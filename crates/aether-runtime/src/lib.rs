//! Inference runtime: KV cache, llama-style forward pass, sampling, streaming.
//!
//! Two execution paths exist and both are real:
//!
//! * **Prefill (batched).** Prompt tokens are processed in chunks. Inside a
//!   chunk each weight row is dequantized *once* and dotted against every token
//!   in the chunk, so quantization overhead is amortised over the batch instead
//!   of paid per token.
//! * **Decode (single token).** Generation advances one position at a time
//!   against the KV cache.
//!
//! Both paths run the same mathematics: RMSNorm → QKV projection → RoPE →
//! grouped-query causal attention → output projection → SwiGLU feed-forward,
//! then final norm and the (possibly tied) output projection.
//!
//! Documented limitations: the KV cache is reset per `generate` call (no
//! multi-turn reuse), there is no paged attention, and speculative decoding is
//! scaffolded in `aether-speculative` but not wired in.

use std::path::Path;
use std::time::Instant;

use aether_core::{AetherError, EngineConfig, KvPrecision, Result, RunMetrics, SamplingConfig};
use aether_memory::{process_memory, MemoryPlan, PlanRequest};
use aether_model::{HParams, Model};
use aether_tensor::rmsnorm;

/// Sliding KV cache for all layers, laid out per position.
pub struct KvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    pub len: usize,
    pub max_len: usize,
    kv_width: usize,
}

impl KvCache {
    pub fn new(n_layer: usize, max_len: usize, kv_width: usize) -> Self {
        KvCache {
            k: (0..n_layer).map(|_| vec![0.0; max_len * kv_width]).collect(),
            v: (0..n_layer).map(|_| vec![0.0; max_len * kv_width]).collect(),
            len: 0,
            max_len,
            kv_width,
        }
    }

    pub fn kv_width(&self) -> usize {
        self.kv_width
    }

    pub fn bytes(&self) -> u64 {
        let per_layer = self.max_len * self.kv_width * 4;
        (per_layer * self.k.len() * 2) as u64
    }

    pub fn reset(&mut self) {
        self.len = 0;
    }

    /// Write K/V for one explicit position.
    fn store_at(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        let off = pos * self.kv_width;
        self.k[layer][off..off + self.kv_width].copy_from_slice(k);
        self.v[layer][off..off + self.kv_width].copy_from_slice(v);
    }
}

/// Deterministic xorshift64* RNG: no dependency, reproducible from a seed.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in [0, 1).
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

/// Sampling: repetition penalty → temperature → top-k → top-p → draw.
pub fn sample(logits: &[f32], cfg: &SamplingConfig, recent: &[u32], rng: &mut Rng) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    let mut logits = logits.to_vec();
    if cfg.repetition_penalty != 1.0 && !recent.is_empty() {
        let window = recent.len().min(64);
        for &id in &recent[recent.len() - window..] {
            if let Some(v) = logits.get_mut(id as usize) {
                if *v > 0.0 {
                    *v /= cfg.repetition_penalty;
                } else {
                    *v *= cfg.repetition_penalty;
                }
            }
        }
    }
    if cfg.greedy() {
        let mut best = 0usize;
        for (i, &v) in logits.iter().enumerate() {
            if v > logits[best] {
                best = i;
            }
        }
        return best as u32;
    }

    let temp = cfg.temperature.max(1e-6);
    for v in logits.iter_mut() {
        *v /= temp;
    }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut kept = idx.len();
    if cfg.top_k > 0 {
        kept = kept.min(cfg.top_k);
    }

    if cfg.top_p < 1.0 && kept > 0 {
        let maxv = idx[..kept].iter().fold(f32::NEG_INFINITY, |m, &i| m.max(logits[i]));
        let denom: f32 = idx[..kept].iter().map(|&i| (logits[i] - maxv).exp()).sum();
        let mut cum = 0.0f32;
        let mut count = 0usize;
        for &i in idx.iter().take(kept) {
            cum += (logits[i] - maxv).exp() / denom;
            count += 1;
            if cum >= cfg.top_p {
                break;
            }
        }
        kept = count.max(1);
    }

    let sel = &idx[..kept.max(1)];
    let maxv = sel.iter().fold(f32::NEG_INFINITY, |m, &i| m.max(logits[i]));
    let mut weights: Vec<f32> = sel.iter().map(|&i| (logits[i] - maxv).exp()).collect();
    let sum: f32 = weights.iter().sum();
    if !(sum > 0.0) {
        return sel[0] as u32;
    }
    for w in weights.iter_mut() {
        *w /= sum;
    }
    let r = rng.next_f32();
    let mut acc = 0.0f32;
    for (k, &i) in sel.iter().enumerate() {
        acc += weights[k];
        if r <= acc {
            return i as u32;
        }
    }
    *sel.last().unwrap() as u32
}

/// A finished generation.
#[derive(Debug, Clone)]
pub struct Generation {
    pub text: String,
    pub ids: Vec<u32>,
    pub prompt_ids: Vec<u32>,
    pub metrics: RunMetrics,
    pub stopped_on_eos: bool,
}

/// The engine: model + configuration + KV cache.
pub struct Engine {
    pub model: Model,
    pub cfg: EngineConfig,
    pub chunk_size: usize,
    kv: KvCache,
    rng: Rng,
    plan: MemoryPlan,
}

impl Engine {
    /// Load a model and prepare the KV cache.
    pub fn load<P: AsRef<Path>>(path: P, cfg: EngineConfig) -> Result<Self> {
        let model = Model::open(path)?;
        let hp = model.hparams.clone();
        // The scheduler is the single source of truth for how many workers to
        // use: an explicit `threads` wins, otherwise it reports the machine's
        // parallelism.
        let sched = aether_scheduler::Scheduler::probe(
            aether_backend_cpu::CAPABILITIES,
            cfg.resolved_threads(),
        );
        let mut cfg = cfg;
        cfg.threads = sched.threads;
        let ctx = cfg.max_context.min(hp.n_ctx).max(16);
        let kv_elem = match cfg.kv_precision {
            KvPrecision::F32 => 4,
            KvPrecision::F16 => 2,
        };
        let plan = aether_memory::plan(&PlanRequest {
            weight_bytes: model.weight_bytes(),
            n_layer: hp.n_layer,
            n_ctx: ctx,
            kv_width: hp.kv_width(),
            kv_element_bytes: kv_elem,
            n_embd: hp.n_embd,
            n_ff: hp.n_ff,
            n_vocab: hp.n_vocab,
            n_head: hp.n_head,
            head_dim: hp.head_dim,
            budget_bytes: cfg.memory_budget_bytes,
        })?;
        if let Some(limit) = cfg.memory_budget_bytes {
            if plan.total_bytes > limit {
                return Err(AetherError::LimitExceeded(plan.summary()));
            }
        }
        let kv = KvCache::new(hp.n_layer, ctx, hp.kv_width());
        let rng = Rng::new(cfg.sampling.seed);
        let chunk_size = cfg.prefill_chunk.max(1);
        Ok(Engine { model, cfg, chunk_size, kv, rng, plan })
    }

    pub fn hparams(&self) -> &HParams {
        &self.model.hparams
    }

    pub fn memory_plan(&self) -> &MemoryPlan {
        &self.plan
    }

    pub fn kv_bytes(&self) -> u64 {
        self.kv.bytes()
    }

    pub fn config_mut(&mut self) -> &mut EngineConfig {
        &mut self.cfg
    }

    /// Tokenize a prompt.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.model.tokenizer.encode(text)
    }

    /// Decode ids to text.
    pub fn decode(&self, ids: &[u32]) -> String {
        self.model.tokenizer.decode(ids)
    }

    /// Process `tokens` starting at `start_pos` and return the logits of the
    /// **last** token in the slice.
    ///
    /// This is the batched path: within a chunk, each weight row is dequantized
    /// once and reused for every token of the chunk.
    fn forward_batch(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<f32>> {
        let hp = self.model.hparams.clone();
        let weights = self.model.weights();
        let threads = self.cfg.resolved_threads();
        let n = tokens.len();
        let n_embd = hp.n_embd;
        let q_width = hp.q_width();
        let kv_width = hp.kv_width();
        let head_dim = hp.head_dim;
        let heads_per_kv = hp.n_head / hp.n_head_kv;

        // Per-token activation vectors.
        let mut x: Vec<Vec<f32>> = Vec::with_capacity(n);
        for &tok in tokens {
            let mut v = vec![0f32; n_embd];
            weights.token_embd.row_into(tok as usize, &mut v)?;
            x.push(v);
        }

        let mut h: Vec<Vec<f32>> = vec![vec![0f32; n_embd]; n];
        let mut q: Vec<Vec<f32>> = vec![vec![0f32; q_width]; n];
        let mut k: Vec<Vec<f32>> = vec![vec![0f32; kv_width]; n];
        let mut v: Vec<Vec<f32>> = vec![vec![0f32; kv_width]; n];
        let mut attn: Vec<Vec<f32>> = vec![vec![0f32; q_width]; n];
        let mut attn_out: Vec<Vec<f32>> = vec![vec![0f32; n_embd]; n];
        let mut gate: Vec<Vec<f32>> = vec![vec![0f32; hp.n_ff]; n];
        let mut up: Vec<Vec<f32>> = vec![vec![0f32; hp.n_ff]; n];
        let mut ffn: Vec<Vec<f32>> = vec![vec![0f32; n_embd]; n];
        let mut scores: Vec<f32> = Vec::new();
        let mut head_out = vec![0f32; head_dim];

        for layer in 0..hp.n_layer {
            let lw = &weights.layers[layer];

            for i in 0..n {
                h[i].copy_from_slice(&rmsnorm(&x[i], &lw.attn_norm, hp.rms_eps));
            }
            aether_backend_cpu::matvec_batch(&lw.wq, &h, &mut q, threads)?;
            aether_backend_cpu::matvec_batch(&lw.wk, &h, &mut k, threads)?;
            aether_backend_cpu::matvec_batch(&lw.wv, &h, &mut v, threads)?;

            for i in 0..n {
                let pos = start_pos + i;
                aether_backend_cpu::rope_inplace(
                    &mut q[i],
                    hp.n_head,
                    head_dim,
                    hp.rope_dim,
                    pos,
                    hp.rope_theta,
                );
                aether_backend_cpu::rope_inplace(
                    &mut k[i],
                    hp.n_head_kv,
                    head_dim,
                    hp.rope_dim,
                    pos,
                    hp.rope_theta,
                );
                self.kv.store_at(layer, pos, &k[i], &v[i]);
            }

            for i in 0..n {
                let positions = start_pos + i + 1;
                for head in 0..hp.n_head {
                    let kv_head = head / heads_per_kv;
                    let qs = &q[i][head * head_dim..(head + 1) * head_dim];
                    aether_backend_cpu::attention_head(
                        qs,
                        &self.kv.k[layer],
                        &self.kv.v[layer],
                        kv_width,
                        kv_head,
                        head_dim,
                        positions,
                        &mut scores,
                        &mut head_out,
                    )?;
                    attn[i][head * head_dim..(head + 1) * head_dim].copy_from_slice(&head_out);
                }
            }

            aether_backend_cpu::matvec_batch(&lw.wo, &attn, &mut attn_out, threads)?;
            for i in 0..n {
                for d in 0..n_embd {
                    x[i][d] += attn_out[i][d];
                }
            }

            for i in 0..n {
                h[i].copy_from_slice(&rmsnorm(&x[i], &lw.ffn_norm, hp.rms_eps));
            }
            aether_backend_cpu::matvec_batch(&lw.gate, &h, &mut gate, threads)?;
            aether_backend_cpu::matvec_batch(&lw.up, &h, &mut up, threads)?;
            for i in 0..n {
                aether_backend_cpu::silu_mul_inplace(&mut gate[i], &up[i])?;
            }
            aether_backend_cpu::matvec_batch(&lw.down, &gate, &mut ffn, threads)?;
            for i in 0..n {
                for d in 0..n_embd {
                    x[i][d] += ffn[i][d];
                }
            }
        }

        self.kv.len = start_pos + n;

        let normed = rmsnorm(&x[n - 1], &weights.output_norm, hp.rms_eps);
        let mut logits = vec![0f32; hp.n_vocab];
        aether_backend_cpu::matvec(&weights.output, &normed, &mut logits, threads)?;
        Ok(logits)
    }

    /// Run the prompt through the model and return the logits of the last
    /// position. Used by `aether logits` for numerical diagnostics.
    pub fn last_logits(&mut self, prompt: &str) -> Result<Vec<f32>> {
        let ids = self.encode(prompt);
        if ids.is_empty() {
            return Err(AetherError::Numeric("prompt produced no tokens".into()));
        }
        if ids.len() > self.kv.max_len {
            return Err(AetherError::LimitExceeded(format!(
                "prompt of {} tokens exceeds the {}-token context",
                ids.len(),
                self.kv.max_len
            )));
        }
        self.kv.reset();
        let mut pos = 0usize;
        let mut logits = Vec::new();
        while pos < ids.len() {
            let end = (pos + self.chunk_size).min(ids.len());
            logits = self.forward_batch(&ids[pos..end], pos)?;
            pos = end;
        }
        Ok(logits)
    }

    /// Generate from a prompt, returning text and metrics.
    pub fn generate(&mut self, prompt: &str, max_new: usize) -> Result<Generation> {
        let mut ids = Vec::new();
        let mut g = self.generate_stream(prompt, max_new, |_, id| {
            ids.push(id);
            true
        })?;
        g.ids = ids;
        Ok(g)
    }

    /// Generate with a per-token callback. Returning `false` cancels generation.
    pub fn generate_stream<F>(
        &mut self,
        prompt: &str,
        max_new: usize,
        mut on_token: F,
    ) -> Result<Generation>
    where
        F: FnMut(&str, u32) -> bool,
    {
        let prompt_ids = self.encode(prompt);
        if prompt_ids.is_empty() {
            return Err(AetherError::Numeric("prompt produced no tokens".into()));
        }
        let ctx = self.kv.max_len;
        if prompt_ids.len() + max_new > ctx {
            return Err(AetherError::LimitExceeded(format!(
                "prompt ({} tokens) + {max_new} new tokens exceed the {ctx}-token context; raise --ctx or shorten the prompt",
                prompt_ids.len()
            )));
        }

        self.kv.reset();
        let eos = self.model.hparams.eos_id;
        let cfg = self.cfg.sampling;
        let mut metrics = RunMetrics {
            prompt_tokens: prompt_ids.len(),
            weight_bytes: self.model.weight_bytes(),
            ..Default::default()
        };

        let t0 = Instant::now();
        let mut logits = Vec::new();
        let mut pos = 0usize;
        while pos < prompt_ids.len() {
            let end = (pos + self.chunk_size).min(prompt_ids.len());
            logits = self.forward_batch(&prompt_ids[pos..end], pos)?;
            pos = end;
        }
        metrics.prompt_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut generated: Vec<u32> = Vec::with_capacity(max_new);
        let mut text = String::new();
        let mut stopped_on_eos = false;
        let t1 = Instant::now();
        let mut history: Vec<u32> = prompt_ids.clone();

        for step in 0..max_new {
            let next = sample(&logits, &cfg, &history, &mut self.rng);
            if next == eos {
                stopped_on_eos = true;
                break;
            }
            generated.push(next);
            history.push(next);
            let piece = self.model.tokenizer.decode_one(next);
            text.push_str(&piece);
            if step == 0 {
                metrics.ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
            }
            if !on_token(&piece, next) {
                break;
            }
            let at = prompt_ids.len() + generated.len() - 1;
            logits = self.forward_batch(&[next], at)?;
        }
        metrics.generation_ms = t1.elapsed().as_secs_f64() * 1000.0;
        metrics.tokens = generated.len();
        if let Some(pm) = process_memory() {
            metrics.peak_rss_bytes = Some(pm.peak_working_set_bytes);
        }

        Ok(Generation {
            text,
            ids: generated,
            prompt_ids,
            metrics,
            stopped_on_eos,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_is_deterministic_and_in_range() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..1000 {
            let x = a.next_f32();
            assert!((0.0..1.0).contains(&x), "{x}");
            assert_eq!(x, b.next_f32());
        }
    }

    #[test]
    fn greedy_sample_picks_argmax() {
        let logits = vec![0.1f32, 3.0, 2.0];
        let cfg = SamplingConfig::default();
        let mut rng = Rng::new(1);
        assert_eq!(sample(&logits, &cfg, &[], &mut rng), 1);
    }

    #[test]
    fn top_k_restricts_sampling_to_best_tokens() {
        let logits = vec![10.0f32, 9.9, 0.0, 0.0];
        let cfg = SamplingConfig {
            temperature: 1.0,
            top_k: 2,
            ..Default::default()
        };
        let mut rng = Rng::new(7);
        for _ in 0..200 {
            let id = sample(&logits, &cfg, &[], &mut rng);
            assert!(id <= 1, "top_k=2 produced token {id}");
        }
    }

    #[test]
    fn top_p_keeps_only_the_nucleus() {
        let logits = vec![8.0f32, 7.9, -8.0, -9.0];
        let cfg = SamplingConfig {
            temperature: 1.0,
            top_p: 0.9,
            ..Default::default()
        };
        let mut rng = Rng::new(11);
        for _ in 0..200 {
            let id = sample(&logits, &cfg, &[], &mut rng);
            assert!(id <= 1, "top_p kept an unlikely token {id}");
        }
    }

    #[test]
    fn repetition_penalty_pushes_repeated_token_down() {
        let logits = vec![2.0f32, 2.0];
        let cfg = SamplingConfig {
            temperature: 1.0,
            repetition_penalty: 4.0,
            ..Default::default()
        };
        let mut rng = Rng::new(3);
        let mut hits = 0;
        for _ in 0..50 {
            if sample(&logits, &cfg, &[0], &mut rng) == 0 {
                hits += 1;
            }
        }
        assert!(hits < 50, "penalty did not reduce the repeated token");
    }

    #[test]
    fn kv_cache_reset_and_bytes() {
        let mut kv = KvCache::new(2, 8, 4);
        assert_eq!(kv.len, 0);
        kv.store_at(0, 3, &[1.0, 2.0, 3.0, 4.0], &[0.0; 4]);
        assert_eq!(kv.k[0][12..16], [1.0, 2.0, 3.0, 4.0]);
        kv.len = 5;
        kv.reset();
        assert_eq!(kv.len, 0);
        assert_eq!(kv.bytes(), (8 * 4 * 4 * 2 * 2) as u64);
    }
}
