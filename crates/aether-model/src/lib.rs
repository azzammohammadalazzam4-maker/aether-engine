//! Model layer: architecture detection, hyper-parameters and weight loading.
//!
//! Supported architecture in Milestone 1: `llama` (which covers TinyLlama,
//! SmolLM/SmolLM2, Llama 2/3-family GGUF files without exotic rope scaling).
//! Unknown architectures are rejected with an explicit error rather than being
//! loaded as if they were llama models.

pub mod tokenizer;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use aether_core::{AetherError, Result};
use aether_quantization::GgmlType;
use aether_storage::{GgufFile, MetaValue};
use aether_tensor::QuantMatrix;

pub use tokenizer::{Tokenizer, TokenizerKind};

/// Architectures this build can execute.
pub const SUPPORTED_ARCHITECTURES: &[&str] = &["llama"];

/// Hyper-parameters read from GGUF metadata.
#[derive(Clone, Debug)]
pub struct HParams {
    pub arch: String,
    pub name: String,
    pub n_vocab: usize,
    pub n_ctx: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub rope_dim: usize,
    pub rms_eps: f32,
    pub eos_id: u32,
    pub bos_id: u32,
}

impl HParams {
    /// Derive hyper-parameters from the metadata table.
    pub fn from_metadata(meta: &BTreeMap<String, MetaValue>) -> Result<Self> {
        let arch = meta
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .ok_or_else(|| AetherError::InvalidFormat("missing general.architecture".into()))?
            .to_string();

        if !SUPPORTED_ARCHITECTURES.contains(&arch.as_str()) {
            return Err(AetherError::UnsupportedArchitecture(format!(
                "'{arch}' is not implemented in this build (supported: {})",
                SUPPORTED_ARCHITECTURES.join(", ")
            )));
        }

        let get_u = |key: &str| -> Option<usize> {
            meta.get(&format!("{arch}.{key}"))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
        };
        let get_f = |key: &str| -> Option<f32> {
            meta.get(&format!("{arch}.{key}"))
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
        };

        let n_embd = get_u("embedding_length")
            .ok_or_else(|| AetherError::InvalidFormat("{arch}.embedding_length missing".into()))?;
        let n_layer = get_u("block_count")
            .ok_or_else(|| AetherError::InvalidFormat("{arch}.block_count missing".into()))?;
        let n_head = get_u("attention.head_count")
            .ok_or_else(|| AetherError::InvalidFormat("{arch}.attention.head_count missing".into()))?;
        let n_head_kv = get_u("attention.head_count_kv").unwrap_or(n_head);
        let head_dim = get_u("attention.key_length")
            .or_else(|| get_u("attention.head_dim"))
            .unwrap_or(n_embd / n_head);
        let n_ff = get_u("feed_forward_length")
            .ok_or_else(|| AetherError::InvalidFormat("{arch}.feed_forward_length missing".into()))?;
        let n_vocab = get_u("vocab_size").unwrap_or_else(|| {
            meta.get("tokenizer.ggml.tokens")
                .and_then(|v| v.as_array())
                .map(|a| a.len())
                .unwrap_or(0)
        });
        if n_vocab == 0 {
            return Err(AetherError::InvalidFormat("vocabulary size is zero".into()));
        }
        if n_embd % n_head != 0 && head_dim * n_head != n_embd {
            return Err(AetherError::InvalidFormat(format!(
                "embedding {n_embd} is not compatible with {n_head} heads"
            )));
        }
        if n_head % n_head_kv != 0 {
            return Err(AetherError::InvalidFormat(format!(
                "{n_head} query heads are not a multiple of {n_head_kv} KV heads"
            )));
        }

        let rope_theta = get_f("rope.freq_base").unwrap_or(10000.0);
        let rope_dim = get_u("rope.dimension_count").unwrap_or(head_dim);
        let rms_eps = get_f("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);

        let tok_u32 = |k: &str, d: u32| -> u32 {
            meta.get(k).and_then(|v| v.as_u64()).map(|v| v as u32).unwrap_or(d)
        };

        Ok(HParams {
            arch: arch.clone(),
            name: meta
                .get("general.name")
                .and_then(|v| v.as_str())
                .unwrap_or("(unnamed)")
                .to_string(),
            n_vocab,
            n_ctx: get_u("context_length").unwrap_or(2048),
            n_embd,
            n_ff,
            n_layer,
            n_head,
            n_head_kv,
            head_dim,
            rope_theta,
            rope_dim,
            rms_eps,
            eos_id: tok_u32("tokenizer.ggml.eos_token_id", 2),
            bos_id: tok_u32("tokenizer.ggml.bos_token_id", 1),
        })
    }

    pub fn kv_width(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    pub fn q_width(&self) -> usize {
        self.n_head * self.head_dim
    }

    /// Bytes needed for the KV cache at a given context length (f32).
    pub fn kv_cache_bytes(&self, tokens: usize, elem: usize) -> u64 {
        let per_layer = 2 * self.kv_width() * tokens * elem;
        (per_layer * self.n_layer) as u64
    }

    pub fn summary(&self) -> String {
        format!(
            "{} ({}): {} layers, embd {}, ff {}, {} heads ({} kv), head_dim {}, ctx {}, vocab {}, rope θ {:.0}, rms ε {:.1e}",
            self.name,
            self.arch,
            self.n_layer,
            self.n_embd,
            self.n_ff,
            self.n_head,
            self.n_head_kv,
            self.head_dim,
            self.n_ctx,
            self.n_vocab,
            self.rope_theta,
            self.rms_eps
        )
    }
}

/// Per-layer weights.
pub struct LayerWeights {
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub wq: QuantMatrix,
    pub wk: QuantMatrix,
    pub wv: QuantMatrix,
    pub wo: QuantMatrix,
    pub gate: QuantMatrix,
    pub up: QuantMatrix,
    pub down: QuantMatrix,
}

impl LayerWeights {
    pub fn stored_bytes(&self) -> u64 {
        (self.wq.bytes() + self.wk.bytes() + self.wv.bytes() + self.wo.bytes() + self.gate.bytes()
            + self.up.bytes()
            + self.down.bytes()) as u64
            + (self.attn_norm.len() + self.ffn_norm.len()) as u64 * 4
    }
}

/// Fully materialized model weights (Milestone 1: resident in RAM).
pub struct Weights {
    pub token_embd: QuantMatrix,
    pub output: QuantMatrix,
    /// True when the file has no `output.weight` and the output projection is
    /// the (cloned) token embedding matrix.
    pub tied_output: bool,
    pub output_norm: Vec<f32>,
    pub layers: Vec<LayerWeights>,
}

impl Weights {
    pub fn stored_bytes(&self) -> u64 {
        let output_bytes = if self.tied_output { 0 } else { self.output.bytes() };
        let mut total = (self.token_embd.bytes() + output_bytes) as u64
            + self.output_norm.len() as u64 * 4;
        for l in &self.layers {
            total += l.stored_bytes();
        }
        total
    }
}

/// An opened model: metadata, tokenizer and (optionally) loaded weights.
pub struct Model {
    pub path: PathBuf,
    pub gguf: GgufFile,
    pub hparams: HParams,
    pub tokenizer: Tokenizer,
    pub weights: Option<Weights>,
}

impl Model {
    /// Open the container and parse metadata without reading tensor payloads.
    pub fn open_meta<P: AsRef<Path>>(path: P) -> Result<Self> {
        let gguf = GgufFile::open(path)?;
        let hparams = HParams::from_metadata(gguf.metadata())?;
        let tokenizer = Tokenizer::from_metadata(gguf.metadata())?;
        if tokenizer.vocab_size() != hparams.n_vocab {
            return Err(AetherError::InvalidFormat(format!(
                "metadata vocab_size {} disagrees with tokenizer vocabulary {}",
                hparams.n_vocab,
                tokenizer.vocab_size()
            )));
        }
        let path = gguf.path().to_path_buf();
        Ok(Model { path, gguf, hparams, tokenizer, weights: None })
    }

    /// Open and load every weight tensor into memory.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mut model = Self::open_meta(path)?;
        model.weights = Some(model.load_weights()?);
        Ok(model)
    }

    /// Tensor types present in the file, for diagnostics.
    pub fn tensor_type_histogram(&self) -> Vec<(String, usize, u64)> {
        let mut map: BTreeMap<String, (usize, u64)> = BTreeMap::new();
        for t in self.gguf.tensors() {
            let e = map.entry(t.ty.name().to_string()).or_insert((0, 0));
            e.0 += 1;
            e.1 += t.byte_len().unwrap_or(0) as u64;
        }
        map.into_iter().map(|(k, (n, b))| (k, n, b)).collect()
    }

    fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<QuantMatrix> {
        let info = self
            .gguf
            .tensor(name)
            .ok_or_else(|| AetherError::NotFound(format!("tensor {name}")))?;
        if info.row_len() != cols {
            return Err(AetherError::InvalidFormat(format!(
                "tensor {name}: row length {} != expected {cols}",
                info.row_len()
            )));
        }
        if info.rows() != rows {
            return Err(AetherError::InvalidFormat(format!(
                "tensor {name}: {} rows != expected {rows}",
                info.rows()
            )));
        }
        let bytes = self.gguf.tensor_bytes(name)?;
        QuantMatrix::new(info.ty, rows, cols, bytes)
    }

    fn f32_vector(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        let info = self
            .gguf
            .tensor(name)
            .ok_or_else(|| AetherError::NotFound(format!("tensor {name}")))?;
        if info.elements() != len {
            return Err(AetherError::InvalidFormat(format!(
                "tensor {name}: {} elements != expected {len}",
                info.elements()
            )));
        }
        let bytes = self.gguf.tensor_bytes(name)?;
        let mut out = vec![0f32; len];
        aether_quantization::dequantize(info.ty, &bytes, &mut out)?;
        Ok(out)
    }

    /// Load all weights. Fails loudly if a required tensor is missing.
    pub fn load_weights(&self) -> Result<Weights> {
        let hp = &self.hparams;
        let token_embd = self.matrix("token_embd.weight", hp.n_vocab, hp.n_embd)?;
        let tied_output = self.gguf.tensor("output.weight").is_none();
        let output = if !tied_output {
            self.matrix("output.weight", hp.n_vocab, hp.n_embd)?
        } else {
            // tied embeddings
            let bytes = self.gguf.tensor_bytes("token_embd.weight")?;
            QuantMatrix::new(token_embd.ty(), hp.n_vocab, hp.n_embd, bytes)?
        };
        let output_norm = self.f32_vector("output_norm.weight", hp.n_embd)?;

        let mut layers = Vec::with_capacity(hp.n_layer);
        for i in 0..hp.n_layer {
            let p = |suffix: &str| format!("blk.{i}.{suffix}");
            layers.push(LayerWeights {
                attn_norm: self.f32_vector(&p("attn_norm.weight"), hp.n_embd)?,
                ffn_norm: self.f32_vector(&p("ffn_norm.weight"), hp.n_embd)?,
                wq: self.matrix(&p("attn_q.weight"), hp.q_width(), hp.n_embd)?,
                wk: self.matrix(&p("attn_k.weight"), hp.kv_width(), hp.n_embd)?,
                wv: self.matrix(&p("attn_v.weight"), hp.kv_width(), hp.n_embd)?,
                wo: self.matrix(&p("attn_output.weight"), hp.n_embd, hp.q_width())?,
                gate: self.matrix(&p("ffn_gate.weight"), hp.n_ff, hp.n_embd)?,
                up: self.matrix(&p("ffn_up.weight"), hp.n_ff, hp.n_embd)?,
                down: self.matrix(&p("ffn_down.weight"), hp.n_embd, hp.n_ff)?,
            });
        }
        Ok(Weights { token_embd, output, tied_output, output_norm, layers })
    }

    pub fn weights(&self) -> &Weights {
        self.weights
            .as_ref()
            .expect("weights not loaded; call Model::open")
    }

    /// Bytes the loaded weights occupy (stored quantized payload).
    pub fn weight_bytes(&self) -> u64 {
        self.weights.as_ref().map(|w| w.stored_bytes()).unwrap_or(0)
    }

    /// Report of the quantization mix, e.g. `Q5_0: 150 tensors (58 MiB)`.
    pub fn quantization_report(&self) -> String {
        self.tensor_type_histogram()
            .into_iter()
            .map(|(name, n, b)| format!("{name}: {n} tensors ({:.1} MiB)", b as f64 / 1048576.0))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// Encode a matrix as F32 bytes (helper for tests and tooling).
pub fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Convenience constructor used by tests: an F32 matrix.
pub fn f32_matrix(rows: usize, cols: usize, values: &[f32]) -> Result<QuantMatrix> {
    if values.len() != rows * cols {
        return Err(AetherError::Numeric("f32_matrix size mismatch".into()));
    }
    QuantMatrix::new(GgmlType::F32, rows, cols, f32_bytes(values))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(pairs: &[(&str, MetaValue)]) -> BTreeMap<String, MetaValue> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
    }

    fn llama_meta() -> BTreeMap<String, MetaValue> {
        meta(&[
            ("general.architecture", MetaValue::Str("llama".into())),
            ("general.name", MetaValue::Str("unit-test".into())),
            ("llama.embedding_length", MetaValue::U32(64)),
            ("llama.block_count", MetaValue::U32(2)),
            ("llama.attention.head_count", MetaValue::U32(4)),
            ("llama.attention.head_count_kv", MetaValue::U32(2)),
            ("llama.feed_forward_length", MetaValue::U32(128)),
            ("llama.context_length", MetaValue::U32(512)),
            ("llama.vocab_size", MetaValue::U32(32)),
            ("llama.rope.freq_base", MetaValue::F32(10000.0)),
            ("llama.attention.layer_norm_rms_epsilon", MetaValue::F32(1e-5)),
        ])
    }

    #[test]
    fn parses_llama_hparams_and_derives_head_dim() {
        let hp = HParams::from_metadata(&llama_meta()).unwrap();
        assert_eq!(hp.n_embd, 64);
        assert_eq!(hp.head_dim, 16);
        assert_eq!(hp.n_head_kv, 2);
        assert_eq!(hp.q_width(), 64);
        assert_eq!(hp.kv_width(), 32);
        assert_eq!(hp.rope_theta, 10000.0);
        assert!(hp.summary().contains("llama"));
    }

    #[test]
    fn rejects_unknown_architecture_explicitly() {
        let mut m = llama_meta();
        m.insert("general.architecture".into(), MetaValue::Str("qwen2".into()));
        let e = HParams::from_metadata(&m).unwrap_err();
        let msg = format!("{e}");
        assert!(msg.contains("unsupported architecture"), "{msg}");
        assert!(msg.contains("qwen2"), "{msg}");
    }

    #[test]
    fn rejects_missing_required_keys() {
        let mut m = llama_meta();
        m.remove("llama.block_count");
        let e = HParams::from_metadata(&m).unwrap_err();
        assert!(format!("{e}").contains("block_count"), "{e}");
    }

    #[test]
    fn rejects_head_mismatch() {
        let mut m = llama_meta();
        m.insert("llama.attention.head_count_kv".into(), MetaValue::U32(3));
        let e = HParams::from_metadata(&m).unwrap_err();
        assert!(format!("{e}").contains("not a multiple"), "{e}");
    }

    #[test]
    fn kv_cache_bytes_scale_with_context() {
        let hp = HParams::from_metadata(&llama_meta()).unwrap();
        let a = hp.kv_cache_bytes(128, 4);
        let b = hp.kv_cache_bytes(256, 4);
        assert_eq!(b, a * 2);
        // 2 * kv_width(32) * 128 tokens * 4 bytes * 2 layers
        assert_eq!(a, 2 * 32 * 128 * 4 * 2);
    }

    #[test]
    fn f32_matrix_helper_validates_size() {
        assert!(f32_matrix(2, 2, &[1.0, 2.0, 3.0, 4.0]).is_ok());
        assert!(f32_matrix(2, 2, &[1.0, 2.0, 3.0]).is_err());
    }
}
