# AETHER ENGINE — Architecture

**Founder & Project Director:** Mohammad Hossam Alazzam (محمد حسام العزام)
**License:** MIT
**Document scope:** the design as implemented in Milestone 1. Everything marked
*planned* is not present in the code and must not be assumed.

---

## 1. Goals and non-goals

Goals for the first milestone:

1. Read a real GGUF container (v2/v3) without a wrapper library.
2. Decode the stored block formats (Q8_0/Q5_0/Q6_K/Q4_K/F16/F32) correctly.
3. Execute a real llama-architecture transformer on the CPU.
4. Produce tokens whose correctness is *measured*, not asserted.
5. Report memory and speed honestly, with tools that reproduce the numbers.

Non-goals for Milestone 1 (explicitly out of scope):

* GPU/NPU execution. The backends are scaffolded and report themselves
  unavailable; no work is dispatched to them.
* Multi-turn KV reuse, continuous batching, paged attention.
* Streaming model weights from disk (the tiered memory engine).
* Universal model support: only the `llama` architecture is executed, and
  unsupported architectures are rejected by name.

## 2. Crate map

```
aether-core          errors, config, device descriptors, metrics, versioning
aether-quantization  ggml block identification + dequantization kernels
aether-tensor        dense f32 tensor, row-major quantized matrix, math primitives
aether-storage       GGUF v2/v3 reader (header, metadata, tensor table, positioned reads)
aether-model         hyper-parameters, tokenizer, weight loading, architecture gate
aether-memory        system memory probe, RSS probe, budget planning
aether-scheduler     device probing, capability-based routing, cost ordering
aether-backend-cpu   matvec, RoPE, SwiGLU, GQA attention (the only enabled backend)
aether-backend-*     cuda / vulkan / metal / npu: probe-only scaffolds
aether-speculative   speculative decoding contract (not enabled)
aether-runtime       KV cache, forward pass, sampling, streaming generation
aether-api           OpenAI-compatible HTTP server (std-only HTTP/1.1 + JSON)
aether-bench         measurement harness, external baseline runner
aether-cli           `aether info|run|bench|serve|devices|tokens|logits|dump`
```

Dependency direction is strictly downward: `runtime` may use `model`, but
`model` never knows about `runtime`; backends never know about models.

## 3. Data path

```
GGUF file
  │  aether-storage: header + metadata + tensor table (positioned reads)
  ▼
HParams  ──────────────► architecture gate (llama only)
Tokenizer ─────────────► byte-level BPE (exact) / SPM (approximate)
  │
  ▼
Weights: QuantMatrix per tensor  (raw quantized bytes, never expanded up front)
  │
  ▼  per token, per layer
rmsnorm → QKV matvec → RoPE → GQA attention over KV cache → out-proj
       → residual → rmsnorm → gate/up matvec → SwiGLU → down matvec → residual
  │
  ▼
final rmsnorm → output matvec (tied to token embeddings when the file has no
`output.weight`) → logits → sampler → token → decode → stream
```

Rationale: keeping weights in their stored form means a 6.17-bit/weight model
occupies ~99 MiB instead of ~540 MiB in f32, which is what makes 8 GiB laptops
viable. The cost is a per-row dequantization inside the matvec, measured in
§8 of `MILESTONE-1.md`.

## 4. Memory model

`aether-memory` provides:

* `system_memory()` — physical total/available via `GlobalMemoryStatusEx`
  (Windows) or `/proc/meminfo` (Linux).
* `process_memory()` — working set / peak working set for RSS reporting.
* `plan(PlanRequest)` — closed-form estimate:
  `weights + KV(2 × layers × kv_width × ctx × elem) + activations`, compared
  against 75 % of available RAM (or an explicit `--budget`).

Milestone 1 loads weights fully into RAM and keeps a fixed-size KV cache.
Tiered storage, prefetching, page-cache awareness, eviction and thrashing
protection are Milestone 2; the crate currently exposes the measurement half of
that design rather than pretending the rest exists.

## 5. Scheduler and backends

`aether-scheduler::Scheduler::probe()` builds a device table. Each entry carries
`available`, the capability list, and an estimated throughput used only to order
candidates. Dispatch asks `select(op)`; if no device advertises the operation,
the call fails with `Unsupported` instead of quietly falling back.

CPU capabilities in this build: `matvec, rmsnorm, rope, attention, swiglu,
sampling`. CUDA/Vulkan/Metal/NPU report `available = false` with the reason.

## 6. Numerical correctness strategy

Correctness is established by cross-implementation agreement, not by trusting a
single implementation:

1. `tools/gguf_inspect.py` parses the container and dequantizes blocks in pure
   Python, independently of the Rust code.
2. `aether dump --tensor <name> --row N` prints the Rust decoder's values for
   the same row.
3. The two are compared value by value (first 8 values + mean/std/min/max).
   Q8_0, Q5_0, Q4_K and Q6_K have been reconciled this way; two real bugs were
   found and fixed by this procedure (see `MILESTONE-1.md` §7).
4. `tools/reference_bpe.py` mirrors the tokenizer to pin down exact token ids.
5. `crates/aether-runtime/tests/model_golden.rs` asserts the model's measurable
   behaviour: tokenizer ids, top-1 next token (" Paris", id 7042) and a coherent
   greedy continuation.

## 7. Concurrency model

* `matvec` is row-parallel using `std::thread::scope`; each worker owns a
  contiguous row block and a private dequantization scratch buffer, so there is
  no locking on the hot path.
* The HTTP server serialises requests behind one engine mutex. That is correct
  but not concurrent; continuous batching is the intended fix.
* Sampling is deterministic given a seed (`xorshift64*`).

## 8. Configurations and defaults

| Setting | Default | Notes |
|---|---|---|
| threads | cores − 1 (min 1) | CPU is the only backend |
| max_context | 2048, capped by model | KV cache is allocated at this size |
| KV precision | f32 | f16 field exists; f16 storage is Milestone 2 |
| precision policy | `Stored` | keeps quantized weights resident |
| temperature | 0.0 (greedy) | top-k 0, top-p 1.0, repetition 1.0 |
| seed | 0xA37E2026 | reproducible sampling |

## 9. Build configuration note (this machine)

The development machine enforces a Device Guard/Application Control policy that
blocks dynamically linked, unsigned executables. `.cargo/config.toml` therefore
sets `-C target-feature=+crt-static`; without it the binary builds but cannot be
executed locally. This does not affect the source or other platforms.

## 10. Known gaps (kept explicit)

* Prompt tokens are evaluated one by one: no batched prompt prefill.
* The KV cache is reset for every `generate` call.
* SentencePiece tokenizers use a greedy longest-match approximation.
* Only `llama` architecture; `qwen2`-style QKV biases are not implemented.
* No mmap: the tensor table is validated up front, payloads are read with
  positioned reads, and weights are then held in RAM.
* No GPU/NPU kernels, no speculative decoding, no continuous batching.

## Execution paths (0.2.0)

The runtime has exactly two execution paths and both run the same mathematics.

### Prefill — batched

```
tokens[start..end]  (chunk, default 64)
   │
   ├─ embed each token                        x[i] : Vec<f32>
   ├─ per layer:
   │    rmsnorm(x[i])                          (per token)
   │    matvec_batch(Wq, Wk, Wv, h[..])        row dequantized ONCE per chunk
   │    rope(q[i], k[i], pos = start + i)
   │    kv.store_at(layer, pos, k[i], v[i])
   │    attention over 0..=pos  per token      (causal, GQA)
   │    matvec_batch(Wo, attn[..]) + residual
   │    rmsnorm → matvec_batch(gate, up) → swiglu → matvec_batch(down) + residual
   └─ final norm → matvec(output) → logits of the LAST token
```

`matvec_batch` (in `aether-backend-cpu`) writes into a row-major scratch matrix
owned by disjoint worker ranges, then transposes into `out[batch][row]`. The
transpose costs `O(rows × batch)` against a matvec cost of
`O(rows × cols × batch)`, and in exchange every weight row is dequantized once
per chunk instead of once per token. This is what took prompt evaluation from
2.80 tok/s to ~10–15 tok/s on the reference model.

The batch path is validated by `batched_matvec_matches_single_token_matvec`,
which asserts elementwise equality with the per-token path, and by the fact that
the reference prompt's logits are unchanged (`p=0.581629` for `" Paris"`).

### Decode — single token

One position per step against the KV cache, exactly the same operators with
`batch = 1`, then sampling (repetition penalty → temperature → top-k → top-p →
draw) and streaming to the caller. `on_token` returning `false` cancels the
generation.

### What batching does *not* change

Decode throughput. Prompt batching amortises *dequantization* over tokens; a
single generated token has nothing to amortise. Generation speed on this host is
bounded by memory bandwidth while streaming ~99 MiB of quantized weights per
token, which is the documented reason decode sits at single digits of tok/s.

## Configuration and diagnostics (0.2.0)

Two new crates sit around the engine without entering the hot path:

- `aether-config` parses a strict TOML subset (`[section]`, `key = value`, ints,
  floats, strings, bools, `#` comments). Unknown syntax is an error with a line
  number; there is no silent defaulting. Precedence is
  flag > file > built-in default, and `aether.toml` in the repository root is a
  complete commented example.
- `aether-diagnostics` composes system memory, process working set, device
  probes and the model's memory plan into one JSON document or a text report.
  It reads; it never estimates a field it cannot measure (`null`, not `0`).

Backends: `aether-backend-hip` joins the CUDA/Vulkan/Metal/NPU scaffolds. All of
them return `available: false` with a reason from `probe()`, and the scheduler
routes only to devices that advertise the specific capability an operation
needs, so a scaffold can never be selected by accident.
