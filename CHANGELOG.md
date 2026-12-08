# Changelog

All notable changes to AETHER ENGINE. Numbers quoted here were produced by
commands in this repository on the machine described in `docs/BENCHMARKS.md`.

## [0.2.0] — 2026-12-08

### Added — batched prompt prefill

Prompt tokens are now processed in chunks (`engine.prefill_chunk`, default 64)
through `aether_backend_cpu::matvec_batch`, which dequantizes each weight row
**once** and dots it against every token in the chunk. Generation still decodes
one token at a time against the KV cache.

Measured on SmolLM2-135M-Instruct-Q4_K_M, 5-token prompt, ctx 256, 6 threads:

| Metric | 0.1.0 (per-token prefill) | 0.2.0 (chunked prefill) |
|---|---|---|
| TTFT | 1786.6 ms | 463.7 ms |
| Prompt eval | 2.80 tok/s | 10.79 tok/s |

Logits are bit-identical across the change (`p=0.581629` for `" Paris"`), which
is the evidence that batching changed the schedule and not the mathematics.

### Added — new crates

- `aether-config`: configuration files (`aether.toml`) parsed by a strict
  TOML-subset reader; unknown syntax is an error with a line number, not a
  silent default. Command-line flags override file values.
- `aether-diagnostics`: one JSON/text report combining system memory, process
  working set, device probing and model cost planning (`aether diagnostics`).
- `aether-backend-hip`: AMD scaffold that reports itself unavailable with a
  reason; it never silently participates in scheduling.

### Added — benchmarking and reporting

- `aether bench --runs N`: repeated measurement with min/median/mean/max
  statistics instead of a single run.
- `aether bench --csv <path>`: per-run CSV export (also `docs/bench-aether-engine.csv`).
- `aether diagnostics [--json]`: machine-readable report for bug reports.

### Fixed — three test expectations that were wrong, not the kernels

Running the CPU backend tests after they stopped being blocked by the host
policy exposed assertions whose expected values did not match their own inputs:

- `matvec_matches_manual_product` expected `20.0` where `4·1 + 5·1 + 6·2 = 21`.
- `silu_mul_matches_reference_formula` used the *up* value where the *gate*
  value belongs in `silu(x)·up`.
- `attention_selects_the_matching_key` used keys too small to concentrate the
  softmax under 1/√d scaling; the assertion now also checks that the attention
  weights sum to 1.

Kernel outputs were correct in all three cases; the tests were fixed to state
the right arithmetic, and a new parity test asserts that batched matvec equals
per-token matvec elementwise.

### Changed

- `Engine::load` asks `aether-scheduler` how many workers to use, making the
  scheduler the single source of truth for parallelism.
- Workspace is warning-free (`cargo build --release` emits 0 warnings).
- Removed unused workspace dependency declarations for backends that no crate
  consumes yet.

## [0.1.0] — 2026-12-08

First milestone: a real engine that reads GGUF and generates real tokens.

### Added

- 17-crate workspace, zero external dependencies.
- `aether-storage`: GGUF v2/v3 reader — metadata, tensor table, positioned
  reads with boundary checks.
- `aether-quantization`: F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K,
  Q4_K, Q5_K, Q6_K block decoders.
- `aether-model`: hyper-parameters from metadata, architecture gating (llama
  only, others rejected by name), weight loading with tied-output detection,
  GPT-2 byte-level BPE tokenizer and an approximate SentencePiece path.
- `aether-tensor` and `aether-backend-cpu`: matvec (multi-threaded), RMSNorm,
  RoPE, grouped-query attention, SwiGLU.
- `aether-runtime`: KV cache, forward pass, sampler (greedy/temperature/top-k/
  top-p/repetition penalty), streaming generation with cancellation.
- `aether-api`: HTTP/1.1 server with `/v1/completions`, `/v1/chat/completions`
  (SSE streaming), `/v1/models`, `/health`, bound to loopback.
- `aether-cli`: `info`, `run`, `bench`, `serve`, `devices`, `tokens`, `logits`,
  `dump`.
- `aether-bench`, `aether-scheduler`, `aether-memory`, `aether-speculative`,
  `aether-core`, and the CUDA/Vulkan/Metal/NPU scaffolds (honest: unavailable).

### Fixed during the milestone

- GPT-2 byte-to-unicode table was indexed by *position* instead of by *byte
  value*, which shifted every token id and produced byte soup.
- Q6_K scale factors were read as `u8` instead of `i8`, inverting the sign of 14
  tensors in the target model.

Both bugs were found by cross-checking Rust against an independent pure-Python
reference, not by inspection.

### Verified

- Tokenizer parity: `"The capital of France is"` → `[504, 3575, 282, 4649, 314]`.
- Inference parity: top-1 for that prompt is `7042 " Paris"` at `p=0.5816`.
- Dequantization parity for Q8_0, Q5_0, Q4_K, Q6_K against `tools/gguf_inspect.py`.
