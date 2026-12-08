# Roadmap

Founder & Project Director: **Mohammad Hossam Alazzam**

Status vocabulary is strict:

- **done** — implemented and verified by a command whose output is in `docs/`.
- **partial** — works for a documented subset; the limits are written down.
- **scaffold** — interface exists, reports unavailable, no kernels.
- **planned** — not started.

## Milestone 1 — Workspace, format, primitives · **done**

Rust workspace (17 crates), GGUF v2/v3 reader, quantization decoders, CPU tensor
primitives, GPT-2 BPE tokenizer, model metadata and weight loading, architecture
gating. Verified by `aether info`, `aether tokens`, `aether logits`.

## Milestone 2 — Real CPU inference · **done**

Full llama-style forward pass on real weights, KV cache, sampler, streaming
generation, CLI, HTTP API. Verified by generating coherent text from
SmolLM2-135M-Instruct-Q4_K_M at 2.4–2.6 tok/s on this machine.

## Milestone 3 — Memory intelligence · **partial**

Done:
- memory planner that computes weights + KV + activations against a budget and
  refuses over-budget plans (`aether_memory::plan`);
- measured system memory and process working set (`aether diagnostics`);
- batched prefill that bounds per-chunk activation memory;
- KV cache sized from the requested context.

Planned:
- mmap-based weight residency with page-fault-driven loading;
- direct I/O and overlapped reads benchmarked against mmap per platform;
- layer-aware prefetch (the `prefetch` flag exists but has no I/O behind it yet —
  do not treat it as active);
- KV quantization to F16 and 8-bit with a documented accuracy check;
- prefix caching across requests.

## Milestone 4 — GPU backends · **scaffold / planned**

CUDA, Vulkan, Metal and HIP crates exist and report unavailability with reasons.
No kernels, no device memory management, no parity tests yet. They are never
selected by the scheduler.

Order of work: CUDA (matvec + rmsnorm + rope), then Vulkan (portability), then
Metal (Apple), then HIP.

## Milestone 5 — Adaptive scheduler, speculative decoding, adaptive precision · **partial**

Done:
- capability discovery and operation routing by advertised capability;
- thread count resolved through the scheduler;
- speculator scaffolding with acceptance-rate accounting and tests.

Planned:
- cost model from measured bandwidth and kernel timings per device;
- hybrid CPU/GPU layer placement;
- draft-model speculative decoding wired into the generation loop with automatic
  disable when it measures slower;
- precision policy driven by layer sensitivity measurements.

## Milestone 6 — API, diagnostics, benchmarks · **done (local scope)**

Done:
- HTTP API with OpenAI-compatible endpoints and SSE streaming on loopback;
- `aether diagnostics` (JSON + text);
- benchmark suite with multi-run statistics, JSON and CSV export;
- external command timing for comparing against another runtime.

Planned:
- cross-platform CI matrix (Linux/macOS/Windows runners);
- long-context stability runs (4k, 8k) once KV reuse lands.

## Milestone 7 — Optimization and release · **planned**

- SIMD kernels (AVX2/NEON) with runtime dispatch;
- direct quantized dot products (no row dequantization to f32);
- KV reuse across turns;
- continuous batching for the server;
- reproducible release artifacts and signed checksums.

## Explicit non-goals

- Training or fine-tuning.
- A hosted service or telemetry.
- Claiming support for a model architecture before reference logits match.
- Presenting llama.cpp as a dependency: it is a *comparison target* only, and
  only when it is installed on the measuring machine.
