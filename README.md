# AETHER ENGINE

Hardware-adaptive local AI inference engine, written from scratch in Rust.
No llama.cpp wrapper, no mock kernels: the runtime loads a real GGUF model,
dequantizes real tensors and generates real tokens on the CPU.

- **Founder & Project Director:** Mohammad Hossam Alazzam (محمد حسام العزام)
- **Studio:** PSHE Studio
- **License:** MIT
- **Status:** Milestone 2 complete (real CPU inference + chunked prefill),
  Milestone 3 partial — see [ROADMAP.md](ROADMAP.md)
- **Platform tested:** Windows 11 x86_64, 6 logical cores, 7.69 GiB RAM, CPU only

![AETHER ENGINE running on a real GGUF model](docs/demo/aether-demo.png)

*Verbatim output of a real session on the machine listed above — window chrome and
colours are added, every number is the engine's own. The same run is saved as
text in [`docs/demo/real-output.txt`](docs/demo/real-output.txt).*

## How it works

One binary, four stages, no hidden runtime:

1. **Parse.** `aether-storage` reads the GGUF header and tensor directory, checks
   every offset against the file boundary, and hands `aether-model` the metadata.
   Architecture is detected by name and anything that is not `llama` is rejected
   before a byte of weights is touched.
2. **Plan.** `aether-memory` turns the tensor table into a memory budget (weights +
   KV cache + activations) and `aether-scheduler` probes the CPU, picks the
   thread count and routes the work to a backend. A backend that cannot run an
   operation says so — nothing falls back silently.
3. **Load.** Weight blocks stay in their GGML quantized form (Q4_K, Q6_K, Q8_0 …).
   They are dequantized per row, on use, so a 135M model costs ~99 MiB instead of
   ~390 MiB of f32.
4. **Run.** `aether-runtime` embeds the prompt, prefills it in chunks through the
   CPU kernels (RMSNorm → QKV → RoPE → GQA attention → SwiGLU, all in f32 per row),
   writes K/V into the cache, then samples one token at a time through softmax with
   temperature, top-k, top-p and repetition penalty.

The output surface is the CLI (`run`, `logits`, `bench`, `diagnostics`, …) or the
OpenAI-compatible loopback server. Full crate graph, data flow and failure modes:
[ARCHITECTURE.md](ARCHITECTURE.md).

## Proof it is real inference

```
$ aether logits -m models/SmolLM2-135M-Instruct-Q4_K_M.gguf -p "The capital of France is"
    7042 p=0.581629 logit= 16.7698  " Paris"      ← correct next token
     260 p=0.173345 logit= 15.5592  " the"

$ aether run -m models/SmolLM2-135M-Instruct-Q4_K_M.gguf -p "The capital of France is" -n 32
 Paris. Paris is a city known for its historical landmarks, art museums,
 fashion, gastronomy, and culture. It is the political and economic center of France,
```

Measured on this machine: **TTFT 494 ms (median of 3), prompt eval 10.1 tok/s,
generation 4.1 tok/s, peak RSS 162.7 MiB**. Full protocol and raw CSV:
[BENCHMARKS.md](BENCHMARKS.md).

## Quick start

```bash
cargo build --release

# 1. inspect a GGUF before spending RAM on it
./target/release/aether info models/SmolLM2-135M-Instruct-Q4_K_M.gguf

# 2. generate
./target/release/aether run -m models/SmolLM2-135M-Instruct-Q4_K_M.gguf \
    -p "The capital of France is" -n 32 --ctx 256

# 3. with a config file (flags still win)
./target/release/aether run -m models/model.gguf -c aether.toml -p "Hello"

# 4. reproducible measurement: median of 5 runs + CSV
./target/release/aether bench -m models/model.gguf -n 32 --ctx 256 --runs 5 \
    --csv docs/bench-aether-engine.csv

# 5. what is this machine, and what will the model cost?
./target/release/aether diagnostics -m models/model.gguf --json

# 6. OpenAI-compatible local server (loopback only)
./target/release/aether serve -m models/model.gguf --port 8088
```

## Workspace layout

| Crate | Responsibility |
|---|---|
| `aether-core` | errors, config types, device descriptors, versioning |
| `aether-quantization` | ggml block formats (F32/F16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K), dequantization |
| `aether-tensor` | f32 tensor primitives and quantized row-major matrices |
| `aether-storage` | GGUF v2/v3 reader, metadata model, boundary-checked tensor payload access |
| `aether-model` | architecture detection and gating, hyper-parameters, tokenizers (byte-level BPE + SPM), weight loading |
| `aether-memory` | memory budget planning, RAM/VRAM/SSD awareness, KV-cache sizing |
| `aether-scheduler` | hardware probing, capability routing, thread-count authority |
| `aether-backend-cpu` | CPU kernels: quantized matvec **and batched matvec**, RMSNorm, RoPE, GQA attention, SwiGLU |
| `aether-backend-cuda` / `-vulkan` / `-metal` / `-hip` / `-npu` | device backends — all report `unavailable` with a reason; no kernels yet |
| `aether-runtime` | batched prefill, KV cache, forward pass, sampling, streaming generation |
| `aether-speculative` | speculative decoding scaffolding (acceptance accounting + tests) |
| `aether-config` | configuration files (strict TOML subset) |
| `aether-diagnostics` | memory/device/model reports as JSON or text |
| `aether-api` | OpenAI-compatible HTTP server (std only, loopback default) |
| `aether-bench` | benchmark harness: multi-run statistics, JSON, CSV, external timing |
| `aether-cli` | `info` / `run` / `bench` / `serve` / `devices` / `diagnostics` / `tokens` / `logits` / `dump` |

## Design constraints

1. **Zero third-party runtime dependencies.** `std` only, so the inference path is
   auditable end to end and builds offline on machines without a C toolchain.
2. **Backends are isolated behind capability checks.** A backend that cannot
   execute an operation reports `Unsupported` or `unavailable` with a reason;
   there is no silent fallback to a mock or a different device.
3. **Every optimization is backed by a measurement**, and the measurement is
   published with its worst run, not just its best.
4. **Model files are never modified.** They are opened read-only.

## What works today

- GGUF v2/v3 parsing with boundary checks and a memory plan printed by `info`.
- Twelve block formats, dequantization verified against an independent Python
  reference for Q8_0, Q5_0, Q4_K and Q6_K.
- GPT-2 byte-level BPE that matches the reference token ids exactly; an
  approximate SentencePiece path, documented as approximate.
- llama-family forward pass (GQA, RoPE, RMSNorm, SwiGLU), tied output weights.
- Chunked prefill (3.9× prompt throughput), KV cache, greedy/temperature/top-k/
  top-p/repetition-penalty sampling, seed control, streaming, cancellation.
- CLI with nine commands, HTTP API with SSE streaming, JSON diagnostics,
  CSV benchmarks.

## What does not work yet

- **No GPU or NPU acceleration.** Every non-CPU backend is a scaffold that
  reports unavailability. Do not read the crate names as capability.
- **Decode is single-digit tok/s** on this host: memory-bandwidth bound, no SIMD
  kernels, no direct quantized dot product.
- **No KV reuse between calls**; the cache resets per generation.
- **Architecture support is `llama` only.** Other architectures are rejected by
  name at load time rather than producing garbage.
- **No llama.cpp comparison**, because it is not installed on the measuring
  machine and this project does not invent numbers.

## Documentation

| File | Contents |
|---|---|
| [INSTALLATION.md](INSTALLATION.md) | build, model setup, Windows policy notes |
| [ARCHITECTURE.md](ARCHITECTURE.md) | crate graph, execution paths, data flow |
| [BENCHMARKS.md](BENCHMARKS.md) | machine, protocol, measured results, CSV |
| [ROADMAP.md](ROADMAP.md) | milestones with honest status vocabulary |
| [CHANGELOG.md](CHANGELOG.md) | what changed, with the measurements that justify it |
| [docs/MILESTONE-1.md](docs/MILESTONE-1.md) | the first milestone: bugs found, limitations |
| [docs/MILESTONE-2.md](docs/MILESTONE-2.md) | batched prefill, new crates, test fixes |
| [CONTRIBUTING.md](CONTRIBUTING.md) | how to add an architecture, backend or kernel |
| [SECURITY.md](SECURITY.md) | threat model for model files and the local API |
| [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) | community standards |

## License

MIT © 2026 Mohammad Hossam Alazzam (محمد حسام العزام), PSHE Studio — see
[LICENSE](LICENSE). Model files and tokenizers carry their own licenses, which
are independent of AETHER's.
