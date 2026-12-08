# Benchmarks

Every number in this file was produced by a command in this repository, on the
machine described below, with the model named below. Nothing here is estimated,
borrowed from another project, or copied from a vendor's marketing page.

## Machine

| Item | Value |
|---|---|
| OS | Windows 11 x86_64 |
| CPU | 6 logical cores (x86_64), no SMT reported |
| RAM | 7.69 GiB physical (8,259,321,856 bytes) |
| GPU | none reported (`nvidia-smi` absent) |
| NPU | none reported |
| Toolchain | rustc 1.100.1, `x86_64-pc-windows-gnu`, `+crt-static` |
| Build | `cargo build --release` (opt-level 3, thin LTO, 1 codegen unit) |

## Model under test

`SmolLM2-135M-Instruct-Q4_K_M.gguf`

| Property | Value |
|---|---|
| File size | 105,454,432 bytes (100.57 MiB) |
| Tensors | 272 |
| Bits per weight | 6.17 |
| Architecture | `llama`, 30 layers, 576 embd, 1536 ff |
| Heads | 9 query / 3 KV, head_dim 64, RoPE θ 1e5 |
| Vocabulary | 49,152 (GPT-2 byte-level BPE), no separate output tensor (tied) |
| Quantization mix | Q5_0 ×166, Q4_K ×16, Q8_0 ×15, Q6_K ×14, F32 ×61 |

## Protocol

```bash
# three measured runs, statistics and raw per-run CSV
./target/release/aether bench \
  -m models/SmolLM2-135M-Instruct-Q4_K_M.gguf \
  -p "The capital of France is" -n 32 --ctx 256 --runs 3 \
  --csv docs/bench-aether-engine.csv

# machine-readable summary of the same runs
./target/release/aether bench ... --runs 3 --json
```

Each run includes model load, tokenization, prefill, and generation of 32 tokens
with greedy sampling. Reported throughput uses the median of the runs; min and
max are shown because this is a shared 6-core laptop, not a quiet server.

## AETHER 0.2.0 — chunked prefill

Command above, run on 2026-12-08.

| Metric | Run 1 | Run 2 | Run 3 | Median |
|---|---|---|---|---|
| TTFT | 337.2 ms | 495.6 ms | 493.9 ms | **493.9 ms** |
| Prompt eval | 14.83 tok/s | 10.10 tok/s | 10.13 tok/s | **10.13 tok/s** |
| Generation (32 tok) | 6043.3 ms | 8062.7 ms | 7752.9 ms | 7752.9 ms |
| Generation throughput | 5.30 tok/s | 3.97 tok/s | 4.13 tok/s | **4.13 tok/s** |
| Peak RSS | 162.4 MiB | 162.7 MiB | 162.8 MiB | **162.7 MiB** |
| Weights resident | 98.9 MiB | 98.9 MiB | 98.9 MiB | 98.9 MiB |
| KV cache (ctx 256) | 11.25 MiB | 11.25 MiB | 11.25 MiB | 11.25 MiB |

Raw per-run data: [`docs/bench-aether-engine.csv`](docs/bench-aether-engine.csv).

A shorter context is measurably faster because the KV cache and its attention
sweep shrink with it — with the same binary, `--ctx 128 -n 16` on the same
prompt measured **6.02 tok/s** and **TTFT 297 ms**.

### Effect of chunked prefill (same session, same prompt, same binary flags)

| Metric | 0.1.0 — one token at a time | 0.2.0 — 64-token chunks | Change |
|---|---|---|---|
| TTFT | 1786.6 ms | 463.7 ms | **−74%** |
| Prompt eval | 2.80 tok/s | 10.79 tok/s | **3.9×** |
| Logits of `" Paris"` | 16.7698 (`p=0.581629`) | 16.7698 (`p=0.581629`) | identical |

The last row is the important one: the speed-up comes from dequantizing each
weight row once per chunk instead of once per token, and the numbers prove the
schedule changed while the mathematics did not.

### What is *not* faster

Decode. Generation numbers between sessions range from 2.40 to 5.30 tok/s on this
laptop depending on background load; **that spread is machine noise, not a
speed-up** and should not be read as one. Decode is memory-bandwidth bound: each
token streams ~99 MiB of quantized weights, which at this host's effective
bandwidth bounds it to single-digit tok/s. Both ends of the observed range are
reported rather than the best one.

## Reference correctness (not a performance metric)

The engine is only useful if its numbers come from real inference:

```
$ aether logits -m models/SmolLM2-135M-Instruct-Q4_K_M.gguf -p "The capital of France is"
prompt: "The capital of France is" (5 tokens)
    7042 p=0.581629 logit=  16.7698  " Paris"
     260 p=0.173345 logit=  15.5592  " the"
    3807 p=0.066714 logit=  14.6043  " located"

$ aether tokens -p "The capital of France is"
tokens: [504, 3575, 282, 4649, 314]
```

Both match an independent reference implementation exactly (see
`docs/MILESTONE-1.md`).

## Cross-runtime comparison

| Runtime | Status on this host |
|---|---|
| llama.cpp | **not measured.** Not installed; this host has no C/C++ toolchain (no `gcc`, `clang`, `cmake`) to build it, and downloading a prebuilt binary is not something a benchmark should silently do. |
| ollama | **not measured.** Not installed. |

`aether bench --external <command> <args...>` exists to measure a competitor's
wall-clock time on identical prompts once such a binary is present; it reports
only what it measures. **No comparison claim is made anywhere in this project
until those rows contain numbers.**

## Reporting template

When you publish a number from your own machine, include:

```
CPU:            <model, physical cores / logical threads>
RAM:            <GiB>
OS:             <version, architecture>
Rust:           <rustc --version>
Command:        <the exact aether command>
Model:          <file name, quant, sha256 prefix>
Runs:           <N>  →  median <tps> tok/s (min <a>, max <b>)
Context:        <--ctx>
```

A single run is an anecdote; a median with its range is evidence.
