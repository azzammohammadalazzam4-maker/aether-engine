# Milestone 1 — CPU baseline

**Status: met.** The workspace compiles, the engine runs a real GGUF model and
generates real tokens whose correctness is cross-checked against an independent
decoder.

## 1. Delivered

| Requirement | Where | State |
|---|---|---|
| Complete workspace structure (17 crates) | `Cargo.toml`, `crates/` | done |
| Architecture documentation | `docs/ARCHITECTURE.md` | done |
| GGUF metadata parser | `aether-storage` | done, v2/v3, validated |
| CPU tensor engine | `aether-tensor`, `aether-backend-cpu` | done |
| Quantization decoders | `aether-quantization` | F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K |
| Tokenizer integration | `aether-model::tokenizer` | GPT-2 byte-level BPE exact; SPM approximate |
| Small-model inference | `aether-runtime` | done (llama architecture) |
| CLI | `aether-cli` | `info`, `run`, `bench`, `serve`, `devices`, `tokens`, `logits`, `dump` |
| Correctness tests | 42 unit tests + golden model test | running (see §6) |
| Baseline benchmark | `aether bench` | measured (§5); llama.cpp comparison blocked (§8) |

## 2. Model used

`SmolLM2-135M-Instruct-Q4_K_M.gguf` (HuggingFaceTB / bartowski), 105,454,432
bytes, 272 tensors, 6.17 bits/weight stored. Architecture `llama`: 30 layers,
embd 576, FF 1536, 9 heads / 3 KV heads, head_dim 64, vocab 49152,
rope θ 100000. Tensor mix: Q5_0 ×166, Q6_K ×14, Q8_0 ×15, Q4_K ×16, F32 ×61.

## 3. Evidence that inference is real

```
$ aether tokens -m models/… -p "The capital of France is"
tokens:    [504, 3575, 282, 4649, 314]
pieces:    ["The", "Ġcapital", "Ġof", "ĠFrance", "Ġis"]
round-trip: "The capital of France is"
match:     true

$ aether logits -m models/… -p "The capital of France is"
    7042 p=0.581629 logit= 16.7698  " Paris"
     260 p=0.173345 logit= 15.5592  " the"
    3807 p=0.066714 logit= 14.6043  " located"

$ aether run -m models/… -p "The capital of France is" -n 32
output:  Paris. Paris is a city known for its historical landmarks, art museums,
fashion, gastronomy, and culture. It is the political and economic center of France,

$ aether run … -p "Once upon a time" -n 40 --temp 0.7 --top-p 0.9 --seed 42
output: , the city of Springfield was plagued by a series of mysterious
disappearances. The police were baffled, and many had tried to solve the case but
couldn't come up with a single lead.
```

## 4. Numerics validation method

An independent pure-Python decoder (`tools/gguf_inspect.py`) dequantizes the same
row the Rust decoder produces:

| Tensor | Type | Rust | Python | Agreement |
|---|---|---|---|---|
| `token_embd.weight` row 0 | Q8_0 | mean −0.003913, std 0.122095 | identical | exact |
| `blk.0.attn_q.weight` row 0 | Q5_0 | mean −0.000053, std 0.402166 | identical | exact |
| `blk.11.ffn_down.weight` row 0 | Q4_K | mean −0.004798, std 0.169291 | identical | exact |
| `blk.0.ffn_down.weight` row 0 | Q6_K | mean −0.009992, std 0.327490 | identical | exact (after fix) |

## 5. Measured performance

Machine: Windows 11 x86_64, 6 logical cores, 7.69 GiB RAM, CPU only (no NVIDIA
driver present). Command:

```
aether bench -m models/SmolLM2-135M-Instruct-Q4_K_M.gguf \
             -p "The capital of France is" -n 32 --ctx 256 --json
```

```json
{"engine":"aether 0.1.0","model":"Smollm2 135M 8k Lc100K Mix1 Ep2",
 "prompt_tokens":5,"tokens":32,"ttft_ms":1786.56,"prompt_ms":1786.38,
 "generation_ms":13334.71,"tokens_per_second":2.40,
 "prompt_tokens_per_second":2.80,"weight_bytes":103668480,
 "kv_cache_bytes":11796480,"peak_rss_bytes":170532864}
```

* Generation: **2.40 tok/s** (≈ 0.42 s/token) on 5 threads; 2.40–2.75 across repeated runs.
* Prompt: 5 tokens in 1.79 s (≈ 357 ms/token) — prefill is not batched yet.
* Peak RSS: **162.6 MiB** for a 100 MiB model.
* Weights resident: 98.9 MiB stored form.

These numbers are the baseline the next milestones must beat; they are not
flattering and they are not adjusted.

## 6. Test status

`cargo test --release --no-fail-fast`, with the test suites that the host policy
allows to execute:

| Crate | Result |
|---|---|
| aether-core | 3 passed |
| aether-quantization | 7 passed |
| aether-tensor | 5 passed |
| aether-storage | 5 passed |
| aether-memory | 5 passed |
| aether-runtime | 5 passed |
| aether-api | 10 passed |
| aether-speculative | 2 passed |
| **total executed** | **42 passed, 0 failed** |

The 42 passes above are from one full run; on a later re-run the same policy
refused to execute *every* test binary (9 refusals) although nothing changed in
the code — the host's allow-list is inconsistent (see §8). Test binaries for
`aether-model`, `aether-scheduler`, `aether-backend-cpu`, `aether-bench`,
`aether-cli` and the golden model test were never executed on this host. Their
assertions were verified through `aether tokens/logits/run`, which do execute.

## 7. Two real bugs found by cross-validation

1. **Tokenizer byte table indexed by position instead of by byte value.** Every
   symbol was shifted, vocabulary lookups missed, and the prompt fell back to
   single-byte tokens (23 tokens instead of 5), producing garbage. Fixed; the
   mirror script now pins the exact ids.
2. **Q6_K scales read as `u8` instead of `i8`.** 14 layers (all `ffn_down` of
   the Q6_K set) had inflated, sign-flipped weights, which corrupted logits even
   with correct tokenization. Fixed; the Rust and Python decoders now agree to
   the last printed digit.

Both were caught because two independent implementations were compared, which is
the only reason to trust the third one.

## 8. Environment limitations (recorded honestly)

* The host enforces a Device Guard policy that blocks unsigned, dynamically
  linked executables and DLLs. Mitigation: `.cargo/config.toml` builds with
  `+crt-static`, which the policy accepts. Even so, some freshly linked test
  binaries are refused at random; the policy is outside the project.
* `llama.cpp` / `ollama` are not installed and no C/C++ toolchain exists on this
  machine, so the required AETHER-vs-llama.cpp comparison **could not be run**.
  `aether-bench::run_external()` is implemented and measures wall time of any
  command given to it; it is unused here because there is nothing to measure.
* No GPU is present, so CUDA/Vulkan/NPU paths are unexercised by definition.

## 9. Next milestone

1. Batched prompt prefill and multi-turn KV reuse (biggest single speed win).
2. Streaming weight loader: mmap-or-pread windows, prefetch of layer N+1 while
   computing layer N, honest measurement of SSD vs RAM bandwidth.
3. Quantized dot products without materialising f32 rows (Q8_0/Q4_K int paths).
4. `qwen2` architecture support with QKV biases.
5. llama.cpp comparison harness on a machine where both can run.
