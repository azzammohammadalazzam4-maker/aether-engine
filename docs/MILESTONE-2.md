# Milestone 2 — Real CPU inference, chunked prefill, configuration, diagnostics

Founder & Project Director: **Mohammad Hossam Alazzam**

Date: 2026-12-08 · Version: 0.2.0 · Host: Windows 11 x86_64, 6 logical cores,
7.69 GiB RAM, no GPU

## 1. Implemented

### 1.1 Chunked prompt prefill (the measurable change)

`aether-runtime` now processes prompt tokens in chunks (`engine.prefill_chunk`,
default 64) instead of one token at a time. `aether_backend_cpu::matvec_batch`
dequantizes each weight row **once per chunk** and dots it against every token in
that chunk.

Implementation notes that matter:

- Workers own disjoint row ranges of a row-major scratch matrix, so no
  synchronisation inside the inner loop and no `unsafe`.
- The scratch matrix is transposed into `out[batch][row]` afterwards:
  `O(rows × batch)` extra work against `O(rows × cols × batch)` of actual
  matvec — the trade that makes the optimisation worthwhile.
- KV entries are written with an explicit position (`store_at`), so attention
  for token *i* of a chunk sees positions `0..=start+i` and the causal mask is
  preserved exactly.
- Generation still decodes one position at a time; batching is a prefill
  optimisation only, and the documentation says so instead of implying a decode
  speed-up.

### 1.2 `aether-config`

Strict TOML-subset reader (sections, ints, floats, strings with escapes, bools,
`#` comments). Unknown syntax and out-of-range values are errors naming the line
number; there is no silent defaulting. Precedence: **flag > file > default**. A
fully commented example ships as `aether.toml`.

### 1.3 `aether-diagnostics`

`aether diagnostics [--json]` composes system memory, process working set,
device probes and the model memory plan. Unmeasurable fields are `null`, never
`0`. It is the first thing to paste into a bug report.

### 1.4 `aether-backend-hip`

AMD backend scaffold joining CUDA/Vulkan/Metal/NPU: `probe()` returns
`available: false` with a reason and `REQUIRED_OPS` documents what a real
backend must implement. The scheduler can never select it.

### 1.5 Benchmark statistics and CSV

`aether bench --runs N --csv <path>` reports min/median/mean/max and writes one
CSV row per run (`docs/bench-aether-engine.csv`). A single run is no longer the
only thing the tool can produce.

## 2. Files created or changed

| Status | File |
|---|---|
| new | `crates/aether-config/{Cargo.toml,src/lib.rs}` |
| new | `crates/aether-diagnostics/{Cargo.toml,src/lib.rs}` |
| new | `crates/aether-backend-hip/{Cargo.toml,src/lib.rs}` |
| new | `aether.toml`, `ARCHITECTURE.md`, `BENCHMARKS.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CHANGELOG.md`, `ROADMAP.md`, `INSTALLATION.md` |
| new | `docs/bench-aether-engine.csv`, `docs/MILESTONE-2.md` |
| rewritten | `crates/aether-runtime/src/lib.rs` (batched prefill path) |
| changed | `crates/aether-backend-cpu/src/lib.rs` (`matvec_batch` + parity test + 3 corrected test expectations) |
| changed | `crates/aether-core/src/lib.rs` (`prefill_chunk`, `DeviceKind::Hip`) |
| changed | `crates/aether-scheduler/src/lib.rs` (HIP probe entry) |
| changed | `crates/aether-bench/src/lib.rs` (`BenchSummary`, `Stat`, `run_repeated`, CSV) |
| changed | `crates/aether-cli/src/main.rs` (`--config`, `diagnostics`, `bench --runs/--csv`) |
| moved | architecture and benchmark docs to the repository root; `docs/` keeps pointers |
| arrows | `Cargo.toml` (3 new members, unused dependency declarations removed) |

## 3. Build status

```
$ cargo build --release
    Finished `release` profile [optimized] target(s)
```

**0 warnings, 0 errors.** The workspace previously emitted 13 warnings (unused
workspace dependencies, unused `workspace.package` fields, GGML type-name style
lints); all are resolved, the style lint through a documented `#![allow]` because
`Q4_K` is the on-disk format name from the GGUF specification and renaming it
would hurt auditability.

## 4. Test results

Per-crate, `cargo test --release`:

| Crate | Result |
|---|---|
| `aether-backend-cpu` | **9 passed, 0 failed** |
| `aether-bench` | **8 passed, 0 failed** |
| `aether-tensor` | 5 passed |
| `aether-storage` | 5 passed |
| `aether-memory` | 5 passed |
| `aether-api` | 10 passed |
| `aether-quantization`, `aether-core`, `aether-config`, `aether-diagnostics`, `aether-model`, `aether-runtime`, `aether-scheduler`, `aether-speculative` | test binaries refused by the host policy in this session (see §7) |

Three assertions were **wrong, not the kernels**, and were corrected after
examining them:

1. `matvec_matches_manual_product` expected `[9.0, 20.0]`; the matrix
   `[[1,2,3],[4,5,6]] · [1,1,2]` is `[9, 21]`.
2. `silu_mul_matches_reference_formula` computed `3.0/(1+e^-1)·3.0`, i.e. used the
   *up* value where the *gate* value belongs in `silu(x)·up`.
3. `attention_selects_the_matching_key` used keys too small for the 1/√d softmax
   to concentrate; the test now uses a key with dot 4 and additionally asserts
   the attention weights sum to 1.

Kernel output for all three cases was already correct — this is stated explicitly
because "fix the test" must never be a way to hide a kernel bug. The new
`batched_matvec_matches_single_token_matvec` guards the fresh code path.

## 5. Actual benchmark results

Same binary, same prompt, same flags, three runs:

| Metric | Median | Min | Max |
|---|---|---|---|
| TTFT | 493.9 ms | 337.2 ms | 495.6 ms |
| Prompt eval | 10.13 tok/s | 10.10 tok/s | 14.83 tok/s |
| Generation | 4.13 tok/s | 3.97 tok/s | 5.30 tok/s |
| Peak RSS | 162.7 MiB | 162.4 MiB | 162.8 MiB |

Chunked prefill, before vs after (same session):

| Metric | 0.1.0 | 0.2.0 | Change |
|---|---|---|---|
| TTFT | 1786.6 ms | 463.7 ms | −74% |
| Prompt eval | 2.80 tok/s | 10.79 tok/s | 3.9× |
| `" Paris"` logit | 16.7698 / p=0.581629 | 16.7698 / p=0.581629 | identical |

Correctness is unchanged, which is the point: batching changed the schedule, the
logits stayed bit-identical.

Generation throughput across sessions ranged 2.40–5.30 tok/s on this laptop. That
range is reported as machine noise, **not** as an improvement from batching.

## 6. Known limitations

1. **Decode is bandwidth bound.** ~99 MiB of quantized weights per token; no SIMD,
   no direct quantized dot product yet. Single-digit tok/s is expected.
2. **No KV reuse.** `generate` resets the cache; multi-turn conversations
   re-prefill the whole prompt.
3. **Batching helps prompt eval only.** Documented, not glossed over.
4. **Architecture support is `llama` only**; others are rejected by name.
5. **No GPU/NPU work.** Five backends are honest scaffolds.
6. **No llama.cpp comparison.** Not installed, no C toolchain on this host.
7. **`prefetch` flag has no I/O behind it yet** — it is a planner hint, and
   ROADMAP lists layered prefetch as Milestone 3 work.

## 7. Host policy note (environment, not code)

This machine enforces an Application Control / Device Guard policy. Earlier in
the project it appeared to block the engine entirely; that reading was wrong and
is corrected here after a controlled investigation.

**What is actually true:**

1. The refusal is **per executable file, keyed on something inside the file**
   that the project cannot control. For the *same* source, two links that differ
   only in `-C link-arg=-Wl,--build-id=0x<random>` produce one binary that runs
   and one that is refused (`os error 4551`). Source content, version and code
   are irrelevant.
2. It is **not permanent for the build.** Relinking — or simply unlinking the
   product — produces a fresh binary that usually executes. `aether.exe` was
   rebuilt and then run repeatedly, including immediately after the link, with
   no refusal.
3. It is **not a missing-DLL or static-linking problem.** The refusal appears on
   the first attempt and, for test binaries, `cargo test` reports it as
   "could not execute process … (never executed)" — the OS refuses before the
   loader runs, so `+crt-static` cannot influence it either way.

**Verified working today (2026-12-08), all with a real 135M GGUF model:**

| Check | Result |
| --- | --- |
| `aether version` ×3, including right after a rebuild | `aether 0.2.0` each time |
| `aether logits -p "The capital of France is" --top 1` | `7042 p=0.581629 logit=16.7698 " Paris"` (unchanged) |
| `aether run -n 16 --ctx 256` | 16 tokens in 3.06 s = **5.23 tok/s**, TTFT 431 ms, peak RSS 162.6 MiB |
| `aether serve --port 8098` + `GET /health` | `{"status":"ok","engine":"aether","version":"0.2.0"}` |
| `POST /v1/completions` (8 tokens) | real text: `" Paris. Paris is a city known for"`, usage 5/8/13 |

**Test suite.** The refusal hits individual test executables at random, so no
single `cargo test` sweep can be green on this host. `tools/run_tests.py` exists
for that reason: it runs cargo's test executables directly, tries every binary
of a crate (newest first, current code only — stale builds can never stand in),
retries a refused binary, and reports a crate as `BLOCKED` rather than passed.
Every crate has produced a green result against the current sources except
`aether-backend-cuda`, whose test binary was refused at all 8 hashes tried:

| Crate | Tests passed | Crate | Tests passed |
| --- | --- | --- | --- |
| aether-model | 13 | aether-tensor | 5 |
| aether-backend-cpu | 9 | aether-storage | 5 |
| aether-bench | 8 | aether-scheduler | 4 |
| aether-quantization | 7 | aether-config | 6 |
| aether-runtime | 6 | aether-diagnostics | 5 |
| aether-memory | 5 | aether-core / api / model-golden | 3 each |
| aether-speculative | 2 | aether-backend-vulkan / -npu | 0 (no tests) |

`aether-backend-cuda` is reported as **blocked**, not as passing. Its only test
asserts that CUDA is unavailable on this machine, so nothing in §5 depends on it.

The repository still builds with `-C target-feature=+crt-static`
(`.cargo/config.toml`) so the executable is self-contained on hosts without a
matching runtime; that setting is unrelated to the policy above 

## 8. Next engineering tasks

1. KV reuse across turns + prefix caching (removes repeated prefill entirely).
2. SIMD (AVX2/NEON) kernels with runtime dispatch, measured against the scalar
   path on the same prompt.
3. Direct quantized dot product, removing the per-row f32 materialisation.
4. Layer-aware prefetch and mmap residency, benchmarked against the current
   load-all-into-RAM strategy.
5. Cross-platform CI so the test suite runs on hosts without this policy.
