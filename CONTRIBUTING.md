# Contributing to AETHER ENGINE

Founder & Project Director: **Mohammad Hossam Alazzam**

Thank you for wanting to improve AETHER. This project has one hard rule that
overrides style preferences:

> **Nothing is described as working until it has been measured working.**

That rule shapes everything below.

## The three laws of this repository

1. **No mocks presented as features.** A backend that does not execute real
   kernels reports itself as unavailable with a reason. There are no empty
   modules pretending to be accelerators.
2. **No invented numbers.** Every figure in `docs/` was produced by a command in
   this repository on the hardware it names. If you cannot measure something,
   write `not measured` and say why.
3. **No silent behaviour changes.** If a policy (KV eviction, sampling, context
   truncation) alters output, it must be visible in configuration, logs or the
   API response.

## Getting started

```bash
git clone https://github.com/azzammohammadalazzam4-maker/AETHER-ENGINE
cd AETHER-ENGINE
cargo build --release
cargo test --release
./target/release/aether devices
```

You need Rust 1.7x or newer (edition 2021) and a small GGUF model; see
[INSTALLATION.md](INSTALLATION.md). The workspace has **zero third-party
dependencies**, and that is a design constraint, not an accident: it keeps the
build auditable and reproducible on locked-down machines.

## Where to work

| Area | Crate | Notes |
|---|---|---|
| GGUF parsing, tensor table | `aether-storage` | Boundary-checked reads only |
| Block formats, dequantization | `aether-quantization` | Bit layouts must match `ggml-quants.c` |
| Tensors, matvec, RMSNorm | `aether-tensor`, `aether-backend-cpu` | Numerical tests required |
| Forward pass, sampling, streaming | `aether-runtime` | Correctness is verified against real logits |
| Tokenizers | `aether-model` | Byte-level BPE must round-trip |
| Device probing, routing | `aether-scheduler` | Never claim a device you cannot verify |
| HTTP API | `aether-api` | Localhost by default |
| Benchmarking | `aether-bench` | Multi-run statistics, never single-run claims |

## Adding a model architecture

Architectures are gated in `aether-model`. Do **not** add an architecture name
to the supported list before you can show:

1. Metadata parsing produces the correct hyper-parameters.
2. A fixed prompt produces the *reference implementation's* top-1 token.
3. The tokenizer round-trips (`aether tokens`) and matches the reference ids.

Paste the commands and their output into the pull request.

## Adding a backend

A backend is complete only when it implements every entry in `REQUIRED_OPS`
(matvec, rmsnorm, rope, attention, swiglu) and passes parity tests against the
CPU path within a documented tolerance. Until then it must keep reporting
itself as unavailable through `probe()`.

## Numerical changes

Any change to kernels, dequantization or the forward pass needs a parity check
against an independent implementation. The repository ships two Python reference
tools in `tools/` that use only the standard library:

```bash
py -3 tools/gguf_inspect.py models/model.gguf --tensors
py -3 tools/reference_bpe.py models/model.gguf "The capital of France is"
```

## Benchmark protocol

When you publish a performance number:

- State CPU model, core count, RAM, OS, Rust version and the exact command.
- Use `--runs` and quote the **median** with min/max, never a single lucky run.
- Do not compare against a runtime you did not install and run yourself.

## Style

- `cargo fmt` before committing; `cargo clippy` warnings should be justified.
- Public items carry doc comments explaining *why*, not just *what*.
- `unsafe` requires a `// SAFETY:` comment naming the invariant that makes it
  sound. The current tree uses none.
- Errors are values (`AetherError`), never `unwrap()` in library paths.

## Commit messages

```
area: what changed and why

Body explaining the measurement or the failing case that motivated it.
```

## Reporting bugs

Include the output of:

```bash
aether version
aether diagnostics --json
<the failing command>
```

That report carries the OS, memory, device probe and model metadata needed to
reproduce most issues.
