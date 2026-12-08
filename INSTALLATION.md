# Installation

Founder & Project Director: **Mohammad Hossam Alazzam**

AETHER ENGINE builds from source with the Rust toolchain and has **no external
dependencies** — no BLAS, no CUDA toolkit, no C++ compiler, no network access at
build time.

## Requirements

| Item | Minimum | Notes |
|---|---|---|
| Rust | edition 2021 (1.70+) | `rustup` is the easiest route |
| OS | Windows 10+, Linux, macOS | CPU path only |
| RAM | model size + context KV | see below |
| Disk | model size | GGUF file is read-only |
| C toolchain | not required | no `cc`, `cmake` or `clang` needed |

Memory rule of thumb: `weights + KV cache + ~200 MiB`. For a 135M Q4_K_M model
that is about `100 MiB + 11 MiB` at 2k context; `aether info` prints the exact
numbers for any model before you run it.

## Build

```bash
git clone https://github.com/azzammohammadalazzam4-maker/AETHER-ENGINE
cd AETHER-ENGINE
cargo build --release
```

The binary lands in `target/release/aether` (`aether.exe` on Windows).

### Verify the build

```bash
./target/release/aether version
./target/release/aether devices
./target/release/aether diagnostics
```

`devices` must list your CPU as available and every GPU/NPU entry as unavailable
with a reason. If a GPU shows "available" on a build that has no kernels, that is
a bug — report it.

## Get a model

Any GGUF file with architecture `llama` works today:

```bash
mkdir -p models
# pick a small model, e.g. SmolLM2-135M-Instruct Q4_K_M (~100 MiB)
```

Then inspect it **before** spending RAM on it:

```bash
./target/release/aether info models/your-model.gguf
```

`info` prints architecture, layer count, embedding width, head layout, context
length, vocabulary, tensor count, bits-per-weight and the memory plan. If the
architecture is unsupported, the command says so by name instead of failing
later inside inference.

## First run

```bash
./target/release/aether run \
  -m models/your-model.gguf \
  -p "The capital of France is" \
  -n 32 --ctx 256
```

You should see a token-per-second figure and real text. Compare against the
reference check in `docs/MILESTONE-1.md`: for SmolLM2-135M-Instruct the top-1
token must be `" Paris"`.

## Configuration file

Copy `aether.toml` and pass it with `-c`:

```bash
./target/release/aether run -m models/your-model.gguf -c aether.toml -p "Hello"
```

Precedence: **command-line flag > config file > built-in default**. Only known
keys are applied; a malformed line is an error with its line number.

## Local API

```bash
./target/release/aether serve -m models/your-model.gguf --port 8088
curl http://127.0.0.1:8088/health
```

Endpoints: `POST /v1/completions`, `POST /v1/chat/completions` (SSE),
`GET /v1/models`, `GET /health`. The server binds to loopback and has no
authentication; do not expose it to a network.

## Benchmarking

```bash
./target/release/aether bench -m models/your-model.gguf -n 32 --ctx 256 --runs 5 \
  --csv bench.csv --json > bench.json
```

Quote the **median**, and include the machine description. See
`docs/BENCHMARKS.md` for the reporting template.

## Windows notes

- If `aether.exe` is refused with `An Application Control policy has blocked this
  file. (os error 4551)`, the machine's application-control policy is rejecting
  that particular file. It is not a build defect and not a missing DLL: the OS
  refuses the file before the loader starts it. **Relink and try again** —
  `cargo build --release` (or `touch crates/aether-cli/src/main.rs && cargo build
  --release`) produces a fresh binary that normally executes. This was verified
  repeatedly on the development host; see `docs/MILESTONE-2.md` §7.
- The same policy can refuse individual **test** binaries, which makes a plain
  `cargo test --release` report "could not execute process … (never executed)".
  Build them and use the retrying runner instead:

  ```bash
  cargo test --release --no-run
  py -3 tools/run_tests.py          # or: python3 tools/run_tests.py
  ```

  It tries every executable of each crate, retries refused ones, and prints
  `BLOCKED` for a crate the OS never let run — it never reports a blocked crate
  as passing.
- This repository ships `.cargo/config.toml` with
  `rustflags = ["-C", "target-feature=+crt-static"]`, so the executable is
  self-contained on hosts without a matching runtime.
- There is no installer and no service registration; AETHER is a single binary.

## Uninstall

Delete the clone and the model files. Nothing is installed elsewhere: no
registry keys, no services, no files in your home directory.
