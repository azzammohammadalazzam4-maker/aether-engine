# Security Policy

Founder & Project Director: **Mohammad Hossam Alazzam**

## Reporting a vulnerability

Open a private security advisory on the repository, or email the maintainer
listed in the repository profile. Please do not open a public issue for
memory-safety bugs, denial-of-service in model parsing, or anything that could
leak a user's prompts.

Expect an acknowledgement within 7 days. This is a volunteer project; there is
no bug bounty.

## Threat model

AETHER runs **untrusted model files** on a **local machine** and serves a
**local HTTP API**. Those are the three surfaces that matter.

### 1. Malicious GGUF files

A crafted GGUF can try to make the parser:

- read outside the mapping (crafted offsets / lengths),
- allocate absurd amounts of memory (huge tensor counts, huge vocab),
- cause integer overflow in shape arithmetic.

Mitigations in place:

- every read goes through a bounds-checked reader that returns an error instead
  of panicking (`aether-storage`);
- tensor shapes are validated against element counts and file size before any
  allocation;
- metadata is read into typed values with explicit length limits;
- the memory planner refuses plans above the configured budget
  (`memory_budget_bytes`) and reports the arithmetic instead of trying anyway.

Model files are opened **read-only** and are never modified.

### 2. The HTTP server

Defaults are conservative:

- binds to `127.0.0.1` only; there is no authentication layer, so exposing it to
  a network is explicitly unsupported;
- request bodies are size-limited and rejected with a JSON error rather than
  buffered without bound;
- unknown paths return 404; malformed JSON returns 400 with a message;
- generation is bounded by the configured context, so no request can allocate
  unbounded KV memory;
- the server has no telemetry, no outbound requests, and no phone-home code.

There are no CORS headers, no file-serving handler, and no directory traversal
surface: the server only exposes the documented completion endpoints.

### 3. Data at rest

- No prompt, completion or model content is written to disk by the engine.
- Benchmark CSVs are written **only** when you pass `--csv <path>`.
- Temporary files are not used by the runtime at all.
- Logs (when enabled) go to stderr and contain model metadata, not prompts.

## Privacy statement

AETHER performs **no** network requests during inference. It does not collect
statistics, does not check for updates, and cannot transmit your prompts
anywhere — there is no code path that opens a socket except the local API
server you start yourself, which listens on loopback.

If you pass a command to `aether bench --external`, that command is executed
locally under your control and AETHER only measures its wall-clock time.

## Dependency policy

The workspace currently has **zero external crates**. Any proposed dependency is
reviewed for:

1. Need — can this be done correctly in a few hundred lines of `std`?
2. Supply chain — maintainer count, release history, build scripts.
3. Blast radius — does it run at build time, in the parser, or in a kernel?

Licenses are tracked in `docs/ARCHITECTURE.md`. Contributions that add a
dependency must state its license and justify it in the pull request.

## Supported versions

Only the latest tagged release receives security fixes. Report issues against
`main`.
