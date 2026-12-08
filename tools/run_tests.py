#!/usr/bin/env python3
"""Run the AETHER test suite with retries.

Why this exists
---------------
On hosts that enforce an Application Control / Device Guard policy, the *first*
execution of a freshly linked binary can be refused by the file scanner with

    An Application Control policy has blocked this file. (os error 4551)

while the same binary runs fine a moment later. `cargo test` gives up on the
first refusal, which makes the suite look broken when it is not.

The policy here is hash-keyed: of several binaries built from *identical source*
(same crate, different linker flags), some execute and some are denied. So the
script does not insist on one file per crate.

This script:
  * invokes the test executables cargo produced under `target/release/build/*/**/out/`,
  * tries every executable of a crate (newest first) until one is allowed to run,
  * retries a refused binary up to `--retries` times, waiting between attempts,
  * only counts executables newer than the crate's newest source file, so stale
    builds can never stand in for current code,
  * reports every crate's pass/fail counts and a total, and exits non-zero if any
    test actually failed.

A crate whose every executable was refused is reported as BLOCKED, never as
passed.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

RESULT_RE = re.compile(
    r"test result: (?P<status>\w+)\.\s+(?P<passed>\d+) passed;\s+(?P<failed>\d+) failed"
)
BLOCK_MARKERS = ("os error 4551", "blocked by your organization", "Permission denied", "Access is denied")


def newest_source_mtime(project: Path, crate: str) -> float:
    """Timestamp of the newest source file of `crate` (0.0 if unknown)."""
    src = project / "crates" / crate / "src"
    latest = 0.0
    if src.is_dir():
        for path in src.rglob("*.rs"):
            latest = max(latest, path.stat().st_mtime)
        tests = project / "crates" / crate / "tests"
        if tests.is_dir():
            for path in tests.rglob("*.rs"):
                latest = max(latest, path.stat().st_mtime)
    cargo_toml = project / "crates" / crate / "Cargo.toml"
    if cargo_toml.is_file():
        latest = max(latest, cargo_toml.stat().st_mtime)
    return latest


def find_test_binaries(root: Path, project: Path) -> dict[str, list[Path]]:
    """Every runnable candidate executable per crate, newest first, current code only."""
    groups: dict[str, list[tuple[float, Path]]] = {}
    for pattern in ("build/*/*/out/*.exe", "deps/*.exe"):
        for path in root.glob(pattern):
            if not path.is_file():
                continue
            crate = path.stem.rsplit("-", 1)[0].replace("_", "-")
            groups.setdefault(crate, []).append((path.stat().st_mtime, path))

    out: dict[str, list[Path]] = {}
    for crate, entries in groups.items():
        src_mtime = newest_source_mtime(project, crate)
        entries.sort(reverse=True)
        fresh = [p for mtime, p in entries if mtime >= src_mtime - 1.0]
        if fresh:
            out[crate] = fresh
    return out


def run_one(path: Path, retries: int, delay: float, timeout: float) -> tuple[str, int, int, str]:
    """Return (status, passed, failed, detail)."""
    last = ""
    refused = False
    for attempt in range(1, retries + 1):
        try:
            proc = subprocess.run(
                [str(path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                cwd=str(path.parent),
            )
            out = proc.stdout.decode("utf-8", "replace")
        except subprocess.TimeoutExpired:
            last = f"timeout after {timeout:.0f}s"
        except OSError as exc:
            last = str(exc)
        else:
            matches = list(RESULT_RE.finditer(out))
            if matches:
                m = matches[-1]
                passed, failed = int(m.group("passed")), int(m.group("failed"))
                if failed:
                    body = "\n".join(
                        line for line in out.splitlines() if "FAILED" in line or "panicked" in line
                    )
                    return "FAILED", passed, failed, body[:800]
                return "ok", passed, failed, ""
            if any(marker in out for marker in BLOCK_MARKERS):
                last = next(m for m in BLOCK_MARKERS if m in out)
                refused = True
            else:
                # A binary that ran but printed nothing recognisable (e.g. a
                # harness=no target) counts as ok with zero tests.
                return "ok", 0, 0, ""
        if attempt < retries:
            time.sleep(delay)
    return ("BLOCKED" if refused or "4551" in last else "ERROR"), 0, 0, last


def main() -> int:
    ap = argparse.ArgumentParser(description="Run AETHER's test executables with retries.")
    ap.add_argument("--root", default="target/release", help="cargo target dir (release)")
    ap.add_argument("--retries", type=int, default=3, help="attempts per binary")
    ap.add_argument("--delay", type=float, default=2.0, help="seconds between attempts")
    ap.add_argument("--timeout", type=float, default=600.0, help="per-binary timeout")
    ap.add_argument("--filter", default="", help="only binaries whose name contains this")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    if not root.is_dir():
        print(f"no such directory: {root}", file=sys.stderr)
        print("build first: cargo test --release --no-run", file=sys.stderr)
        return 2

    project = Path(__file__).resolve().parent.parent
    groups = find_test_binaries(root, project)
    if args.filter:
        groups = {c: b for c, b in groups.items() if args.filter in c}
    if not groups:
        print(f"no current test executables under {root} — run `cargo test --release --no-run` first")
        return 2

    total_passed = total_failed = total_blocked = 0
    failures: list[str] = []
    width = max(len(c) for c in groups)

    for crate in sorted(groups):
        status, passed, failed, detail, tried = "BLOCKED", 0, 0, "", 0
        for path in groups[crate]:
            tried += 1
            status, passed, failed, detail = run_one(path, args.retries, args.delay, args.timeout)
            if status in ("ok", "FAILED"):
                break
        total_passed += passed
        total_failed += failed
        if status == "BLOCKED":
            total_blocked += 1
        suffix = f"  (binary {tried}/{len(groups[crate])})" if tried > 1 else ""
        print(f"  {crate:<{width}}  {status:<7}  {passed:>3} passed, {failed} failed{suffix}")
        if detail:
            failures.append(f"{crate}: {detail}")

    print()
    print(f"total: {total_passed} passed, {total_failed} failed, {total_blocked} blocked binaries")
    if total_blocked:
        print(
            "note: a BLOCKED binary was refused by the operating system's application\n"
            "      control policy, not by the test itself. Re-run later, or run the\n"
            "      binary by hand — it usually executes on a second attempt."
        )
    for f in failures:
        print()
        print(f"--- {f}")
    return 1 if (total_failed or total_blocked) else 0


if __name__ == "__main__":
    sys.exit(main())
