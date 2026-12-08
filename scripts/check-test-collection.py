#!/usr/bin/env python3
"""Check that every test-bearing source file is collected by a running binary.

Zig collects tests by import: a `test "..."` block runs only when its file is
reachable from a test binary's root through `@import`. A file nobody imports
compiles never, runs never, and passes silently forever. This check walks the
import graph from every test root `build.zig` declares and fails on any file
under `src/` that holds tests but is reachable from none of them.

Kernel sources under `src/backend/kernels/cuda/` and `.../rocm/` are roots in
their own right (`all.zig`, compiled to PTX/HSACO by the `ptx`/`amdgcn` steps):
their tests are collected when those files are compiled as test roots for the
host target, which is how the CUDA/ROCm kernel fuzz tests run in CI. They are
therefore treated as reachable roots, not as orphans. Everything else must be
imported by `src/main.zig`, `src/micro_bench.zig`, `src/wasm_entry.zig` or
`tests/test_stdout.zig` (transitively).

Exemptions must stay explicit and reasoned: a file listed in
`UNREACHABLE_ALLOWED` is known-unreachable on purpose (for example a standalone
repro root compiled only by hand). Anything else failing here is a test that
runs nowhere.

Run directly: `python3 scripts/check-test-collection.py`
Wired into `zig build check`.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


def find_root() -> Path:
    """Walk up from this file to the directory holding build.zig.zon."""
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "build.zig.zon").is_file():
            return candidate
    sys.exit("check-test-collection: no build.zig.zon found above this script")


ROOT = find_root()

# Test roots declared in build.zig (addTest root_source_file) plus the WASM
# entry, whose tests build.zig also collects. `tests/models/*.zig` golden
# roots spawn the built binary and are run by scripts/run-golden-tests.sh;
# they are not import roots for src/ files.
TEST_ROOTS = [
    "src/main.zig",
    "src/micro_bench.zig",
    "src/wasm_entry.zig",
    "tests/test_stdout.zig",
    # GPU kernel aggregators, compiled standalone for nvptx64/amdgcn and as
    # host test roots; every kernel source they import is collected there.
    "src/backend/kernels/cuda/all.zig",
    "src/backend/kernels/rocm/all.zig",
]

# Files allowed to hold tests while reachable from no root above. Each entry
# needs a reason; empty today.
UNREACHABLE_ALLOWED: set[str] = set()

IMPORT_RE = re.compile(r'@import\("([^"]+)"\)')
TEST_RE = re.compile(r'^\s*test\s+"', re.MULTILINE)
# Imports that are not source files in this tree.
EXTERNAL_PREFIXES = ("std", "build_options", "root", "builtin")


def resolve(importer: Path, target: str) -> str | None:
    """Resolve an @import path relative to its importer, repo-relative."""
    if target.startswith(EXTERNAL_PREFIXES):
        return None
    joined = (importer.parent / target).resolve()
    try:
        return str(joined.relative_to(ROOT.resolve()))
    except ValueError:
        return None


def reachable() -> set[str]:
    """All repo-relative paths reachable from TEST_ROOTS through @import."""
    seen: set[str] = set()
    stack = list(TEST_ROOTS)
    while stack:
        rel = stack.pop()
        if rel in seen:
            continue
        seen.add(rel)
        path = ROOT / rel
        if not path.is_file():
            continue
        for target in IMPORT_RE.findall(path.read_text(encoding="utf-8", errors="replace")):
            nxt = resolve(path, target)
            if nxt is not None and nxt not in seen:
                stack.append(nxt)
    return seen


def test_count(path: Path) -> int:
    return len(TEST_RE.findall(path.read_text(encoding="utf-8", errors="replace")))


def main() -> int:
    seen = reachable()
    orphans: list[str] = []
    for path in sorted((ROOT / "src").rglob("*.zig")):
        rel = str(path.relative_to(ROOT))
        count = test_count(path)
        if count and rel not in seen and rel not in UNREACHABLE_ALLOWED:
            orphans.append(f"{rel} ({count} test{'s' if count != 1 else ''})")
    if orphans:
        print(
            "check-test-collection: test-bearing files reachable from no test root (their tests run nowhere):",
            file=sys.stderr,
        )
        for orphan in orphans:
            print(f"  {orphan}", file=sys.stderr)
        print(
            "Import the file from a test root (src/main.zig, src/micro_bench.zig,\n"
            "src/wasm_entry.zig, tests/test_stdout.zig, or a kernel all.zig), or add\n"
            "it to UNREACHABLE_ALLOWED with a reason in scripts/check-test-collection.py.",
            file=sys.stderr,
        )
        return 1
    print("check-test-collection: every test-bearing file under src/ is collected by a test root.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
