#!/usr/bin/env python3
"""Check that every test-bearing source file is collected by a running binary.

Zig collects tests by import: a `test "..."` block runs only when its file is
reachable from a test binary's root through `@import`. A file nobody imports
compiles never, runs never, and passes silently forever. This check walks the
import graph from every test root `build.zig` declares (`addTest`) and fails
on any file under `src/` that holds tests but is reachable from none of them.

GPU kernel sources under `src/backend/kernels/cuda/` and `.../rocm/` are
compiled only for nvptx64/amdgcn (`zig build ptx` / `amdgcn`), never as host
test roots: their inline PTX asm and `callconv(.nvptx_device)` will not
compile for the host, and no `addTest` in build.zig names their `all.zig`
(verified: `zig test src/backend/kernels/cuda/all.zig` fails with calling
convention errors). Their tests therefore run nowhere today. They are listed
in `UNREACHABLE_ALLOWED` with that reason, not silently treated as roots:
claiming them collected hid 108 orphaned files behind a green check. Wire a
host `addTest` root (or delete the dead tests) and remove them from the
allowlist; until then this check keeps naming them.

Everything else must be imported by `src/main.zig`, `src/micro_bench.zig` or
`src/wasm_entry.zig` (transitively). `src/test_stdout.zig` is reached through
those roots' test imports, and is a test root in its own right only via them.

Exemptions must stay explicit and reasoned: a file listed in
`UNREACHABLE_ALLOWED` is known-unreachable on purpose. Anything else failing
here is a test that runs nowhere.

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
]

# Test-bearing helpers under tests/ that a build.zig test binary already
# collects as its own root, so they need no second collection check. The
# SDPA oracle is also imported by tests/sdpa_harness.zig, which the CUDA
# and Metal SDPA tests import, but those tests are gated on
# enable_cuda/enable_metal and skip at runtime with no device: on a
# CPU-only build the harness path collects nothing, so the dedicated
# oracle binary in build.zig is the only guaranteed runner.
TEST_ROOTS += [
    "tests/sdpa_oracle.zig",
    "tests/models/golden_harness.zig",
]

# Files allowed to hold tests while reachable from no root above. Each entry
# needs a reason. The CUDA/ROCm kernel trees are compiled only for
# nvptx64/amdgcn (ptx/amdgcn steps), never as host test binaries, so their
# inline tests (mostly `std.testing.fuzz` no-ops referencing the host-
# uncompilable kernel bodies) collect nowhere. Listed by directory prefix
# here via UNREACHABLE_PREFIXES so a new kernel file cannot silently join the
# exemption without this file being touched; remove the prefix once a host
# test root actually runs them.
UNREACHABLE_ALLOWED: set[str] = set()
UNREACHABLE_PREFIXES = (
    "src/backend/kernels/cuda/",
    "src/backend/kernels/rocm/",
)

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
    exempt: list[str] = []
    for path in sorted((ROOT / "src").rglob("*.zig")):
        rel = str(path.relative_to(ROOT))
        count = test_count(path)
        if not count or rel in seen:
            continue
        if rel in UNREACHABLE_ALLOWED or rel.startswith(UNREACHABLE_PREFIXES):
            exempt.append(f"{rel} ({count} test{'s' if count != 1 else ''})")
        else:
            orphans.append(f"{rel} ({count} test{'s' if count != 1 else ''})")
    # Helpers under tests/ that hold tests but are reachable from no test
    # root above run nowhere. Hardware test roots (tests/test_*.zig,
    # tests/models/test_*.zig) are binaries in their own right in
    # build.zig, so they are roots, not helpers, and are skipped here.
    for path in sorted((ROOT / "tests").rglob("*.zig")):
        rel = str(path.relative_to(ROOT))
        count = test_count(path)
        if not count or rel in seen:
            continue
        if rel.startswith("tests/test_") or rel.startswith("tests/models/test_"):
            continue
        orphans.append(f"{rel} ({count} test{'s' if count != 1 else ''})")
    if exempt:
        print(
            "check-test-collection: test-bearing files reachable from no test root (known-unreachable, exempted):",
            file=sys.stderr,
        )
        for item in exempt:
            print(f"  {item}", file=sys.stderr)
    if orphans:
        print(
            "check-test-collection: test-bearing files reachable from no test root (their tests run nowhere):",
            file=sys.stderr,
        )
        for orphan in orphans:
            print(f"  {orphan}", file=sys.stderr)
        print(
            "Import the file from a test root (src/main.zig, src/micro_bench.zig\n"
            "or src/wasm_entry.zig), or add it to UNREACHABLE_ALLOWED with a\n"
            "reason in scripts/check-test-collection.py.",
            file=sys.stderr,
        )
        return 1
    if exempt:
        print(
            f"check-test-collection: every non-exempt test-bearing file under src/ is collected "
            f"by a test root ({len(exempt)} exempt file(s) listed above)."
        )
    else:
        print("check-test-collection: every test-bearing file under src/ is collected by a test root.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
