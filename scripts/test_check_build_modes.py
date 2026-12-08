#!/usr/bin/env python3
"""Unit tests for scripts/check-build-modes.py.

The guard scans the real tree by default; these cases drive its
violations_for() over staged text so a bad call site is pinned without
touching the tree. A bare `zig test` defaults to Debug, which breaks
linking on GCC 16 and no-ops nothing the ReleaseSafe suite relies on;
a timing flag on agave-debug would record ReleaseSafe figures as if
they were the shipped ReleaseFast binary.
"""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "check-build-modes.py"
spec = importlib.util.spec_from_file_location("check_build_modes", SCRIPT)
if spec is None or spec.loader is None:
    raise RuntimeError("could not load check-build-modes.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def violations_for(name: str, text: str) -> list[str]:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        path.write_text(text, encoding="utf-8")
        return mod.violations_for(path, name)


class TestZigTestMode(unittest.TestCase):
    def test_bare_shell_zig_test_is_flagged(self) -> None:
        errs = violations_for("x.sh", "zig test tests/model.zig --test-filter CPU\n")
        self.assertTrue(any("defaults" in e for e in errs), errs)

    def test_releasesafe_shell_zig_test_passes(self) -> None:
        errs = violations_for("x.sh", "zig test -OReleaseSafe tests/model.zig --test-filter CPU\n")
        self.assertEqual([], errs)

    def test_comment_and_prose_are_ignored(self) -> None:
        errs = violations_for("x.sh", "# zig test tests/model.zig\nzig build test\n")
        self.assertEqual([], errs)

    def test_bare_python_argv_is_flagged(self) -> None:
        errs = violations_for("x.py", 'subprocess.run(["zig", "test", "src/x.zig"])\n')
        self.assertTrue(any("argv" in e for e in errs), errs)

    def test_releasesafe_python_argv_passes(self) -> None:
        errs = violations_for("x.py", 'subprocess.run(["zig", "test", "-OReleaseSafe", "src/x.zig"])\n')
        self.assertEqual([], errs)


class TestMultiCommandLine(unittest.TestCase):
    def test_bare_test_before_ampersand_is_flagged(self) -> None:
        errs = violations_for("x.sh", "zig test a.zig & zig test -OReleaseSafe b.zig\n")
        self.assertTrue(any("defaults" in e for e in errs), errs)

    def test_timing_flag_in_later_command_is_not_debug(self) -> None:
        errs = violations_for("x.sh", "echo agave-debug; ./zig-out/bin/agave m.gguf --profile\n")
        self.assertEqual([], errs)

    def test_debug_without_timing_in_later_command_passes(self) -> None:
        errs = violations_for("x.sh", "./zig-out/bin/agave-debug m.gguf; ./zig-out/bin/agave m.gguf --profile\n")
        self.assertEqual([], errs)


class TestTimingBinary(unittest.TestCase):
    def test_profile_on_debug_binary_is_flagged(self) -> None:
        errs = violations_for("x.sh", "./zig-out/bin/agave-debug model.gguf --profile\n")
        self.assertTrue(any("agave-debug" in e for e in errs), errs)

    def test_profile_on_shipped_binary_passes(self) -> None:
        errs = violations_for("x.sh", "./zig-out/bin/agave model.gguf --profile\n")
        self.assertEqual([], errs)

    def test_benchmark_on_debug_binary_is_flagged(self) -> None:
        errs = violations_for("x.sh", "./zig-out/bin/agave-debug model.gguf --benchmark\n")
        self.assertTrue(any("agave-debug" in e for e in errs), errs)


if __name__ == "__main__":
    unittest.main()
