#!/usr/bin/env python3
"""Guard build-mode mixing: timing figures only from the shipped mode.

Section 4 of the build review: a command that takes a timing, benchmark or
profile figure must run the shipped (ReleaseFast) binary, and a bare
`zig test` defaults to Debug, which miscompiles or mismeasures where the
suite needs ReleaseSafe. This checks the commands CI and scripts actually
run, not prose: every shell or YAML `zig test` invocation names a non-Debug
optimize mode, every Python argv-form `zig test` does too (argv may wrap
across physical lines), and no timing command names `agave-debug` in shell
or Python argv form. Shell variable indirection (`BIN=...agave-debug;
$BIN ... --benchmark`) is not chased: no such call site exists, and the
binaries themselves warn outside ReleaseFast. perf-gate.py still refuses
non-ReleaseFast answers; this guard keeps a new call site from quietly
producing an unoptimized figure before it reaches those gates.

Run directly: `python3 scripts/check-build-modes.py`
Wired into `zig build check`.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path


def find_root() -> Path:
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "build.zig.zon").is_file():
            return candidate
    sys.exit("check-build-modes: no build.zig.zon found above this script")


ROOT = find_root()

# Every tree that can hold a runnable command. `zig build` itself is not
# here: its test artifacts name a mode in build.zig, not by scanning prose.
SCAN_DIRS = ("scripts", ".github/workflows", "tests", "tools", "research")
SELF = {"scripts/check-build-modes.py", "scripts/test_check_build_modes.py"}

# agave-bench has no timing flag: every invocation times (kernel mode and
# e2e mode alike), and --validate still runs the timed kernel. Naming
# only the agave flags left `agave-debug ... gemv_f32` and `agave-bench`
# under a debug path unjudged.
TIMING_FLAGS = ("--benchmark", "--frontier-bench", "--profile")
DEBUG_BINARY = "agave-debug"

# A `zig test` in command position in shell/YAML: start of line or after a
# separator, `$(`, `run:` or `=`. Prose mentions (docstrings, comments)
# do not match. Comments are stripped first.
SHELL_TEST_RE = re.compile(r"(?:^|[\s;|&(\$=:])zig\s+test\b")
# Modes that satisfy the guard. -ODebug is the bare-`zig test` default the
# guard exists to refuse (GCC 16 .sframe link break, no safety checks the
# suite relies on), so naming it must not clear an invocation.
NAMED_MODES = ("-OReleaseSafe", "-OReleaseFast", "-OReleaseSmall")


def strip_comment(line: str) -> str:
    if line.lstrip().startswith("#"):
        return ""
    # Inline comment in shell/YAML. URLs contain no " #", code rarely does.
    return line.split(" #", 1)[0]


def has_mode(text: str) -> bool:
    if any(mode in text for mode in NAMED_MODES):
        return True
    return "zig build" in text and " test" in text


def _logical_lines(lines: list[str]) -> list[tuple[int, str]]:
    """Join backslash-continued lines, keeping the first physical line number.

    A mode flag on the continuation line of a wrapped `zig test` invocation
    belongs to that invocation, so it must be judged together.
    """
    out: list[tuple[int, str]] = []
    buf = ""
    start = 1
    for lineno, raw in enumerate(lines, 1):
        stripped = raw.rstrip()
        if not buf:
            start = lineno
        if stripped.endswith("\\"):
            buf += stripped[:-1] + " "
            continue
        out.append((start, buf + stripped))
        buf = ""
    if buf:
        out.append((start, buf))
    return out


def _bench_positional(args: list[str]) -> bool:
    """True when args name a benchmark kernel or e2e, not a model path.

    agave-bench takes no timing flag, so a debug binary running it is
    told apart by its first positional: a bare kernel name or `e2e`,
    where a model path carries a directory or a `.gguf` suffix.
    """
    for arg in args:
        if arg.startswith("-"):
            continue
        return "/" not in arg and "." not in arg
    return False


def _python_violations(text: str, rel: str) -> list[str] | None:
    """Violations from literal Python argv lists, or None if unparseable.

    An AST walk sees a wrapped list whole (continuation lines included) and
    never mistakes prose or a comment for an argv list. Only literal string
    elements count: a list built from variables (``[bin, ...]``) is not
    judged, so a variable holding the shipped binary cannot false-positive.
    """
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    errors: list[str] = []
    for node in ast.walk(tree):
        # subprocess and helpers such as `subprocess.run` accept a tuple
        # argv exactly like a list; judging only lists let a tuple slip
        # past with no error.
        if not isinstance(node, (ast.List, ast.Tuple)) or not node.elts:
            continue
        parts: list[str] = []
        for elt in node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                parts.append(elt.value)
            else:
                parts.append("")
        lineno = node.lineno
        snippet = ast.get_source_segment(text, node) or ""
        snippet = " ".join(snippet.split())[:120]
        if len(parts) >= 2 and parts[0] == "zig" and parts[1] == "test" and not has_mode(" ".join(parts)):
            errors.append(f"{rel}:{lineno}: bare zig test argv defaults to Debug; name -OReleaseSafe: {snippet}")
        joined = " ".join(parts)
        if any(flag in p for p in parts for flag in TIMING_FLAGS) and DEBUG_BINARY in parts[0]:
            errors.append(
                f"{rel}:{lineno}: timing flag with {DEBUG_BINARY} (ReleaseSafe), "
                f"not the shipped ReleaseFast agave: {snippet}"
            )
        if DEBUG_BINARY in parts[0] and _bench_positional(parts[1:]):
            errors.append(f"{rel}:{lineno}: benchmark via {DEBUG_BINARY}: {snippet}")
    return errors


def violations_for(path: Path, rel: str) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    errors: list[str] = []
    is_python = path.suffix == ".py"
    if is_python:
        found = _python_violations(text, rel)
        if found is not None:
            return found
        # Unparseable Python: fail closed. Falling through to the shell
        # scan judged nothing here (the scan skips Python lines), so a
        # syntax error silently cleared the file.
        return [f"{rel}:1: unparseable Python; check-build-modes cannot judge its argv"]
    raw_lines = text.splitlines()
    # Shell/YAML invocations may wrap across `\`-continued lines; judge the
    # joined logical line so a mode flag on a continuation line belongs to
    # its invocation.
    indexed = _logical_lines(raw_lines)
    for lineno, raw in indexed:
        line = raw if is_python else strip_comment(raw)
        if not line.strip():
            continue
        snippet = raw.strip()[:120]
        if is_python:
            continue
        for match in SHELL_TEST_RE.finditer(line):
            # Judge the rest of this invocation only: a mode flag belonging
            # to a later `zig test` on the same line must not clear this one.
            window = line[match.start() :]
            # Cut at the next command separator so the window cannot reach
            # past this invocation into a following one.
            cut = len(window)
            for sep in (";", "&", "|", "&&", "||"):
                pos = window.find(sep)
                if pos != -1:
                    cut = min(cut, pos)
            window = window[:cut]
            if not has_mode(window):
                errors.append(
                    f"{rel}:{lineno}: zig test names no optimize mode and defaults "
                    f"to Debug; use -OReleaseSafe (or zig build test): {snippet}"
                )
                break
        # Judge timing per command: a debug binary in one `;`-separated
        # command must not condemn a shipped-binary timing run in the next.
        for command in re.split(r"[;|&]|\|\||&&", line):
            if any(flag in command for flag in TIMING_FLAGS) and DEBUG_BINARY in command:
                errors.append(
                    f"{rel}:{lineno}: timing flag with {DEBUG_BINARY} (ReleaseSafe), "
                    f"not the shipped ReleaseFast agave: {snippet}"
                )
                break
        # agave-bench with no timing flag still times: judge it per
        # command and only in command position (first token), so a
        # case guard or echo mentioning agave-debug is not an invocation.
        for command in re.split(r"[;|&]|\|\||&&", line):
            tokens = command.split()
            if tokens and DEBUG_BINARY in tokens[0] and _bench_positional(tokens[1:]):
                errors.append(f"{rel}:{lineno}: benchmark via {DEBUG_BINARY}: {snippet}")
                break
    return errors


def main() -> int:
    errors: list[str] = []
    for base in SCAN_DIRS:
        root = ROOT / base
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix not in {".sh", ".py", ".yml", ".yaml"}:
                continue
            rel = str(path.relative_to(ROOT))
            if rel in SELF:
                continue
            errors.extend(violations_for(path, rel))
    if errors:
        for err in errors:
            print(f"check-build-modes: {err}", file=sys.stderr)
        return 1
    print("check-build-modes: every zig test names its mode; no timing command uses agave-debug")
    return 0


if __name__ == "__main__":
    sys.exit(main())
