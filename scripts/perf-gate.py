# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Hold decode throughput and greedy determinism against committed baselines.

`docs/CONTRIBUTING.md` asks every change under `src/backend/`, `src/models/`
or `src/kvcache/` to ship before/after numbers, and treats a regression past
5% as needing a written justification. Nothing enforced either, so both
depended on whoever wrote the change remembering.

This runs the baselines in `benchmarks/baselines.json` that this machine can
actually run and fails on:

  * decode throughput more than `--tolerance` percent under its baseline, and
  * greedy generation that is not byte-identical across two runs at the same
    seed and virtual clock.

Entries whose model file is missing are reported as skipped, never as passes:
a gate that silently measures nothing reads like a healthy gate. A run that
generated no tokens, or returned no decode throughput, is refused as a failed
entry rather than measured at zero. Exit code 2 means the gate could not run
at all (no binary, malformed baselines), 1 means a real regression or a failed
entry, 0 means every runnable entry held. `--update-baselines` still exits 1
when any entry failed, so a partially poisoned recording cannot read as a
success.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

# A release build is the only thing worth measuring: `agave-debug` is
# ReleaseSafe and its profile does not predict the shipped binary's.
BINARY = "zig-out/bin/agave"
BASELINES = "benchmarks/baselines.json"
# Matches the "> 5% regression needs a written justification" rule in
# CLAUDE.md, so the gate and the policy cannot drift apart.
DEFAULT_TOLERANCE_PCT = 5.0
# Benchmark runs per entry. The gate keeps the fastest, which is the sample
# least contaminated by whatever else the machine was doing; see
# `best_decode_tps`. More runs cost wall clock and buy a tighter floor.
BENCHMARK_REPEATS = 3
# Determinism runs are short: the check is whether two runs agree, not how
# fast they are.
DETERMINISM_TOKENS = 32
DETERMINISM_SEED = 42
# Pinning the clock keeps timing out of the sampled path, so a difference
# between the two runs is the model and not the scheduler.
DETERMINISM_CLOCK_MS = 0
RUN_TIMEOUT_S = 900
# Key fields recorded beside every entry when baselines are written, so a
# result can be told apart from one taken on another device or driver.
# `clock_level` stays "unpinned" until a run holds clocks fixed; nothing
# here pins them. Older entries without these fields still load and gate.
KEY_FIELDS = ("device_name", "driver_version", "clock_level")
# Flags run_benchmark/run_greedy pass themselves, before entry args. The
# CLI parser overwrites duplicates, so an entry arg with one of these names
# replaces the gate's value (see the check in load_baselines).
GATE_FIXED_FLAGS = {
    "--backend",
    "--benchmark",
    "--json",
    "--output",
    "--quiet",
    "--seed",
    "--sim-clock-ms",
    "--serve",
    "-n",
    "--max-tokens",
    "-t",
    "--temperature",
}
# `--backend` value in an entry -> `backend_name` a run must answer with.
# `BackendState.init` falls back to CPU when a requested GPU backend is
# unavailable, so without this check a GPU entry silently gates (and, with
# --update-baselines, records) CPU speed under a GPU name. An `auto`
# entry passes whatever agreement its repeats reached: the repeats must
# still all answer with one concrete backend (`best_decode_tps` refuses a
# mixture), but an `auto` entry records no expected name, so an `auto`
# baseline recorded on a GPU would silently gate a later CPU fallback
# run. Entries that pin a backend get the exact-name check; prefer a
# concrete backend in an entry over `auto` for that reason.
BACKEND_NAME_BY_CHOICE = {
    "cpu": "CPU",
    "metal": "Metal",
    "vulkan": "Vulkan",
    "cuda": "CUDA",
    "rocm": "ROCm",
    "webgpu": "WebGPU",
}


def find_root() -> Path:
    """Walk up from this file to the directory holding build.zig.zon."""
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "build.zig.zon").is_file():
            return candidate
    sys.exit("perf-gate: no build.zig.zon found above this script")


# Flags the gate itself sets on every generated command. `args` are appended
# after them and the CLI parser keeps the last value (`options.put` in
# src/cli.zig), so an `args` entry naming one of these would silently
# redefine the gated run: `--seed 7` in args replaces the determinism
# seed, `--backend cpu` replaces the entry backend, `--benchmark` in a
# greedy run replaces generation with the benchmark. `--profile` halves
# throughput, `--mmap` folds page faults into the timed region, and
# `--frontier-bench` replaces the benchmark mode itself. Refuse them at load
# instead of letting recorded args change what the verdict measures. Both
# `--flag value` and `--flag=value` forms are refused, as are the short
# forms where they name the same option (`-t`, `-n`).
GATE_OWNED_FLAGS = frozenset(
    {
        "--benchmark",
        "--frontier-bench",
        "--json",
        "--backend",
        "--seed",
        "--sim-clock-ms",
        "--quiet",
        "--profile",
        "--mmap",
        "-t",
        "-n",
        "--temperature",
        "--max-tokens",
    }
)


class GateError(Exception):
    """The gate could not run, as opposed to running and finding a regression."""


def load_baselines(path: Path) -> list[dict[str, Any]]:
    """Read the committed baseline entries, or an empty list if absent.

    A malformed entry (not an object, missing required fields, or a
    wrongly typed `decode_tps`, `determinism`, `args` or key field) is a
    GateError. Refusing it here keeps a hand-edited or truncated baselines
    file from passing the loader and then crashing the gate loop with a
    bare TypeError (or, for `decode_tps: true`, gating against float(True)).
    """
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as err:
        raise GateError(f"{path}: malformed JSON: {err}") from err
    if not isinstance(data, dict):
        raise GateError(f"{path}: expected an object with an 'entries' array")
    entries = data.get("entries")
    if not isinstance(entries, list):
        raise GateError(f"{path}: expected an 'entries' array")
    # Names key the measured map and the update-baselines write-back in
    # main(): two entries sharing a name collapse into one measured value,
    # so the second silently gates (and re-records) against the first's
    # number. Refuse the file instead of guessing which entry owns it.
    seen_names: set[str] = set()
    for entry in entries:
        if isinstance(entry, dict) and isinstance(entry.get("name"), str):
            if entry["name"] in seen_names:
                raise GateError(f"{path}: duplicate entry name {entry['name']!r}; entry names must be unique")
            seen_names.add(entry["name"])
    for entry in entries:
        if not isinstance(entry, dict):
            raise GateError(f"{path}: entry {entry!r} is not an object")
        missing = {"name", "model", "backend"} - set(entry)
        if missing:
            raise GateError(f"{path}: entry {entry!r} is missing {sorted(missing)}")
        for field in ("name", "model", "backend"):
            if not isinstance(entry[field], str) or not entry[field]:
                raise GateError(f"{path}: entry {entry['name']!r}: {field} must be a non-empty string")
        if "decode_tps" in entry and entry["decode_tps"] is not None:
            value = entry["decode_tps"]
            # bool is an int subclass: float(True) is 1.0, so a JSON true
            # would otherwise gate against a 1 tok/s floor.
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise GateError(f"{path}: entry {entry['name']!r}: decode_tps {value!r} is not a number")
            # JSON permits Infinity/NaN in Python's parser; a non-finite
            # floor gates nothing (inf) or never fires (nan), so refuse it
            # here rather than in the verdict path alone.
            if not math.isfinite(float(value)):
                raise GateError(f"{path}: entry {entry['name']!r}: decode_tps {value!r} is not finite")
        for field in KEY_FIELDS:
            if field in entry and entry[field] is not None and (not isinstance(entry[field], str) or not entry[field]):
                raise GateError(f"{path}: entry {entry['name']!r}: {field} must be a non-empty string")
        if "determinism" in entry and not isinstance(entry["determinism"], bool):
            raise GateError(f"{path}: entry {entry['name']!r}: determinism must be a boolean")
        if "args" in entry and entry["args"] is not None:
            args_value = entry["args"]
            if not isinstance(args_value, list) or not all(isinstance(a, str) for a in args_value):
                raise GateError(f"{path}: entry {entry['name']!r}: args must be an array of strings")
            # run_benchmark/run_greedy append entry args after the flags they
            # fix/own themselves, and the CLI parser keeps the last duplicate
            # (src/cli.zig options.put / ParseResult.option). An entry arg
            # naming one of those flags therefore silently replaces the gate's
            # own choice: `-n 1` would gate a baseline recorded over 512 tokens
            # against a 1-token run, `--seed 7` would judge determinism at a
            # seed the gate never named, a second `--backend` would switch the
            # measured backend under this entry's name, and `--benchmark` in a
            # greedy run would replace generation with the benchmark. Refuse
            # the override at load instead of measuring different work than
            # the entry says. Both `--flag value` and `--flag=value` forms
            # (and the short aliases) count.
            gated_flags = GATE_FIXED_FLAGS | GATE_OWNED_FLAGS
            for a in args_value:
                if a.startswith("--"):
                    flag = "--" + a[2:].split("=", 1)[0]
                elif a.startswith("-") and len(a) > 1 and not a[1].isdigit():
                    # Short form: `-n`, `-n512`, `-n=512` and clusters ending
                    # in an option char (`-qn512`) all carry the option;
                    # check each char so none slips past as a cluster.
                    flag = next((f"-{c}" for c in a[1:].split("=", 1)[0] if f"-{c}" in gated_flags), a[:2])
                else:
                    continue
                if flag in gated_flags:
                    raise GateError(
                        f"{path}: entry {entry['name']!r}: args {a!r} overrides a flag the gate fixes "
                        f"({flag}, gate-owned); refusing to gate or record different work "
                        "than the entry names, so this entry would measure different "
                        "work than its name and baseline claim"
                    )
    return entries


def run_benchmark(binary: Path, entry: dict[str, Any], root: Path) -> dict[str, float]:
    """Run one `--benchmark --json` pass and return its parsed numbers."""
    model = Path(entry["model"])
    if not model.is_absolute():
        model = root / model
    cmd = [
        str(binary),
        str(model),
        "--benchmark",
        "--json",
        "--backend",
        str(entry["backend"]),
    ]
    cmd += [str(a) for a in entry.get("args", [])]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=RUN_TIMEOUT_S, check=False
    )
    if proc.returncode != 0:
        raise GateError(f"{entry['name']}: benchmark exited {proc.returncode}\n{proc.stderr.strip()}")
    for raw in reversed(proc.stdout.splitlines()):
        line = raw.strip()
        if line.startswith("{"):
            return json.loads(line)
    raise GateError(f"{entry['name']}: no JSON object in benchmark output")


def run_greedy(binary: Path, entry: dict[str, Any], root: Path) -> str:
    """Generate once at a fixed seed and virtual clock, returning the text."""
    model = Path(entry["model"])
    if not model.is_absolute():
        model = root / model
    cmd = [
        str(binary),
        str(model),
        entry.get("prompt", "Count to five."),
        "--quiet",
        "--backend",
        str(entry["backend"]),
        "--seed",
        str(DETERMINISM_SEED),
        "--sim-clock-ms",
        str(DETERMINISM_CLOCK_MS),
        "-t",
        "0",
        "-n",
        str(DETERMINISM_TOKENS),
    ]
    cmd += [str(a) for a in entry.get("args", [])]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=RUN_TIMEOUT_S, check=False
    )
    if proc.returncode != 0:
        raise GateError(f"{entry['name']}: generation exited {proc.returncode}\n{proc.stderr.strip()}")
    return proc.stdout


def best_decode_tps(binary: Path, entry: dict[str, Any], root: Path) -> tuple[float, dict[str, float]]:
    """Fastest decode throughput over `BENCHMARK_REPEATS` runs.

    `--benchmark` times one real generation, so each sample carries whatever
    else the machine was doing. Contention only ever adds time, so the
    fastest run holds the least of it and is the only figure here that does
    not move with load. A mean or a median moves with it directly: agave's
    Metal GEMM measured 156 and 332 GFLOP/s for one shape minutes apart on a
    median, and 161.5-161.9 on a minimum.
    """
    best = 0.0
    last_measured: dict[str, float] = {}
    run_keys: set[tuple[Any, Any, Any]] = set()
    modes: set[Any] = set()
    token_counts: set[float] = set()
    backends: set[Any] = set()
    for _ in range(BENCHMARK_REPEATS):
        measured = run_benchmark(binary, entry, root)
        backends.add(measured.get("backend_name"))
        run_keys.add(
            (
                measured.get("device_name") if isinstance(measured.get("device_name"), str) else None,
                measured.get("driver_version") if isinstance(measured.get("driver_version"), str) else None,
                measured.get("clock_level") if isinstance(measured.get("clock_level"), str) else "unpinned",
            )
        )
        modes.add(measured.get("build_mode"))
        if measured.get("build_mode") != "ReleaseFast":
            raise GateError(
                f"{entry['name']}: benchmark answered build_mode {measured.get('build_mode')!r}, not 'ReleaseFast'; "
                "refusing to gate or record a figure from a non-shipped build "
                "(build with `zig build` and measure zig-out/bin/agave)"
            )
        tokens = measured.get("decode_tokens")
        # bool is an int subclass and float(True) is 1.0; a JSON true must
        # not read as one token of work.
        if isinstance(tokens, bool):
            raise GateError(f"{entry['name']}: benchmark decode_tokens {tokens!r} is not a number; refusing it")
        try:
            token_count = float(tokens) if tokens is not None else 0.0
        except (TypeError, ValueError) as err:
            raise GateError(
                f"{entry['name']}: benchmark decode_tokens {tokens!r} is not a number; refusing it"
            ) from err
        if not math.isfinite(token_count) or token_count <= 0:
            raise GateError(
                f"{entry['name']}: benchmark generated no decode tokens "
                f"(decode_tokens={tokens!r}); refusing to measure an empty run"
            )
        token_counts.add(token_count)
        tps_raw = measured.get("decode_tps")
        if tps_raw is None:
            raise GateError(f"{entry['name']}: benchmark output has no decode_tps; refusing to measure it as 0.0")
        # bool is an int subclass and float(True) is 1.0; a JSON true must
        # not read as a timing (same guard as decode_tokens above).
        if isinstance(tps_raw, bool):
            raise GateError(f"{entry['name']}: benchmark decode_tps {tps_raw!r} is not a number; refusing it")
        try:
            tps = float(tps_raw)
        except (TypeError, ValueError) as err:
            raise GateError(f"{entry['name']}: benchmark decode_tps {tps_raw!r} is not a number; refusing it") from err
        if not math.isfinite(tps):
            raise GateError(f"{entry['name']}: benchmark decode_tps {tps_raw!r} is not finite; refusing it")
        # A non-positive sample is an empty or broken timed region, not a
        # slow run: `best = max(...)` would silently drop it beside a good
        # repeat and gate on the rest, hiding that one repeat did no work.
        # Refuse it per sample, like the zero-token case above, instead of
        # only when every repeat is non-positive.
        if tps <= 0.0:
            raise GateError(
                f"{entry['name']}: benchmark decode_tps {tps_raw!r} is not positive; refusing to measure an empty run"
            )
        best = max(best, tps)
        last_measured = measured
    if best <= 0.0:
        raise GateError(f"{entry['name']}: benchmark reported decode_tps {best}; refusing to measure an empty run")
    if len(run_keys) > 1:
        raise GateError(
            f"{entry['name']}: repeats answered on differing device/driver/clock keys {sorted(run_keys)!r}; "
            "refusing to take a best across keys"
        )
    if modes != {"ReleaseFast"}:
        raise GateError(
            f"{entry['name']}: repeats answered build_modes {sorted(repr(m) for m in modes)!r}; "
            "refusing to take a best across build modes"
        )
    if len(token_counts) > 1:
        raise GateError(
            f"{entry['name']}: repeats generated differing decode_tokens {sorted(token_counts)!r}; "
            "refusing to take a best across different amounts of work"
        )
    requested = str(entry.get("backend", ""))
    expected = BACKEND_NAME_BY_CHOICE.get(requested)
    if requested == "auto":
        # "auto" has no expected name: the repeats must still agree on one
        # concrete backend (the `modes`/`run_keys` checks above do not
        # cover it, so enforce it here).
        if len(backends) != 1 or None in backends:
            raise GateError(
                f"{entry['name']}: requested backend 'auto' answered with "
                f"backend_name {sorted(repr(b) for b in backends)!r}; "
                "refusing to take a best across different backends"
            )
    elif expected is None:
        # An unknown backend name has no expected answering name, so it can
        # never prove the run answered the requested backend; gating it
        # would trust the CPU fallback blindly (see `load_baselines`).
        raise GateError(
            f"{entry['name']}: requested backend {requested!r} is not a known backend "
            f"(known: {sorted(BACKEND_NAME_BY_CHOICE)} plus 'auto'); refusing to gate or record "
            "a figure whose answering backend cannot be verified"
        )
    elif backends != {expected}:
        raise GateError(
            f"{entry['name']}: requested backend {requested!r} but benchmark answered "
            f"backend_name {sorted(repr(b) for b in backends)!r}, expected {expected!r}; "
            "refusing to gate or record a figure from another backend "
            "(an unavailable GPU backend falls back to CPU)"
        )
    return best, last_measured


def record_key_fields(entry: dict[str, Any], measured_json: dict[str, float]) -> None:
    """Copy the device key fields a benchmark run reported into its entry.

    Every field the run reported is stored, so a re-recorded entry names the
    device and clock level its number came from. `clock_level` comes from the
    run too (the binary reports "unpinned"; nothing here pins clocks), and
    falls back to "unpinned" when the binary reported none. A field the
    binary did not report stays absent rather than being invented.
    """
    for field in ("device_name", "driver_version"):
        value = measured_json.get(field)
        if isinstance(value, str) and value:
            entry[field] = value
        else:
            # This run did not report the field. Drop any stored key so
            # the recorded number never sits under the previous device's
            # name; a missing key gates (key_mismatch skips it) rather
            # than misnaming the run.
            entry.pop(field, None)
    clock = measured_json.get("clock_level")
    entry["clock_level"] = clock if isinstance(clock, str) and clock else "unpinned"


def key_mismatch(entry: dict[str, Any], measured_json: dict[str, float]) -> str | None:
    """Why this run cannot be judged against the stored baseline, or None.

    A baseline holds for one GPU, driver and clock level. When the stored
    entry names a value the run answered with a different one, the figure
    must not be compared across keys: refuse it rather than pass or fail a
    change on another device's number. Fields the stored entry never
    recorded (older recordings) cannot mismatch. A field the stored entry
    recorded but this run did not report also cannot be compared: the run
    cannot prove it answered on the recorded device, so refuse it too
    instead of gating a number whose key is unknown (``clock_level`` keeps
    its fallback, since the binary reports it unconditionally).
    """
    for field in KEY_FIELDS:
        stored = entry.get(field)
        if not isinstance(stored, str) or not stored:
            continue
        reported = measured_json.get(field)
        if not isinstance(reported, str) or not reported:
            if field == "clock_level":
                reported = "unpinned"
            else:
                return (
                    f"stored {field} {stored!r}, but this run reported no {field}; "
                    "refusing to gate a figure whose device/driver key is unproven "
                    "(re-record baselines on this machine)"
                )
        if reported != stored:
            return (
                f"stored {field} {stored!r} differs from this run's {reported!r}; "
                "refusing to gate across device/driver/clock keys (re-record baselines on this machine)"
            )
    return None


def check_entry(binary: Path, entry: dict[str, Any], root: Path, tolerance: float) -> tuple[str, float, list[str]]:
    """Measure one entry. Returns its name, decode tok/s and any failures."""
    failures: list[str] = []
    decode_tps, measured_json = best_decode_tps(binary, entry, root)
    mismatch = key_mismatch(entry, measured_json)
    if mismatch is not None and entry.get("decode_tps") is not None:
        raise GateError(f"{entry['name']}: {mismatch}")
    record_key_fields(entry, measured_json)

    baseline = entry.get("decode_tps")
    if baseline is not None:
        # A bool baseline would read as float(True) == 1.0 and gate against
        # a 1 tok/s floor that anything passes; refuse it as aimed.
        if isinstance(baseline, bool):
            failures.append(
                f"{entry['name']}: stored baseline decode_tps {baseline!r} "
                "is not a positive finite number; refusing to gate against it"
            )
            baseline = None
        else:
            try:
                baseline_tps = float(baseline)
            except (TypeError, ValueError):
                baseline_tps = math.nan
            if not math.isfinite(baseline_tps):
                failures.append(
                    f"{entry['name']}: stored baseline decode_tps {baseline!r} "
                    "is not a positive finite number; refusing to gate against it"
                )
                baseline = None
            elif baseline_tps <= 0.0:
                raise GateError(
                    f"{entry['name']}: baseline decode_tps {baseline!r} is not positive; "
                    "refusing to gate against a zero floor that any run passes"
                )
            else:
                floor = baseline_tps * (1.0 - tolerance / 100.0)
                if decode_tps < floor:
                    drop = (1.0 - decode_tps / baseline_tps) * 100.0
                    failures.append(
                        f"{entry['name']}: decode {decode_tps:.1f} tok/s is {drop:.1f}% under "
                        f"the {baseline_tps:.1f} tok/s baseline (tolerance {tolerance:.0f}%)"
                    )

    if entry.get("determinism", True):
        first = run_greedy(binary, entry, root)
        second = run_greedy(binary, entry, root)
        # Two empty runs agree trivially, so an empty-output determinism
        # check proves nothing: a generation that did no work (immediate
        # EOG, empty prompt) would pass as deterministic. Refuse it
        # instead, the same way `best_decode_tps` refuses a zero-token run.
        if not first.strip() or not second.strip():
            raise GateError(
                f"{entry['name']}: greedy generation produced no output; refusing to judge determinism on an empty run"
            )
        if first != second:
            failures.append(f"{entry['name']}: greedy generation differs between two runs at seed {DETERMINISM_SEED}")
    # A stored baseline is a shipped-mode figure; refuse to gate it (or,
    # with --update-baselines, overwrite it) against any other mode's run.
    if entry.get("decode_tps") is not None and measured_json.get("build_mode") != "ReleaseFast":
        raise GateError(
            f"{entry['name']}: benchmark answered build_mode {measured_json.get('build_mode')!r}, not 'ReleaseFast'; "
            "refusing to gate a stored baseline against a non-shipped build"
        )
    return entry["name"], decode_tps, failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--update-baselines",
        action="store_true",
        help="rewrite benchmarks/baselines.json with the measured numbers",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_TOLERANCE_PCT,
        help=f"percent below baseline that still passes (default {DEFAULT_TOLERANCE_PCT})",
    )
    args = parser.parse_args()
    # A tolerance at or past 100 (or non-finite) makes the floor zero or
    # negative, so every run passes; a negative one fails exact matches.
    # Refuse both instead of gating against a meaningless floor.
    if not math.isfinite(args.tolerance) or not 0.0 <= args.tolerance < 100.0:
        print(
            f"perf-gate: --tolerance {args.tolerance!r} is not in [0, 100); refusing to gate",
            file=sys.stderr,
        )
        return 2

    root = find_root()
    binary = root / BINARY
    baselines_path = root / BASELINES

    try:
        entries = load_baselines(baselines_path)
    except GateError as err:
        print(f"perf-gate: {err}", file=sys.stderr)
        return 2

    if not entries:
        print(f"perf-gate: no entries in {BASELINES}, nothing to gate")
        return 0
    if not binary.is_file():
        print(f"perf-gate: {BINARY} not built; run `zig build` first", file=sys.stderr)
        return 2

    failures: list[str] = []
    skipped: list[str] = []
    measured: dict[str, float] = {}

    for entry in entries:
        model = Path(entry["model"])
        if not model.is_absolute():
            model = root / model
        if not model.exists():
            skipped.append(f"{entry['name']} (no {entry['model']})")
            continue
        try:
            name, decode_tps, entry_failures = check_entry(binary, entry, root, args.tolerance)
        except (GateError, subprocess.TimeoutExpired, json.JSONDecodeError) as err:
            failures.append(f"{entry['name']}: {err}")
            continue
        measured[name] = decode_tps
        failures += entry_failures
        baseline = entry.get("decode_tps")
        shown = f" (baseline {float(baseline):.1f})" if baseline is not None else " (no baseline)"
        device = entry.get("device_name")
        shown += f" [{device}]" if device else ""
        print(f"perf-gate: {name}: {decode_tps:.1f} tok/s{shown}")

    if args.update_baselines:
        # Refuse to record a mixed set: writing measured entries beside
        # stale baselines for skipped ones produces a file that reads as
        # freshly recorded everywhere while half its numbers name another
        # machine/day, and a failed entry likewise must not let measured
        # entries take this run's numbers beside old baselines, leaving a
        # mixed-generation file that later gates read as one recording
        # (exit 1 is easy for a script to ignore; the file on disk is what
        # the next gate trusts). Fail without writing, like a failed entry
        # and like the loader refusing a malformed file.
        if skipped or failures:
            reasons: list[str] = []
            if skipped:
                reasons.append("entries were skipped")
            if failures:
                reasons.append(f"{len(failures)} entr(ies) failed")
            for note in skipped:
                print(f"perf-gate: skipped {note}", file=sys.stderr)
            for failure in failures:
                print(f"perf-gate: FAIL {failure}", file=sys.stderr)
            print(
                "perf-gate: --update-baselines refused: "
                + "; ".join(reasons)
                + f"; refusing to write a partially refreshed baselines file, {BASELINES} left unchanged"
                + (" (fix the failures and re-record)" if failures else ""),
                file=sys.stderr,
            )
            return 1
        for entry in entries:
            if entry["name"] in measured:
                entry["decode_tps"] = round(measured[entry["name"]], 1)
            elif entry["name"] not in measured:
                # Unmeasured and unskipped can only mean it failed above;
                # rewriting it unchanged beside fresh numbers would hide
                # that. The failures list below already exits 1; do not
                # write at all in that case.
                print(f"perf-gate: {entry['name']}: no measurement; refusing to write baselines", file=sys.stderr)
                return 1
        baselines_path.write_text(json.dumps({"entries": entries}, indent=2) + "\n", encoding="utf-8")
        print(f"perf-gate: wrote {len(measured)} measured baselines to {BASELINES}")
        for note in skipped:
            print(f"perf-gate: skipped {note}")
        return 0

    for note in skipped:
        print(f"perf-gate: skipped {note}")
    if skipped and measured:
        # Mixed run: measured entries held, but skipped entries verified
        # nothing. Exit stays 0 (documented: machines without models must
        # not fail builds), but the verdict must not read as a full pass.
        print(
            f"perf-gate: WARNING {len(skipped)} of {len(entries)} entries skipped (unverified); "
            f"{len(measured)} measured entries held",
            file=sys.stderr,
        )
    if skipped and not measured:
        # Every entry skipped. Saying "passed" here would be a faked zero.
        print("perf-gate: no entry could run on this machine; nothing was verified")
        return 0
    for failure in failures:
        print(f"perf-gate: FAIL {failure}", file=sys.stderr)
    if failures:
        return 1
    print(f"perf-gate: {len(measured)} entries held")
    return 0


if __name__ == "__main__":
    sys.exit(main())
