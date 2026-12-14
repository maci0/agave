#!/usr/bin/env python3
"""Unit tests for the throughput and determinism gate in perf-gate.py.

Covers the parts that decide pass, fail and skip. The subprocess runs
themselves need a model and a built binary, so they are stubbed: what matters
here is that a missing model reports as skipped rather than as a pass, and
that a regression past the tolerance fails.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import patch

GATE = Path(__file__).resolve().parent / "perf-gate.py"
_spec = importlib.util.spec_from_file_location("perf_gate", GATE)
if _spec is None or _spec.loader is None:
    raise SystemExit(f"cannot import {GATE}")
perf_gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(perf_gate)


class LoadBaselines(unittest.TestCase):
    def test_absent_file_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(perf_gate.load_baselines(Path(tmp) / "nope.json"), [])

    def test_malformed_json_is_a_gate_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "b.json"
            path.write_text("{not json")
            with self.assertRaises(perf_gate.GateError):
                perf_gate.load_baselines(path)

    def test_entries_must_be_a_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "b.json"
            path.write_text(json.dumps({"entries": {}}))
            with self.assertRaises(perf_gate.GateError):
                perf_gate.load_baselines(path)

    def test_missing_required_field_names_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "b.json"
            path.write_text(json.dumps({"entries": [{"name": "x", "model": "m.gguf"}]}))
            with self.assertRaises(perf_gate.GateError) as caught:
                perf_gate.load_baselines(path)
            self.assertIn("backend", str(caught.exception))

    def test_committed_baselines_parse(self) -> None:
        # Assert on the parsed result, not just absence of exception: the
        # committed file ships empty ({"entries": []}), and a loader that
        # silently returned [] for a malformed file would pass this while
        # the gate measured nothing. The shape check keeps that visible.
        root = Path(__file__).resolve().parent.parent
        entries = perf_gate.load_baselines(root / perf_gate.BASELINES)
        self.assertIsInstance(entries, list)
        self.assertEqual(entries, [])
        committed = json.loads((root / perf_gate.BASELINES).read_text(encoding="utf-8-sig"))
        self.assertEqual(committed, {"entries": entries})

    def test_non_object_entry_is_a_gate_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "b.json"
            path.write_text(json.dumps({"entries": [42]}))
            with self.assertRaises(perf_gate.GateError):
                perf_gate.load_baselines(path)

    def test_top_level_array_is_a_gate_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "b.json"
            path.write_text("[]")
            with self.assertRaises(perf_gate.GateError):
                perf_gate.load_baselines(path)

    def test_bool_baseline_is_a_gate_error(self) -> None:
        # JSON true loads as Python True, and float(True) is 1.0: without
        # the type check a boolean baseline gates against a 1 tok/s floor.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "b.json"
            entries = [{"name": "e", "model": "m.gguf", "backend": "cpu", "decode_tps": True}]
            path.write_text(json.dumps({"entries": entries}))
            with self.assertRaises(perf_gate.GateError):
                perf_gate.load_baselines(path)

    def test_duplicate_entry_name_is_a_gate_error(self) -> None:
        # main() keys measured results by name: two entries sharing one
        # collapse into a single measured value, so the second gates and
        # re-records against the first's number.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "b.json"
            entries = [
                {"name": "e", "model": "a.gguf", "backend": "cpu"},
                {"name": "e", "model": "b.gguf", "backend": "cpu"},
            ]
            path.write_text(json.dumps({"entries": entries}))
            with self.assertRaises(perf_gate.GateError) as caught:
                perf_gate.load_baselines(path)
            self.assertIn("duplicate entry name", str(caught.exception))

    def test_non_string_key_field_is_a_gate_error(self) -> None:
        # 123/true as a stored device names no device; key_mismatch
        # skips non-strings, so any run would gate against it. Refuse
        # at load, like a bool decode_tps. Null means unrecorded.
        for bad in (123, True, ""):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "b.json"
                entries = [{"name": "e", "model": "m.gguf", "backend": "cpu", "device_name": bad}]
                path.write_text(json.dumps({"entries": entries}))
                with self.assertRaises(perf_gate.GateError) as caught:
                    perf_gate.load_baselines(path)
                self.assertIn("device_name", str(caught.exception))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "b.json"
            entries = [{"name": "e", "model": "m.gguf", "backend": "cpu", "device_name": None}]
            path.write_text(json.dumps({"entries": entries}))
            self.assertEqual(len(perf_gate.load_baselines(path)), 1)

    def test_args_overriding_a_gate_fixed_flag_is_a_gate_error(self) -> None:
        # Entry args are appended after the flags the gate fixes, and the
        # CLI parser keeps the last duplicate: `-n 1` would gate a 512-token
        # baseline against a 1-token run, `--seed 7` would judge determinism
        # at an unnamed seed. Refuse every fixed flag in either form.
        for bad in (
            ["-n", "1"],
            ["--max-tokens=1"],
            ["--backend", "cpu"],
            ["-t", "0"],
            ["--temperature=0.7"],
            ["--seed", "7"],
            ["--sim-clock-ms", "5"],
            ["-qn512"],
        ):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "b.json"
                entries = [{"name": "e", "model": "m.gguf", "backend": "cpu", "args": bad}]
                path.write_text(json.dumps({"entries": entries}))
                with self.assertRaises(perf_gate.GateError) as caught:
                    perf_gate.load_baselines(path)
                self.assertIn("overrides a flag the gate fixes", str(caught.exception))
        # A workload knob the gate does not fix stays allowed.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "b.json"
            entries = [{"name": "e", "model": "m.gguf", "backend": "cpu", "args": ["--kv-type", "turbo4"]}]
            path.write_text(json.dumps({"entries": entries}))
            self.assertEqual(len(perf_gate.load_baselines(path)), 1)

    def test_string_args_is_a_gate_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "b.json"
            entries = [{"name": "e", "model": "m.gguf", "backend": "cpu", "args": "--foo"}]
            path.write_text(json.dumps({"entries": entries}))
            with self.assertRaises(perf_gate.GateError):
                perf_gate.load_baselines(path)

    def test_empty_key_field_is_a_gate_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "b.json"
            entries = [{"name": "e", "model": "m.gguf", "backend": "cpu", "clock_level": ""}]
            path.write_text(json.dumps({"entries": entries}))
            with self.assertRaises(perf_gate.GateError) as caught:
                perf_gate.load_baselines(path)
            self.assertIn("clock_level must be a non-empty string", str(caught.exception))

    def test_non_finite_decode_tps_is_a_gate_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "b.json"
            path.write_text('{"entries": [{"name": "e", "model": "m.gguf", "backend": "cpu", "decode_tps": Infinity}]}')
            with self.assertRaises(perf_gate.GateError) as caught:
                perf_gate.load_baselines(path)
            self.assertIn("decode_tps", str(caught.exception))
            self.assertIn("not finite", str(caught.exception))

    def test_gate_owned_flag_in_args_is_a_gate_error(self) -> None:
        # args are appended after the gate's own flags and the CLI keeps
        # the last value, so `--seed 7` in args silently replaces the
        # determinism seed and `--backend cpu` the entry backend. Refuse
        # at load instead of measuring different work than claimed.
        for bad in (
            ["--seed", "7"],
            ["--seed=7"],
            ["--backend=cuda"],
            ["-t", "0.7"],
            ["--benchmark"],
            ["--profile"],
            ["--mmap"],
            ["--frontier-bench"],
        ):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "b.json"
                entries = [{"name": "e", "model": "m.gguf", "backend": "cpu", "args": bad}]
                path.write_text(json.dumps({"entries": entries}))
                with self.assertRaises(perf_gate.GateError) as caught:
                    perf_gate.load_baselines(path)
                self.assertIn("gate-owned", str(caught.exception))
        # A benign arg still loads.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "b.json"
            entries = [{"name": "e", "model": "m.gguf", "backend": "cpu", "args": ["--kv-type", "turbo4"]}]
            path.write_text(json.dumps({"entries": entries}))
            self.assertEqual(len(perf_gate.load_baselines(path)), 1)


class CheckEntry(unittest.TestCase):
    ENTRY: ClassVar[dict[str, Any]] = {
        "name": "e",
        "model": "m.gguf",
        "backend": "cpu",
        "decode_tps": 100.0,
        "determinism": False,
    }

    def helper(self, tps: float) -> dict[str, float]:
        # Shape of `agave --benchmark --json` (src/main.zig runBenchmark).
        return {"decode_tps": tps, "decode_tokens": 512, "build_mode": "ReleaseFast", "backend_name": "CPU"}

    def test_within_tolerance_passes(self) -> None:
        with patch.object(perf_gate, "run_benchmark", return_value=self.helper(96.0)):
            _, tps, failures = perf_gate.check_entry(Path("agave"), self.ENTRY, Path("."), 5.0)
        self.assertEqual(tps, 96.0)
        self.assertEqual(failures, [])

    def test_regression_past_tolerance_fails(self) -> None:
        with patch.object(perf_gate, "run_benchmark", return_value=self.helper(90.0)):
            _, _, failures = perf_gate.check_entry(Path("agave"), self.ENTRY, Path("."), 5.0)
        self.assertEqual(len(failures), 1)
        self.assertIn("10.0% under", failures[0])

    def test_entry_without_a_baseline_only_reports(self) -> None:
        entry = dict(self.ENTRY)
        del entry["decode_tps"]
        with patch.object(perf_gate, "run_benchmark", return_value=self.helper(1.0)):
            _, tps, failures = perf_gate.check_entry(Path("agave"), entry, Path("."), 5.0)
        self.assertEqual(tps, 1.0)
        self.assertEqual(failures, [])

    def test_nondeterministic_generation_fails(self) -> None:
        entry = dict(self.ENTRY, determinism=True)
        with (
            patch.object(perf_gate, "run_benchmark", return_value=self.helper(100.0)),
            patch.object(perf_gate, "run_greedy", side_effect=["one", "two"]),
        ):
            _, _, failures = perf_gate.check_entry(Path("agave"), entry, Path("."), 5.0)
        self.assertEqual(len(failures), 1)
        self.assertIn("differs between two runs", failures[0])

    def test_zero_token_run_is_refused(self) -> None:
        # EOG on the first token makes gen_count 0 and decode_tps 0.0; with no
        # baseline that used to pass, and `--update-baselines` wrote a 0.0
        # floor every later run passes against.
        entry = dict(self.ENTRY)
        del entry["decode_tps"]
        run = {"decode_tps": 0.0, "decode_tokens": 0, "build_mode": "ReleaseFast"}
        with (
            patch.object(perf_gate, "run_benchmark", return_value=run),
            self.assertRaises(perf_gate.GateError) as caught,
        ):
            perf_gate.check_entry(Path("agave"), entry, Path("."), 5.0)
        self.assertIn("no decode tokens", str(caught.exception))

    def test_zero_baseline_is_refused(self) -> None:
        # A recorded baseline of 0 makes the floor 0, so any measured run
        # passes no matter how slow. That is the poisoned recording the
        # zero-token refusal exists to keep out, arriving from the other side.
        entry = dict(self.ENTRY, decode_tps=0.0)
        with (
            patch.object(perf_gate, "run_benchmark", return_value=self.helper(50.0)),
            self.assertRaises(perf_gate.GateError) as caught,
        ):
            perf_gate.check_entry(Path("agave"), entry, Path("."), 5.0)
        self.assertIn("baseline", str(caught.exception))

    def test_missing_decode_tps_is_refused(self) -> None:
        with (
            patch.object(perf_gate, "run_benchmark", return_value={"decode_tokens": 512, "build_mode": "ReleaseFast"}),
            self.assertRaises(perf_gate.GateError) as caught,
        ):
            perf_gate.check_entry(Path("agave"), self.ENTRY, Path("."), 5.0)
        self.assertIn("no decode_tps", str(caught.exception))

    def test_non_finite_decode_tps_is_refused(self) -> None:
        for bad in (float("inf"), float("nan")):
            run = {"decode_tps": bad, "decode_tokens": 512, "build_mode": "ReleaseFast"}
            with (
                patch.object(perf_gate, "run_benchmark", return_value=run),
                self.assertRaises(perf_gate.GateError) as caught,
            ):
                perf_gate.check_entry(Path("agave"), self.ENTRY, Path("."), 5.0)
            self.assertIn("not finite", str(caught.exception))

    def test_non_positive_decode_tps_sample_is_refused(self) -> None:
        # best-of-repeats must not drop a broken sample beside good ones:
        # one repeat reporting 0.0 tok/s did no timed work, and gating on
        # the rest hides it.
        entry = dict(self.ENTRY, determinism=False)
        runs = [self.helper(0.0), self.helper(100.0), self.helper(100.0)]
        with (
            patch.object(perf_gate, "run_benchmark", side_effect=runs),
            self.assertRaises(perf_gate.GateError) as caught,
        ):
            perf_gate.check_entry(Path("agave"), entry, Path("."), 5.0)
        self.assertIn("not positive", str(caught.exception))

    def test_non_finite_stored_baseline_fails(self) -> None:
        entry = dict(self.ENTRY, decode_tps=float("inf"))
        with patch.object(perf_gate, "run_benchmark", return_value=self.helper(100.0)):
            _, _, failures = perf_gate.check_entry(Path("agave"), entry, Path("."), 5.0)
        self.assertEqual(len(failures), 1)
        self.assertIn("not a positive finite number", failures[0])

    def test_bool_stored_baseline_fails(self) -> None:
        entry = dict(self.ENTRY, decode_tps=True)
        with patch.object(perf_gate, "run_benchmark", return_value=self.helper(100.0)):
            _, _, failures = perf_gate.check_entry(Path("agave"), entry, Path("."), 5.0)
        self.assertEqual(len(failures), 1)
        self.assertIn("not a positive finite number", failures[0])

    def test_bool_decode_tps_is_refused(self) -> None:
        run = {"decode_tps": True, "decode_tokens": 512, "build_mode": "ReleaseFast", "backend_name": "CPU"}
        with (
            patch.object(perf_gate, "run_benchmark", return_value=run),
            self.assertRaises(perf_gate.GateError) as caught,
        ):
            perf_gate.check_entry(Path("agave"), self.ENTRY, Path("."), 5.0)
        self.assertIn("not a number", str(caught.exception))

    def test_bool_decode_tokens_is_refused(self) -> None:
        run = {"decode_tps": 100.0, "decode_tokens": True, "build_mode": "ReleaseFast", "backend_name": "CPU"}
        with (
            patch.object(perf_gate, "run_benchmark", return_value=run),
            self.assertRaises(perf_gate.GateError) as caught,
        ):
            perf_gate.check_entry(Path("agave"), self.ENTRY, Path("."), 5.0)
        self.assertIn("not a number", str(caught.exception))

    def test_key_fields_recorded_from_run(self) -> None:
        entry = dict(self.ENTRY)
        run = dict(self.helper(100.0), device_name="GPU X", driver_version="1.2")
        with patch.object(perf_gate, "run_benchmark", return_value=run):
            perf_gate.check_entry(Path("agave"), entry, Path("."), 5.0)
        self.assertEqual(entry["device_name"], "GPU X")
        self.assertEqual(entry["driver_version"], "1.2")
        self.assertEqual(entry["clock_level"], "unpinned")

    def test_unreported_key_field_drops_stale_key_on_record(self) -> None:
        # A run that reports no device/driver must not record its number
        # under the previous device's name.
        entry = dict(self.ENTRY, device_name="GPU Old", driver_version="9.9")
        del entry["decode_tps"]
        run = dict(self.helper(100.0))  # no device_name/driver_version keys
        with patch.object(perf_gate, "run_benchmark", return_value=run):
            perf_gate.check_entry(Path("agave"), entry, Path("."), 5.0)
        self.assertNotIn("device_name", entry)
        self.assertNotIn("driver_version", entry)
        self.assertEqual(entry["clock_level"], "unpinned")

    def test_clock_level_recorded_from_run_not_kept_stale(self) -> None:
        # A stored clock level from an older recording must not survive a
        # run that answered at another level: the recorded key has to name
        # the device the number beside it was taken on.
        entry2 = dict(self.ENTRY, clock_level="pinned-1500mhz")
        del entry2["decode_tps"]
        run = dict(self.helper(100.0), device_name="GPU X", driver_version="1.2", clock_level="unpinned")
        with patch.object(perf_gate, "run_benchmark", return_value=run):
            perf_gate.check_entry(Path("agave"), entry2, Path("."), 5.0)
        self.assertEqual(entry2["clock_level"], "unpinned")

    def test_cross_key_baseline_is_refused(self) -> None:
        # A baseline recorded on another GPU/driver/clock must not produce
        # a pass or a fail: there is no verdict across keys.
        entry = dict(self.ENTRY, device_name="GPU Old", driver_version="1.0", clock_level="unpinned")
        run = dict(self.helper(100.0), device_name="GPU New", driver_version="1.0", clock_level="unpinned")
        with (
            patch.object(perf_gate, "run_benchmark", return_value=run),
            self.assertRaises(perf_gate.GateError) as caught,
        ):
            perf_gate.check_entry(Path("agave"), entry, Path("."), 5.0)
        self.assertIn("device_name", str(caught.exception))
        self.assertIn("refusing to gate across", str(caught.exception))

    def test_missing_key_field_from_run_is_refused(self) -> None:
        # A run that reports no device/driver cannot prove it answered on
        # the device the baseline was recorded on: gating it compares
        # across an unknown key, which reads as a pass or fail on another
        # GPU's number. Refuse it like a differing key.
        entry = dict(self.ENTRY, device_name="GPU Old", driver_version="1.0", clock_level="unpinned")
        run = dict(self.helper(100.0))
        with (
            patch.object(perf_gate, "run_benchmark", return_value=run),
            self.assertRaises(perf_gate.GateError) as caught,
        ):
            perf_gate.check_entry(Path("agave"), entry, Path("."), 5.0)
        self.assertIn("reported no device_name", str(caught.exception))

    def test_cross_key_clock_baseline_is_refused(self) -> None:
        entry = dict(self.ENTRY, clock_level="pinned-1500mhz")
        run = dict(self.helper(100.0), clock_level="unpinned")
        with (
            patch.object(perf_gate, "run_benchmark", return_value=run),
            self.assertRaises(perf_gate.GateError) as caught,
        ):
            perf_gate.check_entry(Path("agave"), entry, Path("."), 5.0)
        self.assertIn("clock_level", str(caught.exception))

    def test_repeats_across_keys_are_refused(self) -> None:
        # Taking the best of repeats that answered on different keys picks
        # the fastest device, not the fastest run on one device.
        entry = dict(self.ENTRY)
        del entry["decode_tps"]
        runs = [
            dict(self.helper(100.0), device_name="GPU A"),
            dict(self.helper(100.0), device_name="GPU B"),
            dict(self.helper(100.0), device_name="GPU A"),
        ]
        with (
            patch.object(perf_gate, "run_benchmark", side_effect=runs),
            self.assertRaises(perf_gate.GateError) as caught,
        ):
            perf_gate.check_entry(Path("agave"), entry, Path("."), 5.0)
        self.assertIn("differing device/driver/clock keys", str(caught.exception))

    def test_non_shipped_build_mode_is_refused(self) -> None:
        # A figure from agave-debug (ReleaseSafe) beside a stored
        # ReleaseFast baseline would gate shipped speed on an
        # unoptimized build. The binary path alone cannot tell them
        # apart, so the run's own build_mode must.
        entry = dict(self.ENTRY)
        run = {"decode_tps": 50.0, "decode_tokens": 512, "build_mode": "ReleaseSafe"}
        with (
            patch.object(perf_gate, "run_benchmark", return_value=run),
            self.assertRaises(perf_gate.GateError) as caught,
        ):
            perf_gate.check_entry(Path("agave"), entry, Path("."), 5.0)
        self.assertIn("ReleaseSafe", str(caught.exception))
        self.assertIn("not 'ReleaseFast'", str(caught.exception))

    def test_missing_build_mode_is_refused(self) -> None:
        entry = dict(self.ENTRY)
        run = {"decode_tps": 100.0, "decode_tokens": 512, "backend_name": "CPU"}
        with (
            patch.object(perf_gate, "run_benchmark", return_value=run),
            self.assertRaises(perf_gate.GateError) as caught,
        ):
            perf_gate.check_entry(Path("agave"), entry, Path("."), 5.0)
        self.assertIn("not 'ReleaseFast'", str(caught.exception))

    def test_gpu_entry_answered_by_cpu_is_refused(self) -> None:
        # An unavailable GPU backend falls back to CPU in BackendState.init.
        # Recording that CPU figure as the GPU baseline poisons every later
        # GPU verdict, so a mismatched backend_name is refused, not gated.
        entry = dict(self.ENTRY, backend="metal")
        run = dict(self.helper(100.0))
        with (
            patch.object(perf_gate, "run_benchmark", return_value=run),
            self.assertRaises(perf_gate.GateError) as caught,
        ):
            perf_gate.check_entry(Path("agave"), entry, Path("."), 5.0)
        self.assertIn("requested backend 'metal'", str(caught.exception))
        self.assertIn("'CPU'", str(caught.exception))

    def test_missing_backend_name_is_refused(self) -> None:
        # An older binary without backend_name cannot prove it ran the
        # requested backend; gating it would trust the fallback blindly.
        entry = dict(self.ENTRY, backend="metal")
        run = {"decode_tps": 100.0, "decode_tokens": 512, "build_mode": "ReleaseFast"}
        with (
            patch.object(perf_gate, "run_benchmark", return_value=run),
            self.assertRaises(perf_gate.GateError) as caught,
        ):
            perf_gate.check_entry(Path("agave"), entry, Path("."), 5.0)
        self.assertIn("backend_name", str(caught.exception))

    def test_auto_backend_may_answer_any_concrete_backend(self) -> None:
        entry = dict(self.ENTRY, backend="auto")
        with patch.object(perf_gate, "run_benchmark", return_value=self.helper(100.0)):
            _, _, failures = perf_gate.check_entry(Path("agave"), entry, Path("."), 5.0)
        self.assertEqual(failures, [])

    def test_empty_greedy_generation_is_refused(self) -> None:
        # Two empty runs agree trivially, so an empty-output determinism
        # check proves nothing: a generation that did no work would pass.
        entry = dict(self.ENTRY, determinism=True)
        with (
            patch.object(perf_gate, "run_benchmark", return_value=self.helper(100.0)),
            patch.object(perf_gate, "run_greedy", return_value=""),
            self.assertRaises(perf_gate.GateError) as caught,
        ):
            perf_gate.check_entry(Path("agave"), entry, Path("."), 5.0)
        self.assertIn("no output", str(caught.exception))

    def test_second_empty_greedy_generation_is_refused(self) -> None:
        # An empty second run differs from a real first run, so it would
        # read as nondeterminism rather than what it is: a run that did
        # no work. Refuse it symmetrically with an empty first run.
        entry = dict(self.ENTRY, determinism=True)
        with (
            patch.object(perf_gate, "run_benchmark", return_value=self.helper(100.0)),
            patch.object(perf_gate, "run_greedy", side_effect=["real output", ""]),
            self.assertRaises(perf_gate.GateError) as caught,
        ):
            perf_gate.check_entry(Path("agave"), entry, Path("."), 5.0)
        self.assertIn("no output", str(caught.exception))

    def test_unknown_backend_is_refused(self) -> None:
        # An unknown backend name has no expected answering name, so the
        # mismatch check could never fire and a silent CPU fallback would
        # gate blindly under the entry's name.
        entry = dict(self.ENTRY, backend="gould")
        with (
            patch.object(perf_gate, "run_benchmark", return_value=self.helper(100.0)),
            self.assertRaises(perf_gate.GateError) as caught,
        ):
            perf_gate.check_entry(Path("agave"), entry, Path("."), 5.0)
        self.assertIn("not a known backend", str(caught.exception))

    def test_repeats_with_differing_token_counts_are_refused(self) -> None:
        # Best-of across different decode_tokens compares different amounts
        # of work: a short run (early EOG) wins best and records a baseline
        # no full run can match, or hides a regression behind fewer tokens.
        entry = dict(self.ENTRY)
        runs = [
            dict(self.helper(100.0), decode_tokens=512),
            dict(self.helper(100.0), decode_tokens=10),
            dict(self.helper(100.0), decode_tokens=512),
        ]
        with (
            patch.object(perf_gate, "run_benchmark", side_effect=runs),
            self.assertRaises(perf_gate.GateError) as caught,
        ):
            perf_gate.check_entry(Path("agave"), entry, Path("."), 5.0)
        self.assertIn("differing decode_tokens", str(caught.exception))

    def test_identical_generation_passes(self) -> None:
        entry = dict(self.ENTRY, determinism=True)
        with (
            patch.object(perf_gate, "run_benchmark", return_value=self.helper(100.0)),
            patch.object(perf_gate, "run_greedy", side_effect=["same", "same"]),
        ):
            _, _, failures = perf_gate.check_entry(Path("agave"), entry, Path("."), 5.0)
        self.assertEqual(failures, [])


class MainSkips(unittest.TestCase):
    def test_missing_model_is_skipped_not_passed(self) -> None:
        # A gate that counts an unrunnable entry as a pass reads as a healthy
        # gate while verifying nothing.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "build.zig.zon").write_text("")
            (root / "benchmarks").mkdir()
            (root / "benchmarks" / "baselines.json").write_text(
                json.dumps({"entries": [{"name": "e", "model": "absent.gguf", "backend": "cpu"}]})
            )
            binary = root / perf_gate.BINARY
            binary.parent.mkdir(parents=True)
            binary.write_text("")
            with (
                patch.object(perf_gate, "find_root", return_value=root),
                patch.object(perf_gate, "run_benchmark", side_effect=AssertionError("must not run")),
                patch("sys.argv", ["perf-gate.py"]),
            ):
                self.assertEqual(perf_gate.main(), 0)


class MainUpdateBaselines(unittest.TestCase):
    def test_update_baselines_exits_1_when_an_entry_failed(self) -> None:
        # Recording must not read as success when an entry failed: a partial
        # write at exit 0 looks like a verified baseline set.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "build.zig.zon").write_text("")
            (root / "benchmarks").mkdir()
            path = root / "benchmarks" / "baselines.json"
            path.write_text(json.dumps({"entries": [{"name": "e", "model": "m.gguf", "backend": "cpu"}]}))
            (root / "m.gguf").write_text("")
            binary = root / perf_gate.BINARY
            binary.parent.mkdir(parents=True)
            binary.write_text("")
            before = path.read_text()
            with (
                patch.object(perf_gate, "find_root", return_value=root),
                patch.object(perf_gate, "check_entry", side_effect=perf_gate.GateError("boom")),
                patch("sys.argv", ["perf-gate.py", "--update-baselines"]),
            ):
                self.assertEqual(perf_gate.main(), 1)
            # No partial write: a mixed-generation file (new numbers for the
            # entries that ran, old ones for the rest) would gate later runs
            # as if it were one recording.
            self.assertEqual(path.read_text(), before)

    def test_update_baselines_refuses_mixed_skip_set_without_writing(self) -> None:
        # Writing fresh numbers beside stale baselines for skipped entries
        # produces a file that reads as recorded everywhere. Refuse the
        # whole write and exit 1.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "build.zig.zon").write_text("")
            (root / "benchmarks").mkdir()
            path = root / "benchmarks" / "baselines.json"
            original = json.dumps(
                {
                    "entries": [
                        {"name": "ran", "model": "m.gguf", "backend": "cpu", "decode_tps": 42.0},
                        {"name": "gone", "model": "absent.gguf", "backend": "cpu", "decode_tps": 99.0},
                    ]
                }
            )
            path.write_text(original)
            (root / "m.gguf").write_text("")
            binary = root / perf_gate.BINARY
            binary.parent.mkdir(parents=True)
            binary.write_text("")

            def fake(binary_, entry, root_, tol):
                return entry["name"], 100.0, []

            with (
                patch.object(perf_gate, "find_root", return_value=root),
                patch.object(perf_gate, "check_entry", side_effect=fake),
                patch("sys.argv", ["perf-gate.py", "--update-baselines"]),
            ):
                self.assertEqual(perf_gate.main(), 1)
            self.assertEqual(path.read_text(), original)


if __name__ == "__main__":
    unittest.main()
