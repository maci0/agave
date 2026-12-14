#!/usr/bin/env python3
"""Unit tests for the regression comparison in tests/harness.py.

A baseline check that cannot compare must fail the run, not pass it: a
missing file, a wrong-shaped file, a dropped scenario, or a non-numeric
stored baseline all used to read as "no regressions" and exit 0.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness


def result(
    tps: float = 100.0,
    arch: str = "qwen",
    quant: str = "q4",
    backend: str = "cpu",
    kv_k: str = "",
    kv_v: str = "",
) -> harness.RunResult:
    return harness.RunResult(
        model="m.gguf",
        arch=arch,
        quant=quant,
        backend=backend,
        status="pass",
        tokens_per_sec=tps,
        kv_type_k=kv_k,
        kv_type_v=kv_v,
    )


def baseline_file(tmp: str, entries: object) -> Path:
    path = Path(tmp) / "baseline.json"
    path.write_text(json.dumps({"inference_results": entries}))
    return path


GOOD = {"arch": "qwen", "quant": "q4", "backend": "cpu", "tokens_per_sec": 100.0}


class CompareToBaseline(unittest.TestCase):
    def test_missing_baseline_file_is_a_regression_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            regs = harness.compare_to_baseline([result()], Path(tmp) / "nope.json")
        self.assertEqual(len(regs), 1)
        self.assertIn("baseline not found", regs[0]["error"])

    def test_wrong_shaped_baseline_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "b.json"
            path.write_text(json.dumps({"entries": []}))
            regs = harness.compare_to_baseline([result()], path)
        self.assertEqual(len(regs), 1)
        self.assertIn("no 'inference_results' array", regs[0]["error"])

    def test_malformed_baseline_entry_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            regs = harness.compare_to_baseline([result()], baseline_file(tmp, [{"arch": "x"}]))
        self.assertEqual(len(regs), 1)
        self.assertIn("lacks arch/quant/backend", regs[0]["error"])

    def test_bool_baseline_tps_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            regs = harness.compare_to_baseline([result()], baseline_file(tmp, [dict(GOOD, tokens_per_sec=True)]))
        self.assertEqual(len(regs), 1)
        self.assertIn("not a positive number", regs[0]["error"])

    def test_dropped_scenario_is_reported(self) -> None:
        dropped = {"arch": "llama", "quant": "q8", "backend": "cuda", "tokens_per_sec": 50.0}
        with tempfile.TemporaryDirectory() as tmp:
            regs = harness.compare_to_baseline([result()], baseline_file(tmp, [GOOD, dropped]))
        self.assertEqual(len(regs), 1)
        self.assertEqual(regs[0]["arch"], "llama")
        self.assertIn("no passing current result", regs[0]["error"])

    def test_slower_than_threshold_is_a_regression(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            regs = harness.compare_to_baseline([result(tps=10.0)], baseline_file(tmp, [GOOD]))
        self.assertEqual(len(regs), 1)
        self.assertNotIn("error", regs[0])
        self.assertAlmostEqual(regs[0]["delta_pct"], -90.0)

    def test_at_baseline_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(harness.compare_to_baseline([result()], baseline_file(tmp, [GOOD])), [])

    def test_kv_config_gates_against_its_own_baseline(self) -> None:
        # Default-KV and turbo4 baselines differ by 10x; keying without KV
        # collapsed them into one slot, so the default run gated against
        # the turbo4 number and a 90% regression passed.
        turbo = dict(GOOD, tokens_per_sec=10.0, kv_type_k="turbo4", kv_type_v="turbo4")
        with tempfile.TemporaryDirectory() as tmp:
            regs = harness.compare_to_baseline(
                [result(tps=90.0), result(tps=10.0, kv_k="turbo4", kv_v="turbo4")],
                baseline_file(tmp, [GOOD, turbo]),
            )
        self.assertEqual(len(regs), 1)
        self.assertEqual(regs[0]["kv_type_k"], "")
        self.assertAlmostEqual(regs[0]["delta_pct"], -10.0)

    def test_duplicate_baseline_key_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            regs = harness.compare_to_baseline([result()], baseline_file(tmp, [GOOD, dict(GOOD, tokens_per_sec=50.0)]))
        self.assertEqual(len(regs), 1)
        self.assertIn("duplicate baseline entry", regs[0]["error"])

    def test_disabling_threshold_is_refused(self) -> None:
        # A threshold at/past 1.0 (or NaN/negative) passes every slowdown;
        # refusing it keeps --regression-threshold 1 from reading green.
        for bad in (1.0, 2.0, float("nan"), float("inf"), -0.5):
            with tempfile.TemporaryDirectory() as tmp:
                regs = harness.compare_to_baseline([result(tps=10.0)], baseline_file(tmp, [GOOD]), bad)
            self.assertEqual(len(regs), 1, bad)
            self.assertIn("not in [0, 1)", regs[0]["error"])


class FallbackRefusals(unittest.TestCase):
    def test_text_fallback_keeps_no_timing(self) -> None:
        # A tok/s scraped from human output carries no build_mode, so it
        # must not read as a shipped-mode measurement.
        r = harness.RunResult(model="m.gguf", arch="qwen", quant="q4", backend="cpu", status="error")
        # The parsers are module-private by intent; this suite pins their
        # refusal behavior directly, so name the rule instead of hiding it.
        harness._parse_stats_fallback(  # noqa: SLF001
            "ready\nhello world\n8 tok \u00b7 26.8 tok/s \u00b7 prefill 9 tok in 391ms (23 tok/s)\n", r
        )
        self.assertEqual(r.tokens_per_sec, 26.8)
        # run_inference zeroes it; the parser alone must not invent a mode.
        self.assertEqual(r.build_mode, "")

    def test_empty_bench_output_is_refused(self) -> None:
        # A clean exit with no parseable kernel line timed nothing.
        self.assertEqual(harness._parse_bench_output('{"mode":"kernel","ns_min":123}\n'), {})  # noqa: SLF001
        # The text form agave-bench no longer emits must not parse either:
        # it used to let a clean exit pass with zero metrics.
        self.assertEqual(harness._parse_bench_output("gemv_f32: 12.5 ms (10.0 GB/s)\n"), {})  # noqa: SLF001

    def test_bench_json_output_parses(self) -> None:
        # Shape of one agave-bench line (emitJson, src/micro_bench.zig).
        line = (
            '{"mode":"kernel","build_mode":"ReleaseFast","kernel":"gemv_f32","backend":"cpu",'
            '"device_name":"x","driver_version":"y","clock_level":"unpinned",'
            '"ns_min":12345,"ns_median":13000,"spread_pct":5.3,"gb_s":61.2,"gflop_s":31.0,"iters":100}\n'
        )
        metrics = harness._parse_bench_output(line)  # noqa: SLF001
        self.assertEqual(metrics["general/gemv_f32"]["ns_min"], {"value": 12345.0, "unit": "ns"})
        self.assertEqual(metrics["general/gemv_f32"]["gb_s"], {"value": 61.2, "unit": "GB/s"})
        self.assertEqual(metrics["general/gemv_f32"]["build_mode"], "ReleaseFast")


class DryRunWithoutRich(unittest.TestCase):
    def test_dry_run_lists_commands_without_rich(self) -> None:
        # A fresh clone has no tests/.venv yet; --dry-run must not demand
        # `uv sync` just to list what would run. Simulate the missing
        # package by hiding it on PYTHONPATH for this subprocess.
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp) / "models"
            models.mkdir()
            (models / "Qwen3.5-0.8B-Q4_K_M.gguf").write_bytes(b"x" * 1024)
            blocker = Path(tmp) / "sitecustomize.py"
            blocker.write_text("import sys; sys.modules['rich'] = None\n")
            env = {"PYTHONPATH": tmp, "PATH": "/usr/bin:/bin:/usr/local/bin"}
            proc = subprocess.run(
                [sys.executable, str(root / "tests" / "harness.py"), "--dry-run", "--model-dir", str(models)],
                capture_output=True,
                text=True,
                cwd=root,
                env=env,
                timeout=60,
                check=False,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("DRY RUN", proc.stdout)
        self.assertIn("Qwen3.5-0.8B-Q4_K_M.gguf", proc.stdout)


if __name__ == "__main__":
    unittest.main()
