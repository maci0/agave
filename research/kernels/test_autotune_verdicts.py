#!/usr/bin/env python3
"""Verdict tests for the research autotuner (no binary, no device).

A failed run must not supply the metric a grid/auto search optimizes on,
the baseline comparison must judge on ns_min (the documented verdict
figure) and must return a nonzero count for regressions, unmatched
entries, and a missing baseline, and JSON parsing must take the result
line out of mixed stdout.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import autotune


class PassMetric(unittest.TestCase):
    def test_failed_run_supplies_no_metric(self) -> None:
        self.assertEqual(autotune.pass_metric({"status": "FAIL", "ns_min": 5}, "ns_min"), 0.0)
        self.assertEqual(autotune.pass_metric({"status": "TIMEOUT", "ns_min": 5}, "ns_min"), 0.0)

    def test_kernel_json_without_status_counts(self) -> None:
        self.assertEqual(autotune.pass_metric({"ns_min": 42}, "ns_min"), 42.0)

    def test_bool_and_zero_are_not_measurements(self) -> None:
        self.assertEqual(autotune.pass_metric({"status": "PASS", "ns_min": True}, "ns_min"), 0.0)
        self.assertEqual(autotune.pass_metric({"status": "PASS", "ns_min": 0}, "ns_min"), 0.0)
        self.assertEqual(autotune.pass_metric({"status": "PASS"}, "ns_min"), 0.0)

    def test_non_shipped_and_non_finite_are_not_measurements(self) -> None:
        self.assertEqual(autotune.pass_metric({"ns_min": 5, "build_mode": "ReleaseSafe"}, "ns_min"), 0.0)
        self.assertEqual(autotune.pass_metric({"ns_min": float("nan")}, "ns_min"), 0.0)
        self.assertEqual(autotune.pass_metric({"tok_per_sec": float("inf")}, "tok_per_sec"), 0.0)
        self.assertEqual(autotune.pass_metric({"ns_min": float("inf")}, "ns_min"), 0.0)
        self.assertEqual(autotune.pass_metric({"ns_min": float("-inf")}, "ns_min"), 0.0)
        self.assertEqual(autotune.pass_metric({"ns_min": 5, "build_mode": "ReleaseFast"}, "ns_min"), 5.0)


class CompareWithBaseline(unittest.TestCase):
    def _baseline(self, tmp: str, entries: list[dict]) -> Path:
        path = Path(tmp) / "baseline.json"
        path.write_text(json.dumps(entries))
        return path

    def _compare(self, tmp: str, results: list[dict]) -> int:
        with patch.object(autotune, "BASELINE_FILE", Path(tmp) / "baseline.json"):
            return autotune.compare_with_baseline(results)

    def test_missing_baseline_counts_as_regression(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self._compare(tmp, [{"kernels": ["k"], "backend": "cpu", "ns_min": 1}]), 1)

    def test_ns_min_regression_counted_median_spike_ignored(self) -> None:
        base = [{"kernels": ["k"], "backend": "cpu", "ns_min": 100, "ns_median": 100}]
        curr = [{"kernels": ["k"], "backend": "cpu", "ns_min": 100, "ns_median": 900}]
        with tempfile.TemporaryDirectory() as tmp:
            self._baseline(tmp, base)
            self.assertEqual(self._compare(tmp, curr), 0)
            slow = [dict(curr[0], ns_min=120)]
            self.assertEqual(self._compare(tmp, slow), 1)

    def test_unmatched_entries_count(self) -> None:
        base = [{"kernels": ["gone"], "backend": "cpu", "ns_min": 100}]
        with tempfile.TemporaryDirectory() as tmp:
            self._baseline(tmp, base)
            # No overlap at all, plus the dropped baseline entry.
            self.assertGreaterEqual(self._compare(tmp, [{"kernels": ["new"], "backend": "cpu", "ns_min": 5}]), 1)

    def test_failed_current_run_is_refused_not_compared(self) -> None:
        # A leftover metric on a FAIL run must not pass as a verdict, and a
        # run with no metric at all must not flip the comparison to e2e.
        base = [{"kernels": ["k"], "backend": "cpu", "ns_min": 100}]
        with tempfile.TemporaryDirectory() as tmp:
            self._baseline(tmp, base)
            failed = [{"kernels": ["k"], "backend": "cpu", "status": "FAIL", "ns_min": 1}]
            self.assertGreaterEqual(self._compare(tmp, failed), 1)
            empty = [{"kernels": ["k"], "backend": "cpu", "status": "FAIL"}]
            self.assertGreaterEqual(self._compare(tmp, empty), 1)

    def test_failed_e2e_run_is_refused(self) -> None:
        base = [{"quant": "q4_0", "backend": "cpu", "tok_per_sec": 100}]
        with tempfile.TemporaryDirectory() as tmp:
            self._baseline(tmp, base)
            failed = [{"quant": "q4_0", "backend": "cpu", "status": "FAIL", "tok_per_sec": 9999}]
            self.assertGreaterEqual(self._compare(tmp, failed), 1)


class RunJsonCmd(unittest.TestCase):
    def test_last_json_line_wins_over_other_stdout(self) -> None:
        class Proc:
            returncode = 0
            stdout = 'warning: something\n{"ns_min": 7}\n'
            stderr = ""

        with patch.object(autotune.subprocess, "run", return_value=Proc()):
            self.assertEqual(autotune.run_json_cmd(["x"]), {"ns_min": 7})

    def test_no_json_line_is_fail(self) -> None:
        class Proc:
            returncode = 0
            stdout = "no json here\n"
            stderr = ""

        with patch.object(autotune.subprocess, "run", return_value=Proc()):
            self.assertEqual(autotune.run_json_cmd(["x"])["status"], "FAIL")


class AppendTsv(unittest.TestCase):
    def test_non_finite_reading_stored_as_no_reading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.tsv"
            with patch.object(autotune, "RESULTS_FILE", path):
                autotune.append_tsv(
                    [
                        {
                            "kernels": ["k"],
                            "backend": "cuda",
                            "tok_per_sec": float("inf"),
                            "gb_s": None,
                            "status": "PASS",
                        }
                    ]
                )
            row = path.read_text().splitlines()[-1].split("\t")
            tok_idx = path.read_text().splitlines()[0].split("\t").index("tok_per_sec")
            self.assertEqual(row[tok_idx], "0.0")
            self.assertNotIn("inf", "\t".join(row))
            self.assertNotIn("nan", "\t".join(row))


class KeyMismatchCompare(unittest.TestCase):
    def _compare(self, tmp: str, baseline: list[dict], current: list[dict]) -> int:
        path = Path(tmp) / "baseline.json"
        path.write_text(json.dumps(baseline))
        with patch.object(autotune, "BASELINE_FILE", path):
            return autotune.compare_with_baseline(current)

    def test_cross_device_baseline_refused(self) -> None:
        base = [
            {
                "kernels": ["k"],
                "backend": "cuda",
                "ns_min": 100,
                "device_name": "GPU A",
                "driver_version": "1",
                "clock_level": "unpinned",
            }
        ]
        curr = [
            {
                "kernels": ["k"],
                "backend": "cuda",
                "ns_min": 90,
                "device_name": "GPU B",
                "driver_version": "1",
                "clock_level": "unpinned",
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            self.assertGreaterEqual(self._compare(tmp, base, curr), 1)

    def test_same_key_still_compares(self) -> None:
        base = [
            {
                "kernels": ["k"],
                "backend": "cuda",
                "ns_min": 100,
                "device_name": "GPU A",
                "driver_version": "1",
                "clock_level": "unpinned",
            }
        ]
        curr = [dict(base[0], ns_min=100)]
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self._compare(tmp, base, curr), 0)

    def test_unkeyed_baseline_still_compares(self) -> None:
        base = [{"kernels": ["k"], "backend": "cuda", "ns_min": 100}]
        curr = [{"kernels": ["k"], "backend": "cuda", "ns_min": 100, "device_name": "GPU B"}]
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self._compare(tmp, base, curr), 0)


if __name__ == "__main__":
    unittest.main()
