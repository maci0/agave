#!/usr/bin/env python3
"""Unit tests for the xctrace report summary (scripts/xctrace_report.py).

A Metal GPU export with no labeled agave interval is an empty capture,
not an idle GPU: exiting 0 there lets a caller chain read an unrecorded
run as a verified zero-cost result. The summary must refuse it, and must
still accept a labeled interval. The hot and labels reports follow the
same rule: an empty export is a failed capture, not a result.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPORT = Path(__file__).resolve().parent / "xctrace_report.py"


def run_gpu(xml: str) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as tmp:
        export = Path(tmp) / "export.xml"
        export.write_text(xml, encoding="utf-8")
        return subprocess.run(
            [sys.executable, str(REPORT), "gpu", str(export), "agave.trace"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )


def run_empty(*argv: str) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as tmp:
        export = Path(tmp) / "export.xml"
        export.write_text("<trace></trace>", encoding="utf-8")
        return subprocess.run(
            [sys.executable, str(REPORT), *argv, str(export)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )


def run_report(args: list[str], xml: str) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as tmp:
        export = Path(tmp) / "export.xml"
        export.write_text(xml, encoding="utf-8")
        return subprocess.run(
            [sys.executable, str(REPORT), *args, str(export)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )


class ReportGpu(unittest.TestCase):
    def test_empty_gpu_export_is_refused(self) -> None:
        proc = run_gpu("<trace><row><duration>100000</duration></row></trace>")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("empty capture is a failure, not an idle GPU", proc.stderr)

    def test_labeled_gpu_interval_passes(self) -> None:
        proc = run_gpu('<trace><row><duration>100000</duration><formatted-label fmt="gemv_q8_0"/></row></trace>')
        self.assertEqual(proc.returncode, 0)
        self.assertIn("gemv_q8_0", proc.stdout)

    def test_empty_labels_export_is_refused(self) -> None:
        proc = run_empty("labels")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("empty capture is a failure, not an idle GPU", proc.stderr)

    def test_empty_hot_export_is_refused(self) -> None:
        proc = run_empty("hot")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("empty capture is a failure, not a result", proc.stderr)


class ReportEmptyCapture(unittest.TestCase):
    def test_empty_hot_export_is_refused(self) -> None:
        proc = run_report(["hot"], "<trace><row/></trace>")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("empty capture is a failure", proc.stderr)

    def test_empty_labels_export_is_refused(self) -> None:
        proc = run_report(["labels"], "<trace><row/></trace>")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("empty capture is a failure, not an idle GPU", proc.stderr)

    def test_labels_with_a_name_passes(self) -> None:
        proc = run_report(["labels"], '<trace><row name="gemv_q8_0"/></trace>')
        self.assertEqual(proc.returncode, 0)
        self.assertIn("gemv_q8_0", proc.stdout)


if __name__ == "__main__":
    unittest.main()
