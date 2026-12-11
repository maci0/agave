#!/usr/bin/env python3
"""Unit tests for the inline-requirement purls in generate-sbom.py.

A `bun add -g` pin is an npm package whether or not its name is scoped, so
an unscoped pin (beautiful-mermaid) must be purl-typed npm, not pypi: a
scanner resolves pkg:npm/beautiful-mermaid, never pkg:pypi/beautiful-mermaid.
"""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

GENERATOR = Path(__file__).resolve().parent / "generate-sbom.py"
_spec = importlib.util.spec_from_file_location("generate_sbom", GENERATOR)
if _spec is None or _spec.loader is None:
    raise SystemExit(f"cannot import {GENERATOR}")
sbom = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sbom)


class ParseInlineRequirementsTest(unittest.TestCase):
    def _components(self, files: dict[str, str]) -> dict[str, str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel, text in files.items():
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            return {c["name"]: c["purl"] for c in sbom.parse_inline_requirements(root)}

    def test_unscoped_bun_pin_is_npm_not_pypi(self) -> None:
        purls = self._components(
            {
                "docs/render-diagrams.mjs": (" *   bun add -g beautiful-mermaid@1.1.3 @resvg/resvg-js@2.6.2\n"),
                "scripts/brand-glyphs.py": ('# /// script\n# dependencies = ["fonttools==4.66.0"]\n# ///\n'),
            }
        )
        self.assertEqual(purls["beautiful-mermaid"], "pkg:npm/beautiful-mermaid@1.1.3")
        self.assertEqual(purls["@resvg/resvg-js"], "pkg:npm/@resvg/resvg-js@2.6.2")
        self.assertEqual(purls["fonttools"], "pkg:pypi/fonttools@4.66.0")


if __name__ == "__main__":
    unittest.main()
