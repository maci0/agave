#!/usr/bin/env python3
"""Unit tests for the inline-requirement and toolchain purls in generate-sbom.py.

A `bun add -g` pin is an npm package whether or not its name is scoped, so
an unscoped pin (beautiful-mermaid) must be purl-typed npm, not pypi, and a brew formula must be purl-typed generic: a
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
                "docs/DS4_BENCHMARK.md": "brew install llama.cpp@b10360\n",
            }
        )
        self.assertEqual(purls["beautiful-mermaid"], "pkg:npm/beautiful-mermaid@1.1.3")
        self.assertEqual(purls["@resvg/resvg-js"], "pkg:npm/@resvg/resvg-js@2.6.2")
        self.assertEqual(purls["fonttools"], "pkg:pypi/fonttools@4.66.0")
        self.assertEqual(purls["llama.cpp"], "pkg:generic/llama.cpp@b10360")


class ParseToolchainsTest(unittest.TestCase):
    def _toolchains(self, files: dict[str, str]) -> dict[str, str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel, text in files.items():
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            return {c["name"]: c["purl"] for c in sbom.parse_toolchains(root)}

    def test_toolchain_pins_come_from_their_owners(self) -> None:
        # Each toolchain is read from the file check-pins.sh already
        # reconciles, so a scanner sees what CI installs and a moved pin
        # fails here instead of vanishing from the SBOM.
        purls = self._toolchains(
            {
                ".zigversion": "0.17.1\n",
                "Dockerfile": (
                    "# syntax=docker/dockerfile:1.28.0\n"
                    f"FROM buildpack-deps:bookworm-curl@sha256:{'a' * 64} AS ca-bundle\n"
                    "FROM debian:bookworm-20261123-slim\n"
                ),
                "package.json": '{"packageManager": "bun@1.4.2"}\n',
                "scripts/check-pins.sh": 'uv_pin="0.12.20"\npython_ci_pin="3.12.14"\n',
                "ruff.toml": 'required-version = "==0.16.4"\n',
                "scripts/lint-shell.sh": "readonly shellcheck_pin=0.10.0\n",
                "scripts/check-shader-artifacts.sh": 'GLSLANG_PIN="11"\n',
                "scripts/install-vulkan-sdk.sh": 'VULKAN_SDK_VERSION="1.4.313.0"\n',
            }
        )
        self.assertEqual(purls["zig"], "pkg:generic/zig@0.17.1")
        self.assertEqual(purls["debian"], "pkg:deb/debian@bookworm-20261123-slim")
        self.assertEqual(purls["library/buildpack-deps"], f"pkg:docker/library/buildpack-deps@sha256:{'a' * 64}")
        self.assertEqual(purls["bun"], "pkg:generic/bun@1.4.2")
        self.assertEqual(purls["uv"], "pkg:pypi/uv@0.12.20")
        self.assertEqual(purls["python"], "pkg:generic/python@3.12.14")
        self.assertEqual(purls["ruff"], "pkg:pypi/ruff@0.16.4")
        self.assertEqual(purls["shellcheck"], "pkg:generic/shellcheck@0.10.0")
        self.assertEqual(purls["glslangValidator"], "pkg:generic/glslangValidator@11")
        self.assertEqual(purls["vulkan-sdk"], "pkg:generic/vulkan-sdk@1.4.313.0")

    def test_a_moved_pin_fails_rather_than_dropping_the_toolchain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            (root / ".zigversion").write_text("0.17.1\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                sbom.parse_toolchains(root)


if __name__ == "__main__":
    unittest.main()
