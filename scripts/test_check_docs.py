#!/usr/bin/env python3
"""Unit tests for the release SemVer guard in check-docs.py.

Builds a throwaway release tree, points the checker at it, and asserts a stale
product version in any guarded file is reported.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

CHECKER = Path(__file__).resolve().parent / "check-docs.py"
_spec = importlib.util.spec_from_file_location("check_docs", CHECKER)
if _spec is None or _spec.loader is None:
    raise SystemExit(f"cannot import {CHECKER}")
check_docs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_docs)

PRODUCT = "9.9.9"

# path -> text, with {v} standing in for the product version
FILES: dict[str, str] = {
    ".zigversion": "0.16.0\n",
    "build.zig.zon": (
        '.{\n    .name = .agave,\n    .version = "' + PRODUCT + '",\n    .minimum_zig_version = "0.16.0",\n}\n'
    ),
    "CHANGELOG.md": (
        f"Product version is **{PRODUCT}**\n\n## [Unreleased]\n\n"
        f"## [{PRODUCT}] - 2026-01-01\n\n"
        f"[unreleased]: https://example.invalid/compare/v{PRODUCT}...HEAD\n"
        f"[{PRODUCT}]: https://example.invalid/compare/v0.0.1...v{PRODUCT}\n"
    ),
    "docs/API.md": f'Product version **{PRODUCT}**\n\n"system_fingerprint": "agave-v{PRODUCT}"\n',
    "docs/CONTRIBUTING.md": f"Product version: **{PRODUCT}**\n",
    "README.md": f"product version `{PRODUCT}`\n",
    "SECURITY.md": f"Product version is **{PRODUCT}**\n",
    "docs/DOCUMENTATION.md": f"product version {PRODUCT}\n",
    "man/agave.1": f'.TH AGAVE 1 "" "agave {PRODUCT}"\n',
    "sbom.cdx.json": json.dumps(
        {
            "metadata": {
                "tools": [{"vendor": "agave", "name": "generate-sbom", "version": PRODUCT}],
                "component": {
                    "bom-ref": f"pkg:agave/agave@{PRODUCT}",
                    "name": "agave",
                    "version": PRODUCT,
                    "purl": f"pkg:agave/agave@{PRODUCT}",
                },
            }
        }
    )
    + "\n",
}


class VersionConsistencyTest(unittest.TestCase):
    def _errors(self, overrides: dict[str, str] | None = None) -> list[str]:
        files = dict(FILES)
        if overrides:
            files.update(overrides)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel, text in files.items():
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            with patch.object(check_docs, "ROOT", root):
                return check_docs.check_version_consistency()

    def test_aligned_tree_reports_nothing(self) -> None:
        self.assertEqual(self._errors(), [])

    def test_stale_readme_is_reported(self) -> None:
        errors = self._errors({"README.md": "product version `0.1.0`\n"})
        self.assertEqual(len(errors), 1)
        self.assertIn("README.md", errors[0])

    def test_stale_security_is_reported(self) -> None:
        errors = self._errors({"SECURITY.md": "Product version is **0.1.0**\n"})
        self.assertEqual(len(errors), 1)
        self.assertIn("SECURITY.md", errors[0])

    def test_stale_documentation_index_is_reported(self) -> None:
        errors = self._errors({"docs/DOCUMENTATION.md": "product version 0.1.0\n"})
        self.assertEqual(len(errors), 1)
        self.assertIn("docs/DOCUMENTATION.md", errors[0])

    def test_missing_guarded_file_is_reported(self) -> None:
        files = dict(FILES)
        del files["SECURITY.md"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel, text in files.items():
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            with patch.object(check_docs, "ROOT", root):
                errors = check_docs.check_version_consistency()
        self.assertTrue(any("SECURITY.md" in e for e in errors), errors)

    def test_zig_pin_mismatch_still_reported(self) -> None:
        errors = self._errors({".zigversion": "0.15.0\n"})
        self.assertTrue(any(".zigversion" in e for e in errors), errors)

    def test_released_section_without_link_definition_is_reported(self) -> None:
        changelog = FILES["CHANGELOG.md"].replace(
            f"\n[{PRODUCT}]: https://example.invalid/compare/v0.0.1...v{PRODUCT}\n", ""
        )
        errors = self._errors({"CHANGELOG.md": changelog})
        self.assertTrue(any("has no" in e and "link definition" in e for e in errors), errors)

    def test_unreleased_compare_against_stale_tag_is_reported(self) -> None:
        changelog = FILES["CHANGELOG.md"].replace(
            f"[unreleased]: https://example.invalid/compare/v{PRODUCT}...HEAD",
            "[unreleased]: https://example.invalid/compare/v0.1.0...HEAD",
        )
        errors = self._errors({"CHANGELOG.md": changelog})
        self.assertTrue(any("[unreleased]" in e for e in errors), errors)

    def test_release_tag_disagreeing_with_manifest_is_reported(self) -> None:
        with patch.object(check_docs, "_tags_at_head", return_value=["v0.4.0"]):
            errors = self._errors()
        self.assertTrue(any("tagged v0.4.0" in e for e in errors), errors)

    def test_milestone_tag_is_not_a_release_tag(self) -> None:
        with patch.object(check_docs, "_tags_at_head", return_value=["v1.0"]):
            errors = self._errors()
        self.assertEqual(errors, [])

    def test_breaking_entry_in_a_patch_release_is_reported(self) -> None:
        # The product version is the newest section, so the Breaking entry
        # belongs there and the patch is the bump from [9.9.8].
        errors = self._errors({"CHANGELOG.md": self._changelog("### Breaking\n- A flag was removed.\n", prev="9.9.8")})
        self.assertTrue(any("[9.9.9]" in e and "Breaking entry" in e for e in errors), errors)

    def test_breaking_entry_in_a_minor_release_is_accepted(self) -> None:
        errors = self._errors({"CHANGELOG.md": self._changelog("### Breaking\n- A flag was removed.\n", prev="9.8.0")})
        self.assertEqual(errors, [])

    def test_unreleased_breaking_entry_at_a_tagged_head_is_reported(self) -> None:
        # A break staged under [Unreleased] only condemns the release once
        # HEAD is tagged at the product version: mid-cycle the next version
        # is unknown, so the gate stays silent until the cut.
        changelog = (
            f"Product version is **{PRODUCT}**\n\n## [Unreleased]\n\n"
            "### Breaking\n- A flag was removed.\n\n"
            f"## [9.8.0] - 2026-01-01\n\n### Fixed\n- Something older.\n\n"
            f"## [{PRODUCT}] - 2026-01-02\n\n### Fixed\n- Something.\n\n"
            f"[unreleased]: https://example.invalid/compare/v{PRODUCT}...HEAD\n"
            f"[{PRODUCT}]: https://example.invalid/compare/v9.8.0...v{PRODUCT}\n"
            "[9.8.0]: https://example.invalid/compare/v0.0.1...v9.8.0\n"
        )
        with patch.object(check_docs, "_tags_at_head", return_value=[f"v{PRODUCT}"]):
            errors = self._errors({"CHANGELOG.md": changelog})
        self.assertTrue(any("still under [Unreleased]" in e and "9.10.0" in e for e in errors), errors)

    def test_unreleased_breaking_entry_before_any_tag_is_accepted(self) -> None:
        changelog = FILES["CHANGELOG.md"].replace(
            "## [Unreleased]\n\n", "## [Unreleased]\n\n### Breaking\n- A flag was removed.\n\n"
        )
        with patch.object(check_docs, "_tags_at_head", return_value=[]):
            errors = self._errors({"CHANGELOG.md": changelog})
        self.assertEqual(errors, [])

    def test_unreleased_without_a_breaking_entry_is_accepted(self) -> None:
        changelog = FILES["CHANGELOG.md"].replace("## [Unreleased]\n\n", "## [Unreleased]\n\n### Fixed\n- A crash.\n\n")
        self.assertEqual(self._errors({"CHANGELOG.md": changelog}), [])

    def test_patch_release_without_a_breaking_entry_is_accepted(self) -> None:
        errors = self._errors({"CHANGELOG.md": self._changelog("### Fixed\n- A crash.\n", prev="9.9.8")})
        self.assertEqual(errors, [])

    def test_bumped_version_without_a_changelog_section_is_reported(self) -> None:
        # The gap the release checklist calls step 1: `.version` moved to
        # 9.9.9 but the notes are still under [Unreleased]. Every string
        # comparison still agrees, so nothing else reports it.
        changelog = FILES["CHANGELOG.md"].replace(f"## [{PRODUCT}] - 2026-01-01\n\n", "")
        errors = self._errors({"CHANGELOG.md": changelog})
        self.assertTrue(any(f".version is {PRODUCT}" in e and "no `##" in e for e in errors), errors)

    def test_notes_dated_above_the_product_version_are_reported(self) -> None:
        changelog = self._changelog("### Fixed\n- A crash.\n", prev="9.9.10")
        errors = self._errors({"CHANGELOG.md": changelog})
        self.assertTrue(any("dated above the product version" in e for e in errors), errors)

    def test_matching_section_is_accepted(self) -> None:
        errors = self._errors({"CHANGELOG.md": self._changelog("### Breaking\n- A flag was removed.\n", prev="9.8.0")})
        self.assertEqual(errors, [])

    def test_stale_manpage_header_is_reported(self) -> None:
        errors = self._errors({"man/agave.1": '.TH AGAVE 1 "" "agave 0.1.0"\n'})
        self.assertTrue(any("man/agave.1" in e and ".TH" in e for e in errors), errors)

    def test_stale_sbom_product_version_is_reported(self) -> None:
        sbom = json.loads(FILES["sbom.cdx.json"])
        sbom["metadata"]["component"]["version"] = "0.1.0"
        errors = self._errors({"sbom.cdx.json": json.dumps(sbom) + "\n"})
        self.assertTrue(any("sbom.cdx.json" in e and "metadata.component.version" in e for e in errors), errors)

    def test_stale_sbom_purl_is_reported(self) -> None:
        sbom = json.loads(FILES["sbom.cdx.json"])
        sbom["metadata"]["component"]["purl"] = "pkg:agave/agave@0.1.0"
        errors = self._errors({"sbom.cdx.json": json.dumps(sbom) + "\n"})
        self.assertTrue(any("sbom.cdx.json" in e and "purl" in e for e in errors), errors)

    @staticmethod
    def _changelog(section: str, prev: str) -> str:
        """A two-release changelog: `prev`, then PRODUCT carrying `section`."""
        return (
            f"Product version is **{PRODUCT}**\n\n## [Unreleased]\n\n"
            f"## [{prev}] - 2026-01-01\n\n### Fixed\n- Something older.\n\n"
            f"## [{PRODUCT}] - 2026-01-02\n\n{section}\n"
            f"[unreleased]: https://example.invalid/compare/v{PRODUCT}...HEAD\n"
            f"[{PRODUCT}]: https://example.invalid/compare/v{prev}...v{PRODUCT}\n"
            f"[{prev}]: https://example.invalid/compare/v0.0.1...v{prev}\n"
        )


class PackagingInstallTest(unittest.TestCase):
    """Prefix installs and the Docker image must ship the same notices."""

    def _errors(self, overrides: dict[str, str] | None = None) -> list[str]:
        files = {
            "Dockerfile": (
                'LABEL org.opencontainers.image.licenses="GPL-3.0-or-later"\n'
                "COPY LICENSE /usr/share/doc/agave/copyright\n"
                "ENV HOME=/home/agave\n"
            ),
            "docker-compose.yml": "    environment:\n      HOME: /home/agave\n",
            ".dockerignore": "*.log\n",
            "build.zig": (
                'b.installFile("LICENSE", "share/doc/agave/copyright");\n'
                'b.installFile("THIRD_PARTY_NOTICES.md", "share/doc/agave/third-party-notices.md");\n'
                'b.installFile("man/agave.1", "share/man/man1/agave.1");\n'
                'b.getInstallStep().dependOn(&b.addInstallFile(\n'
                '    version_file.add("version", package_version ++ "\\n"),\n'
                '    "share/agave/version",\n'
                'b.installFile("scripts/systemd/agave.service", "lib/systemd/system/agave.service");\n'
                'b.installFile("scripts/systemd/agave-conv-store-backup.service", '
                '"lib/systemd/system/agave-conv-store-backup.service");\n'
                'b.installFile("scripts/systemd/agave-conv-store-backup.timer", '
                '"lib/systemd/system/agave-conv-store-backup.timer");\n'
                'b.installFile("scripts/systemd/agave-backup-alert@.service", '
                '"lib/systemd/system/agave-backup-alert@.service");\n'
            ),
            "man/agave.1": "<install-prefix>/share/doc/agave/copyright\n",
            "LICENSE": "or (at your option) any later version.\n",
        }
        if overrides:
            files.update(overrides)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel, text in files.items():
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(text, encoding="utf-8")
            with patch.object(check_docs, "ROOT", root):
                return check_docs.check_docker_packaging()

    def test_complete_tree_reports_nothing(self) -> None:
        self.assertEqual(self._errors(), [])

    def test_missing_prefix_copyright_is_reported(self) -> None:
        build = 'b.installFile("man/agave.1", "share/man/man1/agave.1");\n'
        errors = self._errors({"build.zig": build})
        self.assertTrue(any("share/doc/agave/copyright" in e for e in errors), errors)
        self.assertTrue(any("third-party-notices" in e for e in errors), errors)

    def test_missing_prefix_version_file_is_reported(self) -> None:
        build = (
            'b.installFile("LICENSE", "share/doc/agave/copyright");\n'
            'b.installFile("THIRD_PARTY_NOTICES.md", "share/doc/agave/third-party-notices.md");\n'
            'b.installFile("man/agave.1", "share/man/man1/agave.1");\n'
            'b.installFile("scripts/systemd/agave.service", "lib/systemd/system/agave.service");\n'
            'b.installFile("scripts/systemd/agave-conv-store-backup.service", '
            '"lib/systemd/system/agave-conv-store-backup.service");\n'
            'b.installFile("scripts/systemd/agave-conv-store-backup.timer", '
            '"lib/systemd/system/agave-conv-store-backup.timer");\n'
            'b.installFile("scripts/systemd/agave-backup-alert@.service", '
            '"lib/systemd/system/agave-backup-alert@.service");\n'
        )
        errors = self._errors({"build.zig": build})
        self.assertTrue(any("share/agave/version" in e for e in errors), errors)

    def test_man_page_bare_usr_share_path_is_reported(self) -> None:
        errors = self._errors({"man/agave.1": "/usr/share/doc/agave/copyright.\n"})
        self.assertTrue(any("install-prefix" in e for e in errors), errors)

    def test_missing_prefix_systemd_unit_is_reported(self) -> None:
        build = (
            'b.installFile("LICENSE", "share/doc/agave/copyright");\n'
            'b.installFile("THIRD_PARTY_NOTICES.md", "share/doc/agave/third-party-notices.md");\n'
            'b.installFile("man/agave.1", "share/man/man1/agave.1");\n'
        )
        errors = self._errors({"build.zig": build})
        self.assertTrue(any("lib/systemd/system/agave.service" in e for e in errors), errors)
        self.assertTrue(any("agave-conv-store-backup.timer" in e for e in errors), errors)


class DocsWorkflowPathsTest(unittest.TestCase):
    """The docs-check path filter must cover every file check-docs.py reads."""

    def _workflow(self, patterns: list[str]) -> str:
        return "on:\n  push:\n    paths:\n" + "".join(f"      - '{p}'\n" for p in patterns)

    def _errors(self, patterns: list[str]) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / ".github" / "workflows" / "docs-check.yml"
            path.parent.mkdir(parents=True)
            path.write_text(self._workflow(patterns), encoding="utf-8")
            with patch.object(check_docs, "ROOT", root):
                return check_docs.check_docs_workflow_paths()

    def test_full_coverage_reports_nothing(self) -> None:
        self.assertEqual(self._errors(check_docs.DOCS_CHECK_PATH_INPUTS), [])

    def test_missing_input_is_reported(self) -> None:
        patterns = [p for p in check_docs.DOCS_CHECK_PATH_INPUTS if p != "package.json"]
        errors = self._errors(patterns)
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("package.json", errors[0])

    def test_single_star_covers_a_direct_child(self) -> None:
        patterns = [
            ".github/workflows/*" if p == ".github/workflows/ci.yml" else p for p in check_docs.DOCS_CHECK_PATH_INPUTS
        ]
        self.assertEqual(self._errors(patterns), [])

    def test_star_pattern_does_not_match_a_sibling_directory(self) -> None:
        # 'scripts/*' covers scripts/check-shader-artifacts.sh, not
        # src/main.zig: the directory part has to match as well as the name.
        patterns = [
            p
            for p in check_docs.DOCS_CHECK_PATH_INPUTS
            if p not in {"scripts/check-shader-artifacts.sh", "src/main.zig"}
        ] + ["scripts/*"]
        errors = self._errors(patterns)
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("src/main.zig", errors[0])

    def test_double_star_md_covers_markdown_at_any_depth(self) -> None:
        patterns = [p for p in check_docs.DOCS_CHECK_PATH_INPUTS if p not in {"README.md", "tools/README.md"}] + [
            "**/*.md"
        ]
        self.assertEqual(self._errors(patterns), [])

    def test_extension_glob_covers_matching_suffix_only(self) -> None:
        patterns = [
            p
            for p in check_docs.DOCS_CHECK_PATH_INPUTS
            if p not in {"scripts/perf-gate.py", "scripts/check-shader-artifacts.sh"}
        ] + ["scripts/*.py"]
        errors = self._errors(patterns)
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("scripts/check-shader-artifacts.sh", errors[0])

    def test_push_only_coverage_is_reported_for_pull_request(self) -> None:
        # A pattern carried on push only (the old tools/** shape) still never
        # runs this gate on a PR touching the file, so per-trigger coverage
        # must hold, not union coverage.
        push = "".join(f"      - '{p}'\n" for p in check_docs.DOCS_CHECK_PATH_INPUTS)
        pr = "".join(f"      - '{p}'\n" for p in check_docs.DOCS_CHECK_PATH_INPUTS if p != "package.json")
        workflow = f"on:\n  push:\n    paths:\n{push}  pull_request:\n    paths:\n{pr}"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / ".github" / "workflows" / "docs-check.yml"
            path.parent.mkdir(parents=True)
            path.write_text(workflow, encoding="utf-8")
            with patch.object(check_docs, "ROOT", root):
                errors = check_docs.check_docs_workflow_paths()
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("pull_request", errors[0])
        self.assertIn("package.json", errors[0])

    def test_missing_workflow_file_is_reported(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(check_docs, "ROOT", Path(tmp)),
        ):
            errors = check_docs.check_docs_workflow_paths()
        self.assertTrue(any("docs-check.yml" in e for e in errors), errors)


class CiWorkflowPathsTest(unittest.TestCase):
    """ci.yml paths-ignore must not cover markdown the fmt-check readers read."""

    def _errors(self, workflow: str) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / ".github" / "workflows" / "ci.yml"
            path.parent.mkdir(parents=True)
            path.write_text(workflow, encoding="utf-8")
            with patch.object(check_docs, "ROOT", root):
                return check_docs.check_ci_workflow_paths()

    @staticmethod
    def _workflow(push_lines: str, pr_lines: str) -> str:
        return (
            "on:\n  push:\n    paths-ignore:\n"
            + push_lines
            + "  pull_request:\n    paths-ignore:\n"
            + pr_lines
            + "  workflow_dispatch:\n"
        )

    def test_tree_reinclusions_cover_every_scanned_tree(self) -> None:
        lines = (
            "      - '**/*.md'\n      - 'docs/**'\n"
            "      - '!docs/**/*.md'\n      - '!research/**/*.md'\n"
            "      - '!tools/**/*.md'\n      - '!tests/**/*.md'\n"
            "      - '!scripts/**/*.md'\n"
        )
        self.assertEqual(self._errors(self._workflow(lines, lines)), [])

    def test_file_only_reinclusions_report_new_docs_in_scanned_trees(self) -> None:
        # The pre-fix shape: known files re-included, trees not. A new
        # setup doc in tools/ then never creates a CI run, so its
        # floating pin passes green there while failing locally.
        lines = (
            "      - '**/*.md'\n      - '!THIRD_PARTY_NOTICES.md'\n      - 'docs/**'\n"
            "      - '!docs/KERNELS.md'\n      - '!docs/DS4_BENCHMARK.md'\n"
            "      - '!research/kernels/tilelang/README.md'\n"
            "      - '!docs/render-diagrams.mjs'\n"
        )
        errors = self._errors(self._workflow(lines, lines))
        self.assertTrue(any("tools/README.md" in e for e in errors), errors)
        self.assertTrue(any("research/kernels/README.md" in e for e in errors), errors)
        self.assertTrue(any("tests/rocm_hsaco_repro.md" in e for e in errors), errors)
        self.assertTrue(any("docs/new-doc.md" in e for e in errors), errors)
        # The re-included DS4 doc itself stays covered.
        self.assertFalse(any("docs/DS4_BENCHMARK.md" in e for e in errors), errors)

    def test_push_only_reinclusion_is_reported_for_pull_request(self) -> None:
        full = "      - '**/*.md'\n      - '!tools/**/*.md'\n"
        errors = self._errors(self._workflow(full, "      - '**/*.md'\n"))
        self.assertTrue(any("pull_request" in e and "tools/README.md" in e for e in errors), errors)


class YamlStructureTest(unittest.TestCase):
    """check_ci_runner_pins also gates workflow YAML structure (no parser dep)."""

    def _errors(self, files: dict[str, str]) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wf = root / ".github" / "workflows"
            wf.mkdir(parents=True)
            (wf / "ci.yml").write_text(
                "name: CI\non:\n  push:\njobs:\n  a:\n    runs-on: ubuntu-24.04\n", encoding="utf-8"
            )
            for rel, text in files.items():
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            with patch.object(check_docs, "ROOT", root):
                return check_docs.check_ci_runner_pins()

    def test_clean_tree_reports_nothing(self) -> None:
        self.assertEqual(self._errors({}), [])

    def test_unbalanced_flow_bracket_is_reported(self) -> None:
        errors = self._errors({".github/workflows/ci.yml": "name: CI\njobs:\n  a:\n    needs: [b\n"})
        self.assertTrue(any("unbalanced flow brackets" in e for e in errors), errors)

    def test_duplicate_top_level_key_is_reported(self) -> None:
        errors = self._errors({".github/workflows/ci.yml": "name: CI\nname: Again\n"})
        self.assertTrue(any("duplicate top-level key" in e for e in errors), errors)

    def test_tab_indentation_is_reported(self) -> None:
        errors = self._errors({"docker-compose.yml": "services:\n\tbad: 1\n"})
        self.assertTrue(any("tab indentation" in e for e in errors), errors)

    def test_bracket_inside_quotes_is_ignored(self) -> None:
        errors = self._errors({".github/workflows/ci.yml": 'name: "CI [draft]"\non:\n  push:\n'})
        self.assertEqual(errors, [], errors)


class EmDashTest(unittest.TestCase):
    def _errors(self, files: dict[str, str]) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel, text in files.items():
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            with patch.object(check_docs, "ROOT", root):
                return check_docs.check_em_dashes()

    def test_clean_prose_reports_nothing(self) -> None:
        self.assertEqual(self._errors({"a.md": "No long dash here, just a comma.\n"}), [])

    def test_em_dash_in_prose_is_reported(self) -> None:
        errors = self._errors({"docs/a.md": "line one\nthe fix shipped — resolving it\n"})
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("docs/a.md:2", errors[0])

    def test_code_span_is_exempt(self) -> None:
        self.assertEqual(self._errors({"a.md": "quoting bad writing: `shipped — resolving it`\n"}), [])

    def test_fenced_block_is_exempt(self) -> None:
        self.assertEqual(self._errors({"a.md": "intro\n\n```\nbad — prose\n```\n\nouttro\n"}), [])

    def test_prose_after_a_closed_fence_is_still_checked(self) -> None:
        errors = self._errors({"a.md": "```\nfine — fine\n```\nnot — fine\n"})
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("a.md:4", errors[0])

    def test_skipped_directories_are_ignored(self) -> None:
        self.assertEqual(self._errors({"vendor/a.md": "x — y\n", ".scratch/b.md": "x — y\n"}), [])


class HttpRoutesDocumentedTest(unittest.TestCase):
    """Every `known_endpoints` route must be named in docs/API.md."""

    SERVER = (
        "const known_endpoints = [_]KnownEndpoint{\n"
        '    .{ .path = "/v1/widgets", .allow = "GET, OPTIONS", .msg = "Use GET." },\n'
        '    .{ .path = "/", .allow = "GET, OPTIONS", .msg = "Use GET." },\n'
        "};\n"
    )

    def _errors(self, api: str, server: str | None = None) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src" / "server").mkdir(parents=True)
            (root / "src" / "server" / "server.zig").write_text(
                self.SERVER if server is None else server, encoding="utf-8"
            )
            (root / "docs").mkdir(parents=True)
            (root / "docs" / "API.md").write_text(api, encoding="utf-8")
            with patch.object(check_docs, "ROOT", root):
                return check_docs.check_http_routes_documented()

    def test_documented_routes_report_nothing(self) -> None:
        self.assertEqual(self._errors("`GET /` serves the UI. Route `/v1/widgets` lists widgets.\n"), [])

    def test_undocumented_route_is_reported(self) -> None:
        errors = self._errors("`GET /` serves the UI.\n")
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("/v1/widgets", errors[0])

    def test_missing_table_is_reported(self) -> None:
        errors = self._errors("anything\n", server="const x = 1;\n")
        self.assertTrue(any("known_endpoints" in e for e in errors), errors)

    def test_root_path_needs_a_whole_token_mention(self) -> None:
        # `/v1/widgets` contains `/`, so a bare substring check would pass
        # the root route on the widget mention alone.
        errors = self._errors("Route `/v1/widgets` lists widgets.\n")
        self.assertTrue(any("missing route / " in e for e in errors), errors)


if __name__ == "__main__":
    sys.exit(not unittest.main(exit=False).result.wasSuccessful())
