#!/usr/bin/env python3
"""Unit tests for the dependency-integrity checks in check-pins.sh.

`check-pins.sh` decides whether a contributor's tree can install what CI will
install: it reconciles every spelling of each pin, hashes the vendored oxlint
rules, and now hashes the patches `bun install` applies. A check that fails to
fire is the failure mode that matters here, because each one guards a hole
nothing else in the tree can see:

- a patch file is read by `bun install` before any script runs and rewritten
  into `node_modules/@rikalabs/oxlint-standards`, so an edit decides which
  rules lint-web enforces while package.json, bun.lock and the manifests all
  stay byte-identical;
- a `patchedDependencies` entry can name a patch that is not in the tree, or
  one outside vendor/patches, and the install still succeeds;
- `@types/bun` and the bun pin are one version by construction, so a bump that
  edits only packageManager's sibling leaves `bun check` typing the UI against an API
  the pinned runner no longer has.

The tests drive the real script end to end against a staged fixture tree, which
is what `check-pins.sh` reads: it resolves its own root from `BASH_SOURCE`, so
copying it beside the fixture files is enough and the logic under test is the
logic that runs in CI. Re-implementing the parses here would test a copy that
can drift from the script; running the script cannot.

Fixtures stage every file the script reads (see FIXTURE_FILES). uv is stubbed
out with a directory holding a fake `uv` on PATH, so the suite stays
network-free and does not resolve anything: `uv lock --check` is not what these
cases are about, and the real uv would need a cache directory to answer.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CHECKER = REPO / "scripts" / "check-pins.sh"

# Every path check-pins.sh reads, relative to the root it derives from
# BASH_SOURCE. The suite copies these into the fixture so the script runs its
# real parses over real file shapes instead of a reconstruction of them.
FIXTURE_FILES = (
    ".zigversion",
    "build.zig",
    "build.zig.zon",
    "Dockerfile",
    "docker-compose.yml",
    "package.json",
    "ruff.toml",
    ".nvmrc",
    "scripts/lint-web.sh",
    "scripts/lint-shell.sh",
    "scripts/lint-python.sh",
    "scripts/product-version.sh",
    "scripts/check-reproducible.sh",
    "scripts/check-shader-artifacts.sh",
    "scripts/install-vulkan-sdk.sh",
    "scripts/profile.sh",
    "scripts/profile-server.sh",
    "scripts/profile-analyze.sh",
    "scripts/profile-gpu.sh",
    "scripts/build-brand.ts",
    "scripts/check-docs.py",
    "scripts/check-third-party-notices.py",
    "scripts/perf-gate.py",
    "scripts/xctrace_report.py",
    ".python-version",
    "scripts/check-docker-image.sh",
    "docs/KERNELS.md",
    "docs/DS4_BENCHMARK.md",
    "docs/render-diagrams.mjs",
    ".github/workflows/ci.yml",
    ".github/workflows/docs-check.yml",
    ".github/workflows/golden_tests.yml",
    ".github/actions/setup-zig/action.yml",
    "tests/pyproject.toml",
    "tests/uv.lock",
    "research/kernels/pyproject.toml",
    "research/kernels/uv.lock",
    "research/kernels/tilelang/README.md",
    "vendor/patches/@rikalabs%2Foxlint-standards@0.8.1.patch",
)

# The vendored oxlint rules the script hashes, with the manifest that anchors
# them. Copied whole so the anti-slop check runs its own logic on real bytes.
VENDORED_ANTI_SLOP = REPO / "tools" / "oxlint" / "anti-slop"

# The patch bun install applies, and the manifest that anchors it.
PATCH_FILE = "@rikalabs%2Foxlint-standards@0.8.1.patch"


def sha256_of(path: Path) -> str:
    """The digest the manifests are written in: `sha256sum`, first field."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


class CheckPinsFixture:
    """A staged tree the real check-pins.sh can run against.

    The script derives its root from its own location, so the fixture is built
    by copying scripts/check-pins.sh in beside the files it reads. Mutating
    methods return self so a case reads as the sequence of edits it makes.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        # The script under test. It resolves its root from BASH_SOURCE, so a
        # copy here reads the fixture files beside it and nothing else.
        scripts = root / "scripts"
        scripts.mkdir(parents=True, exist_ok=True)
        shutil.copy2(CHECKER, scripts / "check-pins.sh")
        for rel in FIXTURE_FILES:
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / rel, dest)

        # The vendored oxlint rules and their manifest.
        anti = root / "tools" / "oxlint" / "anti-slop"
        shutil.copytree(VENDORED_ANTI_SLOP, anti)

        # The patches and their manifest, regenerated from the staged bytes so
        # the fixture starts in the state the tree is in when the check passes.
        self.rewrite_patch_manifest()

        # uv stands in as a stub: `uv lock --check` needs a writable cache and
        # the network, and none of these cases assert on it. The stub answers
        # the pinned version for `--version` (check-pins enforces it locally)
        # and 0 for everything else, keeping the script's freshness branch
        # reachable. Cases that need a wrong version rewrite it via set_uv_version.
        self._stub_uv()

    def _stub_uv(self, version: str = "0.14.0") -> None:
        stub_dir = self.root / "stub-bin"
        stub_dir.mkdir(exist_ok=True)
        uv = stub_dir / "uv"
        uv.write_text(
            f'#!/bin/sh\nif [ "$1" = "--version" ]; then echo "uv {version} (x86_64-unknown-linux-gnu)"; fi\nexit 0\n',
            encoding="utf-8",
        )
        uv.chmod(0o755)

    def set_uv_version(self, version: str) -> None:
        """Restub uv at a wrong version: the local-pin gate must fire."""
        self._stub_uv(version)

    # -- patch manifest ----------------------------------------------------

    @property
    def patch_path(self) -> Path:
        return self.root / "vendor" / "patches" / PATCH_FILE

    @property
    def patch_manifest(self) -> Path:
        return self.root / "vendor" / "patches" / "VENDORED.sha256"

    def rewrite_patch_manifest(self) -> None:
        """Regenerate vendor/patches/VENDORED.sha256 from the staged bytes.

        Public because a deliberate re-patch is a supported way through the
        check: the manifest moves in the same change as the patch.
        """
        lines = []
        for path in sorted(self.root.glob("vendor/patches/*.patch")):
            lines.append(f"{sha256_of(path)}  {path.name}\n")
        self.patch_manifest.write_text("".join(lines), encoding="utf-8")

    def edit_patch(self, extra: str = "\n# drift\n") -> None:
        """Append bytes to the patch: the shape an unreviewed edit takes."""
        with self.patch_path.open("a", encoding="utf-8") as handle:
            handle.write(extra)

    def add_stray_patch(self) -> Path:
        """Add a .patch nothing anchors, so the reverse direction has a case."""
        stray = self.root / "vendor" / "patches" / "stray.patch"
        stray.write_text("--- a\n+++ b\n", encoding="utf-8")
        return stray

    def set_patch_target(self, target: str) -> None:
        """Point package.json patchedDependencies at `target`."""
        pkg = self.root / "package.json"
        pkg.write_text(
            pkg.read_text(encoding="utf-8").replace(f'"vendor/patches/{PATCH_FILE}"', f'"{target}"'),
            encoding="utf-8",
        )

    # -- manifest pins -----------------------------------------------------

    def set_types_bun(self, version: str) -> None:
        pkg = self.root / "package.json"
        text = pkg.read_text(encoding="utf-8")
        start = text.index('"@types/bun": "')
        end = text.index('"', start + len('"@types/bun": "'))
        pkg.write_text(
            text[:start] + f'"@types/bun": "{version}"' + text[end:],
            encoding="utf-8",
        )

    def drop_types_bun(self) -> None:
        pkg = self.root / "package.json"
        pkg.write_text(
            pkg.read_text(encoding="utf-8").replace('"@types/bun": "1.5.0",', ""),
            encoding="utf-8",
        )

    # -- run ---------------------------------------------------------------

    def run(self) -> subprocess.CompletedProcess:
        """Run the real script inside the fixture, with the uv stub on PATH."""
        env = dict(os.environ)
        env["PATH"] = f"{self.root / 'stub-bin'}{os.pathsep}{env['PATH']}"
        return subprocess.run(
            ["bash", str(self.root / "scripts" / "check-pins.sh")],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )


class CheckPinsPatchManifestTest(unittest.TestCase):
    """The patch manifest: what must fail, and what must stay green."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()
        self.fixture = CheckPinsFixture(self.root)

    def test_untouched_fixture_passes(self) -> None:
        """The state the repository is in is green, so the assertions below
        are about the edits and not about a fixture that never passed."""
        result = self.fixture.run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Patch source OK", result.stdout)

    def test_edited_patch_fails(self) -> None:
        """A byte added to the patch is the hole this closes: bun install
        applies it to node_modules and nothing else in the tree records it."""
        self.fixture.edit_patch()
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("is not the patch", result.stderr)
        self.assertIn(PATCH_FILE, result.stderr)

    def test_unlisted_patch_fails(self) -> None:
        """The reverse direction: a .patch nothing hashes can be pointed at by
        a patchedDependencies entry without any manifest change."""
        self.fixture.add_stray_patch()
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("stray.patch", result.stderr)
        self.assertIn("not in", result.stderr)

    def test_patch_target_outside_vendor_fails(self) -> None:
        """package.json naming a patch outside vendor/patches is the same hole
        one level up, and must not resolve."""
        self.fixture.set_patch_target("scripts/somewhere-else.patch")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("outside vendor/patches", result.stderr)

    def test_missing_patch_file_fails(self) -> None:
        """A patchedDependencies entry whose file is gone must fail, not pass
        because the manifest no longer lists it either."""
        self.fixture.patch_path.unlink()
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("no longer in the tree", result.stderr)

    def test_manifest_rewrite_makes_the_edit_legitimate(self) -> None:
        """The other direction of the same gate: a deliberate re-patch, with the
        manifest regenerated in the same change, is accepted. Without this the
        check would be a lock the tree cannot legitimately leave."""
        self.fixture.edit_patch()
        self.fixture.rewrite_patch_manifest()
        result = self.fixture.run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Patch source OK", result.stdout)


class CheckPinsTypesBunTest(unittest.TestCase):
    """@types/bun and the bun pin are one version by construction."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()
        self.fixture = CheckPinsFixture(self.root)

    def test_matching_pin_passes(self) -> None:
        result = self.fixture.run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Bun pin OK", result.stdout)

    def test_drifted_types_bun_fails(self) -> None:
        """A @types/bun that trails the bun pin typechecks the UI against an
        API the pinned runner no longer has, with nothing reporting it."""
        self.fixture.set_types_bun("1.4.1")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("@types/bun", result.stderr)

    def test_unparseable_types_bun_fails(self) -> None:
        """A missing pin is not a passing pin: without the entry the parse
        returns empty and the check must say so rather than compare nothing."""
        self.fixture.drop_types_bun()
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("could not parse", result.stderr)


class CheckPinsNodeFloorTest(unittest.TestCase):
    """engines.node and .nvmrc are spellings of lint-web's Node floor."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()
        self.fixture = CheckPinsFixture(self.root)

    def test_matching_floor_passes(self) -> None:
        result = self.fixture.run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Node floor OK", result.stdout)

    def test_drifted_engines_node_fails(self) -> None:
        pkg = self.root / "package.json"
        pkg.write_text(pkg.read_text(encoding="utf-8").replace('"node": ">=22"', '"node": ">=20"'), encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("engines.node", result.stderr)

    def test_drifted_nvmrc_fails(self) -> None:
        (self.root / ".nvmrc").write_text("20\n", encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn(".nvmrc", result.stderr)


class CheckPinsUvPinTest(unittest.TestCase):
    """Every setup-uv version in ci.yml is one pin, checked like the bun pin,
    and the uv on PATH locally must be that pin."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()
        self.fixture = CheckPinsFixture(self.root)

    def _set_ci_uv_version(self, version: str) -> None:
        ci = self.root / ".github/workflows/ci.yml"
        text = ci.read_text(encoding="utf-8")
        self.assertIn('version: "0.14.0"', text)
        ci.write_text(text.replace('version: "0.14.0"', f'version: "{version}"'), encoding="utf-8")

    def test_matching_pin_passes(self) -> None:
        result = self.fixture.run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Uv pin OK", result.stdout)

    def test_drifted_uv_pin_fails(self) -> None:
        """A job bumping only its own setup-uv would freshness-check the
        locks with a different uv than the pin names, silently."""
        self._set_ci_uv_version("0.12.19")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("setup-uv version", result.stderr)

    def test_wrong_local_uv_fails(self) -> None:
        """A host uv newer than the pin resolved locks CI would not write,
        and `uv lock --check` passed locally while CI differed."""
        self.fixture.set_uv_version("0.15.0")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("uv 0.15.0 != the uv pin (0.14.0)", result.stderr)


class CheckPinsShellcheckPinTest(unittest.TestCase):
    """The lint-shell job installs the shellcheck pin lint-shell.sh owns."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()
        self.fixture = CheckPinsFixture(self.root)

    def test_matching_pin_passes(self) -> None:
        result = self.fixture.run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ShellCheck pin OK", result.stdout)

    def test_drifted_ci_shellcheck_fails(self) -> None:
        """Dropping/bumping only the CI install left findings gated by the
        runner image version while local runs stayed pinned, silently."""
        ci = self.root / ".github/workflows/ci.yml"
        text = ci.read_text(encoding="utf-8")
        self.assertIn("releases/download/v0.10.0/shellcheck-v0.10.0", text)
        ci.write_text(
            text.replace("releases/download/v0.10.0/shellcheck-v0.10.0", "releases/download/v0.9.0/shellcheck-v0.9.0"),
            encoding="utf-8",
        )
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("ci.yml shellcheck install", result.stderr)


class CheckPinsPythonPinTest(unittest.TestCase):
    """Every hosted job running python3 installs the one pinned interpreter."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()
        self.fixture = CheckPinsFixture(self.root)

    def test_matching_pin_passes(self) -> None:
        result = self.fixture.run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Python pin OK", result.stdout)

    def test_drifted_docs_python_pin_fails(self) -> None:
        """A docs-check job bumping only its own interpreter would run the
        docs gate on a different Python than ci.yml, silently."""
        docs = self.root / ".github/workflows/docs-check.yml"
        text = docs.read_text(encoding="utf-8")
        docs.write_text(text.replace("uv python install 3.12.14", "uv python install 3.12.15"), encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("docs-check.yml runs 'python3 scripts/...' without 'uv python install 3.12.14'", result.stderr)

    def test_python3_without_pinned_install_fails(self) -> None:
        """Dropping the install step leaves the job on the runner image's
        floating python3 while ci.yml ahead of it stays pinned."""
        docs = self.root / ".github/workflows/docs-check.yml"
        text = docs.read_text(encoding="utf-8")
        docs.write_text(text.replace("run: uv python install 3.12.14", "run: true"), encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("without 'uv python install 3.12.14'", result.stderr)


class CheckPinsActionPinTest(unittest.TestCase):
    """Every external action is pinned to a full commit SHA."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()
        self.fixture = CheckPinsFixture(self.root)

    def test_matching_pins_pass(self) -> None:
        result = self.fixture.run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Action pins OK", result.stdout)

    def test_tag_pinned_action_fails(self) -> None:
        """A tag ref is mutable upstream: the step would run whatever the
        tag points at that day, with no diff in this tree."""
        ci = self.root / ".github/workflows/ci.yml"
        text = ci.read_text(encoding="utf-8")
        ci.write_text(
            text.replace(
                "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1",
                "actions/checkout@v7",
            ),
            encoding="utf-8",
        )
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("not pinned to a full 40-char commit SHA", result.stderr)
        self.assertIn("actions/checkout@v7", result.stderr)

    def test_unpinned_composite_action_fails(self) -> None:
        """The setup-zig composite wraps an external action; a tag there is
        invisible to a workflows-only scan."""
        action = self.root / ".github/actions/setup-zig/action.yml"
        text = action.read_text(encoding="utf-8")
        action.write_text(text.replace("@abea47f85e598557f500fa1fd2ab7464fcb39406 # v2.2.1", "@v2"), encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("action.yml", result.stderr)

    def test_setup_uv_in_other_workflow_is_checked(self) -> None:
        """A setup-uv added to golden_tests.yml with a drifted version was
        outside the ci.yml-only parse and passed silently."""
        golden = self.root / ".github/workflows/golden_tests.yml"
        text = golden.read_text(encoding="utf-8")
        golden.write_text(
            text.replace(
                "      - uses: ./.github/actions/setup-zig\n",
                "      - uses: astral-sh/setup-uv@68559e99cc807c1eb7e9238fd43a15bba460eec2 # v10.3.3\n"
                "        with:\n"
                '          version: "0.12.19"\n\n'
                "      - uses: ./.github/actions/setup-zig\n",
            ),
            encoding="utf-8",
        )
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("golden_tests.yml setup-uv version", result.stderr)

    def test_missing_golden_epoch_fails(self) -> None:
        """golden_tests.yml runs `zig build`; dropping its SOURCE_DATE_EPOCH
        wall-clock-timestamps that build, which a ci.yml-only parse missed."""
        golden = self.root / ".github/workflows/golden_tests.yml"
        text = golden.read_text(encoding="utf-8")
        without_epoch = "".join(
            line for line in text.splitlines(keepends=True) if not line.startswith("  SOURCE_DATE_EPOCH:")
        )
        self.assertNotEqual(text, without_epoch)
        golden.write_text(without_epoch, encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("golden_tests.yml", result.stderr)
        self.assertIn("SOURCE_DATE_EPOCH", result.stderr)

    def test_docker_cache_mount_shared_fails(self) -> None:
        """Dropping sharing=locked reopens the cross-arch zig cache race."""
        dockerfile = self.root / "Dockerfile"
        text = dockerfile.read_text(encoding="utf-8")
        dockerfile.write_text(
            text.replace(",sharing=locked", ""),
            encoding="utf-8",
        )
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("sharing=locked", result.stderr)

    def test_uv_run_without_no_project_fails(self) -> None:
        """Dropping --no-project lets an ambient project decide the
        PEP 723 script environment."""
        profile = self.root / "scripts" / "profile.sh"
        text = profile.read_text(encoding="utf-8")
        profile.write_text(text.replace("uv run --no-project", "uv run"), encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("uv run --no-project", result.stderr)


class CheckPinsBunGlobalPinTest(unittest.TestCase):
    """A floating bun add -g spec resolves outside every lockfile."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()
        self.fixture = CheckPinsFixture(self.root)

    def test_exact_bun_global_pins_pass(self) -> None:
        result = self.fixture.run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("brew install lines and pinned git clones are exact", result.stdout)

    def test_floating_uv_tool_spec_fails(self) -> None:
        """A floating uv tool install resolves outside every lockfile."""
        doc = self.root / "docs" / "DS4_BENCHMARK.md"
        text = doc.read_text(encoding="utf-8")
        doc.write_text(text.replace("mlx-lm==0.31.1", "mlx-lm>=0.31"), encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("does not pin one exact version", result.stderr)
        self.assertIn("mlx-lm>=0.31", result.stderr)

    def test_floating_uv_pip_spec_fails(self) -> None:
        """A floating quoted uv pip install resolves outside every lockfile."""
        doc = self.root / "research" / "kernels" / "tilelang" / "README.md"
        text = doc.read_text(encoding="utf-8")
        doc.write_text(text.replace("torch==2.8.0+rocm6.4", "torch>=2.8"), encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("does not pin one exact version", result.stderr)
        self.assertIn("torch>=2.8", result.stderr)

    def test_bare_brew_install_fails(self) -> None:
        """A bare brew install follows the formula, not a pinned version."""
        doc = self.root / "docs" / "DS4_BENCHMARK.md"
        text = doc.read_text(encoding="utf-8")
        doc.write_text(text.replace("llama.cpp@b10360", "llama.cpp"), encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("brew install", result.stderr)
        self.assertIn("does not pin one exact version", result.stderr)

    def test_prose_brew_install_mention_passes(self) -> None:
        """A backticked prose mention installs nothing and must not fail.

        docs/THREAT_MODEL.md names the BREW_INSTALL reader in prose; the
        fence gate keeps that from reading as a setup command, while the
        fenced bare install above still fails.
        """
        prose = self.root / "docs" / "THREAT_MODEL.md"
        prose.write_text(
            "manual `brew install` specs inside `BREW_INSTALL`\n",
            encoding="utf-8",
        )
        result = self.fixture.run()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_unpinned_git_clone_fails(self) -> None:
        """A clone-and-build line with no checkout builds floating HEAD."""
        doc = self.root / "docs" / "DS4_BENCHMARK.md"
        text = doc.read_text(encoding="utf-8")
        start = text.index("git clone")
        end = text.index("\n", start)
        bare = "git clone https://github.com/antirez/ds4.git && cd ds4 && make"
        doc.write_text(text[:start] + bare + text[end:], encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("without a pinned checkout", result.stderr)

    def test_floating_bun_global_spec_fails(self) -> None:
        render = self.root / "docs" / "render-diagrams.mjs"
        text = render.read_text(encoding="utf-8")
        render.write_text(text.replace("beautiful-mermaid@1.1.3", "beautiful-mermaid@^1"), encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("does not pin one exact version", result.stderr)
        self.assertIn("beautiful-mermaid@^1", result.stderr)


class CheckPinsAptHttpsTest(unittest.TestCase):
    """Apt snapshot sources are HTTPS in both Dockerfile stages."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()
        self.fixture = CheckPinsFixture(self.root)

    def test_https_sources_pass(self) -> None:
        result = self.fixture.run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Apt HTTPS OK", result.stdout)

    def test_plaintext_snapshot_source_fails(self) -> None:
        """An http:// snapshot source has no TLS: the pinned day attests
        nothing when a network attacker can serve different bytes at the
        same pinned path."""
        dockerfile = self.root / "Dockerfile"
        text = dockerfile.read_text(encoding="utf-8")
        http_text = text.replace("deb https://snapshot.debian.org", "deb http://snapshot.debian.org", 1)
        dockerfile.write_text(http_text, encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("apt sources must use https://", result.stderr)

    def test_ca_bundle_stage_passes(self) -> None:
        result = self.fixture.run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Apt CA bundle OK", result.stdout)

    def test_ca_bundle_by_tag_fails(self) -> None:
        """A floating tag swaps the trust roots apt checks the snapshot against."""
        dockerfile = self.root / "Dockerfile"
        text = dockerfile.read_text(encoding="utf-8")
        dockerfile.write_text(re.sub(r"@sha256:[0-9a-f]{64} AS ca-bundle", " AS ca-bundle", text), encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("ca-bundle stage must be FROM <image>@sha256", result.stderr)

    def test_ca_bundle_copied_into_one_stage_fails(self) -> None:
        """Without the bundle, apt in that stage cannot fetch over https."""
        dockerfile = self.root / "Dockerfile"
        text = dockerfile.read_text(encoding="utf-8")
        copy = "COPY --from=ca-bundle /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt\n"
        dockerfile.write_text(text.replace(copy, "", 1), encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("found 1 of 2", result.stderr)


class CheckPinsWorkflowTokenScopeTest(unittest.TestCase):
    """Every workflow is contents: read; every checkout drops its token."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()
        self.fixture = CheckPinsFixture(self.root)

    def test_token_scope_passes(self) -> None:
        result = self.fixture.run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Workflow token scope OK", result.stdout)

    def test_missing_top_level_permissions_fails(self) -> None:
        """Without the top-level block the workflow inherits the repository
        default token scope, which may be writable."""
        docs = self.root / ".github/workflows/docs-check.yml"
        text = docs.read_text(encoding="utf-8")
        docs.write_text(text.replace("permissions:\n  contents: read\n", ""), encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("no top-level permissions:", result.stderr)

    def test_checkout_without_persist_credentials_false_fails(self) -> None:
        """A checkout that persists its token leaves it in git config for
        every later step to reuse."""
        ci = self.root / ".github/workflows/ci.yml"
        text = ci.read_text(encoding="utf-8")
        ci.write_text(text.replace("persist-credentials: false", "persist-credentials: true", 1), encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("persist-credentials: false", result.stderr)

    def test_write_grant_beside_read_grant_at_top_level_fails(self) -> None:
        """Presence of `contents: read` alone passed: a `contents: write`
        beside it widened every job's token with no red check."""
        docs = self.root / ".github/workflows/docs-check.yml"
        text = docs.read_text(encoding="utf-8")
        docs.write_text(
            text.replace("permissions:\n  contents: read\n", "permissions:\n  contents: write\n"), encoding="utf-8"
        )
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("top-level permissions", result.stderr)

    def test_extra_top_level_write_grant_fails(self) -> None:
        """`contents: read` plus `packages: write` still contains the read
        grant the presence test looked for; the block must hold nothing else."""
        docs = self.root / ".github/workflows/docs-check.yml"
        text = docs.read_text(encoding="utf-8")
        docs.write_text(
            text.replace("permissions:\n  contents: read\n", "permissions:\n  contents: read\n  packages: write\n"),
            encoding="utf-8",
        )
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("grant more than contents: read", result.stderr)
        self.assertIn("packages: write", result.stderr)

    def test_unlisted_job_level_write_grant_fails(self) -> None:
        """Only ci.yml docker-build's actions: write is granted. A second
        job-level write grant anywhere else widened that job's token past
        the named exception."""
        golden = self.root / ".github/workflows/golden_tests.yml"
        text = golden.read_text(encoding="utf-8")
        golden.write_text(
            text.replace(
                "  golden-tests:\n",
                "  golden-tests:\n    permissions:\n      contents: read\n      packages: write\n",
                1,
            ),
            encoding="utf-8",
        )
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("job-level permission 'packages:write'", result.stderr)


class CheckPinsFetchTimeoutTest(unittest.TestCase):
    """Every curl in scripts/ carries retry and a time bound."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()
        # fetch-changelogs.sh is not in FIXTURE_FILES (check-pins does not
        # read it today); stage it beside the checker so this case can
        # mutate the copy the gate reads.
        self.fixture = CheckPinsFixture(self.root)
        shutil.copy2(REPO / "scripts" / "fetch-changelogs.sh", self.root / "scripts" / "fetch-changelogs.sh")

    def test_bounded_fetch_passes(self) -> None:
        result = self.fixture.run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Network fetch bounds OK", result.stdout)

    def test_unbounded_curl_fails(self) -> None:
        """Dropping --max-time/--connect-timeout leaves a hung host holding
        the refresh (or CI step) until the job timeout."""
        script = self.root / "scripts" / "fetch-changelogs.sh"
        text = script.read_text(encoding="utf-8")
        script.write_text(
            text.replace("--connect-timeout 10 --max-time 60 ", ""),
            encoding="utf-8",
        )
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("curl", result.stderr)
        self.assertIn("--max-time", result.stderr)

    def test_unbounded_dockerfile_curl_fails(self) -> None:
        """The Dockerfile toolchain fetch builds the shipped image: dropping
        its bound leaves a hung ziglang.org holding the docker-build job
        until its 60-minute timeout. The fixture stages Dockerfile, so
        removing the flags must fail the same way scripts/ does."""
        dockerfile = self.root / "Dockerfile"
        text = dockerfile.read_text(encoding="utf-8")
        dockerfile.write_text(
            text.replace("--connect-timeout 10 --max-time 300 ", ""),
            encoding="utf-8",
        )
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("Dockerfile", result.stderr)
        self.assertIn("--max-time", result.stderr)


class CheckPinsGlslangPinTest(unittest.TestCase):
    """The glslangValidator pin and docs/KERNELS.md restatement agree."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()
        self.fixture = CheckPinsFixture(self.root)

    def test_matching_pin_passes(self) -> None:
        result = self.fixture.run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Glslang pin OK", result.stdout)

    def test_drifted_docs_pin_fails(self) -> None:
        """Bumping GLSLANG_PIN without the docs restatement left the
        documented install form naming a different release than the
        checker enforces."""
        kernels = self.root / "docs/KERNELS.md"
        text = kernels.read_text(encoding="utf-8")
        kernels.write_text(text.replace("default 11,", "default 12,"), encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("glslangValidator pin", result.stderr)


class CheckPinsReproFlagsTest(unittest.TestCase):
    """The reproducibility gate must build the same model set CI ships."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()
        self.fixture = CheckPinsFixture(self.root)

    def test_missing_qwen4exp_flag_fails(self) -> None:
        """Dropping -Denable-qwen4exp=false from BUILD_FLAGS left the gate
        compiling a model the shipped image disables, and the old
        backends-only comparison never saw it (its sed also dropped the
        digit-bearing slug)."""
        repro = self.root / "scripts/check-reproducible.sh"
        text = repro.read_text(encoding="utf-8")
        repro.write_text(
            "".join(line for line in text.splitlines(keepends=True) if "enable-qwen4exp" not in line),
            encoding="utf-8",
        )
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("ENABLE_QWEN4EXP=false", result.stderr)


class CheckPinsDockerfileFrontendTest(unittest.TestCase):
    """The syntax directive must name an exact frontend version."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()
        self.fixture = CheckPinsFixture(self.root)

    def test_pinned_frontend_passes(self) -> None:
        result = self.fixture.run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Dockerfile frontend OK", result.stdout)

    def test_floating_frontend_fails(self) -> None:
        """A floating frontend tag resolves to whatever is current that
        day, so the build that ran in CI is not described by this tree."""
        dockerfile = self.root / "Dockerfile"
        text = dockerfile.read_text(encoding="utf-8")
        dockerfile.write_text(text.replace("docker/dockerfile:1.28.0", "docker/dockerfile:1"), encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("not an exact X.Y.Z pin", result.stderr)

    def test_missing_frontend_directive_fails(self) -> None:
        dockerfile = self.root / "Dockerfile"
        text = dockerfile.read_text(encoding="utf-8")
        dockerfile.write_text(text.replace("# syntax=docker/dockerfile:1.28.0\n", ""), encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("no syntax directive", result.stderr)


class CheckPinsVulkanSdkPinTest(unittest.TestCase):
    """The LunarG SDK install in the golden leg stays pinned."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()
        self.fixture = CheckPinsFixture(self.root)

    def test_matching_pin_passes(self) -> None:
        result = self.fixture.run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Vulkan SDK pin OK", result.stdout)

    def test_unpinned_install_fails(self) -> None:
        """Dropping the pinned suffix turns the golden Vulkan leg into a
        floating apt install with no red check."""
        script = self.root / "scripts/install-vulkan-sdk.sh"
        text = script.read_text(encoding="utf-8")
        text = text.replace('"vulkan-sdk=${VULKAN_SDK_VERSION}"', '"vulkan-sdk"')
        script.write_text(text, encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("must pin vulkan-sdk exactly once", result.stderr)

    def test_drifted_pin_fails(self) -> None:
        script = self.root / "scripts/install-vulkan-sdk.sh"
        text = script.read_text(encoding="utf-8")
        script.write_text(text.replace("1.4.313.0~rc3-1lunarg24.04-1", "9.9.9"), encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("VULKAN_SDK_VERSION", result.stderr)


class CheckPinsPythonFloorTest(unittest.TestCase):
    """Every Python floor spelling names .python-version."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()
        self.fixture = CheckPinsFixture(self.root)

    def test_matching_floor_passes(self) -> None:
        result = self.fixture.run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Python floor OK", result.stdout)

    def test_drifted_header_fails(self) -> None:
        """Bumping .python-version without the PEP 723 headers leaves an
        interpreter at the old floor failing mid-import."""
        (self.root / ".python-version").write_text("3.12\n", encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("requires-python", result.stderr)

    def test_drifted_guard_fails(self) -> None:
        guard = self.root / "scripts/check-docs.py"
        text = guard.read_text(encoding="utf-8")
        guard.write_text(text.replace("(3, 11)", "(3, 10)"), encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("version_info guard", result.stderr)


class CheckPinsStripTest(unittest.TestCase):
    """Unstripping the shipped module alone must fail, even when other
    modules keep .strip = true."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()
        self.fixture = CheckPinsFixture(self.root)

    def test_strip_present_passes(self) -> None:
        result = self.fixture.run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Hardening OK", result.stdout)

    def test_unstripped_agave_module_fails(self) -> None:
        build = self.root / "build.zig"
        text = build.read_text(encoding="utf-8")
        start = text.index("const mod_rel =")
        end = text.index("});", start)
        text = text[:start] + text[start:end].replace(".strip = true,", "") + text[end:]
        build.write_text(text, encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("mod_rel must keep .strip = true", result.stderr)


class CheckPinsRunEnvTest(unittest.TestCase):
    """pinEnv must clear FORCE_COLOR and reach the HSACO link step."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()
        self.fixture = CheckPinsFixture(self.root)

    def test_run_step_env_pin_present_passes(self) -> None:
        result = self.fixture.run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Run-step env pin OK", result.stdout)

    def test_force_color_not_cleared_fails(self) -> None:
        build = self.root / "build.zig"
        text = build.read_text(encoding="utf-8")
        text = text.replace('cmd.removeEnvironmentVariable("FORCE_COLOR");', "")
        build.write_text(text, encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("FORCE_COLOR", result.stderr)

    def test_hsaco_link_unpinned_fails(self) -> None:
        build = self.root / "build.zig"
        text = build.read_text(encoding="utf-8")
        text = text.replace("pinEnv(link);", "")
        build.write_text(text, encoding="utf-8")
        result = self.fixture.run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("pinEnv(link)", result.stderr)


if __name__ == "__main__":
    unittest.main()
