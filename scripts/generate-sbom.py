# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Generate a CycloneDX SBOM from the committed lockfiles, offline.

The shipped Zig engine has no third-party dependencies (`build.zig.zon`
declares none), but the web bundles, the Python research/test trees, and
CI itself resolve hundreds of pinned packages. Until now nothing turned
that inventory into a per-release artifact a consumer or vulnerability
scanner could read: `THIRD_PARTY_NOTICES.md` names what ships, and
`bun.lock`/`uv.lock` name what resolves, but neither is an SBOM.

This reads only in-tree lockfiles (no network, stdlib only):

- `bun.lock` packages (sha512 integrity where the lockfile carries it;
  the two `file:vendor/*` shims carry none and are listed by path).
- `tests/uv.lock`, `research/kernels/uv.lock`,
  `research/kernels/tilelang/uv.lock` packages (sha256 sdist hash where
  recorded; the virtual project roots are skipped).
- GitHub Actions pinned by full commit SHA in `.github/workflows/*.yml`
  and `.github/actions/*/action.yml`.
- Inline requirements that live in no lockfile at all (PEP 723 headers,
  `bun add -g` header lines, and README `uv pip install` / `uv tool install`
  pins), the same inventory `scripts/check-third-party-notices.py` enforces
  against `THIRD_PARTY_NOTICES.md`. Without these, a package a script
  installs by hand is invisible to a vulnerability scanner even though the
  notices file names it.
- Pinned build/CI toolchains fetched outside every lockfile (Zig, the
  Debian base and Dockerfile frontend, bun, uv, the CI Python, ruff,
  ShellCheck, glslangValidator, the Vulkan SDK), each read from the pin
  that already owns it and that `scripts/check-pins.sh` reconciles. A
  scanner reading only the lockfiles never sees these, yet a compromised
  toolchain release is exactly the supply-chain event an SBOM exists to
  name; the Node pin is a floor (`>=22`, `.nvmrc`), not an exact install,
  so it is deliberately not listed as an exact version.

Output is deterministic for a given lockfile set: components sorted by
purl, a fixed timestamp, and a serial number derived from the component
list, so `zig build check-sbom` can byte-compare a fresh regeneration
against the committed `sbom.cdx.json` and fail on drift after a bump
that forgot to regenerate. Regenerate with `zig build build-sbom`
(or `python3 scripts/generate-sbom.py sbom.cdx.json`).
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import uuid
from pathlib import Path


def find_root() -> Path:
    """Walk up from this file to the directory holding package.json."""
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "package.json").is_file():
            return candidate
    raise SystemExit("generate-sbom: could not find repo root (no package.json)")


def _bun_lock_scopes(data: dict) -> dict[str, str]:
    """Map package name to CycloneDX scope from the workspace roots.

    bun.lock records the root dependencies under workspaces."" and every
    package's declared dependencies. A package reachable only from a
    devDependency root is optional in CycloneDX terms (build/test only,
    never shipped); anything reachable from a production root is
    required. Peer and optionalPeer edges count, matching the resolver:
    a peer that bun resolved (for example @types/react through a Radix
    primitive) ships or not exactly as its parent does. Names map to
    their first resolved entry; a name resolved at two versions (for
    example detect-libc, 1.x under @parcel/watcher and 2.x under
    lightningcss) keeps the stricter scope of either edge.
    """
    packages: dict[str, list] = {}
    for value in data.get("packages", {}).values():
        if value and isinstance(value[0], str) and "@" in value[0]:
            name = value[0].rpartition("@")[0]
            if name:
                packages.setdefault(name, []).append(value)

    def edges(value: list) -> list[str]:
        names: list[str] = []
        if len(value) > 2 and isinstance(value[2], dict):
            for key in ("dependencies", "peerDependencies", "optionalDependencies"):
                declared = value[2].get(key)
                if isinstance(declared, dict):
                    names.extend(declared)
            # optionalPeers that bun actually resolved into the tree.
            for name in value[2].get("optionalPeers") or []:
                if name in packages:
                    names.append(name)
        return names

    def closure(roots: list[str]) -> set[str]:
        seen: set[str] = set()
        stack = list(roots)
        while stack:
            name = stack.pop()
            if name in seen:
                continue
            seen.add(name)
            for value in packages.get(name, []):
                stack.extend(edges(value))
        return seen

    workspace = data.get("workspaces", {}).get("", {})
    production = closure(list(workspace.get("dependencies", {})))
    development = closure(list(workspace.get("devDependencies", {})))
    return {name: ("required" if name in production else "optional") for name in set(production) | set(development)}


def parse_bun_lock(root: Path) -> list[dict]:
    """Components from bun.lock (JSONC with trailing commas)."""
    text = (root / "bun.lock").read_text(encoding="utf-8")
    data = json.loads(re.sub(r",(\s*[}\]])", r"\1", text))
    scopes = _bun_lock_scopes(data)
    components = []
    for value in data.get("packages", {}).values():
        if not value or not isinstance(value[0], str) or "@" not in value[0]:
            continue
        name, _, version = value[0].rpartition("@")
        if not name:
            continue
        purl = f"pkg:npm/{name}@{version}"
        component: dict = {
            "type": "library",
            "bom-ref": purl,
            "name": name,
            "version": version,
            "purl": purl,
            "scope": scopes.get(name, "optional"),
        }
        integrity = value[3] if len(value) > 3 else None
        if isinstance(integrity, str) and integrity:
            digest = integrity.removeprefix("sha512-")
            component["hashes"] = [{"alg": "SHA-512", "content": digest}]
        components.append(component)
    return components


def parse_uv_lock(path: Path) -> list[dict]:
    """Components from one uv.lock (virtual project root excluded)."""
    components = []
    for block in re.split(r"\n\[\[package\]\]\n?", path.read_text(encoding="utf-8"))[1:]:
        name_match = re.search(r'^name = "([^"]+)"', block, re.MULTILINE)
        if not name_match:
            continue
        version_match = re.search(r'^version = "([^"]+)"', block, re.MULTILINE)
        source_match = re.search(r'^source = "([^"]+)"', block, re.MULTILINE)
        source = source_match.group(1) if source_match else ""
        if source == "virtual" or source.startswith("editable"):
            continue
        name = name_match.group(1)
        version = version_match.group(1) if version_match else ""
        purl = f"pkg:pypi/{name}@{version}"
        component: dict = {
            "type": "library",
            "bom-ref": purl,
            "name": name,
            "version": version,
            "purl": purl,
            "scope": "required",
        }
        hash_match = re.search(r"sha256:([0-9a-f]{64})", block)
        if hash_match:
            component["hashes"] = [{"alg": "SHA-256", "content": hash_match.group(1)}]
        components.append(component)
    return components


def parse_actions(root: Path) -> list[dict]:
    """SHA-pinned GitHub Actions from workflows and composite actions."""
    seen: dict[str, dict] = {}
    paths = sorted((root / ".github" / "workflows").glob("*.yml"))
    paths += sorted((root / ".github" / "actions").glob("*/action.yml"))
    for path in paths:
        for match in re.finditer(r"uses:\s*([\w./-]+)@([0-9a-f]{40})", path.read_text(encoding="utf-8")):
            name, sha = match.group(1), match.group(2)
            purl = f"pkg:githubactions/{name}@{sha}"
            seen[purl] = {
                "type": "library",
                "bom-ref": purl,
                "name": name,
                "version": sha,
                "purl": purl,
                "scope": "required",
            }
    return list(seen.values())


# Inline requirements in no lockfile: the same header forms
# `scripts/check-third-party-notices.py` reads (PEP 723 `dependencies`,
# `bun add -g` specs, README `uv pip install` / `uv tool install` /
# `brew install` pins),
# folded to `name==version`. Duplicated here rather than imported so the
# generator stays runnable as a standalone `uv run` script with no repo
# package on the path; the two readers must change together.
PEP723_DEPENDENCIES = re.compile(r"^# dependencies = \[(?P<body>.*?)\]", re.MULTILINE | re.DOTALL)
PEP723_MARKER = re.compile(r"^# /// script$", re.MULTILINE)
GLOBAL_BUN_ADD = re.compile(r"bun add -g (?P<specs>[^\n*]+)")
MANUAL_PIP_INSTALL = re.compile(r'uv pip install "([^"\s]+)"')
UV_TOOL_INSTALL = re.compile(r"""uv tool install[ \t]+"?(?P<spec>[^\s"'`]+)""")
BREW_INSTALL = re.compile(r"""brew install[ \t]+"?(?P<spec>[^\s"'`]+)""")


def parse_inline_requirements(root: Path) -> list[dict]:
    """Components from inline pins that no lockfile records."""
    requirements: set[str] = set()
    for base in ("scripts", "tools", "tests", "research"):
        for path in sorted((root / base).rglob("*.py")):
            if ".venv" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if not PEP723_MARKER.search(text):
                continue
            for body in PEP723_DEPENDENCIES.findall(text):
                requirements.update(re.findall(r'"([^"]+)"', body))
    brew_requirements: set[str] = set()
    npm_requirements: set[str] = set()
    for base in ("scripts", "tools", "docs", "web", "src"):
        for path in sorted((root / base).rglob("*")):
            if path.is_dir() or path.suffix not in (".mjs", ".js", ".ts", ".tsx"):
                continue
            for specs in GLOBAL_BUN_ADD.findall(path.read_text(encoding="utf-8", errors="replace")):
                for spec in specs.split():
                    at = spec.rfind("@")
                    folded = f"{spec[:at]}=={spec[at + 1 :]}" if at > 0 else spec
                    requirements.add(folded)
                    if "==" in folded:
                        npm_requirements.add(folded.partition("==")[0])
    for base in ("research", "docs", "tools", "tests", "scripts"):
        for path in sorted((root / base).rglob("*.md")):
            if ".venv" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            requirements.update(MANUAL_PIP_INSTALL.findall(text))
            requirements.update(UV_TOOL_INSTALL.findall(text))
            for spec in BREW_INSTALL.findall(text):
                at = spec.rfind("@")
                folded = f"{spec[:at]}=={spec[at + 1 :]}" if at > 0 else spec
                requirements.add(folded)
                if "==" in folded:
                    brew_requirements.add(folded.partition("==")[0])
    components = []
    for req in sorted(requirements):
        if "==" not in req:
            continue
        name, _, version = req.partition("==")
        # Ecosystem comes from the header that named the package, not the
        # scope prefix: `bun add -g` installs npm packages unscoped too
        # (beautiful-mermaid beside @resvg/resvg-js in docs/render-diagrams.mjs),
        # so purling by `name.startswith("@")` filed an npm package as PyPI
        # and a scanner looking up pkg:npm/beautiful-mermaid never saw it.
        # The bun set is rebuilt here from its header lines rather than
        # carried through the folded `name==version` set, which loses which
        # ecosystem each pin came from.
        if name in brew_requirements:
            # A brew formula has no ecosystem purl type in scanner use;
            # generic names the pinned formula version without claiming
            # an npm or PyPI resolution a reader never performs.
            purl = f"pkg:generic/{name}@{version}"
        elif name in npm_requirements:
            purl = f"pkg:npm/{name}@{version}"
        else:
            purl = f"pkg:pypi/{name}@{version}"
        components.append(
            {
                "type": "library",
                "bom-ref": purl,
                "name": name,
                "version": version,
                "purl": purl,
                "scope": "optional",
            }
        )
    return components


def _pinned(root: Path, rel: str, pattern: str, owner: str) -> str:
    """One exact pin from its owning file, or fail naming that file.

    The owners are the spellings `scripts/check-pins.sh` already
    reconciles, so a pin that moved or changed shape fails here with the
    file to fix instead of silently dropping a toolchain a scanner
    should see.
    """
    try:
        text = (root / rel).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise SystemExit(f"generate-sbom: could not parse {owner} from {rel} (missing)") from None
    match = re.search(pattern, text, re.MULTILINE)
    if not match:
        raise SystemExit(f"generate-sbom: could not parse {owner} from {rel}")
    return match.group(1)


def parse_toolchains(root: Path) -> list[dict]:
    """Pinned toolchains CI installs outside every lockfile.

    Scope is optional throughout: none of these ships in a release
    artifact, which is the same convention the bun parser uses for
    dev-only roots. `glslangValidator` carries its pinned major only,
    because the owner pins a major (`11`), not a release.
    """
    pins = [
        ("zig", "generic", _pinned(root, ".zigversion", r"^\s*(\S+)\s*$", "the Zig pin")),
        (
            "debian",
            "deb",
            _pinned(root, "Dockerfile", r"^FROM .*debian:([^\s]+)", "the Debian base tag"),
        ),
        (
            "library/buildpack-deps",
            "docker",
            _pinned(
                root,
                "Dockerfile",
                r"^FROM buildpack-deps:[^@\s]+@(sha256:[0-9a-f]{64}) AS ca-bundle$",
                "the ca-bundle image digest",
            ),
        ),
        (
            "docker/dockerfile",
            "docker",
            _pinned(root, "Dockerfile", r"^# syntax=docker/dockerfile:([^\s]+)", "the Dockerfile frontend pin"),
        ),
        (
            "bun",
            "generic",
            _pinned(root, "package.json", r'"packageManager":\s*"bun@([^"]+)"', "the bun pin"),
        ),
        ("uv", "pypi", _pinned(root, "scripts/check-pins.sh", r'^uv_pin="([^"]+)"', "the uv pin")),
        (
            "python",
            "generic",
            _pinned(root, "scripts/check-pins.sh", r'^python_ci_pin="([^"]+)"', "the CI Python pin"),
        ),
        ("ruff", "pypi", _pinned(root, "ruff.toml", r'required-version\s*=\s*"==([^"]+)"', "the ruff pin")),
        (
            "shellcheck",
            "generic",
            _pinned(root, "scripts/lint-shell.sh", r"shellcheck_pin=([^\s]+)", "the ShellCheck pin"),
        ),
        (
            "glslangValidator",
            "generic",
            _pinned(
                root,
                "scripts/check-shader-artifacts.sh",
                r'GLSLANG_PIN="([0-9][0-9]*)"',
                "the glslangValidator pin",
            ),
        ),
        (
            "vulkan-sdk",
            "generic",
            _pinned(root, "scripts/install-vulkan-sdk.sh", r'VULKAN_SDK_VERSION="([^"]+)"', "the Vulkan SDK pin"),
        ),
    ]
    return [
        {
            "type": "library",
            "bom-ref": f"pkg:{ecosystem}/{name}@{version}",
            "name": name,
            "version": version,
            "purl": f"pkg:{ecosystem}/{name}@{version}",
            "scope": "optional",
        }
        for name, ecosystem, version in pins
    ]


def build_sbom(root: Path) -> dict:
    """The full SBOM document for the current lockfiles."""
    by_purl: dict[str, dict] = {}
    for component in parse_bun_lock(root):
        by_purl.setdefault(component["bom-ref"], component)
    for rel in ("tests/uv.lock", "research/kernels/uv.lock", "research/kernels/tilelang/uv.lock"):
        lock = root / rel
        if lock.is_file():
            for component in parse_uv_lock(lock):
                by_purl.setdefault(component["bom-ref"], component)
    for component in parse_actions(root):
        by_purl.setdefault(component["bom-ref"], component)
    for component in parse_inline_requirements(root):
        # A pin already resolved by a lockfile (numpy, the PyPI torch) is
        # listed once, with its lockfile hash; only lockfile-less pins and
        # distinct variants (the ROCm torch wheel) add a component.
        by_purl.setdefault(component["bom-ref"], component)
    for component in parse_toolchains(root):
        by_purl.setdefault(component["bom-ref"], component)
    components = [by_purl[purl] for purl in sorted(by_purl)]

    zon = (root / "build.zig.zon").read_text(encoding="utf-8")
    version_match = re.search(r'\.version = "([^"]+)"', zon)
    version = version_match.group(1) if version_match else "0.0.0"

    digest = hashlib.sha256("\n".join(c["bom-ref"] for c in components).encode(encoding="utf-8")).hexdigest()
    serial = str(uuid.UUID(digest[:32]))
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:{serial}",
        "version": 1,
        "metadata": {
            "timestamp": "2026-01-01T00:00:00Z",
            "tools": [{"vendor": "agave", "name": "generate-sbom", "version": version}],
            "component": {
                "type": "application",
                "bom-ref": f"pkg:agave/agave@{version}",
                "name": "agave",
                "version": version,
                "purl": f"pkg:agave/agave@{version}",
            },
        },
        "components": components,
    }


def main() -> int:
    args = sys.argv[1:]
    root = find_root()
    if args[:1] == ["--check"]:
        expected = (root / "sbom.cdx.json").read_text(encoding="utf-8")
        actual = json.dumps(build_sbom(root), indent=2) + "\n"
        if actual != expected:
            print(
                "generate-sbom: sbom.cdx.json is stale; regenerate with `zig build build-sbom`",
                file=sys.stderr,
            )
            return 1
        count = len(json.loads(expected)["components"])
        print(f"generate-sbom: sbom.cdx.json matches lockfiles ({count} components)")
        return 0
    out = Path(args[0]) if args else root / "sbom.cdx.json"
    if not out.is_absolute():
        out = root / out
    bom = build_sbom(root)
    out.write_text(json.dumps(bom, indent=2) + "\n", encoding="utf-8")
    print(f"generate-sbom: wrote {out} ({len(bom['components'])} components)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
