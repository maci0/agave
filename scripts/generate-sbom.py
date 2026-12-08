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


def parse_bun_lock(root: Path) -> list[dict]:
    """Components from bun.lock (JSONC with trailing commas)."""
    text = (root / "bun.lock").read_text(encoding="utf-8")
    data = json.loads(re.sub(r",(\s*[}\]])", r"\1", text))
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
            "scope": "required",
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
