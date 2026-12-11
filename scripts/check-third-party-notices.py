# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Every third-party package that ships in a committed bundle is listed in THIRD_PARTY_NOTICES.md.

`src/web/app.js` and `web/shell.js` are committed minified bundles of Preact,
Radix, lucide and friends. The bundler drops every upstream license header, and
the project is GPL-3.0-or-later, which requires the copyright and permission
notices of the bundled code to travel with it. A notices file nobody regenerates
is a notices file that goes stale on the first dependency bump, so the closure
is recomputed here from package.json and bun.lock and compared both ways.

Two other dependency sets exist in-tree, and neither is covered by
package.json, bun.lock or any uv.lock, so nothing else can see them:

- PEP 723 headers (`# /// script`) make a Python file its own environment.
  `uv run scripts/brand-glyphs.py` resolves the requirements in that header
  against PyPI with no lockfile in between.
- docs/render-diagrams.mjs pins its two renderer packages in its header and
  installs them with `bun add -g`, so no manifest holds them.
- research/kernels/tilelang/README.md installs a ROCm torch build with
  `uv pip install "torch==2.8.0+rocm6.4" --index-url ...`. That build comes
  from a hardware-specific index, so listing torch in that directory's
  pyproject.toml would pull the PyPI wheel and break ROCm hosts; the pin
  therefore lives only in the README setup command, outside every lockfile.
- docs/DS4_BENCHMARK.md installs the MLX comparison engine with
  `uv tool install mlx-lm==0.31.1`, into uv's tool environment. No lockfile
  records that resolve either, so the pin lives only in the setup command.

Neither ships in a release artifact, so the closure above cannot name them and
the versioned `name@version` table is the wrong shape for them. They are
recorded in the notices file in PEP 508 form (`name==version`), which the
table's PACKAGE_REF does not match, and the check below compares that set both
ways so neither direction drifts: the two sources are folded into one set, so a
renderer that leaves the header, or a header that gains a package, fails here.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

# bun.lock stores every resolved package as
#   "name": ["name@version", "", { dependencies: {...} }, "sha512-..."],
# with one line per package and no nesting beyond the dependency object. The
# manifest is JSONC (trailing commas), so it is not json.loads-able as is.
PACKAGE_ENTRY = re.compile(
    r'^\s{4}"?(?P<name>[^"\n]+?)"?:\s*\["(?P<name2>[^"]+?)@(?P<version>\d[^"]*)",'
    r'\s*"",\s*(?P<deps>\{.*?\}),\s*"sha',
    re.MULTILINE | re.DOTALL,
)


def find_root() -> Path:
    """Walk up from this file to the directory holding package.json."""
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "package.json").is_file():
            return candidate
    sys.exit("check-third-party-notices: could not find the project root (no package.json above this file)")


def strip_jsonc(text: str) -> str:
    """Drop // and /* */ comments so json.loads accepts package.json.

    String literals are copied verbatim: a value holding comment markers
    is data, not a comment, and deleting it would corrupt the manifest.
    """
    out: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == '"':
            j = i + 1
            while j < len(text):
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == '"':
                    j += 1
                    break
                j += 1
            out.append(text[i:j])
            i = j
        elif text.startswith("//", i):
            while i < len(text) and text[i] != "\n":
                i += 1
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            i = len(text) if end == -1 else end + 2
            out.append(" ")
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def read_lock(root: Path) -> dict[str, dict[str, dict[str, str]]]:
    """Map package name -> version -> its dependency names, from bun.lock."""
    body = (root / "bun.lock").read_text(encoding="utf-8-sig")
    packages: dict[str, dict[str, dict[str, str]]] = {}
    for match in PACKAGE_ENTRY.finditer(body):
        key = match.group("name").strip('"')
        name = match.group("name2")
        if key != name:
            if not key.endswith("/" + name):
                # A bun alias entry (["alias@npm:name@version", ...]) resolves
                # to a package the notices file would have to name differently.
                # The tree has none today, so fail rather than skip one.
                sys.exit(
                    f"check-third-party-notices: bun.lock entry {key} is an alias, which this script does not resolve"
                )
            # "<parent>/<name>" with "bundled": true is a dependency npm ships
            # inside the parent tarball. The same name@version has its own
            # top-level entry, so walking the top-level map already covers it.
            continue
        versions = packages.setdefault(name, {})
        versions[match.group("version")] = json.loads(match.group("deps")).get("dependencies", {})
    if not packages:
        sys.exit("check-third-party-notices: no packages parsed from bun.lock")
    return packages


def local_package(root: Path, spec: str) -> Path | None:
    """Resolve a `file:`/`link:` dependency spec to its directory.

    `vendor/react` and `vendor/react-dom` are repo-local shims that re-export
    preact/compat under the names the shadcn/ui components and Radix import. They
    are this project's own source, so they are not third-party notices entries;
    what they re-export is, so the walk continues into their manifests.
    """
    for prefix in ("file:", "link:"):
        if spec.startswith(prefix):
            return (root / spec[len(prefix) :]).resolve()
    return None


def production_closure(root: Path) -> set[str]:
    """Every third-party name@version reachable from package.json dependencies."""
    manifest = json.loads(strip_jsonc((root / "package.json").read_text(encoding="utf-8-sig")))
    lock = read_lock(root)

    deps: list[tuple[str, str]] = list(manifest["dependencies"].items())
    missing = sorted(name for name, spec in deps if name not in lock and local_package(root, spec) is None)
    if missing:
        sys.exit(f"check-third-party-notices: package.json dependencies absent from bun.lock: {', '.join(missing)}")

    closure: set[str] = set()
    queue: list[tuple[str, str]] = deps
    while queue:
        name, spec = queue.pop()
        shim = local_package(root, spec)
        if shim is not None:
            inner = json.loads(strip_jsonc((shim / "package.json").read_text(encoding="utf-8-sig")))
            queue.extend(inner.get("dependencies", {}).items())
            continue
        versions = lock.get(name)
        if versions is None:
            sys.exit(f"check-third-party-notices: transitive dependency {name} is absent from bun.lock")
        for version, deps_of in versions.items():
            closure.add(f"{name}@{version}")
            queue.extend(deps_of.items())
    return closure


# A package reference: an optional @scope, a name, an exact version. Only
# these are compared, so prose that mentions a package without pinning it
# (an upgrade note, a version range) is not mistaken for a listed entry.
PACKAGE_REF = re.compile(r"`(?P<name>@?[\w.-]+(?:/[\w.-]+)*)@(?P<version>\d[^\s`]*)`")


def listed_entries(notices: Path) -> set[str]:
    """name@version pairs listed in the notices file."""
    return {match.group(0).strip("`") for match in PACKAGE_REF.finditer(notices.read_text(encoding="utf-8-sig"))}


# A PEP 508 reference (`name==version`), the form an inline requirement takes in
# a PEP 723 header or on a `bun add -g` line. Distinct from PACKAGE_REF, so a
# `name==version` in the notices file is not read as a bundle entry and vice
# versa. The name part matches PACKAGE_REF's, scoped name included: a scoped
# package that the pinned list could not read would be invisible here, so its
# notices row would never be compared against anything.
PEP508_REF = re.compile(r"`(?P<name>@?[\w.-]+(?:/[\w.-]+)*)==(?P<version>[^\s`]+)`")


def listed_pep508(notices: Path) -> set[str]:
    """name==version pairs listed in the notices file."""
    return {match.group(0).strip("`") for match in PEP508_REF.finditer(notices.read_text(encoding="utf-8-sig"))}


# `# dependencies = ["fonttools==4.66.0", ...]` in a PEP 723 header. The list
# is read as a block from the opening bracket to the line that closes it, so a
# header that wraps across lines is read the same as an inline one: uv reads
# both identically, so this must too.
PEP723_DEPENDENCIES = re.compile(r"^# dependencies = \[(?P<body>.*?)\]", re.MULTILINE | re.DOTALL)
PEP723_MARKER = re.compile(r"^# /// script$", re.MULTILINE)

# The renderer scripts hold their requirements where no manifest can: the
# `bun add -g` line in their own header, which is also what a re-run has to
# type, so the pin is recorded in a comment rather than installed anywhere.
#   bun add -g beautiful-mermaid@1.1.3 @resvg/resvg-js@2.6.2
# The names are folded to PEP 508 (`name==version`) so they land in the same
# inventory as the inline Python requirements: the notices table shape
# (PACKAGE_REF) would read `name@version` prose as a bundled package, and the
# renderer output ships no third-party code.
GLOBAL_BUN_ADD = re.compile(r"bun add -g (?P<specs>[^\n*]+)")


def pep723_requirements(root: Path) -> set[str]:
    """Every inline requirement a PEP 723 script in the tree carries."""
    found: set[str] = set()
    for base in ("scripts", "tools", "tests", "research"):
        for path in sorted((root / base).rglob("*.py")):
            if ".venv" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if not PEP723_MARKER.search(text):
                continue
            for body in PEP723_DEPENDENCIES.findall(text):
                found.update(re.findall(r'"([^"]+)"', body))
    return found


def global_bun_requirements(root: Path) -> set[str]:
    """`name==version` for every package a header installs with `bun add -g`."""
    found: set[str] = set()
    for base in ("scripts", "tools", "docs", "web", "src"):
        for path in sorted((root / base).rglob("*")):
            if path.suffix not in (".mjs", ".js", ".ts", ".tsx") or path.is_dir():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            specs_list = GLOBAL_BUN_ADD.findall(text)
            if not specs_list:
                continue
            for specs in specs_list:
                for spec in specs.split():
                    at = spec.rfind("@")
                    found.add(f"{spec[:at]}=={spec[at + 1 :]}" if at > 0 else spec)
    return found


# A manual install pin in a README setup block:
#   uv pip install "torch==2.8.0+rocm6.4" --index-url https://...
# Only a quoted `name==version` specifier counts, so prose that mentions a
# package and a version separately is not mistaken for an install pin. The
# first `uv pip install` in the tilelang README installs the local project
# (`uv pip install .`), which carries no specifier and yields nothing.
MANUAL_PIP_INSTALL = re.compile(r'uv pip install "([^"\s]+)"')

# The same class of hand install, into uv's isolated tool environment:
#   uv tool install mlx-lm==0.31.1
# (docs/DS4_BENCHMARK.md). Nothing resolves it against a lockfile either, so
# it joins the same inventory. The specifier is read unquoted-or-quoted as
# one token, pinned or floating, so a range is reported here and rejected by
# scripts/check-pins.sh rather than passing unseen.
UV_TOOL_INSTALL = re.compile(r"""uv tool install[ \t]+"?(?P<spec>[^\s"'`]+)""")

# The same class again, on macOS: a `brew install name@version` setup line
# (docs/DS4_BENCHMARK.md installs the llama.cpp comparison engine). The
# `@version` suffix is brew's pin form, folded to `name==version` so it
# lands in the same inline inventory as the uv forms; a bare
# `brew install name` reads as the unpinned specifier itself and is
# rejected by scripts/check-pins.sh rather than passing unseen.
BREW_INSTALL = re.compile(r"""brew install[ \t]+"?(?P<spec>[^\s"'`]+)""")


def manual_requirements(root: Path) -> set[str]:
    """Every quoted pin a README setup block installs by hand."""
    found: set[str] = set()
    for base in ("research", "docs", "tools", "tests", "scripts"):
        for path in sorted((root / base).rglob("*.md")):
            if ".venv" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            found.update(MANUAL_PIP_INSTALL.findall(text))
            found.update(UV_TOOL_INSTALL.findall(text))
            for spec in BREW_INSTALL.findall(text):
                at = spec.rfind("@")
                found.add(f"{spec[:at]}=={spec[at + 1 :]}" if at > 0 else spec)
    return found


def sbom(root: Path) -> dict:
    """CycloneDX inventory of every shipped package, from the same closure.

    Consumers and vulnerability scanners need a machine-readable list of what
    shipped; THIRD_PARTY_NOTICES.md is the human copy and this is the same
    set in CycloneDX form, so the two cannot disagree. Built only from
    package.json and bun.lock already in-tree, so generation works offline.
    License identifiers and upstream URLs come from the notices table.
    """
    notices = root / "THIRD_PARTY_NOTICES.md"
    text = notices.read_text(encoding="utf-8-sig")
    licenses: dict[str, str] = {}
    upstreams: dict[str, str] = {}
    for row in re.finditer(
        r"^\| `(?P<ref>[^`]+)` \| (?P<license>[^|]+?) \| <(?P<url>[^>]+)> \|",
        text,
        re.MULTILINE,
    ):
        name = row.group("ref").rsplit("@", 1)[0]
        licenses[name] = row.group("license").strip()
        upstreams[name] = row.group("url").strip()
    components = []
    for ref in sorted(production_closure(root)):
        name, _, version = ref.rpartition("@")
        component: dict = {
            "type": "library",
            "name": name,
            "version": version,
            "bom-ref": f"pkg:npm/{name}@{version}",
            "licenses": [{"license": {"id": licenses[name]}}],
        }
        if name in upstreams:
            component["externalReferences"] = [{"type": "vcs", "url": upstreams[name]}]
        components.append(component)
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.6",
        "version": 1,
        "components": components,
    }


def main() -> int:
    root = find_root()
    if "--sbom" in sys.argv[1:]:
        print(json.dumps(sbom(root), indent=2))
        return 0
    notices = root / "THIRD_PARTY_NOTICES.md"
    if not notices.is_file():
        sys.exit(
            "check-third-party-notices: THIRD_PARTY_NOTICES.md is missing; the committed "
            "web bundles carry no license headers of their own"
        )

    closure = production_closure(root)
    listed = listed_entries(notices)

    unlisted = sorted(closure - listed)
    if unlisted:
        sys.exit(
            "check-third-party-notices: these bundled packages are missing from THIRD_PARTY_NOTICES.md:\n"
            + "\n".join(f"  {entry}" for entry in unlisted)
            + "\nadd each with its upstream license and version, then rerun"
        )

    stale = sorted(listed - closure)
    if stale:
        sys.exit(
            "check-third-party-notices: THIRD_PARTY_NOTICES.md lists packages that no longer ship in a bundle:\n"
            + "\n".join(f"  {entry}" for entry in stale)
            + "\nremove them, or move them to the not-shipped section if they are build-only"
        )

    # PEP 723 headers, `bun add -g` header lines, README `uv pip install`
    # pins, `uv tool install` lines and `brew install` lines are all
    # manifests a package.json cannot hold, so they share one inventory
    # and one notices section: a package installed by none of the
    # headed forms is silently unaccounted for.
    inline = pep723_requirements(root) | global_bun_requirements(root) | manual_requirements(root)
    listed_inline = listed_pep508(notices)
    unlisted_inline = sorted(inline - listed_inline)
    if unlisted_inline:
        sys.exit(
            "check-third-party-notices: these inline script requirements are missing from "
            "THIRD_PARTY_NOTICES.md:\n"
            + "\n".join(f"  {entry}" for entry in unlisted_inline)
            + "\nrecord each with its license in the not-shipped section, then rerun"
        )
    stale_inline = sorted(listed_inline - inline)
    if stale_inline:
        sys.exit(
            "check-third-party-notices: THIRD_PARTY_NOTICES.md lists inline requirements that "
            "no script header in the tree carries:\n"
            + "\n".join(f"  {entry}" for entry in stale_inline)
            + "\nremove them, or record the package that needs them"
        )

    print(
        f"Third-party notices OK: {len(closure)} bundled packages and "
        f"{len(inline)} inline requirement(s) listed in THIRD_PARTY_NOTICES.md"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
