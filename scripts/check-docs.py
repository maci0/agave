# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Lightweight docs hygiene checks for Agave.

Validates relative links, `path:line` claims in the security docs, mermaid vs
diagram asset counts, backend kernel count claims against source constants,
product SemVer / Zig version alignment across build.zig.zon, CHANGELOG, API
docs, README, SECURITY, man/agave.1 (.TH header), sbom.cdx.json (product
component), and .zigversion, and Docker image packaging (Debian pin, OCI
license, LICENSE shipment).
"""

from __future__ import annotations

import fnmatch
import json
import re
import subprocess
import sys
from pathlib import Path

# `zig build check` runs this file with a bare `python3`, so the
# `requires-python` metadata above and ruff.toml's `target-version` are enforced
# by nothing on that path. The 3.11-only `datetime.UTC` below reports as an
# ImportError from the middle of the import block, naming neither this script
# nor the version it needs, so the requirement is stated here instead. UP036
# reads the guard as dead code under that target and is the point of it.
if sys.version_info < (3, 11):  # noqa: UP036
    sys.exit(
        f"check-docs: needs Python 3.11+ (running {sys.version.split()[0]}). "
        "Install a newer Python, then rerun `zig build check`."
    )

from datetime import UTC, datetime


def find_root() -> Path:
    """Walk up from this file to the directory holding build.zig.zon."""
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "build.zig.zon").is_file():
            return candidate
    sys.exit("check-docs: no build.zig.zon found above this script")


ROOT = find_root()

# Directories whose markdown is not ours to style: build output, vendored
# third-party source, and scratch space.
SKIP_DIRS = {".scratch", "node_modules", "zig-out", ".zig-cache", ".git", "vendor"}


def check_links() -> list[str]:
    errors: list[str] = []
    md_files = [*(ROOT / "docs").rglob("*.md"), ROOT / "README.md"]
    link_re = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
    for f in md_files:
        text = f.read_text(encoding="utf-8", errors="replace")
        for m in link_re.finditer(text):
            url = m.group(2).split()[0]
            if url.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path_part = url.split("#")[0]
            if not path_part:
                continue
            target = (f.parent / path_part).resolve()
            if not target.exists():
                line = text[: m.start()].count("\n") + 1
                errors.append(f"{f.relative_to(ROOT)}:{line}: broken link -> {url}")
    return errors


LINE_REF_DOCS = ("docs/THREAT_MODEL.md", "SECURITY.md")
LINE_REF_RE = re.compile(
    r"(?:\.\./)?((?:src|web|scripts|docs|tests|tools|research)/[A-Za-z0-9_./-]+\.(?:zig|ts|js|py|sh|md|html)"
    r"|Dockerfile|docker-compose\.yml|build\.zig\.zon):(\d+)(?:-(\d+))?"
)


def check_em_dashes() -> list[str]:
    """No em dashes in committed markdown.

    AGENTS.md "Prose" bans them: use a comma, period, colon, or parentheses.
    They are the most reliable punctuation tell of machine-written prose, and
    25 had accumulated across nine files before anything checked, so this is
    a gate rather than something left to review.

    Code spans and fenced blocks are exempt: an em dash inside a quoted
    command or a sample of bad writing is the subject, not the voice.
    """
    errors: list[str] = []
    fence_re = re.compile(r"^\s*```")
    code_span_re = re.compile(r"`[^`]*`")
    for f in sorted(ROOT.rglob("*.md")):
        rel = f.relative_to(ROOT)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        in_fence = False
        for n, raw in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if fence_re.match(raw):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            if "—" in code_span_re.sub("", raw):
                errors.append(f"{rel}:{n}: em dash; use a comma, period, colon, or parentheses")
    return errors


def check_doc_line_refs() -> list[str]:
    """Every `path:line` claim in the security docs must land inside the file.

    Catches the gross drift mode: a renamed file, a deleted file, or a section
    that shrank past a cited line. Line shifts within a surviving file are not
    detectable here and need a re-anchoring pass.
    """
    errors: list[str] = []
    for rel in LINE_REF_DOCS:
        doc = ROOT / rel
        if not doc.is_file():
            continue
        text = doc.read_text(encoding="utf-8", errors="replace")
        for m in LINE_REF_RE.finditer(text):
            ref = m.group(1)
            target = (ROOT / ref).resolve()
            line = text[: m.start()].count("\n") + 1
            if not target.is_file():
                errors.append(f"{rel}:{line}: line ref to missing file -> {ref}")
                continue
            count = target.read_text(encoding="utf-8", errors="replace").count("\n") + 1
            for num in filter(None, (m.group(2), m.group(3))):
                if int(num) > count:
                    errors.append(f"{rel}:{line}: line ref past EOF -> {ref}:{num} (file has {count} lines)")
    return errors


def check_diagram_counts() -> list[str]:
    """Warn-only: mermaid in Markdown is the source of truth; PNGs are optional renders."""
    warnings: list[str] = []
    tutorial = ROOT / "docs" / "tutorial"
    diagrams = ROOT / "docs" / "diagrams"
    for md in sorted(tutorial.glob("*.md")):
        if md.name == "README.md":
            continue
        n_m = len(re.findall(r"```mermaid", md.read_text(encoding="utf-8", errors="replace")))
        if n_m == 0:
            continue
        ddir = diagrams / md.stem
        n_png = len(list(ddir.glob("*.png"))) if ddir.exists() else 0
        if n_png and n_png != n_m:
            warnings.append(
                f"{md.relative_to(ROOT)}: mermaid={n_m} png={n_png} (optional: re-run docs/render-diagrams.mjs)"
            )
    for w in warnings:
        print(f"  warn: {w}")
    return []


def check_kernel_constants() -> list[str]:
    errors: list[str] = []
    kernels_md = (ROOT / "docs" / "KERNELS.md").read_text(encoding="utf-8", errors="replace")
    checks = [
        ("metal.zig", r"n_pipelines:\s*u32\s*=\s*(\d+)", "Metal", r"Metal `n_pipelines = (\d+)`"),
        ("cuda.zig", r"n_kernels:\s*u32\s*=\s*(\d+)", "CUDA", r"CUDA `n_kernels = (\d+)`"),
        ("rocm.zig", r"n_kernels:\s*u32\s*=\s*(\d+)", "ROCm", r"ROCm `n_kernels = (\d+)`"),
        ("vulkan.zig", r"n_pipelines:\s*u32\s*=\s*(\d+)", "Vulkan", r"Vulkan `n_pipelines = (\d+)`"),
    ]
    for fname, src_pat, name, doc_pat in checks:
        src = (ROOT / "src" / "backend" / fname).read_text(encoding="utf-8", errors="replace")
        sm = re.search(src_pat, src)
        dm = re.search(doc_pat, kernels_md)
        if not sm:
            errors.append(f"src/backend/{fname}: missing {name} count constant")
            continue
        code_n = sm.group(1)
        if not dm:
            errors.append(f"docs/KERNELS.md: missing documented {name} count (code has {code_n})")
            continue
        if dm.group(1) != code_n:
            errors.append(f"docs/KERNELS.md: {name} count {dm.group(1)} != code {code_n} in {fname}")
    return errors


def check_version_consistency() -> list[str]:
    """Keep product SemVer and minimum Zig aligned across release SSOT files."""
    errors: list[str] = []
    zon = (ROOT / "build.zig.zon").read_text(encoding="utf-8", errors="replace")
    ver_m = re.search(r'\.version\s*=\s*"([^"]+)"', zon)
    zig_m = re.search(r'\.minimum_zig_version\s*=\s*"([^"]+)"', zon)
    if not ver_m:
        return ["build.zig.zon: missing .version string"]
    if not zig_m:
        return ["build.zig.zon: missing .minimum_zig_version string"]
    product = ver_m.group(1)
    min_zig = zig_m.group(1)

    zigversion_path = ROOT / ".zigversion"
    if zigversion_path.exists():
        file_zig = zigversion_path.read_text(encoding="utf-8", errors="replace").strip()
        if file_zig != min_zig:
            errors.append(f".zigversion: {file_zig!r} != build.zig.zon minimum_zig_version {min_zig!r}")
    else:
        errors.append(".zigversion: missing (must match build.zig.zon .minimum_zig_version)")

    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8", errors="replace")
    if f"Product version is **{product}**" not in changelog:
        errors.append(f"CHANGELOG.md: must state Product version is **{product}** (match build.zig.zon .version)")
    if "## [Unreleased]" not in changelog:
        errors.append("CHANGELOG.md: missing ## [Unreleased] section")

    api = (ROOT / "docs" / "API.md").read_text(encoding="utf-8", errors="replace")
    if f"Product version **{product}**" not in api:
        errors.append(f"docs/API.md: must state Product version **{product}** (match build.zig.zon .version)")
    if f'"agave-v{product}"' not in api and f"agave-v{product}" not in api:
        errors.append(f"docs/API.md: system_fingerprint examples should use agave-v{product}")

    contrib = (ROOT / "docs" / "CONTRIBUTING.md").read_text(encoding="utf-8", errors="replace")
    if f"Product version: **{product}**" not in contrib:
        errors.append(f"docs/CONTRIBUTING.md: must state Product version: **{product}** (match build.zig.zon .version)")

    # Reader-facing pages that restate the product version. Nothing in the build
    # or the binary reads them, so they drift silently at the next release bump.
    secondary = [
        ("README.md", f"product version `{product}`"),
        ("SECURITY.md", f"Product version is **{product}**"),
        ("docs/DOCUMENTATION.md", f"product version {product}"),
    ]
    for rel, needle in secondary:
        path = ROOT / rel
        if not path.exists():
            errors.append(f"{rel}: missing (states the product version)")
        elif needle not in path.read_text(encoding="utf-8", errors="replace"):
            errors.append(f"{rel}: must state {needle!r} (match build.zig.zon .version)")

    # Leftover "until the next tagged product release bumps `0.1.0`" after a 0.2.0 cut.
    for bump in re.findall(r"bumps `([0-9]+\.[0-9]+\.[0-9]+)`", changelog):
        if bump != product:
            errors.append(f"CHANGELOG.md: 'bumps `{bump}`' is stale (product version is {product})")

    errors.extend(_check_release_tags(changelog, product))
    errors.extend(_check_release_section_matches_manifest(changelog, product))
    errors.extend(_check_bump_matches_breaking(changelog))
    errors.extend(_check_manpage_header(product))
    errors.extend(_check_sbom_product_version(product))
    return errors


def _released_sections(changelog: str) -> list[tuple[str, str]]:
    """(version, body) for every dated release section, oldest first.

    Sorted by parsed version rather than file position: a section appended out
    of order would otherwise compare against the wrong predecessor, and a hand
    reordered changelog must not decide whether a break is reported.
    """
    pat = re.compile(r"^## \[(\d+\.\d+\.\d+)\] - \d{4}-\d{2}-\d{2}$", re.M)
    matches = list(pat.finditer(changelog))
    out: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(changelog)
        version = m.group(1)
        out.append((version, changelog[m.end() : end]))
    out.sort(key=lambda pair: [int(p) for p in pair[0].split(".")])
    return out


def _check_release_section_matches_manifest(changelog: str, product: str) -> list[str]:
    """`build.zig.zon` `.version` must name a section the changelog actually has.

    Every other guard compares a string against the manifest, and a link
    definition against a heading, so a version with no section at all slips
    between them: bump `.version` to 0.11.0, repoint `[unreleased]` at
    `v0.11.0...HEAD`, and every check passes with the notes still sitting under
    `## [Unreleased]`. The release then ships a version whose entry describes no
    release, and a `### Breaking` heading under `[Unreleased]` never reaches
    `_check_bump_matches_breaking`, which reads only dated sections.
    """
    errors: list[str] = []
    sections = {version for version, _ in _released_sections(changelog)}
    if product not in sections:
        errors.append(
            f"CHANGELOG.md: build.zig.zon .version is {product} but no `## [{product}] - YYYY-MM-DD` "
            f"section exists; move the Unreleased notes into one in the same commit that bumps the version"
        )
    product_parts = [int(p) for p in product.split(".")]
    ahead = sorted(v for v in sections if [int(p) for p in v.split(".")] > product_parts)
    if ahead:
        errors.append(
            f"CHANGELOG.md: {', '.join('[' + v + ']' for v in ahead)} is dated above the product version "
            f"{product}; those notes belong under [Unreleased] until the version is cut"
        )
    return errors


def _unreleased_body(changelog: str) -> str:
    """Body of `## [Unreleased]`, or empty when the heading is absent.

    The heading precedes every dated section, so it runs to the first dated
    heading (or, with no dated section, to end of file).
    """
    m = re.search(r"^## \[Unreleased\]\n", changelog, re.M)
    if not m:
        return ""
    rest = changelog[m.end() :]
    dated = re.search(r"^## \[\d+\.\d+\.\d+\] - \d{4}-\d{2}-\d{2}$", rest, re.M)
    return rest[: dated.start()] if dated else rest


def _check_bump_matches_breaking(changelog: str) -> list[str]:
    """A `### Breaking` entry may not ride a patch release.

    The 0.x rule in docs/CONTRIBUTING.md lets a breaking change land without a
    major digit but still requires at least a minor bump, so a consumer who
    tracks `-Dversion_patch` upgrades without reading notes keeps the breaking
    one. This is the only check that ties a section's content to its bump;
    every other guard compares strings against the manifest.

    Unreleased breaks get the same heading check at the cut, not before:
    `_released_sections` reads only dated sections, so a break committed under
    `[Unreleased]` silently rode a patch cut that moved it into the dated
    section by hand. Mid-cycle the check cannot know the next version, so it
    fires only once HEAD itself is tagged `v<product>` (the release commit):
    then staging a break under `[Unreleased]` means the tagged release either
    carries it undocumented in a patch, or the tag was cut before the notes
    moved. The next minor is the lowest version that can carry it.
    """
    errors: list[str] = []
    sections = _released_sections(changelog)
    tags = _tags_at_head()
    if sections and tags is not None and re.search(r"^### Breaking", _unreleased_body(changelog), re.M):
        latest = max((v for v, _ in sections), key=lambda v: [int(p) for p in v.split(".")])
        parts = latest.split(".")
        next_minor = f"{parts[0]}.{int(parts[1]) + 1}.0"
        for tag in tags:
            if re.fullmatch(r"v\d+\.\d+\.\d+", tag):
                errors.append(
                    f"CHANGELOG.md: HEAD is tagged {tag} with a Breaking entry still under "
                    f"[Unreleased]; move it into a dated section cut as at least {next_minor} "
                    f"(minor or major bump from [{latest}]), not a patch"
                )
    prev: str | None = None
    for version, body in sections:
        if prev is not None and re.search(r"^### Breaking", body, re.M):
            prev_parts = prev.split(".")
            parts = version.split(".")
            is_patch = prev_parts[:2] == parts[:2]
            if is_patch:
                errors.append(
                    f"CHANGELOG.md: [{version}] has a Breaking entry but bumps only "
                    f"the patch digit from [{prev}]; cut it as a minor release "
                    f"({prev_parts[0]}.{int(prev_parts[1]) + 1}.0) or drop the Breaking heading"
                )
        prev = version
    return errors


def _check_manpage_header(product: str) -> list[str]:
    """man/agave.1 `.TH` header must stamp the product SemVer.

    `scripts/gen-manpage.sh` renders the header from build.zig.zon, and the
    drift test in src/main.zig pins it in the Zig suite, but `zig build check`
    (which runs this script) does not run that suite: a version bump in
    build.zig.zon without regenerating the man page shipped a page labeled
    with the previous release while every other guard passed.
    """
    path = ROOT / "man" / "agave.1"
    if not path.exists():
        return ["man/agave.1: missing (its .TH header stamps the product version)"]
    needle = f'.TH AGAVE 1 "" "agave {product}"'
    if needle not in path.read_text(encoding="utf-8", errors="replace"):
        return [
            (
                f"man/agave.1: .TH header must carry {needle!r} (match build.zig.zon .version); "
                "rerun `bash scripts/gen-manpage.sh`"
            )
        ]
    return []


def _check_sbom_product_version(product: str) -> list[str]:
    """sbom.cdx.json product component must carry the product SemVer.

    `scripts/generate-sbom.py` stamps the component, bom-ref and purl from
    build.zig.zon and `zig build check-sbom` byte-compares the regeneration,
    so this is a second, independent pin: it fails in the docs gate (which
    runs on every markdown PR) if either file was hand-edited or the SBOM
    was regenerated from a stale manifest, instead of only in the fmt-check
    job that owns check-sbom.
    """
    path = ROOT / "sbom.cdx.json"
    if not path.exists():
        return ["sbom.cdx.json: missing (its product component stamps the product version)"]
    try:
        doc = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        return [f"sbom.cdx.json: invalid JSON ({exc}); regenerate with `zig build build-sbom`"]
    errors: list[str] = []
    metadata = doc.get("metadata") or {}
    component = metadata.get("component") or {}
    if component.get("version") != product:
        errors.append(
            f"sbom.cdx.json: metadata.component.version is {component.get('version')!r}, "
            f"expected {product!r} (match build.zig.zon .version); regenerate with `zig build build-sbom`"
        )
    for field in ("bom-ref", "purl"):
        expected = f"pkg:agave/agave@{product}"
        if component.get(field) != expected:
            errors.append(
                f"sbom.cdx.json: metadata.component.{field} is {component.get(field)!r}, "
                f"expected {expected!r} (match build.zig.zon .version)"
            )
    tools = metadata.get("tools") or []
    tool_versions = [
        tool.get("version") for tool in tools if isinstance(tool, dict) and tool.get("name") == "generate-sbom"
    ]
    if tool_versions and tool_versions[0] != product:
        errors.append(
            f"sbom.cdx.json: metadata.tools generate-sbom version is {tool_versions[0]!r}, "
            f"expected {product!r} (match build.zig.zon .version)"
        )
    return errors


def _tags_at_head() -> list[str] | None:
    """Tags pointing at HEAD, or None when git is unavailable or HEAD is untagged."""
    if not (ROOT / ".git").exists():
        return None
    try:
        out = subprocess.run(
            ["git", "tag", "--points-at", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return [t for t in out.stdout.split() if t]


def _check_release_tags(changelog: str, product: str) -> list[str]:
    """A release must be taggable and already-tagged commits must match the manifest.

    Covers the two ways a release goes out inconsistent: shipping a tag whose
    name disagrees with `build.zig.zon` `.version`, and cutting a version with a
    changelog section no link definition resolves.
    """
    errors: list[str] = []

    for version in re.findall(r"^## \[([0-9]+\.[0-9]+\.[0-9]+)\] - \d{4}-\d{2}-\d{2}$", changelog, re.M):
        if f"\n[{version}]:" not in changelog:
            errors.append(f"CHANGELOG.md: released section [{version}] has no [{version}]: link definition")

    # The Unreleased section diffs against the last cut, so its base tag has to
    # be the current product version.
    m = re.search(r"^\[unreleased\]: (\S+)$", changelog, re.M)
    if not m:
        errors.append("CHANGELOG.md: missing [unreleased] link definition")
    elif f"v{product}" not in m.group(1):
        errors.append(
            f"CHANGELOG.md: [unreleased] compares against {m.group(1)}, "
            f"which is not tag v{product} (match build.zig.zon .version)"
        )

    tags = _tags_at_head()
    if tags:
        expected = f"v{product}"
        for tag in tags:
            if tag != expected and re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+.*", tag):
                errors.append(
                    f"HEAD is tagged {tag} but build.zig.zon .version is {product} (a release tag must be v{expected})"
                )

    return errors


_BACKEND_ENABLE = frozenset(
    {
        "enable-cpu",
        "enable-metal",
        "enable-cuda",
        "enable-rocm",
        "enable-vulkan",
        "enable-webgpu",
        "enable-debug",
        "enable-bench",
    }
)


def check_cli_flags_in_readme() -> list[str]:
    """Every cli_specs long flag must appear in the README CLI Options block."""
    main = (ROOT / "src" / "main.zig").read_text(encoding="utf-8", errors="replace")
    specs = re.search(
        r"const cli_specs = \[_\]cli_mod\.ArgSpec\{(.*?)^};",
        main,
        re.S | re.M,
    )
    if not specs:
        return ["src/main.zig: could not find cli_specs array"]
    flags = re.findall(r'\.long = "([^"]+)"', specs.group(1))
    if not flags:
        return ["src/main.zig: cli_specs has no .long flags"]

    readme = (ROOT / "README.md").read_text(encoding="utf-8", errors="replace")
    cli_block = re.search(r"## CLI Options\n\n```(?:[a-z]*)\n(.*?)```", readme, re.S)
    if not cli_block:
        return ["README.md: missing ## CLI Options fenced block"]
    block = cli_block.group(1)
    errors: list[str] = []
    for flag in flags:
        if f"--{flag}" not in block:
            errors.append(f"README.md CLI Options: missing --{flag} (declared in src/main.zig cli_specs)")
    return errors


def check_http_routes_documented() -> list[str]:
    """Every route in `known_endpoints` must be named in docs/API.md.

    `known_endpoints` is the server's route table (auth policy, `Allow`
    header, Anthropic-envelope routing all key off it), so a route added
    there is public API whether or not anyone documents it. `/social-card.png`
    shipped documented only because a later pass remembered; gating the
    table against the API doc makes the next route document itself in the
    same change or fail here. The root `/` is named by backticked `GET /`
    style prose, so match it as a whole token rather than a substring.
    """
    server = (ROOT / "src" / "server" / "server.zig").read_text(encoding="utf-8", errors="replace")
    table = re.search(r"const known_endpoints = \[_\]KnownEndpoint\{(.*?)^};", server, re.S | re.M)
    if not table:
        return ["src/server/server.zig: could not find known_endpoints table"]
    paths = re.findall(r'\.path = "([^"]+)"', table.group(1))
    if not paths:
        return ["src/server/server.zig: known_endpoints table has no .path entries"]

    api = (ROOT / "docs" / "API.md").read_text(encoding="utf-8", errors="replace")
    errors: list[str] = []
    for path in paths:
        mentioned = path in api if path != "/" else re.search(r"`(?:GET|POST) /`", api) is not None or " `GET /`" in api
        if not mentioned:
            errors.append(f"docs/API.md: missing route {path} (declared in src/server/server.zig known_endpoints)")
    return errors


def check_model_enable_flags() -> list[str]:
    """Model -Denable-* flags must be documented and passable through Docker."""
    build = (ROOT / "build.zig").read_text(encoding="utf-8", errors="replace")
    all_enable = re.findall(r'b\.option\(bool, "(enable-[^"]+)"', build)
    models = [name for name in all_enable if name not in _BACKEND_ENABLE]
    if not models:
        return ["build.zig: no model enable-* options found"]

    readme = (ROOT / "README.md").read_text(encoding="utf-8", errors="replace")
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8", errors="replace")
    errors: list[str] = []
    for name in models:
        if f"`{name}`" not in readme:
            errors.append(f"README.md: missing build option `{name}`")
        zig_flag = f"-D{name}="
        if zig_flag not in dockerfile:
            errors.append(f"Dockerfile: missing {zig_flag} (model defaults on; image/compose cannot disable it)")
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8", errors="replace")
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8", errors="replace")
    # Local Compose / CI docker-build / README "minimal" claim "CPU + Gemma4
    # only"; every other model ENABLE_* must be turned off there or the image
    # silently compiles it in (Dockerfile ARG defaults are true), and Gemma4
    # itself must stay on or the "single model" image ships no model at all
    # and every load fails at initFromArch (unreachable on the void type).
    kept_model = "ENABLE_GEMMA4"
    skip_compose = {
        "ENABLE_CPU",
        "ENABLE_METAL",
        "ENABLE_VULKAN",
        "ENABLE_CUDA",
        "ENABLE_ROCM",
        "ENABLE_WEBGPU",
        "ENABLE_DEBUG",
        "ENABLE_BENCH",
        kept_model,
    }
    for arg in re.findall(r"^ARG (ENABLE_[A-Z0-9_]+)=", dockerfile, re.M):
        if arg in skip_compose:
            continue
        if f"{arg}:" not in compose:
            errors.append(
                f"docker-compose.yml: missing {arg} (Dockerfile ARG; "
                "Gemma4-only image would compile it in at the Zig default)"
            )
        if f"{arg}=false" not in ci:
            errors.append(
                f".github/workflows/ci.yml: missing {arg}=false "
                "(docker-build is 'single model'; Dockerfile ARG defaults on)"
            )
        if f"{arg}=false" not in readme:
            errors.append(f"README.md: missing --build-arg {arg}=false (Minimal build: single model + CPU only)")
    if not re.search(rf'^\s*{kept_model}:\s*"true"', compose, re.M):
        errors.append(
            f'docker-compose.yml: {kept_model} must be "true" '
            "(minimal image keeps Gemma4; off ships an image that loads no model)"
        )
    if f"{kept_model}=true" not in ci:
        errors.append(
            f".github/workflows/ci.yml: missing {kept_model}=true "
            "(docker-build is 'single model'; off ships an image that loads no model)"
        )
    if f"--build-arg {kept_model}=true" not in readme:
        errors.append(f"README.md: missing --build-arg {kept_model}=true (Minimal build: single model + CPU only)")
    return errors


def check_debian_snapshot_pin() -> list[str]:
    """FROM bookworm-YYYYMMDD-slim, DEBIAN_SNAPSHOT, and SOURCE_DATE_EPOCH share a day."""
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8", errors="replace")
    days = re.findall(r"debian:bookworm-(\d{8})-slim", text)
    snaps = re.findall(r"DEBIAN_SNAPSHOT=(\d{8})T", text)
    epoch_m = re.search(r"^ARG SOURCE_DATE_EPOCH=(\d+)", text, re.M)
    if not days:
        return ["Dockerfile: missing debian:bookworm-YYYYMMDD-slim FROM tag"]
    if not snaps:
        return ["Dockerfile: missing DEBIAN_SNAPSHOT=YYYYMMDDT... ARG"]
    if not epoch_m:
        return ["Dockerfile: missing ARG SOURCE_DATE_EPOCH"]
    from_day = days[0]
    errors: list[str] = []
    if any(d != from_day for d in days) or any(s != from_day for s in snaps):
        errors.append(f"Dockerfile: debian FROM days {days} and DEBIAN_SNAPSHOT days {snaps} must all equal {from_day}")
    expected = int(datetime.strptime(from_day, "%Y%m%d").replace(tzinfo=UTC).timestamp())
    got = int(epoch_m.group(1))
    if got != expected:
        errors.append(f"Dockerfile: SOURCE_DATE_EPOCH {got} != midnight UTC of {from_day} ({expected})")
    epochs = re.findall(r"SOURCE_DATE_EPOCH=(\d+)", text)
    if epochs and any(e != str(got) for e in epochs):
        errors.append(f"Dockerfile: SOURCE_DATE_EPOCH values disagree: {epochs} (expected {got})")
    return errors


def check_docker_packaging() -> list[str]:
    """OCI license, LICENSE shipment, and HOME in the image.

    The Debian snapshot pin is checked by check_debian_snapshot_pin().
    """
    errors: list[str] = []
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8", errors="replace")
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8", errors="replace")

    if 'org.opencontainers.image.licenses="GPL-3.0-or-later"' not in dockerfile:
        errors.append('Dockerfile: OCI licenses label must be "GPL-3.0-or-later" (LICENSE is GPLv3 or later)')
    if "LICENSE /usr/share/doc/agave/copyright" not in dockerfile:
        errors.append("Dockerfile: must COPY LICENSE to /usr/share/doc/agave/copyright")
    build = (ROOT / "build.zig").read_text(encoding="utf-8", errors="replace")
    for want in (
        'b.installFile("LICENSE", "share/doc/agave/copyright")',
        'b.installFile("THIRD_PARTY_NOTICES.md", "share/doc/agave/third-party-notices.md")',
        'b.installFile("man/agave.1", "share/man/man1/agave.1")',
        '"share/agave/version"',
        'b.installFile("scripts/systemd/agave.service", "lib/systemd/system/agave.service")',
        (
            'b.installFile("scripts/systemd/agave-conv-store-backup.service", '
            '"lib/systemd/system/agave-conv-store-backup.service")'
        ),
        (
            'b.installFile("scripts/systemd/agave-conv-store-backup.timer", '
            '"lib/systemd/system/agave-conv-store-backup.timer")'
        ),
        (
            'b.installFile("scripts/systemd/agave-backup-alert@.service", '
            '"lib/systemd/system/agave-backup-alert@.service")'
        ),
    ):
        if want not in build:
            errors.append(f"build.zig: prefix install must ship {want}")
    man_page = (ROOT / "man" / "agave.1").read_text(encoding="utf-8", errors="replace")
    if "<install-prefix>/share/doc/agave/copyright" not in man_page:
        errors.append(
            "man/agave.1: COPYRIGHT must name <install-prefix>/share/doc/agave/copyright "
            "(a bare /usr/share/... path is wrong for --prefix installs)"
        )
    if "HOME=/home/agave" not in dockerfile:
        errors.append("Dockerfile: must set ENV HOME=/home/agave for non-Docker OCI runtimes")
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8", errors="replace")
    if "HOME: /home/agave" not in compose:
        errors.append("docker-compose.yml: must set HOME: /home/agave (same as the image ENV)")

    for i, raw in enumerate(dockerignore.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if line in {"LICENSE", "/LICENSE", "**/LICENSE"}:
            errors.append(f".dockerignore:{i}: excludes LICENSE (runtime image must ship the GPL notice)")

    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8", errors="replace")
    if "(at your option) any later version" not in license_text:
        errors.append("LICENSE: expected GPL-3.0-or-later wording ('(at your option) any later version')")

    return errors


def check_bun_pin() -> list[str]:
    """package.json packageManager, engines.bun, and CI lint-web must agree."""
    errors: list[str] = []
    pkg = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))
    pm = pkg.get("packageManager", "")
    m = re.fullmatch(r"bun@([0-9]+\.[0-9]+\.[0-9]+)", str(pm))
    if not m:
        return ["package.json: packageManager must be bun@X.Y.Z"]
    ver = m.group(1)
    engines = (pkg.get("engines") or {}).get("bun")
    if engines != ver:
        errors.append(f"package.json: engines.bun ({engines!r}) must equal packageManager bun@{ver}")
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8", errors="replace")
    if f'bun-version: "{ver}"' not in ci:
        errors.append(f'.github/workflows/ci.yml: bun-version must be "{ver}" (package.json packageManager)')
    return errors


def check_cuda_sm_default() -> list[str]:
    """Bare `zig build ptx` must match CI kernel-artifacts (committed PTX SM)."""
    build = (ROOT / "build.zig").read_text(encoding="utf-8", errors="replace")
    m = re.search(
        r'b\.option\(CudaSm, "cuda-sm", "CUDA SM target \(default: (sm_\d+)\)"\) orelse \.(sm_\d+)',
        build,
    )
    if not m:
        return ["build.zig: could not parse cuda-sm default"]
    if m.group(1) != m.group(2):
        return [f"build.zig: cuda-sm option text default {m.group(1)} != orelse .{m.group(2)}"]
    default = m.group(1)
    errors: list[str] = []
    script = (ROOT / "scripts" / "check-shader-artifacts.sh").read_text(encoding="utf-8", errors="replace")
    if f"zig build ptx -Dcuda-sm={default}" not in script:
        errors.append(
            f"scripts/check-shader-artifacts.sh: PTX rebuild must use -Dcuda-sm={default} "
            "(same as build.zig default so `zig build ptx` matches CI)"
        )
    readme = (ROOT / "README.md").read_text(encoding="utf-8", errors="replace")
    if not re.search(
        rf"`cuda-sm`\s*\|\s*enum\s*\|\s*{re.escape(default)}\s*\|",
        readme,
    ):
        errors.append(f"README.md: cuda-sm default column must be {default}")
    if '@embedFile(".zigversion")' not in build:
        errors.append("build.zig: must embed .zigversion and refuse a mismatched compiler")
    return errors


def check_ci_runner_pins() -> list[str]:
    """GitHub Actions must not use floating *-latest runner tags, and every
    workflow YAML must at least parse.

    No YAML analyzer ran on .github/workflows/*.yml, .github/actions/**,
    .github/dependabot.yml or docker-compose.yml: a syntax error there
    surfaced only when GitHub rejected the workflow or the docker-build
    job reached `docker compose config`. PyYAML is not a declared
    dependency (the PEP 723 header pins none, and check-docs must run
    under a bare python3), so this is a structural scan, not a full
    parse: tab indentation, duplicate top-level keys, and unbalanced
    flow collection brackets outside quotes/comments. It catches the
    defects a hand edit actually makes here; it does not try to be a
    YAML parser.
    """
    errors: list[str] = []
    workflows = ROOT / ".github" / "workflows"
    if not workflows.is_dir():
        return [".github/workflows: missing"]
    yaml_files = sorted(workflows.glob("*.yml"))
    yaml_files += sorted((ROOT / ".github" / "actions").rglob("*.yml"))
    yaml_files += sorted((ROOT / ".github").glob("dependabot.yml"))
    yaml_files.append(ROOT / "docker-compose.yml")
    for path in yaml_files:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        rel = path.relative_to(ROOT)
        seen_keys: dict[str, int] = {}
        depth = 0
        for i, line in enumerate(text.splitlines(), 1):
            if "\t" in line[: len(line) - len(line.lstrip())]:
                errors.append(f"{rel}:{i}: tab indentation (YAML forbids it)")
            stripped = line.split("#", 1)[0]
            if re.search(r"\b(ubuntu|macos|windows)-latest\b", stripped):
                errors.append(f"{rel}:{i}: floating runner tag (pin ubuntu-24.04 / macos-15)")
            # Duplicate top-level key: `on:` twice, or a second `jobs:`.
            # Indented keys repeat legitimately (every job has `name:`).
            m = re.match(r"^([A-Za-z_-]+):(\s|$)", line)
            if m:
                key = m.group(1)
                if key in seen_keys:
                    errors.append(f"{rel}:{i}: duplicate top-level key {key!r} (first at line {seen_keys[key]})")
                else:
                    seen_keys[key] = i
            # Flow brackets outside quotes: a missing `]` in a `needs:` list
            # is the classic hand-edit break. Strip quoted spans first so a
            # bracket in a string does not count.
            scrubbed = re.sub(r"'(?:[^']|'')*'|\"(?:\\.|[^\"\\])*\"", "", stripped)
            for ch in scrubbed:
                if ch in "[{":
                    depth += 1
                elif ch in "]}":
                    depth -= 1
                    if depth < 0:
                        errors.append(f"{rel}:{i}: unbalanced flow bracket (extra {ch!r})")
                        depth = 0
        if depth != 0:
            errors.append(f"{rel}: unbalanced flow brackets across file (depth {depth}; a `[` or `{{` never closed)")
    return errors


# Repo-relative inputs the docs-check workflow must trigger on: everything
# below is read by a check in this file or by the third-party notices gate
# this workflow also runs, so a path filter that omits one means those checks
# never run on the PR that changed the file.
#
# bun.lock is read by scripts/check-third-party-notices.py (the gate the
# docs-check job runs alongside this script), not by this file: a lock-only
# dependency bump changed the shipped bundle's package versions without
# triggering either gate, since ci.yml ignores markdown and the notices
# change rides along only in fmt-check. The workflow and action files are
# inputs because check_ci_runner_pins scans every workflow and
# check_docs_workflow_paths reads docs-check.yml itself, so editing
# golden_tests.yml to a floating runner tag, or docs-check.yml to drop a
# path, was the one edit this gate could not see.
#
# The glob entries below name reads that are not single files, so the
# workflow paths must carry the same glob or the covered() test passes on a
# literal that never fires:
# - "**/*.md" : check_em_dashes rglobs every markdown file outside SKIP_DIRS
#   except vendor, so an em dash in tools/README.md or benchmarks/README.md
#   was only checked when some other docs-path file changed in the same push.
# - "scripts/*.py", "tools/*.py", "tests/*.py" (as directory globs in the
#   workflow): pep723_requirements rglobs those trees for a `# /// script`
#   header, so adding fonttools to scripts/perf-gate.py changed the inline
#   inventory without triggering the notices gate.
# - "research/**/*.py", "tools/**/*.py", "tests/**/*.py": the same rglob is
#   recursive, so research/gemma3_ref.py, tools/dir-steering/*.py and
#   tests/golden/*.py carried headers `scripts/*.py` never matched.
# - "web/**/*.ts", "src/**/*.ts" (and .tsx/.mjs/.js): global_bun_requirements
#   scans web/ and src/ recursively for `bun add -g`; a line there changed the
#   inline inventory without triggering the notices gate.
# - check_doc_line_refs reads every `src/...:line` target cited from
#   SECURITY.md and docs/THREAT_MODEL.md (40 files today) for existence and
#   line count: shrinking src/server/server.zig past its cited line was
#   invisible to docs-check on that PR. "src/**" and "web/**" below cover the
#   whole cited set, not only the instances listed.
# - check_diagram_counts counts docs/diagrams/<stem>/*.png against tutorial
#   mermaid blocks: deleting a diagram PNG was invisible outside docs/**.
# - docs/brand/README.md links scripts/build-brand.ts (check_links resolves
#   it), and check_links resolves every non-md link target in docs/, so a
#   deleted or renamed target file must trigger this gate. The filter carries
#   the whole "scripts/**" tree now (both triggers): per-extension globs
#   alone left other extensions uncovered, and check_links targets are not
#   extension-bound (a linked scripts/ target with another extension stayed
#   invisible until its glob was added). The whole-tree entry is pinned by
#   the scripts/conv-store-backup.sh and scripts/systemd/* instances below,
#   not by extension instances alone.
# - "docs/*.mjs" etc: global_bun_requirements scans docs/, scripts/, tools/,
#   web/, src/ for `bun add -g` lines; docs/render-diagrams.mjs is covered by
#   docs/** but a new such line in scripts/ was not.
# - "tools/**" (whole tree, both triggers): check_links resolves link targets
#   into tools/ (docs pages cite tools/dir-steering and friends), the notices
#   gate rglobs tools/ for PEP 723 headers, manual README pins and bun-add
#   lines, and its markdown rides the "**/*.md" glob. The filter carried the
#   whole tree on both triggers but named it only beside the markdown-era
#   entries, so nothing pinned tools/ code (tools/oxlint rules ship in the
#   lint-web config) against a future narrowing to the .py globs alone.
# - "tests/**" (whole tree, both triggers): LINE_REF_RE admits tests/ targets
#   from SECURITY.md and docs/THREAT_MODEL.md, and the notices gate rglobs
#   tests/ for PEP 723 headers and manual pins. The filter carried only
#   "tests/*.py"/"tests/**/*.py", so deleting tests/sdpa_oracle.zig, which a
#   THREAT_MODEL citation resolves against, ran no docs check.
# - "benchmarks/**", "man/**": check_links resolves docs targets into
#   benchmarks/ (docs/BENCHMARKS.md cites benchmarks/README.md), and
#   check_docker_packaging pins build.zig's "man/agave.1" install line, whose
#   source file the filter did not cover at all.
# - ".github/workflows/**" (whole tree): check_ci_runner_pins scans every
#   *.yml under workflows/, so a new workflow file on a floating runner tag
#   was the one edit this gate could not see; the filter named the three
#   files that existed.
# - "vendor/react/package.json", "vendor/react-dom/package.json": the shim
#   manifests production_closure follows via local_package; a dependency
#   added there changes the shipped closure.
# - ".github/actions/setup-zig/action.yml": check_ci_runner_pins scans only
#   workflows, but this composite action is part of the gate configuration
#   (it reads .zigversion itself); ci.yml path-ignored markdown does not
#   cover it either, and a broken setup would otherwise only fail a full
#   push run rather than the docs PR that touched it.
# - ".github/dependabot.yml": check_ci_runner_pins also scans it (tab
#   indentation, duplicate top-level keys, unbalanced flow brackets), so
#   a dependabot edit breaking that scan ran no docs check until some
#   other covered path changed in the same push.
# The workflow must list every glob below verbatim (or a wider pattern that
# covered() accepts); keep the two lists in step when a check learns a read.
DOCS_CHECK_PATH_INPUTS = (
    "README.md",
    "CHANGELOG.md",
    "SECURITY.md",
    "AGENTS.md",
    "LICENSE",
    "build.zig",
    "build.zig.zon",
    ".zigversion",
    "Dockerfile",
    ".dockerignore",
    "docker-compose.yml",
    "package.json",
    "src/main.zig",
    "src/backend/metal.zig",
    "src/backend/cuda.zig",
    "src/backend/rocm.zig",
    "src/backend/vulkan.zig",
    "scripts/check-docs.py",
    "scripts/test_check_docs.py",
    "scripts/check-third-party-notices.py",
    "scripts/test_check_third_party_notices.py",
    "scripts/brand-glyphs.py",
    "THIRD_PARTY_NOTICES.md",
    "scripts/check-shader-artifacts.sh",
    # check_docker_packaging verifies these three prefix paths; the unit
    # contents themselves are not read, but a rename under scripts/systemd/
    # would leave build.zig pointing at a missing file.
    "scripts/systemd/agave.service",
    "scripts/systemd/agave-conv-store-backup.service",
    "scripts/systemd/agave-conv-store-backup.timer",
    "scripts/systemd/agave-backup-alert@.service",
    "bun.lock",
    ".github/workflows/ci.yml",
    ".github/workflows/docs-check.yml",
    ".github/workflows/golden_tests.yml",
    ".github/workflows/new-workflow.yml",
    ".github/actions/setup-zig/action.yml",
    ".github/dependabot.yml",
    "vendor/react/package.json",
    "vendor/react-dom/package.json",
    "docs/render-diagrams.mjs",
    # Glob reads: listed as representative instances so covered() checks the
    # workflow carries a pattern that matches the whole read set. The
    # workflow entries are the globs themselves; covered() expands `**` and
    # `/*` but not a trailing `/**` on a file, so instances are used here.
    "tools/README.md",
    "tools/oxlint/anti-slop/rules/no-chained-type-assertions.ts",
    "scripts/perf-gate.py",
    "scripts/xctrace_report.py",
    # check_doc_line_refs targets (SECURITY.md, docs/THREAT_MODEL.md):
    # instances spanning each tree/extension class the regex admits, so the
    # workflow's "src/**"/"web/**" patterns are pinned, not only the class.
    "src/calibrate.zig",
    "src/server/server.zig",
    "src/web/chat/markdown.ts",
    "web/agave.ts",
    "scripts/conv-store-backup.sh",
    "scripts/build-brand.ts",
    # Non-code scripts/ reads: the systemd unit contents are pinned by
    # check_docker_packaging's build.zig install lines, and check_links
    # resolves docs targets under scripts/ regardless of extension. These
    # instances pin the whole scripts tree, not only per-extension globs.
    "scripts/systemd/agave.service",
    "scripts/systemd/agave-backup-alert@.service",
    # tests/ line-ref targets (LINE_REF_RE admits tests/...:(line) citations):
    # a zig instance pins "tests/**", not only the .py globs.
    "tests/sdpa_oracle.zig",
    # check_links targets already under the trees above: instances pinning
    # "benchmarks/**" and "man/**" (man/agave.1 is build.zig's install source;
    # benchmarks/README.md is cited from docs/BENCHMARKS.md).
    "benchmarks/baselines.json",
    "man/agave.1",
    # _check_sbom_product_version reads the committed SBOM product stamp.
    "sbom.cdx.json",
    # pep723_requirements rglobs recursively: nested instances.
    "research/gemma3_ref.py",
    "tools/dir-steering/build_direction.py",
    "tests/golden/verify_output.py",
    # check_diagram_counts reads docs/diagrams/<stem>/*.png counts.
    "docs/diagrams/00-getting-started/diagram-01.png",
)


def check_docs_workflow_paths() -> list[str]:
    """docs-check.yml must trigger on every file this script reads.

    The workflow filters on `paths:`, so a check whose input is missing from
    that list never runs: package.json can change the bun pin or
    scripts/check-shader-artifacts.sh the -Dcuda-sm default, and docs-check
    stays silent on the PR that made the change.
    """
    workflow = ROOT / ".github" / "workflows" / "docs-check.yml"
    if not workflow.is_file():
        return [".github/workflows/docs-check.yml: missing"]
    text = workflow.read_text(encoding="utf-8", errors="replace")
    all_patterns = re.findall(r"^\s+- '([^']+)'$", text, re.M)
    if not all_patterns:
        return [".github/workflows/docs-check.yml: no path filters found"]

    # Each trigger filters independently: a path carried only on push (the
    # old "tools/**" markdown-era pattern) still never runs this gate on a
    # pull_request that touches it, so coverage must hold per trigger, not
    # in the union. Sections run to the next top-level key.
    trigger_patterns: list[tuple[str, list[str]]] = []
    for trigger in ("push", "pull_request"):
        marker = re.search(rf"^  {trigger}:\n", text, re.M)
        if marker is None:
            continue
        rest = text[marker.end() :]
        nxt = re.search(r"^  \S", rest, re.M)
        section = rest[: nxt.start()] if nxt else rest
        pats = re.findall(r"^\s+- '([^']+)'$", section, re.M)
        if pats:
            trigger_patterns.append((trigger, pats))
    if not trigger_patterns:
        trigger_patterns = [("push", all_patterns)]

    def covered(rel: str, patterns: list[str]) -> bool:
        for pat in patterns:
            if pat.startswith("**/"):
                # `**/*.md` matches at any depth, the form ci.yml uses to
                # ignore markdown. Without this branch a workflow carrying
                # that pattern still reports every markdown input uncovered.
                if fnmatch.fnmatch(rel.rpartition("/")[2], pat[3:]):
                    return True
            elif pat.endswith("/**"):
                if rel.startswith(pat[:-2]):
                    return True
            elif pat.endswith("/*") or ("*" in pat.rpartition("/")[2] and "/" in pat):
                # GitHub path filters: `*` matches within one path segment and
                # never crosses `/`, which fnmatch's `*` does. Compare the
                # directory part with the pattern's, and the last segment on
                # its own, so a `*` cannot swallow a `/`. Covers `scripts/*`
                # and `scripts/*.py` alike.
                dir_pattern, _, file_pattern = pat.rpartition("/")
                dir_actual, _, name = rel.rpartition("/")
                if (
                    (dir_pattern == dir_actual or fnmatch.fnmatch(dir_actual, dir_pattern))
                    and name
                    and fnmatch.fnmatch(name, file_pattern)
                ):
                    return True
            elif pat == rel:
                return True
        return False

    return [
        f".github/workflows/docs-check.yml: {trigger} paths filter does not cover {rel} "
        "(this script reads it, so its checks would not run on that PR)"
        for rel in DOCS_CHECK_PATH_INPUTS
        for trigger, patterns in trigger_patterns
        if not covered(rel, patterns)
    ]


# Trees the fmt-check readers in ci.yml rglob/grep for markdown install
# pins: check-pins.sh greps research/docs/tools/tests/scripts markdown
# for uv/brew/git-clone lines, and check-third-party-notices.py /
# generate-sbom.py rglob the same five trees. ci.yml ignores all other
# markdown, so each tree needs a re-inclusion after its ignore patterns,
# on push and on pull_request, or a floating pin in a new setup doc
# passes CI green while failing locally. Instances (not the trees)
# because covered() above expands `**/` and a trailing `/**` only.
CI_MANUAL_PIN_MD_INPUTS = (
    "docs/DS4_BENCHMARK.md",
    "docs/new-doc.md",
    "research/kernels/README.md",
    "research/kernels/tilelang/README.md",
    "tools/README.md",
    "tools/new-tool/README.md",
    "tests/rocm_hsaco_repro.md",
    "tests/new-note.md",
    "scripts/new-note.md",
)


def check_ci_workflow_paths() -> list[str]:
    """ci.yml must not paths-ignore markdown the fmt-check readers read.

    ci.yml runs on paths-ignore, so a covered-by-ignore input never
    creates a run at all. The negations must re-include each scanned
    tree (last-match-wins), per trigger, the same way
    check_docs_workflow_paths pins docs-check.yml's `paths:` list.
    """
    workflow = ROOT / ".github" / "workflows" / "ci.yml"
    if not workflow.is_file():
        return [".github/workflows/ci.yml: missing"]
    text = workflow.read_text(encoding="utf-8", errors="replace")

    def ignored(rel: str, patterns: list[str]) -> bool:
        state = False
        for pat in patterns:
            neg = pat.startswith("!")
            body = pat[1:] if neg else pat
            matched = False
            if body.startswith("**/"):
                matched = fnmatch.fnmatch(rel.rpartition("/")[2], body[3:])
            elif body.endswith("/**"):
                matched = rel.startswith(body[:-2])
            elif body.endswith("/*.md") or ("/" in body and "*" in body):
                matched = fnmatch.fnmatch(rel, body)
                # fnmatch `*` crosses `/`; a `**` segment does not need
                # the special case here because the tree negations above
                # are the forms ci.yml carries.
                if "/**/" in body:
                    head, tail = body.split("/**/", 1)
                    matched = rel.startswith(head + "/") and fnmatch.fnmatch(
                        rel.rpartition("/")[2], tail
                    )
            else:
                matched = pat == rel or body == rel
            if matched:
                state = not neg
        return state

    errors: list[str] = []
    for trigger in ("push", "pull_request"):
        marker = re.search(rf"^  {trigger}:\n", text, re.M)
        if marker is None:
            continue
        rest = text[marker.end() :]
        nxt = re.search(r"^  \S", rest, re.M)
        section = rest[: nxt.start()] if nxt else rest
        pats = re.findall(r"^\s+- '([^']+)'$", section, re.M)
        if not pats:
            continue
        errors.extend(
            f".github/workflows/ci.yml: {trigger} paths-ignore covers {rel} "
            "(fmt-check readers grep it for install pins, so its checks would not run)"
            for rel in CI_MANUAL_PIN_MD_INPUTS
            if ignored(rel, pats)
        )
    return errors


def main() -> int:
    errors: list[str] = []
    errors.extend(check_links())
    errors.extend(check_em_dashes())
    errors.extend(check_doc_line_refs())
    errors.extend(check_diagram_counts())
    errors.extend(check_kernel_constants())
    errors.extend(check_version_consistency())
    errors.extend(check_cli_flags_in_readme())
    errors.extend(check_http_routes_documented())
    errors.extend(check_model_enable_flags())
    errors.extend(check_debian_snapshot_pin())
    errors.extend(check_docker_packaging())
    errors.extend(check_ci_runner_pins())
    errors.extend(check_docs_workflow_paths())
    errors.extend(check_ci_workflow_paths())
    errors.extend(check_bun_pin())
    errors.extend(check_cuda_sm_default())
    if errors:
        print(f"check-docs: {len(errors)} issue(s)")
        for e in errors:
            print(f"  {e}")
        return 1
    print("check-docs: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
