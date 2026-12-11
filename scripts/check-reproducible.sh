#!/usr/bin/env bash
# check-reproducible.sh, build the same source twice and require the two
# `agave` binaries to be byte-identical.
#
# The build already strips ReleaseFast, so nothing in the shipped binary
# should depend on where or when it was built. That is a claim, not a
# measurement, and a claim nobody checks stops being true the first time an
# `@src().file`, a panic message carrying an absolute path, or a build_runner
# path slips into a release artifact. The two builds here differ in every axis
# a leak would use:
#
#   source directory   a copy under a shorter, differently named path
#   install prefix     --prefix, into a different scratch dir
#   local cache dir    --cache-dir, so nothing is shared through zig-out
#   global cache dir   ZIG_GLOBAL_CACHE_DIR, so build B cannot relink
#                      build A's objects out of ~/.cache/zig
#   SOURCE_DATE_EPOCH  a different value
#   TZ / LC_ALL        a different timezone and locale
#
# Each build gets its own --cache-dir and ZIG_GLOBAL_CACHE_DIR under $SCRATCH,
# so neither reuses the other's (or the developer's ~/.cache/zig) objects.
# Sharing the global cache made build B a relink of build A's objects, so
# codegen nondeterminism from a cold cache (uninitialized memory, hash-seed
# iteration) passed silently while path/time/locale leaks still failed.
#
# The flags are the CPU-only, one-model set CI's docker-build job ships
# (Gemma4 on, every other model off, qwen4exp off included), so the gate
# measures the binary that ships and fits a normal CI budget.
# scripts/check-pins.sh fails if this list and ci.yml's build-args diverge.
# Artifacts that are conditionally @embedFile'd
# away by those flags are covered by their own rebuild-and-compare gates
# (scripts/check-shader-artifacts.sh, scripts/check-web-artifacts.sh).
#
# Exit 0 when the two binaries are identical, 1 on drift.
# Usage: scripts/check-reproducible.sh
set -euo pipefail
export LC_ALL=C TZ=UTC

# Build B copies only tracked, committed files (`git ls-files` below),
# so an uncommitted edit or untracked file is never in B: comparing a
# dirty tree against that copy measures the edit, not nondeterminism.
# Refuse a dirty tree up front (AGAVE_REPRO_ALLOW_DIRTY=1 overrides for
# a scratch diagnosis only), naming the offending paths, rather than
# reporting the edit as path/epoch leak drift.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Fail fast on a dirty tree: build A reads the working tree, build B
# reads only committed files, so any diff would be the edit itself.
if [[ "${AGAVE_REPRO_ALLOW_DIRTY:-}" != "1" ]]; then
    dirty_files="$(git -C "$ROOT" status --porcelain --untracked-files=all 2>/dev/null || true)"
    if [[ -n "$dirty_files" ]]; then
        echo "error: working tree is dirty; the reproducibility gate compares committed sources only (build B copies git ls-files)" >&2
        printf '%s\n' "$dirty_files" >&2
        echo "error: commit or stash the changes, or rerun with AGAVE_REPRO_ALLOW_DIRTY=1 for a scratch diagnosis" >&2
        exit 1
    fi
fi

if ! command -v zig >/dev/null 2>&1; then
    echo "check-reproducible: zig not on PATH. Install $(tr -d '[:space:]' < "$ROOT/.zigversion") from https://ziglang.org/download/." >&2
    exit 1
fi

# The build refuses a Zig that is not the .zigversion pin, so report the pin
# before a long build fails for that reason at the end.
ZIG_VERSION="$(tr -d '[:space:]' < "$ROOT/.zigversion")"
echo "== Zig $ZIG_VERSION, $(zig version) on PATH"

# Same as `zig build` for a host binary, minus the GPU backends and the model
# architectures, so the gate runs in minutes rather than tens of minutes.
BUILD_FLAGS=(
    -Denable-cuda=false
    -Denable-rocm=false
    -Denable-metal=false
    -Denable-vulkan=false
    -Denable-webgpu=false
    -Denable-debug=false
    -Denable-bench=false
    -Denable-qwen35=false
    -Denable-qwen4exp=false
    -Denable-qwen4-exp=false
    -Denable-gemma4=true
    -Denable-diffusion-gemma=false
    -Denable-deepseek4=false
    -Denable-llama4=false
    -Denable-dflash2=false
)

SCRATCH="$(mktemp -d)"
trap 'rm -rf "$SCRATCH"' EXIT

# A copy at a different path is the only way the build root, and therefore
# every relative path the compiler bakes in, can differ between the two runs.
# .git, the caches and zig-out are build state, not source; node_modules is
# TypeScript tooling that no Zig artifact reads. .agave-cache (the host-path
# AGAVE_CACHE_DIR: Hub blobs and the conversation store) and .venv are
# gitignored local state that no build reads: copying them would put the whole
# download cache and the plaintext conversation history in a temp tree.
SRC_B="$SCRATCH/src"
mkdir -p "$SRC_B"
# Top-level entries are listed instead of excluded: bsdtar (macOS) matches
# `--exclude=./models` against `./src/models` as well, so the exclude form
# silently dropped every model source and the copy failed to build. Naming the
# roots to copy is anchored on both bsdtar and GNU tar.
# .git/ and .agave-cache/ are also skipped: they hold the full history and
# the plaintext conversation store. A plain `cp -r`-style copy of build B's
# tree is state a previous build left behind (zig-out, caches, scratch
# outputs), so name only the inputs a build reads: the tracked sources. That
# keeps a developer-local file from changing build B, and keeps the gate a
# test of the checked-in tree rather than of whatever else is in the root.
copy_roots=()
while IFS= read -r entry || [[ -n "$entry" ]]; do
    case "$entry" in
        "") continue ;;
        -*)
            echo "error: refusing to copy build root entry with a leading dash: $entry" >&2
            exit 1
            ;;
    esac
    copy_roots+=("$entry")
done < <(git -C "$ROOT" ls-files 2>/dev/null)
if [[ "${#copy_roots[@]}" -eq 0 ]]; then
    echo "error: git ls-files returned no tracked files under $ROOT; refusing to build B from a copy that may not match the source" >&2
    exit 1
fi
tar -C "$ROOT" -cf - -- "${copy_roots[@]}" | tar -C "$SRC_B" -xf -

echo "== Build A: $ROOT"
SOURCE_DATE_EPOCH=1600000000 TZ=UTC LC_ALL=C ZIG_GLOBAL_CACHE_DIR="$SCRATCH/global-a" \
    zig build --build-file "$ROOT/build.zig" --cache-dir "$SCRATCH/cache-a" \
    --prefix "$SCRATCH/out-a" "${BUILD_FLAGS[@]}"

echo "== Build B: $SRC_B (different path, SOURCE_DATE_EPOCH=1700000000, TZ=Asia/Tokyo, LC_ALL=en_US.UTF-8)"
SOURCE_DATE_EPOCH=1700000000 TZ=Asia/Tokyo LC_ALL=en_US.UTF-8 ZIG_GLOBAL_CACHE_DIR="$SCRATCH/global-b" \
    zig build --build-file "$SRC_B/build.zig" --cache-dir "$SCRATCH/cache-b" \
    --prefix "$SCRATCH/out-b" "${BUILD_FLAGS[@]}"

A="$SCRATCH/out-a/bin/agave"
B="$SCRATCH/out-b/bin/agave"
for bin in "$A" "$B"; do
    if [[ ! -f "$bin" ]]; then
        echo "check-reproducible: $bin was not produced" >&2
        exit 1
    fi
done

# macOS ships no coreutils sha256sum; shasum is the same tool by another name.
# Without the fallback the gate died on the last line, after both builds, with
# a bare "command not found" instead of a verdict.
if command -v sha256sum >/dev/null 2>&1; then
    sha_cmd=(sha256sum)
elif command -v shasum >/dev/null 2>&1; then
    sha_cmd=(shasum -a 256)
else
    echo "check-reproducible: no sha256sum or shasum on PATH" >&2
    exit 1
fi

sha_a="$("${sha_cmd[@]}" "$A" | cut -d' ' -f1)"
sha_b="$("${sha_cmd[@]}" "$B" | cut -d' ' -f1)"
echo "A sha256 $sha_a"
echo "B sha256 $sha_b"

if [[ "$sha_a" != "$sha_b" ]]; then
    echo "error: two builds of the same source differ; the artifact carries build path, time, locale or install state." >&2
    if command -v diffoscope >/dev/null 2>&1; then
        diffoscope "$A" "$B" || true
    else
        echo "install diffoscope and rerun to see what differs" >&2
    fi
    exit 1
fi

echo "OK: byte-identical across a different source path, prefix, cache dir, epoch, timezone and locale"
