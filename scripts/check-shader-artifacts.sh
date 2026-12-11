#!/usr/bin/env bash
# check-shader-artifacts.sh, verify committed GPU kernel artifacts are fresh.
#
# The CUDA PTX (src/backend/kernels/cuda/*.ptx) and Vulkan SPIR-V
# (src/backend/kernels/vulkan/*.spv) binaries are generated artifacts checked
# into git and @embedFile'd into the binaries. They are NOT rebuilt by
# `zig build`, so editing a .zig/.comp kernel source silently leaves the
# committed artifact stale unless it is regenerated. This script rebuilds both
# artifact sets into a scratch dir and byte-compares them against the tree.
#
# Canonical regeneration commands:
#   CUDA PTX   zig build ptx -Dcuda-sm=sm_120     (see docs/KERNELS.md)
#              then copy zig-out/ptx/*.ptx to src/backend/kernels/cuda/
#   ROCm HSACO zig build amdgcn                    (needs ld.lld; see below)
#              then copy zig-out/rocm/kernels.hsaco to src/backend/kernels/rocm/
#   SPIR-V     glslangValidator -V --target-env vulkan1.1 foo.comp -o foo.spv
#
# Exit 0 when everything matches; exit 1 on drift or missing copies.
# Usage: scripts/check-shader-artifacts.sh [--ptx-only]
set -euo pipefail
export LC_ALL=C TZ=UTC

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA_DIR="$REPO_ROOT/src/backend/kernels/cuda"
VK_DIR="$REPO_ROOT/src/backend/kernels/vulkan"
PTX_ONLY=false
[[ "${1:-}" == "--ptx-only" ]] && PTX_ONLY=true

# Fail fast on a pin override (full runs only): checked here, before the
# PTX/ROCm legs spend minutes rebuilding, so a bad env fails in seconds
# with the override named. --ptx-only never reaches the SPIR-V leg.
if [[ "$PTX_ONLY" != "true" && -n "${GLSLANG_VERSION:-}" && "${GLSLANG_VERSION}" != "11" ]]; then
    echo "error: GLSLANG_VERSION=${GLSLANG_VERSION} overrides the pinned major 11; unset it (the pin lives in this script, bump it with the regenerated .spv set)" >&2
    exit 1
fi

SCRATCH="$(mktemp -d)"
trap 'rm -rf "$SCRATCH"' EXIT

drift=0

echo "== CUDA PTX (zig build ptx -Dcuda-sm=sm_120)"
if ! command -v zig >/dev/null 2>&1; then
    echo "error: zig not found in PATH (required to rebuild CUDA PTX)" >&2
    exit 1
fi
zig build ptx -Dcuda-sm=sm_120 --prefix "$SCRATCH/ptx-out"
shopt -s nullglob
ptx_built=("$SCRATCH"/ptx-out/ptx/*.ptx)
shopt -u nullglob
if [[ ${#ptx_built[@]} -eq 0 ]]; then
    echo "error: zig build ptx produced no .ptx files" >&2
    exit 1
fi
for gen in "${ptx_built[@]}"; do
    name="$(basename "$gen")"
    committed="$CUDA_DIR/$name"
    if [[ ! -f "$committed" ]]; then
        echo "MISSING committed copy: src/backend/kernels/cuda/$name"
        drift=$((drift + 1))
    elif ! cmp -s "$gen" "$committed"; then
        echo "STALE: src/backend/kernels/cuda/$name differs from fresh build"
        drift=$((drift + 1))
    fi
done
# Reverse direction: a committed .ptx the build no longer emits is orphaned
# (its .zig source or kernel_files entry was deleted, or it was committed by
# hand). Iterating only built files left drift at 0 for orphans, so a stale
# artifact shipped embedded-or-not while the gate reported clean. The one
# known orphan is allowlisted below (fused_ffn_q8_0_sm120.ptx, no source);
# allowlist it explicitly so removing it later is a deliberate deletion.
shopt -s nullglob
committed_ptx=("$CUDA_DIR"/*.ptx)
shopt -u nullglob
for committed in "${committed_ptx[@]}"; do
    name="$(basename "$committed")"
    if [[ "$name" == "fused_ffn_q8_0_sm120.ptx" ]]; then
        echo "SKIP (allowlisted orphan, no source): src/backend/kernels/cuda/$name"
        continue
    fi
    if [[ ! -f "$SCRATCH/ptx-out/ptx/$name" ]]; then
        echo "ORPHAN: src/backend/kernels/cuda/$name is committed but no longer built (deleted source/kernel_files entry, or hand-committed); delete it or add it to build.zig kernel_files (and allowlist it here with a note if it must stay)"
        drift=$((drift + 1))
    fi
done
[[ $drift -eq 0 ]] && echo "OK: all committed PTX match a fresh build"

if $PTX_ONLY; then
    echo
    echo "Result: $drift artifact(s) drifted"
    exit "$drift"
fi

echo
echo "== ROCm HSACO (zig build amdgcn)"
# The committed HSACO is embedded by rocm.zig and not rebuilt by `zig build`,
# so a ROCm kernel edit without regeneration ships stale code silently.
# Fail closed when ld.lld is missing, like the PTX leg fails without zig:
# a SKIP here would report drift 0 having checked nothing.
HSACO_COMMITTED="$REPO_ROOT/src/backend/kernels/rocm/kernels.hsaco"
if [[ ! -f "$HSACO_COMMITTED" ]]; then
    echo "MISSING committed copy: src/backend/kernels/rocm/kernels.hsaco"
    drift=$((drift + 1))
elif ! command -v ld.lld >/dev/null 2>&1; then
    echo "error: ld.lld not in PATH (required to rebuild the ROCm HSACO; ROCm ships it at /opt/rocm/lib/llvm/bin/ld.lld)" >&2
    exit 1
else
    zig build amdgcn --prefix "$SCRATCH/amdgcn-out"
    if [[ ! -f "$SCRATCH/amdgcn-out/rocm/kernels.hsaco" ]]; then
        echo "error: zig build amdgcn produced no kernels.hsaco" >&2
        exit 1
    elif ! cmp -s "$SCRATCH/amdgcn-out/rocm/kernels.hsaco" "$HSACO_COMMITTED"; then
        echo "STALE: src/backend/kernels/rocm/kernels.hsaco differs from fresh build"
        drift=$((drift + 1))
    else
        echo "OK: committed HSACO matches a fresh build"
    fi
fi

echo
echo "== Vulkan SPIR-V (glslangValidator -V --target-env vulkan1.1)"
# Pinned glslangValidator version: SPIR-V word 2 (generator) embeds the
# compiler, so an unpinned tool makes every byte-compare false drift (or,
# if diffs are ignored, a silent pass). The committed .spv files carry
# generator word 0x0008000b (Khronos glslang, generator 8, tool version
# 11). Bump the pin and regenerate together (docs/KERNELS.md). Checked
# against the --version banner because it names the release the words
# came from (major matching the generator word; exact patch still shows
# as byte drift). A non-default GLSLANG_VERSION is rejected outright:
# the old =skip escape let an ambient env var turn the whole SPIR-V
# leg into a byte-compare against the wrong generator while still
# exiting 0. Diagnose a mismatch by editing the pin in a scratch copy.
GLSLANG_PIN="11"
if ! command -v glslangValidator >/dev/null 2>&1; then
    # Fail closed, like the PTX leg above fails when zig is missing. A SKIP
    # here left drift at 0, so a full (non --ptx-only) run exited 0 having
    # checked no committed .spv at all: stale SPIR-V shipped silently on any
    # machine without the SDK. CI runs --ptx-only, which never reaches this
    # leg; a local full run must install the tool or fail loudly.
    echo "error: glslangValidator not found in PATH (pinned ${GLSLANG_PIN}; see docs/KERNELS.md for the install form)" >&2
    exit 1
elif ! glslangValidator --version 2>&1 | grep -Eq "^Glslang Version: ${GLSLANG_PIN}(\.| |$)"; then
    echo "error: glslangValidator $(glslangValidator --version 2>&1 | head -n1) != pinned major ${GLSLANG_PIN}; SPIR-V byte-compare is only exact for the release that produced the committed set" >&2
    exit 1
elif compgen -G "$VK_DIR/*.comp" >/dev/null; then
    for comp in "$VK_DIR"/*.comp; do
        name="$(basename "$comp" .comp)"
        committed="$VK_DIR/$name.spv"
        out="$SCRATCH/$name.spv"
        if [[ ! -f "$committed" ]]; then
            echo "MISSING compiled shader: src/backend/kernels/vulkan/$name.spv"
            drift=$((drift + 1))
            continue
        fi
        # Byte-compare only flags true staleness when the compiler version that
        # produced the commit is used; different glslang releases embed their
        # generator version, so treat any diff as "stale OR different tool".
        # A compile failure is not drift: report it separately and keep its
        # stderr, or a broken .comp looks like a stale artifact.
        if ! glslangValidator -V --target-env vulkan1.1 "$comp" -o "$out"; then
            echo "COMPILE_FAIL: $comp failed to compile with glslangValidator -V --target-env vulkan1.1"
            drift=$((drift + 1))
            continue
        fi
        if ! cmp -s "$out" "$committed"; then
            echo "DRIFT?: src/backend/kernels/vulkan/$name.spv differs from fresh compile"
            drift=$((drift + 1))
        fi
    done
    [[ $drift -eq 0 ]] && echo "OK: all committed SPIR-V match a fresh compile"
else
    echo "error: no .comp shaders under $VK_DIR" >&2
    exit 1
fi

echo
if [[ $drift -gt 0 ]]; then
    echo "Result: $drift artifact(s) drifted from sources."
    echo "Regenerate with:"
    echo "  zig build ptx -Dcuda-sm=sm_120 && cp zig-out/ptx/*.ptx src/backend/kernels/cuda/"
    echo "  zig build amdgcn && cp zig-out/rocm/kernels.hsaco src/backend/kernels/rocm/"
    echo "  cd src/backend/kernels/vulkan && for f in *.comp; do glslangValidator -V --target-env vulkan1.1 \"\$f\" -o \"\${f%.comp}.spv\"; done"
    exit 1
fi
echo "Result: all shader artifacts fresh"
