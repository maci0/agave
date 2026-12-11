#!/usr/bin/env bash
# DS4 Benchmark Suite, speed + coherence across quants and KV types
#
# Usage: DS4_BLOB_DIR=<hf-hub blob dir> ./scripts/ds4-benchmark.sh
# DS4_BLOB_DIR is the default HuggingFace cache layout for the DS4 GGUF repo.
# Models that are not there are reported as SKIP rather than silently scoring 0.
set -euo pipefail
export LC_ALL=C TZ=UTC

AGAVE="${DS4_AGAVE:-./zig-out/bin/agave}"
# This script prints tok/s, so a non-shipped build would record figures it
# cannot predict (agave-debug is ReleaseSafe). Probe the binary's own
# build_mode (agave --output json --version) instead of trusting its name:
# a renamed or copied binary still answers for its compile mode. Refuse
# rather than warn, because the tok/s lines are the output a reader copies
# into a report and a stderr warning is easy to lose.
if [[ -x "$AGAVE" ]]; then
    mode_line="$("$AGAVE" --output json --version 2>/dev/null || true)"
    if [[ "$mode_line" != *'"build_mode":"ReleaseFast"'* ]]; then
        echo "ds4-benchmark: $AGAVE is not a ReleaseFast build (${mode_line:-no build_mode reported}); refusing to record tok/s from it. Build with \`zig build\` and measure zig-out/bin/agave." >&2
        exit 1
    fi
else
    echo "ds4-benchmark: $AGAVE not found or not executable; run \`zig build\` first." >&2
    exit 1
fi
# Mirror `agave pull` (src/pull.zig hfCacheDir + src/config.zig cacheDir):
# HF_HOME wins, then absolute XDG_CACHE_HOME, then ~/Library/Caches on
# macOS, else ~/.cache. The old "${HOME:-}/.cache/huggingface" default
# missed every macOS download, so on that claimed platform every model
# reported SKIP with the blobs sitting in ~/Library/Caches.
if [[ -n "${HF_HOME:-}" ]]; then
    HF_CACHE="${HF_HOME%/}"
elif [[ -n "${HF_HUB_CACHE:-}" ]]; then
    HF_CACHE="${HF_HUB_CACHE%/}"
elif [[ "${XDG_CACHE_HOME:-}" == /* ]]; then
    HF_CACHE="${XDG_CACHE_HOME%/}/huggingface"
elif [[ "$(uname -s)" == "Darwin" && -n "${HOME:-}" ]]; then
    HF_CACHE="${HOME%/}/Library/Caches/huggingface"
else
    HF_CACHE="${HOME:-}/.cache/huggingface"
fi
BLOB_DIR="${DS4_BLOB_DIR:-$HF_CACHE/hub/models--ggml-org--DeepSeek-V4-Flash-0731-GGUF/blobs}"
PROMPT="Explain the theory of relativity step by step."

echo "============================================"
echo "DS4 Benchmark Suite, $(date)"
echo "============================================"
echo ""

SKIPPED=0
FAILED=0
benchmark_model() {
    local name="$1"
    local model="$2"
    local -a base=("$AGAVE" "$model" --ssd-streaming)

    echo "--- $name ---"

    # Check model exists
    if [[ ! -f "$model" ]]; then
        echo "  SKIP: model not found: $model"
        echo ""
        SKIPPED=$((SKIPPED + 1))
        return
    fi
    
    # Warmup
    "${base[@]}" --max-tokens 8 --ctx-size 512 -t 0.0 "Hi" > /dev/null 2>&1 || true
    sleep 1
    
    # Speed benchmark (3 runs, report all)
    echo "  Speed (128 tok, t=0.0):"
    for run in 1 2 3; do
        result=$("${base[@]}" --max-tokens 128 --ctx-size 512 -t 0.0 "Hello" 2>&1 | grep "tok/s" || echo "FAIL")
        echo "    Run $run: $result"
        if [[ "$result" == "FAIL" ]]; then
            FAILED=$((FAILED + 1))
        fi
    done
    
    # Coherence check (t=0.7 for more natural output)
    echo "  Coherence (t=0.7):"
    output=$("${base[@]}" --max-tokens 64 --ctx-size 512 -t 0.7 "$PROMPT" 2>&1 | grep -v "^info:\|^agave\|^system:\|^loading\|^recipe:\|^context:\|^loaded:\|^ssd-\|^error")
    echo "    $output"
    echo ""
}

# Q2_K (baseline)
benchmark_model "Q2_K" "$BLOB_DIR/DeepSeek-V4-Flash-0731-Q2_K-00001-of-00002.gguf"

# Q2_K_S
benchmark_model "Q2_K_S" "$BLOB_DIR/DeepSeek-V4-Flash-0731-Q2_K_S-00001-of-00002.gguf"

# MXFP4
benchmark_model "MXFP4" "$BLOB_DIR/DeepSeek-V4-Flash-0731-MXFP4-00001-of-00002.gguf"

echo "============================================"
echo "Done, $(date)"
if (( SKIPPED > 0 || FAILED > 0 )); then
    echo "ds4-benchmark: INCOMPLETE: $SKIPPED model(s) skipped, $FAILED speed run(s) failed; figures above are partial and must not be read as the full suite." >&2
fi
echo "============================================"
# A partial suite exits non-zero under set -e callers; a complete suite
# (3 models, 9 speed runs) exits 0. Skipping every model is incomplete.
if (( SKIPPED > 0 || FAILED > 0 )); then
    exit 1
fi
