#!/usr/bin/env bash
# profile-server.sh, attach xctrace to a running agave server process
#
# Usage:
#   # 1. Start server (model loads once)
#   ./zig-out/bin/agave model.gguf --serve &
#   SERVER_PID=$!
#   sleep 8   # wait for model to load
#
#   # 2. Run requests to generate load, then profile
#   ./scripts/profile-server.sh $SERVER_PID [duration=30] [out=.scratch/agave-server-<ts>.trace]
#
# Or just profile by name:
#   ./scripts/profile-server.sh agave [duration=30]
#
# Best for: capturing pure decode hotpath without model-load overhead.
# Symbols: dsymutil'd shipped (ReleaseFast) agave. Profiling agave-debug
# (ReleaseSafe) here would measure a different program than the one that
# ships, so this never swaps binaries; attach to the process the server
# was actually started from.
#
# Metal GPU work shows up here as thread_start/IOGPUCommandQueue. Use
# scripts/profile-gpu.sh for GPU-side hotpaths.

set -euo pipefail

export LC_ALL=C TZ=UTC

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/.scratch"

TARGET="${1:-agave}"   # PID or process name

# Attach-by-name (or by PID) can land on agave-debug (ReleaseSafe), whose
# profile does not predict the shipped ReleaseFast agave. The header below
# already states the comment above as intent; make it visible per run by
# naming the target's executable path when it can be resolved, so a trace
# taken from the wrong binary is recognisable from its log alone. A name
# that resolves to agave-debug is refused outright below, before recording.
target_exe=""
if [[ "$TARGET" =~ ^[0-9]+$ ]]; then
    target_exe="$(ps -p "$TARGET" -o comm= 2>/dev/null | sed 's/^ *//;s/ *$//' || true)"
    if [[ -z "$target_exe" ]]; then
        target_exe="$(lsof -p "$TARGET" 2>/dev/null | grep -m1 ' txt ' | awk '{print $NF}' || true)"
    fi
else
    case "$TARGET" in
        *agave-debug*)
            echo "profile-server: '$TARGET' names agave-debug (ReleaseSafe); its profile does not predict the shipped ReleaseFast agave. Attach to the shipped agave PID instead." >&2
            exit 1
            ;;
    esac
    target_exe="$(pgrep -f "$TARGET" 2>/dev/null | head -n1 || true)"
    if [[ -n "$target_exe" ]]; then
        target_exe="$(ps -p "$target_exe" -o comm= 2>/dev/null | sed 's/^ *//;s/ *$//' || true)"
    fi
fi
case "$target_exe" in
    *agave-debug*)
        echo "profile-server: target $TARGET is $target_exe (ReleaseSafe agave-debug); refusing to record a profile that does not predict the shipped ReleaseFast agave. Attach to the shipped agave PID instead." >&2
        exit 1
        ;;
esac

DURATION="${2:-30}"
OUTPUT="${3:-$ROOT/.scratch/agave-server-$(date -u +%Y%m%d_%H%M%S)-$$.trace}"
HOT_N="${4:-25}"

# Generate dSYM if we have ReleaseFast binary (helps symbol resolution)
if [[ -f "$ROOT/zig-out/bin/agave" && ! -d "$ROOT/zig-out/bin/agave.dSYM" ]]; then
    echo "-> Generating dSYM for symbol resolution..."
    dsymutil "$ROOT/zig-out/bin/agave" -o "$ROOT/zig-out/bin/agave.dSYM" 2>/dev/null || true
fi

echo "=================================================="
echo "agave server profiling (attach mode)"
echo "  Target   : $TARGET${target_exe:+ (executable: $target_exe)}"
echo "  Duration : ${DURATION}s"
echo "  Output   : $OUTPUT"
echo "=================================================="
echo ""
echo "TIP: while recording, send requests:"
echo "  curl http://localhost:49453/v1/chat/completions \\"
echo "       -d '{\"messages\":[{\"role\":\"user\",\"content\":\"Count to 100\"}],\"max_tokens\":200}'"
echo ""

xctrace record \
    --template "Time Profiler" \
    --time-limit "${DURATION}s" \
    --output "$OUTPUT" \
    --attach "$TARGET" \
    2>&1 | grep -Ev '^$' || true

[[ ! -e "$OUTPUT" ]] && { echo "ERROR: trace not saved (is agave running?)" >&2; exit 1; }

echo ""
echo "Trace: $OUTPUT"
echo ""

TMP_XML=$(mktemp "$ROOT/.scratch/agave-srv-XXXXXXXXXX")
trap 'rm -f "$TMP_XML"' EXIT

xctrace export \
    --input "$OUTPUT" \
    --xpath '//table[@schema="time-profile"]' \
    --output "$TMP_XML" \
    2>/dev/null || true

if [[ -s "$TMP_XML" ]]; then
    uv run --no-project --script "$ROOT/scripts/xctrace_report.py" hot "$TMP_XML" --top "$HOT_N"
else
    # An empty export is a failed capture, not a quiet profile: exiting 0
    # here let a wrapper read success from a trace with no samples.
    echo "profile-server: no time-profile data exported from '$OUTPUT' (empty capture is a failure, not a result)" >&2
    exit 1
fi

echo ""
echo "Open: open '$OUTPUT'"
