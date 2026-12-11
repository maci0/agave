#!/usr/bin/env bash
# profile-gpu.sh, GPU kernel profiling via xctrace Metal System Trace
#
# Requires: agave compiled with metal encoder labels (current build has these).
# Requires: macOS with Metal backend (Apple Silicon or AMD/Intel Mac with Metal).
#
# Usage:
#   # 1. Start server, send load
#   ./zig-out/bin/agave model.gguf --serve &
#   PID=$!; sleep 8
#
#   # 2. Profile while load runs
#   ./scripts/profile-gpu.sh $PID [duration=25] [out=.scratch/agave-gpu-<ts>.trace]
#
# Then also open the .trace in Instruments for GPU timeline visualization.

set -euo pipefail

export LC_ALL=C TZ=UTC

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/.scratch"

TARGET="${1:-agave}"

# Same guard as profile-server.sh: attach can land on agave-debug
# (ReleaseSafe), whose profile does not predict the shipped ReleaseFast
# agave. Refuse a target that resolves to it, and name the resolved
# executable in the header so the trace's log says what was profiled.
target_exe=""
if [[ "$TARGET" =~ ^[0-9]+$ ]]; then
    target_exe="$(ps -p "$TARGET" -o comm= 2>/dev/null | sed 's/^ *//;s/ *$//' || true)"
    if [[ -z "$target_exe" ]]; then
        target_exe="$(lsof -p "$TARGET" 2>/dev/null | grep -m1 ' txt ' | awk '{print $NF}' || true)"
    fi
else
    case "$TARGET" in
        *agave-debug*)
            echo "profile-gpu: '$TARGET' names agave-debug (ReleaseSafe); its profile does not predict the shipped ReleaseFast agave. Attach to the shipped agave PID instead." >&2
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
        echo "profile-gpu: target $TARGET is $target_exe (ReleaseSafe agave-debug); refusing to record a profile that does not predict the shipped ReleaseFast agave. Attach to the shipped agave PID instead." >&2
        exit 1
        ;;
esac

DURATION="${2:-25}"
OUTPUT="${3:-$ROOT/.scratch/agave-gpu-$(date -u +%Y%m%d_%H%M%S)-$$.trace}"

echo "=================================================="
echo "agave GPU profiling (Metal System Trace)"
echo "  Target   : $TARGET${target_exe:+ (executable: $target_exe)}"
echo "  Duration : ${DURATION}s"
echo "  Output   : $OUTPUT"
echo "=================================================="
echo ""
echo "Send requests while recording:"
echo "  for i in \$(seq 1 50); do"
echo "    curl -s http://localhost:49453/v1/chat/completions -H 'Content-Type: application/json' \\"
echo "         -d '{\"messages\":[{\"role\":\"user\",\"content\":\"Count to 50\"}],\"max_tokens\":80}' > /dev/null &"
echo "  done"
echo ""

xctrace record \
    --template "Metal System Trace" \
    --time-limit "${DURATION}s" \
    --output "$OUTPUT" \
    --attach "$TARGET" \
    2>&1 | grep -Ev "^$|Ctrl-C" || true

[[ ! -e "$OUTPUT" ]] && { echo "ERROR: trace not saved" >&2; exit 1; }
echo ""
echo "Trace: $OUTPUT"
echo ""

TMP_G=$(mktemp "$ROOT/.scratch/agave-gpu-intv-XXXXXXXXXX")
trap 'rm -f "$TMP_G"' EXIT

xctrace export --input "$OUTPUT" \
  --xpath '//table[@schema="metal-gpu-intervals"]' \
  --output "$TMP_G" 2>/dev/null || true

[[ ! -s "$TMP_G" ]] && {
    echo "ERROR: no GPU data exported from trace (empty capture reads as no result, not an idle GPU)." >&2
    echo "Open .trace in Instruments for analysis." >&2
    exit 1
}

uv run --no-project --script "$ROOT/scripts/xctrace_report.py" gpu "$TMP_G" "$OUTPUT"
