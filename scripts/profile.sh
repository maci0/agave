#!/usr/bin/env bash
# profile.sh, xctrace profiling harness for agave
#
# Usage:
#   ./scripts/profile.sh [options] -- <agave args>
#
# Options:
#   -t <template>   xctrace template (default: "Time Profiler")
#   -d <seconds>    duration cap in seconds (default: 30)
#   -o <path>       output .trace file (default: .scratch/agave-<ts>.trace)
#   --hot <n>       show top-N hot symbols (default: 20)
#   --metal         use "Metal System Trace" template
#
# Examples:
#   ./scripts/profile.sh -- ./zig-out/bin/agave model.gguf -q -n 100 "prompt"
#   ./scripts/profile.sh -d 60 --hot 30 -- ./zig-out/bin/agave model.gguf -q -n 300 "prompt"
#   ./scripts/profile.sh --metal -- ./zig-out/bin/agave model.gguf -q -n 100 "prompt"
#
# To profile an already-running server without the model-load cost, use
# scripts/profile-server.sh (CPU) or scripts/profile-gpu.sh (Metal).

set -euo pipefail

export LC_ALL=C TZ=UTC

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/.scratch"

usage() {
    sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed -e '$d' -e 's/^# \{0,1\}//'
}

die() {
    echo "profile: $*" >&2
    exit 2
}

# A value-taking option at the end of argv would otherwise abort with a bare
# bash "unbound variable", which names neither the option nor the fix.

TEMPLATE="Time Profiler"
DURATION=30
OUTPUT=""
HOT_N=20
METAL=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        -t | -d | -o | --hot)
            [[ $# -ge 2 ]] || die "$1 requires a value"
            case "$1" in
                -t) TEMPLATE="$2" ;;
                -d) DURATION="$2" ;;
                -o) OUTPUT="$2" ;;
                --hot) HOT_N="$2" ;;
            esac
            shift 2
            ;;
        --metal) METAL=true; shift ;;
        --) shift; break ;;
        -h | --help) usage; exit 0 ;;
        *) die "unknown option '$1' (see --help)" ;;
    esac
done

if [[ $# -eq 0 ]]; then
    usage >&2
    exit 2
fi

# Profile the shipped binary as-is. Swapping zig-out/bin/agave for
# agave-debug (ReleaseSafe) measured a program whose timing does not
# predict the shipped ReleaseFast agave, and since agave-debug left the
# default install the swap's `zig build` stopped producing it at all, so
# a stale binary from an older build was profiled under the shipped
# binary's name. Symbols instead come from a dSYM generated off the
# ReleaseFast binary itself; an explicit agave-debug command is kept but
# warned about, because its profile answers for ReleaseSafe only.
CMD=("$@")
for i in "${!CMD[@]}"; do
    case "${CMD[$i]}" in
        *agave-debug*)
            echo "warning: ${CMD[$i]} is ReleaseSafe (agave-debug); its profile does not predict the shipped ReleaseFast agave" >&2
            ;;
        *zig-out/bin/agave)
            echo "-> Profiling shipped ReleaseFast binary as-is: ${CMD[$i]}"
            if command -v dsymutil >/dev/null 2>&1 && [[ -x "${CMD[$i]}" && ! -d "${CMD[$i]}.dSYM" ]]; then
                dsymutil "${CMD[$i]}" -o "${CMD[$i]}.dSYM" 2>/dev/null || true
            fi
            ;;
    esac
done

[[ "$METAL" == true ]] && TEMPLATE="Metal System Trace"

TS=$(date -u +%Y%m%d_%H%M%S)
# UTC, not local: a local stamp repeats for the whole repeated hour at a
# fall-back transition, so the pid suffix alone kept two runs an hour apart
# sorting as if simultaneous (and reading as the same wall time). A
# wall-clock second-resolution stamp also repeats for two runs in the same
# second (and across an NTP step backward); xctrace would overwrite the
# first trace. Suffix with the pid so concurrent runs stay distinct.
TRACE_FILE="${OUTPUT:-$ROOT/.scratch/agave-${TS}-$$.trace}"
TMP_XML=$(mktemp "$ROOT/.scratch/agave-profile-XXXXXXXXXX")
trap 'rm -f "$TMP_XML"' EXIT

echo "=================================================="
echo "agave profiling harness"
echo "  Template : $TEMPLATE"
echo "  Duration : ${DURATION}s"
echo "  Output   : $TRACE_FILE"
echo "  Command  : ${CMD[*]}"
echo "=================================================="

xctrace record \
    --template "$TEMPLATE" \
    --time-limit "${DURATION}s" \
    --output "$TRACE_FILE" \
    --launch -- "${CMD[@]}" \
    2>&1 | grep -Ev '^$|Ctrl-C' || true

[[ ! -e "$TRACE_FILE" ]] && { echo "ERROR: trace not saved" >&2; exit 1; }
echo ""
echo "Trace: $TRACE_FILE"
echo ""

if [[ "$TEMPLATE" == "Time Profiler" || "$TEMPLATE" == "CPU Profiler" ]]; then
    echo "== Hot paths =========================================="

    xctrace export \
        --input "$TRACE_FILE" \
        --xpath '//table[@schema="time-profile"]' \
        --output "$TMP_XML" \
        2>/dev/null || true

    if [[ -s "$TMP_XML" ]]; then
        uv run --no-project --script "$ROOT/scripts/xctrace_report.py" hot "$TMP_XML" --top "$HOT_N"
    else
        # Empty export from a recorded trace is a failed capture, not an
        # idle program; fail closed like profile-gpu.sh does.
        echo "profile: no time-profile data exported from '$TRACE_FILE' (empty capture is a failure, not a result)" >&2
        exit 1
    fi

elif [[ "$TEMPLATE" == "Metal System Trace" ]]; then
    echo "== Metal GPU =========================================="
    xctrace export \
        --input "$TRACE_FILE" \
        --xpath '//table[starts-with(@schema,"gpu")]' \
        --output "$TMP_XML" \
        2>/dev/null || true
    if [[ -s "$TMP_XML" ]]; then
        uv run --no-project --script "$ROOT/scripts/xctrace_report.py" labels "$TMP_XML"
    else
        echo "profile: no GPU data exported from '$TRACE_FILE' (empty capture is a failure, not an idle GPU)" >&2
        exit 1
    fi
fi

echo ""
echo "=================================================="
echo "Interactive: open '$TRACE_FILE'"
