#!/usr/bin/env bash
# Shared agave-debug (ReleaseSafe) attach guard for profile-gpu.sh and profile-server.sh.
# Usage: resolve_release_target <caller_label> <target>
# Sets `target_exe` in the caller and exits 1 if <target> names or resolves to agave-debug.

resolve_release_target() {
    local caller="$1"
    local target="$2"
    target_exe=""
    if [[ "$target" =~ ^[0-9]+$ ]]; then
        target_exe="$(ps -p "$target" -o comm= 2>/dev/null | sed 's/^ *//;s/ *$//' || true)"
        if [[ -z "$target_exe" ]]; then
            target_exe="$(lsof -p "$target" 2>/dev/null | grep -m1 ' txt ' | awk '{print $NF}' || true)"
        fi
    else
        case "$target" in
            *agave-debug*)
                echo "${caller}: '$target' names agave-debug (ReleaseSafe); its profile does not predict the shipped ReleaseFast agave. Attach to the shipped agave PID instead." >&2
                exit 1
                ;;
        esac
        target_exe="$(pgrep -f "$target" 2>/dev/null | head -n1 || true)"
        if [[ -n "$target_exe" ]]; then
            target_exe="$(ps -p "$target_exe" -o comm= 2>/dev/null | sed 's/^ *//;s/ *$//' || true)"
        fi
    fi
    case "$target_exe" in
        *agave-debug*)
            echo "${caller}: target $target is $target_exe (ReleaseSafe agave-debug); refusing to record a profile that does not predict the shipped ReleaseFast agave. Attach to the shipped agave PID instead." >&2
            exit 1
            ;;
    esac
}
