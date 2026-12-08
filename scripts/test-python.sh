#!/usr/bin/env bash
# Python unit tests: the stdlib unittest suites under scripts/ and tools/.
# Canonical: zig build test-python  (or this script from the repo root).
# Every suite here is network-free and dependency-free; a suite that needs
# weights or an API key does not belong in this list.
set -euo pipefail
export LC_ALL=C TZ=UTC

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if ! command -v python3 >/dev/null 2>&1; then
    echo "test-python: python3 not found (Python $(tr -d '[:space:]' < .python-version)+)." >&2
    exit 1
fi

# Fail closed below the .python-version floor with a named reason, instead of
# a mid-suite ImportError (e.g. datetime.UTC). CI reaches this via the runner
# python3; the floor is the pin file, same as doctor.sh reads.
py_floor="$(tr -d '[:space:]' < .python-version)"
if ! PY_FLOOR="$py_floor" python3 -c 'import os,sys; f=tuple(map(int,os.environ["PY_FLOOR"].split(".")[:2])); sys.exit(0 if sys.version_info[:2] >= f else 1)'; then
    echo "test-python: python3 $(python3 -c 'import sys; print(sys.version.split()[0])') is older than ${py_floor} (.python-version)" >&2
    exit 1
fi

# The suites the repo actually has, one path each so a new one is added here
# rather than discovered by a grep over the tree.
suites=(
    scripts/test_check_build_modes.py
    scripts/test_check_docs.py
    scripts/test_check_third_party_notices.py
    scripts/test_check_pins.py
    scripts/test_perf_gate.py
    scripts/test_test_file.py
    tools/mixed-quant/test_splice_mixed_experts.py
    tools/quality-testing/test_collect_continuations.py
)

for suite in "${suites[@]}"; do
    if [[ ! -f "$suite" ]]; then
        echo "test-python: missing suite $suite" >&2
        exit 1
    fi
    echo "test-python: $suite"
    python3 "$suite"
done

echo "test-python: ${#suites[@]} suite(s) passed"
