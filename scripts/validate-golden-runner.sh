#!/usr/bin/env bash
# Validate the golden-tests `runner` workflow_dispatch input.
# Canonical: bash scripts/validate-golden-runner.sh with RUNNER_INPUT set
# (CI golden-tests job, first step).
#
# `runs-on: ${{ inputs.runner || matrix.runner }}` takes the dispatch value
# verbatim. Without this check a typo queued for a runner that does not
# exist, or named a GitHub-hosted label with no model weights, and the run
# failed 45 minutes later at the models check for a reason that looked like
# a missing checkout. Empty is the documented hosted path, so it passes.
# A non-empty value must be a comma-separated label set containing
# `self-hosted`: that is the only form that can reach a checkout with
# ./models, and it keeps a dispatch from silently landing on a hosted
# runner that will fail by design.
set -euo pipefail
export LC_ALL=C TZ=UTC

input="${RUNNER_INPUT:-}"

if [[ -z "$input" ]]; then
    echo "validate-golden-runner: empty input (GitHub-hosted matrix legs)"
    exit 0
fi

# A trailing or doubled comma is a typo, not a label. Checked on the raw
# input: `read -a` drops a trailing empty field, so "self-hosted," would
# otherwise split to one label and pass.
if [[ "$input" == ,* || "$input" == *, || "$input" == *,,* ]]; then
    echo "::error::golden-tests runner input '$input' contains an empty label" >&2
    exit 1
fi

# Split on commas, trim spaces, and reject any label with characters a
# runner label cannot carry.
IFS=',' read -r -a labels <<<"$input"
found_self_hosted=0
for raw in "${labels[@]}"; do
    label="${raw#"${raw%%[![:space:]]*}"}"
    label="${label%"${label##*[![:space:]]}"}"
    if [[ -z "$label" ]]; then
        echo "::error::golden-tests runner input '$input' contains an empty label" >&2
        exit 1
    fi
    if [[ ! "$label" =~ ^[A-Za-z0-9._-]+$ ]]; then
        echo "::error::golden-tests runner label '$label' has invalid characters" >&2
        exit 1
    fi
    if [[ "$label" == "self-hosted" ]]; then
        found_self_hosted=1
    fi
done

if ((found_self_hosted == 0)); then
    echo "::error::golden-tests runner input '$input' does not include 'self-hosted'" >&2
    echo "  GitHub-hosted runners have no model weights; dispatch with a self-hosted label set, e.g. -f runner=self-hosted,linux or leave runner empty" >&2
    exit 1
fi
echo "validate-golden-runner: ok ($input)"
