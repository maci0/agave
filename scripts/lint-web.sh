#!/usr/bin/env bash
# CI lint-web job: oxlint + tsc for src/web and web, the chat UI smoke test,
# the vendored oxlint plugin tests, and W3C conformance
# (scripts/check-w3c.sh). The UI is a Preact tree that only exists once
# mounted, so a broken import or a dead render passes every static check;
# `bun test src/web` mounts it against a stubbed server and fails if a turn
# does not land in the log. The anti-slop rules are load-bearing lint:
# their RuleTester suites run under Node (oxlint plugins-dev refuses bun:
# it needs an ArrayBuffer larger than 4 GiB), so a broken rule merges green
# unless they run here.
# Canonical: zig build lint-web  (or this script from the repo root).
set -euo pipefail
export LC_ALL=C TZ=UTC

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# The oxlint ignorePatterns ratchet first: it needs no toolchain, and a path
# excluded from linting is a defect the oxlint run below cannot report.
bash scripts/check-web-lint-scope.sh

PIN="$(sed -n 's/.*"packageManager": "bun@\([^"]*\)".*/\1/p' package.json | head -n1)"
if [[ -z "$PIN" ]]; then
    echo "lint-web: could not parse package.json packageManager bun@X.Y.Z" >&2
    exit 1
fi

if ! command -v bun >/dev/null 2>&1; then
    echo "lint-web: bun not found. Install bun ${PIN} (package.json packageManager), then:" >&2
    echo "  bun install --frozen-lockfile" >&2
    exit 1
fi

got="$(bun --version)"
if [[ "$got" != "$PIN" ]]; then
    echo "lint-web: bun ${got} != package.json packageManager bun@${PIN} (CI lint-web uses that pin)" >&2
    exit 1
fi

if [[ ! -x "$ROOT/node_modules/.bin/oxlint" || ! -x "$ROOT/node_modules/.bin/tsc" ]]; then
    echo "lint-web: JS deps missing. From the repo root:" >&2
    echo "  bun install --frozen-lockfile" >&2
    exit 1
fi

bun run lint
bun run typecheck
bun test src/web

# Vendored oxlint plugin (tools/oxlint/anti-slop/) tests. Floor, not a pin:
# oxlint RuleTester needs Node 22+ and refuses bun outright, so any Node at
# or past the floor carries the check. Fail closed below the floor rather
# than report the plugin untested as clean, the same shape as
# lint-shell.sh shellcheck floor. CI ubuntu-24.04 runner ships a Node at
# or past it; a workstation without one learns here, not in CI.
readonly node_floor_major=22
if ! command -v node >/dev/null 2>&1; then
    echo "lint-web: node not found. Install Node ${node_floor_major}+ (oxlint RuleTester for tools/oxlint/anti-slop tests), then rerun." >&2
    exit 1
fi
node_major="$(node -p 'process.versions.node.split(".")[0]' 2>/dev/null || true)"
if [[ -z "$node_major" || "$node_major" -lt "$node_floor_major" ]]; then
    echo "lint-web: node $(node --version 2>/dev/null || echo unknown) is older than v${node_floor_major} (oxlint RuleTester floor for tools/oxlint/anti-slop tests)" >&2
    exit 1
fi
node --test tools/oxlint/anti-slop/rules/*.test.ts

bash scripts/check-w3c.sh
