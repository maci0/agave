#!/usr/bin/env bash
# Report whether this machine can run the local gate, and name every tool it
# is missing, before `zig build ci` fails halfway through on the first gap.
# Canonical: zig build doctor  (or this script from the repo root).
#
# A probe, not a gate: it always exits 0 and prints its verdict on the last
# line, so it can be run on any machine, including one that is deliberately
# only part-provisioned. Version pins are read from the files the gates read
# (.zigversion, package.json, ruff.toml) rather than repeated here, so a pin
# bump cannot leave this script reporting a stale requirement.
set -euo pipefail
export LC_ALL=C TZ=UTC

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

missing=0

# ok <tool> <detail> / gap <tool> <how to get it>
ok() { printf 'ok      %-10s %s\n' "$1" "$2"; }
gap() {
    printf 'MISSING %-10s %s\n' "$1" "$2"
    missing=$((missing + 1))
}
optional() { printf 'n/a     %-10s %s\n' "$1" "$2"; }

# Zig, at the exact pin build.zig refuses to build against.
zig_pin="$(tr -d '[:space:]' < .zigversion)"
zig_got="$(zig version 2>/dev/null || true)"
if [[ "$zig_got" == "$zig_pin" ]]; then
    ok zig "$zig_got (pin $zig_pin)"
else
    gap zig "found '${zig_got:-none}', need $zig_pin (https://ziglang.org/download/)"
fi

# Python, for scripts/check-docs.py, check-third-party-notices.py and the
# unit suites. Floor read from .python-version (single source of truth, the
# same file pyenv/uv honor locally); check-docs.py states the same floor as
# its earliest-failure guard. A bump of .python-version moves this probe and
# test-python.sh together instead of leaving a stale 3.11 literal here.
py_floor="$(tr -d '[:space:]' < .python-version)"
if command -v python3 >/dev/null 2>&1; then
    py_ok="$(PY_FLOOR="$py_floor" python3 -c 'import os,sys; f=tuple(map(int,os.environ["PY_FLOOR"].split(".")[:2])); print(sys.version_info[:2] >= f)' 2>/dev/null || echo False)"
    if [[ "$py_ok" == "True" ]]; then
        ok python3 "$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:3])))') (need ${py_floor}+)"
    else
        gap python3 "$(python3 -c 'import sys; print(sys.version.split()[0])') is older than ${py_floor} (.python-version)"
    fi
else
    gap python3 "not on PATH (zig build check needs Python ${py_floor}+)"
fi

# bun, at the pin lint-web.sh refuses to run against, plus the installed deps
# it then requires.
if command -v bun >/dev/null 2>&1; then
    bun_pin="$(sed -n 's/.*"packageManager": "bun@\([^"]*\)".*/\1/p' package.json | head -n1)"
    bun_got="$(bun --version 2>/dev/null || true)"
    if [[ -z "$bun_pin" ]]; then
        gap bun "could not parse packageManager bun@X.Y.Z from package.json"
    elif [[ "$bun_got" != "$bun_pin" ]]; then
        gap bun "found $bun_got, need $bun_pin (package.json packageManager)"
    elif [[ -x node_modules/.bin/oxlint && -x node_modules/.bin/tsc ]]; then
        ok bun "$bun_got (node_modules installed)"
    else
        gap bun "$bun_got installed but node_modules is missing: bun install --frozen-lockfile"
    fi
else
    gap bun "not on PATH (zig build lint-web needs it; pin: package.json packageManager)"
fi

# Node, for the vendored oxlint plugin tests lint-web.sh runs. Floor read
# from lint-web.sh rather than respelled here, so a bump there cannot leave
# this probe reporting a stale requirement. RuleTester refuses bun, so
# Node is load-bearing here even though bun carries the rest of lint-web.
node_floor_major="$(sed -n 's/^readonly node_floor_major=//p' scripts/lint-web.sh | head -n1)"
if [[ -z "$node_floor_major" ]]; then
    gap node "could not parse node_floor_major from scripts/lint-web.sh (lint-web owns the floor)"
elif command -v node >/dev/null 2>&1; then
    node_major="$(node -p 'process.versions.node.split(".")[0]' 2>/dev/null || true)"
    if [[ -z "$node_major" || "$node_major" -lt "$node_floor_major" ]]; then
        gap node "found $(node --version 2>/dev/null || echo unknown), need v${node_floor_major}+ (zig build lint-web: oxlint RuleTester)"
    else
        ok node "$(node --version 2>/dev/null) (floor v${node_floor_major} enforced by lint-web)"
    fi
else
    gap node "not on PATH (zig build lint-web needs v${node_floor_major}+)"
fi

# Java runs vnu (the vnu-jar dev dependency) for scripts/check-w3c.sh.
# check-w3c.sh only tests presence, so an old runtime passes the gate check
# here and then fails inside vnu; report the floor it actually needs.
java_floor=11
if command -v java >/dev/null 2>&1; then
    java_ver="$(java -version 2>&1 | grep -o 'version "[0-9][0-9]*' | grep -o '[0-9][0-9]*' | head -n1)"
    if [[ -n "$java_ver" && "$java_ver" -ge "$java_floor" ]]; then
        ok java "$(java -version 2>&1 | head -n1) (vnu for check-w3c, need ${java_floor}+)"
    elif [[ -n "$java_ver" ]]; then
        gap java "found Java $java_ver, need ${java_floor}+ (zig build lint-web runs vnu)"
    else
        gap java "found unparsable java version, need ${java_floor}+ (zig build lint-web runs vnu)"
    fi
else
    gap java "not on PATH (zig build lint-web runs vnu, which needs Java ${java_floor}+)"
fi

# Static shell analysis. lint-shell.sh owns the 0.9.0 floor its two optional
# checks arrived in; below it the gate fails, so doctor must not call it ok.
# Read the floor from lint-shell.sh rather than respelling it here, so a bump
# there cannot leave this probe reporting a stale requirement.
shellcheck_floor="$(sed -n 's/^readonly shellcheck_floor=//p' scripts/lint-shell.sh | head -n1)"
if [[ -z "$shellcheck_floor" ]]; then
    gap shellcheck "could not parse shellcheck_floor from scripts/lint-shell.sh (lint-shell owns the floor)"
else
if command -v shellcheck >/dev/null 2>&1; then
    sc_ver="$(shellcheck --version | sed -n '2s/^version: //p')"
    # Field-wise dotted compare, same shape as lint-shell.sh's version_lt.
    sc_old=0
    IFS='.' read -r -a sc_parts <<<"$sc_ver"
    IFS='.' read -r -a sc_floor_parts <<<"$shellcheck_floor"
    for i in 0 1 2; do
        l="${sc_parts[i]:-0}"; l="${l%%[^0-9]*}"; l="${l:-0}"
        r="${sc_floor_parts[i]:-0}"
        if ((10#$l < 10#$r)); then sc_old=1; break; fi
        if ((10#$l > 10#$r)); then break; fi
    done
    if ((sc_old)); then
        gap shellcheck "found $sc_ver, need $shellcheck_floor+ (zig build lint-shell)"
    else
        ok shellcheck "$sc_ver (floor $shellcheck_floor enforced by lint-shell)"
    fi
else
    gap shellcheck "not on PATH (zig build lint-shell needs $shellcheck_floor+)"
fi
fi

# ruff, resolved the way lint-python.sh resolves it: a PATH ruff already at
# the pin, else uvx, else a documented install.
ruff_pin="$(sed -n 's/^[[:space:]]*required-version[[:space:]]*=[[:space:]]*"==\([^"]*\)".*/\1/p' ruff.toml | head -n1)"
if [[ -z "$ruff_pin" ]]; then
    gap ruff "could not parse required-version \"==<version>\" from ruff.toml"
elif command -v ruff >/dev/null 2>&1 && [[ "$(ruff --version 2>/dev/null)" == "ruff ${ruff_pin}" ]]; then
    ok ruff "$ruff_pin (on PATH)"
elif command -v uvx >/dev/null 2>&1; then
    ok ruff "$ruff_pin via uvx (no network install needed at lint time)"
else
    gap ruff "no ruff $ruff_pin on PATH and no uvx: uv tool install ruff==${ruff_pin}"
fi

# Tools only the CI-only jobs need. Listed so the list is complete, never
# counted against the verdict.
for tool in docker glslangValidator jq gh; do
    if command -v "$tool" >/dev/null 2>&1; then
        optional "$tool" "present (only some CI jobs need it)"
    else
        optional "$tool" "absent (only some CI jobs need it)"
    fi
done

# uv, required by `zig build check`: check-pins.sh fails closed without it
# (it runs `uv lock --check` on the committed uv.locks; skipping would let a
# stale lock ship green). This was listed optional/n/a, so doctor printed
# "ready for `zig build ci`" on machines where the gate then died at
# check-pins. The pin is read from check-pins.sh, which owns it; presence is
# the gate (check-pins accepts any uv on PATH), so a different local version
# is reported, not counted missing. uvx (above) is a separate concern: the
# ruff fallback needs it, check-pins needs the uv binary either way.
uv_pin="$(sed -n 's/^uv_pin="\([^"]*\)".*/\1/p' scripts/check-pins.sh | head -n1)"
if [[ -z "$uv_pin" ]]; then
    gap uv "could not parse uv_pin from scripts/check-pins.sh (check-pins owns the pin)"
elif command -v uv >/dev/null 2>&1; then
    ok uv "$(uv --version 2>/dev/null | head -n1) (zig build check: check-pins uv.lock freshness; pin ${uv_pin})"
else
    gap uv "not on PATH (zig build check needs it: check-pins.sh runs uv lock --check; pin ${uv_pin}; https://docs.astral.sh/uv/)"
fi

if ((missing == 0)); then
    echo "RESULT: ready for \`zig build ci\`"
else
    echo "RESULT: ${missing} tool(s) missing; \`zig build check\` alone needs only Zig, Python ${py_floor}+ and uv"
fi
