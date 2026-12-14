#!/usr/bin/env bash
# Reproducibility pins that CI's fmt-check job and `zig build check` both run.
#
# A green `zig build check` must not disagree with CI: these pins
# (Zig toolchain, Zig download checksums, Debian snapshot day,
# SOURCE_DATE_EPOCH, apt source isolation, listen port, ruff version, bun
# version) are what make a build or a gate reproducible, and a mismatch only
# surfaced in CI, so a contributor learned about it after pushing.
#
# Exit 0 when every pin agrees, 1 on a mismatch or an unparseable file.
set -euo pipefail
export LC_ALL=C TZ=UTC

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Midnight UTC of a calendar date, as a Unix epoch, in POSIX shell arithmetic.
#
# `date -u -d <str> +%s` parses the string but is GNU-only: BSD date (macOS, the
# platform the Metal backend and the macOS test job target) has no -d, so it
# exited non-zero and took `zig build check` down with it on a developer Mac.
# Days-from-civil needs no date(1), no locale and no timezone database, so both
# platforms compute the same number. The known-epoch table below is what pins
# the arithmetic; it was cross-checked against GNU date(1) when it was written.
# The formula alone rolls an invalid date into the next month (2026-02-30
# reads as 2026-03-02, 1989-02-29 as 1989-03-01), so a mistyped snapshot day
# whose rolled epoch happened to match SOURCE_DATE_EPOCH passed silently.
# Validate the calendar date first, leap years included.
valid_calendar_date() {
    local year=$((10#$1)) month=$((10#$2)) day=$((10#$3))
    local leap=0 days_in_month
    if (( (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 )); then
        leap=1
    fi
    case $month in
        1 | 3 | 5 | 7 | 8 | 10 | 12) days_in_month=31 ;;
        4 | 6 | 9 | 11) days_in_month=30 ;;
        2) days_in_month=$((28 + leap)) ;;
        *) return 1 ;;
    esac
    (( day >= 1 && day <= days_in_month ))
}

midnight_epoch() {
    # 10# keeps a zero-padded "08" out of bash's octal-integer parsing.
    local year=$((10#$1)) month=$((10#$2)) day=$((10#$3))
    valid_calendar_date "$year" "$month" "$day" ||
        { echo "check-pins: not a calendar date: $1-$2-$3" >&2; return 1; }
    local y era yoe doy doe days
    if ((month <= 2)); then
        y=$((year - 1))
    else
        y=$year
    fi
    era=$(((y >= 0 ? y : y - 399) / 400))
    yoe=$((y - era * 400))
    if ((month > 2)); then
        doy=$(((153 * (month - 3) + 2) / 5 + day - 1))
    else
        doy=$(((153 * (month + 9) + 2) / 5 + day - 1))
    fi
    doe=$((yoe * 365 + yoe / 4 - yoe / 100 + doy))
    days=$((era * 146097 + doe - 719468))
    echo $((days * 86400))
}

# Known epochs, so a typo in the arithmetic above fails here instead of turning
# a correct SOURCE_DATE_EPOCH into a spurious mismatch (or, worse, accepting a
# wrong one). 2026-08-24 is the Debian snapshot day this repo pins.
while read -r want y m d; do
    got="$(midnight_epoch "$y" "$m" "$d")"
    if [[ "$got" != "$want" ]]; then
        echo "check-pins: midnight_epoch $y-$m-$d = $got, expected $want" >&2
        exit 1
    fi
done <<'EOF'
0 1970 01 01
1009843200 2002 01 01
1787529600 2026 08 24
951782400 2000 02 29
EOF
echo "midnight_epoch arithmetic OK"

# Read the pin from .zigversion rather than from a CI step output, so the
# local and CI paths run the identical check.
pin="$(tr -d '[:space:]' < .zigversion)"

zon="$(sed -n 's/^[[:space:]]*\.minimum_zig_version[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' build.zig.zon | head -n1)"
if [[ -z "$zon" ]]; then
    echo "check-pins: could not parse minimum_zig_version from build.zig.zon" >&2
    exit 1
fi
if [[ "$pin" != "$zon" ]]; then
    echo "check-pins: .zigversion ($pin) != build.zig.zon minimum_zig_version ($zon)" >&2
    exit 1
fi
echo "Zig pin OK: $pin"

# The Dockerfile verifies the Zig tarball by SHA256, but nothing tied those
# hashes to a Zig release: bumping .zigversion and build.zig.zon left the old
# hashes in place, `zig build check` stayed green, and only the docker-build job
# failed, at the download, with a checksum warning. ZIG_CHECKSUMS_FOR names the
# release the hashes were copied from, so the bump is caught here instead.
checksums_for="$(sed -n 's/^ARG ZIG_CHECKSUMS_FOR=\([^[:space:]]*\).*/\1/p' Dockerfile | head -n1)"
if [[ -z "$checksums_for" ]]; then
    echo "check-pins: could not parse ARG ZIG_CHECKSUMS_FOR from Dockerfile" >&2
    exit 1
fi
if [[ "$checksums_for" != "$pin" ]]; then
    echo "check-pins: Dockerfile ZIG_SHA256_* are for Zig $checksums_for != .zigversion pin $pin" >&2
    echo "check-pins: replace ZIG_CHECKSUMS_FOR and both ZIG_SHA256_* with the values from https://ziglang.org/download/$pin/shasum.txt" >&2
    exit 1
fi
for arch in X86_64 AARCH64; do
    sha="$(sed -n "s/^ARG ZIG_SHA256_${arch}=\([0-9a-f]*\).*/\1/p" Dockerfile | head -n1)"
    if [[ ! "$sha" =~ ^[0-9a-f]{64}$ ]]; then
        echo "check-pins: Dockerfile ZIG_SHA256_${arch} is not a 64-char lowercase sha256: '$sha'" >&2
        exit 1
    fi
done
echo "Zig download checksums OK: $checksums_for (ZIG_SHA256_X86_64, ZIG_SHA256_AARCH64)"

# Dated debian:bookworm-YYYYMMDD-slim must match DEBIAN_SNAPSHOT=YYYYMMDDT...
from_day="$(sed -n 's/.*debian:bookworm-\([0-9]\{8\}\)-slim.*/\1/p' Dockerfile | head -n1)"
snap_day="$(sed -n 's/.*DEBIAN_SNAPSHOT=\([0-9]\{8\}\)T.*/\1/p' Dockerfile | head -n1)"
if [[ -z "$from_day" || -z "$snap_day" ]]; then
    echo "check-pins: could not parse debian FROM tag day and DEBIAN_SNAPSHOT from Dockerfile" >&2
    exit 1
fi
if [[ "$from_day" != "$snap_day" ]]; then
    echo "check-pins: Dockerfile debian day ($from_day) != DEBIAN_SNAPSHOT day ($snap_day)" >&2
    exit 1
fi
epoch="$(sed -n 's/^ARG SOURCE_DATE_EPOCH=\([0-9][0-9]*\).*/\1/p' Dockerfile | head -n1)"
expected_epoch="$(midnight_epoch "${from_day:0:4}" "${from_day:4:2}" "${from_day:6:2}")"
if [[ -z "$epoch" ]]; then
    echo "check-pins: could not parse ARG SOURCE_DATE_EPOCH from Dockerfile" >&2
    exit 1
fi
if [[ "$epoch" != "$expected_epoch" ]]; then
    echo "check-pins: Dockerfile SOURCE_DATE_EPOCH ($epoch) != midnight UTC of debian day $from_day ($expected_epoch)" >&2
    exit 1
fi
echo "Debian snapshot day OK: $from_day (SOURCE_DATE_EPOCH=$epoch)"

# CI release builds (cross-compile matrix) must carry the same epoch: the
# workflow env pins it, and a bump of the Dockerfile day must move both, or
# the host-built and image-built binaries disagree on any timestamp.
# golden_tests.yml builds with `zig build` too, so it carries the pin for the
# same reason; docs-check.yml never compiles, so it needs none. Every
# workflow that runs `zig build` must pin the epoch, by name, or its binaries
# are wall-clock timestamped and a rebuild elsewhere disagrees.
for workflow in ci.yml golden_tests.yml; do
    wf_epoch="$(sed -n 's/^[[:space:]]*SOURCE_DATE_EPOCH:[[:space:]]*"\([0-9][0-9]*\)".*/\1/p' ".github/workflows/$workflow" | head -n1)"
    if [[ -z "$wf_epoch" ]]; then
        echo "check-pins: could not parse SOURCE_DATE_EPOCH from .github/workflows/$workflow env; pin it there to the Dockerfile epoch ($epoch)" >&2
        exit 1
    fi
    if [[ "$wf_epoch" != "$epoch" ]]; then
        echo "check-pins: .github/workflows/$workflow SOURCE_DATE_EPOCH ($wf_epoch) != Dockerfile SOURCE_DATE_EPOCH ($epoch)" >&2
        exit 1
    fi
done
echo "CI SOURCE_DATE_EPOCH OK: $epoch (.github/workflows/ci.yml and golden_tests.yml env match Dockerfile)"

# Direct `python3 scripts/...` steps in CI bypass build.zig pinEnv, so
# the workflow env must pin the same hash seed (and IO encoding) or a
# runner's random PYTHONHASHSEED reorders any unsorted dict/set output
# relative to a local `zig build` run. ci.yml and docs-check.yml both
# run such steps; golden_tests.yml runs none.
for workflow in ci.yml docs-check.yml; do
    if ! grep -q '^  PYTHONHASHSEED: "0"$' ".github/workflows/$workflow"; then
        echo "check-pins: .github/workflows/$workflow env must pin PYTHONHASHSEED: \"0\" (matches build.zig pinEnv); an unpinned hash seed makes direct python3 steps nondeterministic across runners" >&2
        exit 1
    fi
    if ! grep -q '^  PYTHONIOENCODING: utf-8$' ".github/workflows/$workflow"; then
        echo "check-pins: .github/workflows/$workflow env must pin PYTHONIOENCODING: utf-8 (matches build.zig pinEnv)" >&2
        exit 1
    fi
done
echo "Workflow PYTHONHASHSEED OK: 0 (ci.yml and docs-check.yml env match build.zig pinEnv)"

# Apt sources must be HTTPS in both stages. The snapshot day pins which
# packages apt resolves, but an http:// source has no TLS: a network attacker
# (or a hostile mirror redirect) between builder and snapshot.debian.org can
# serve different .deb bytes at the same pinned path, and the day pin then
# attests nothing. Fetching over https authenticates the archive origin;
# the pinned snapshot still decides the versions.
if grep -q 'deb http://' Dockerfile; then
    echo "check-pins: Dockerfile apt sources must use https:// (found deb http://); a pinned snapshot over plaintext HTTP attests nothing" >&2
    exit 1
fi
https_sources="$(grep -c 'deb https://snapshot\.debian\.org' Dockerfile || true)"
if [[ "$https_sources" != "4" ]]; then
    echo "check-pins: Dockerfile must configure https snapshot sources in both stages (found $https_sources of 4)" >&2
    exit 1
fi
echo "Apt HTTPS OK: 4 snapshot sources in both stages use https://"

# The slim base has no CA bundle, so apt's first https fetch needs one copied
# in from the ca-bundle stage. That stage must be digest-pinned (a floating tag
# swaps the trust roots apt checks the snapshot against) and both apt stages
# must copy from it.
if ! grep -q '^FROM [^[:space:]]*@sha256:[0-9a-f]\{64\} AS ca-bundle$' Dockerfile; then
    echo "check-pins: Dockerfile ca-bundle stage must be FROM <image>@sha256:<64 hex> AS ca-bundle" >&2
    exit 1
fi
ca_copies="$(grep -c '^COPY --from=ca-bundle /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt$' Dockerfile || true)"
if [[ "$ca_copies" != "2" ]]; then
    echo "check-pins: Dockerfile must copy the ca-bundle CA file into both apt stages (found $ca_copies of 2)" >&2
    exit 1
fi
echo "Apt CA bundle OK: digest-pinned ca-bundle stage copied into both stages"

# Both stages must drop the base image's deb822 debian.sources, or apt
# keeps resolving against live deb.debian.org and the pin does nothing.
dropped="$(grep -c 'rm -f /etc/apt/sources.list.d/\*\.list /etc/apt/sources.list.d/\*\.sources' Dockerfile || true)"
if [[ "$dropped" != "2" ]]; then
    echo "check-pins: Dockerfile must remove pre-existing apt sources in both stages (found $dropped of 2)" >&2
    exit 1
fi
echo "Apt source isolation OK"

# The image declares its listen port three times (ENV, EXPOSE, HEALTHCHECK) and
# docker-compose.yml a fourth time in its own healthcheck. They must agree: an
# unset AGAVE_PORT with an unbraced $AGAVE_PORT collapses the probe URL to
# http://localhost/ready, so the probe silently checks port 80 and reports the
# container healthy while the server listens elsewhere.
env_port="$(sed -n 's/^ENV AGAVE_PORT=\([0-9][0-9]*\).*/\1/p' Dockerfile | head -n1)"
expose_port="$(sed -n 's/^EXPOSE \([0-9][0-9]*\).*/\1/p' Dockerfile | head -n1)"
# shellcheck disable=SC2016  # the ${...} below is sed's literal, not a shell expansion
probe_port="$(sed -n 's/.*http:\/\/localhost:\$\${AGAVE_PORT:-\([0-9][0-9]*\)}\/ready.*/\1/p' Dockerfile | head -n1)"
# shellcheck disable=SC2016  # the ${AGAVE_PORT:-...} below is sed's literal pattern, not a shell expansion
compose_probe_port="$(sed -n 's/.*AGAVE_PORT:-\([0-9][0-9]*\)}\/ready.*/\1/p' docker-compose.yml | head -n1)"
if [[ -z "$env_port" || -z "$expose_port" || -z "$probe_port" || -z "$compose_probe_port" ]]; then
    echo "check-pins: could not parse the AGAVE_PORT default from Dockerfile (ENV/EXPOSE/HEALTHCHECK) or docker-compose.yml" >&2
    exit 1
fi
if [[ "$env_port$expose_port$probe_port$compose_probe_port" != "$env_port$env_port$env_port$env_port" ]]; then
    echo "check-pins: port mismatch: ENV=$env_port EXPOSE=$expose_port Dockerfile HEALTHCHECK=$probe_port compose healthcheck=$compose_probe_port" >&2
    exit 1
fi
echo "Listen port OK: $env_port (ENV, EXPOSE, both healthchecks)"

# The runtime user is spelled out in four places: the Dockerfile creates it,
# docker-compose.yml runs as it and mounts the tmpfs it owns, and the CI smoke
# test asserts it. They agree today because someone edited all four. Change the
# UID in the Dockerfile alone and CI still goes green (the smoke test reads the
# id out of the image, which is now the new one, against its own literal, which
# fails loudly there) while compose keeps running the server as an account the
# image does not have and its tmpfs mounts land root-owned. That surfaces as an
# EACCES inside a running container, hours later, not as a red check. All four
# must carry the Dockerfile's numbers.
df_uid="$(sed -n 's/^[[:space:]]*.*useradd -r -u \([0-9][0-9]*\).*/\1/p' Dockerfile | head -n1)"
df_gid="$(sed -n 's/^[[:space:]]*.*groupadd -r -g \([0-9][0-9]*\).*/\1/p' Dockerfile | head -n1)"
compose_user="$(sed -n 's/^[[:space:]]*user: "\([0-9][0-9]*\):\([0-9][0-9]*\)".*/\1:\2/p' docker-compose.yml | head -n1)"
compose_tmpfs="$(sed -n 's/.*uid=\([0-9][0-9]*\),gid=\([0-9][0-9]*\).*/\1:\2/p' docker-compose.yml | head -n1)"
ci_uid="$(sed -n 's/.*expected USER agave (uid \([0-9][0-9]*\)).*/\1/p' scripts/check-docker-image.sh | head -n1)"
if [[ -z "$df_uid" || -z "$df_gid" || -z "$compose_user" || -z "$compose_tmpfs" || -z "$ci_uid" ]]; then
    echo "check-pins: could not parse the runtime uid/gid from Dockerfile, docker-compose.yml or scripts/check-docker-image.sh" >&2
    exit 1
fi
if [[ "$compose_user" != "$df_uid:$df_gid" || "$compose_tmpfs" != "$df_uid:$df_gid" || "$ci_uid" != "$df_uid" ]]; then
    echo "check-pins: runtime uid mismatch: Dockerfile useradd=$df_uid groupadd=$df_gid, compose user:=$compose_user, compose tmpfs uid/gid=$compose_tmpfs, check-docker-image.sh=$ci_uid" >&2
    echo "check-pins: the Dockerfile owns the value; update docker-compose.yml (user:, tmpfs) and the smoke test in scripts/check-docker-image.sh in the same change" >&2
    exit 1
fi
echo "Runtime user OK: $df_uid:$df_gid (Dockerfile, compose user:, compose tmpfs, check-docker-image.sh)"

# The image is built from three files that each spell out the backend and model
# -Denable-* flags: docker-compose.yml (the documented local entry point), the
# ci.yml docker-build job's build-args, and scripts/check-reproducible.sh's
# BUILD_FLAGS. They agree today because someone edited all three; a new
# architecture added to only one of them compiles fine everywhere and ships an
# image, or gates a reproducibility check, that silently does not cover it.
# None of the three can see the others, so compare the lists here.
#
# ENABLE_METAL is unset in compose and CI (macOS-only, unusable in Docker, and
# the Dockerfile already defaults it off) and ENABLE_CPU / ENABLE_BENCH are
# never turned off, so only the flags each side actually spells out are
# compared. compose and CI are the same build and their lists must match
# exactly; check-reproducible.sh builds a deliberately smaller one, so only its
# GPU backends are compared (below).
compose_build_flags="$(
    sed -n '/^[[:space:]]*args:/,/^[[:space:]]*image:/p' docker-compose.yml |
        sed -n 's/^[[:space:]]*\(ENABLE_[A-Z0-9_]*\):[[:space:]]*"\([a-z]*\)".*/\1=\2/p' |
        LC_ALL=C sort
)"
ci_build_flags="$(
    sed -n '/^[[:space:]]*build-args:[[:space:]]*|/,/^[[:space:]]*cache-from:/p' .github/workflows/ci.yml |
        sed -n 's/^[[:space:]]*\(ENABLE_[A-Z0-9_]*\)=[[:space:]]*\([a-z]*\)[[:space:]]*$/\1=\2/p' |
        LC_ALL=C sort
)"
if [[ -z "$compose_build_flags" || -z "$ci_build_flags" ]]; then
    echo "check-pins: could not parse the -Denable-* flag list from docker-compose.yml or ci.yml" >&2
    exit 1
fi
flag_diff="$(comm -3 <(printf '%s\n' "$compose_build_flags") <(printf '%s\n' "$ci_build_flags"))"
if [[ -n "$flag_diff" ]]; then
    echo "check-pins: -Denable-* build-arg mismatch between docker-compose.yml and ci.yml" >&2
    printf '%s\n' "$flag_diff" | sed 's/^\t/  only in ci.yml: /;s/^\([^ ]\)/  only in docker-compose.yml: \1/' >&2
    echo "check-pins: update both files in the same change" >&2
    exit 1
fi
# check-reproducible.sh spells the same flags as -Denable-<slug>=false, one
# quoted array element per line with kebab-case slugs, so fold both sides to
# one spelling and compare every flag it spells out: the four dlopen backends
# (a backend left on here builds a glibc binary while CI's docker-build job
# ships the static musl one) and every model it disables (a model omitted
# here, as qwen4exp once was, compiles into the reproducibility gate while
# the shipped image disables it, so the gate measures a binary nothing
# ships). A model flag the gate deliberately keeps on must stay out of
# BUILD_FLAGS and say so where that list is defined, not pass by omission.
backend_re='^ENABLE_(CUDA|VULKAN|ROCM|WEBGPU)='
compose_backends="$(printf '%s\n' "$compose_build_flags" | grep -E "$backend_re" | LC_ALL=C sort)"
ci_backends="$(printf '%s\n' "$ci_build_flags" | grep -E "$backend_re" | LC_ALL=C sort)"
repro_backends="$(
    sed -n 's/^[[:space:]]*-Denable-\([a-z][a-z0-9-]*\)=false.*$/\1=false/p' scripts/check-reproducible.sh |
        awk 'BEGIN { FS = "=" } $1 ~ /^(cuda|vulkan|rocm|webgpu)$/ { print "ENABLE_" toupper($1) "=" $2 }' |
        LC_ALL=C sort
)"
# Every `-Denable-<slug>=false` the gate spells, folded to the build-arg
# spelling (upper case, dashes to underscores: qwen4-exp is ENABLE_QWEN4_EXP,
# qwen4exp is ENABLE_QWEN4EXP). Each must be a `false` in ci.yml's arg list:
# the gate disabling a model the image keeps, or keeping one the image
# disables by leaving it unspelled while ci.yml spells it `false`, would
# measure a different binary than the one that ships. The sed pattern above
# now carries digits, so qwen4exp is not silently dropped from the parse.
# `=true` spellings fold too (the gate keeps gemma4 on, as the shipped image
# does): a `=false`-only parse would drop ENABLE_GEMMA4=true and let the two
# model sets drift by omission. ENABLE_METAL and ENABLE_BENCH are exempt from
# the include check below: ci.yml omits METAL (macOS-only, Dockerfile default
# off) and BENCH (never built into the image), while the gate spells both
# `=false` explicitly, which is the same build.
repro_flags="$(
    sed -n 's/^[[:space:]]*-Denable-\([a-z][a-z0-9-]*\)=\(true\|false\).*/\1=\2/p' scripts/check-reproducible.sh |
        awk 'BEGIN { FS = "=" } { slug = toupper($1); gsub(/-/, "_", slug); print "ENABLE_" slug "=" $2 }' |
        LC_ALL=C sort
)"
if [[ -z "$compose_backends" || -z "$ci_backends" || -z "$repro_backends" ]]; then
    echo "check-pins: could not parse the backend enable flags from docker-compose.yml, ci.yml or check-reproducible.sh" >&2
    exit 1
fi
backend_mismatch() {
    local name=$1 have=$2
    if [[ "$have" != "$ci_backends" ]]; then
        echo "check-pins: $name does not disable the same GPU backends as ci.yml" >&2
        echo "check-pins:   $name: $(printf '%s ' "$have")" >&2
        echo "check-pins:   ci.yml: $(printf '%s ' "$ci_backends")" >&2
        exit 1
    fi
}
backend_mismatch "docker-compose.yml" "$compose_backends"
backend_mismatch "check-reproducible.sh" "$repro_backends"
# The gate must not disable anything ci.yml keeps enabled (and vice versa:
# the model list ci.yml disables that the gate spells out must match, or the
# two builds measure different model sets). Every repro flag must appear in
# ci.yml with the same value, and every model flag ci.yml disables must be
# spelled by the gate too, unless the gate's header documents keeping it on.
repro_extra="$(comm -23 <(printf '%s\n' "$repro_flags") <(printf '%s\n' "$ci_build_flags") | grep -vE '^ENABLE_(METAL|BENCH)=' || true)"
model_re='^ENABLE_(QWEN35|QWEN4EXP|QWEN4_EXP|GEMMA4|DIFFUSION_GEMMA|DEEPSEEK4|LLAMA4|DFLASH2)='
ci_models="$(printf '%s\n' "$ci_build_flags" | grep -E "$model_re" | LC_ALL=C sort)"
repro_models="$(printf '%s\n' "$repro_flags" | grep -E "$model_re" | LC_ALL=C sort)"
model_gap="$(comm -3 <(printf '%s\n' "$ci_models") <(printf '%s\n' "$repro_models"))"
if [[ -n "$repro_extra" || -n "$model_gap" ]]; then
    echo "check-pins: -Denable-* mismatch between scripts/check-reproducible.sh and ci.yml docker-build" >&2
    if [[ -n "$repro_extra" ]]; then
        printf '%s\n' "$repro_extra" | sed 's/^/  only in check-reproducible.sh: /' >&2
    fi
    if [[ -n "$model_gap" ]]; then
        printf '%s\n' "$model_gap" | sed 's/^\t/  only in ci.yml: /;s/^\([^ ]\)/  only in check-reproducible.sh: \1/' >&2
    fi
    echo "check-pins: the reproducibility gate must build the same model/backend set ci.yml ships; update scripts/check-reproducible.sh BUILD_FLAGS (and its header if a model is deliberately kept on) in the same change" >&2
    exit 1
fi
echo "Image build flags OK: $(printf '%s\n' "$ci_build_flags" | wc -l | tr -d ' ') -Denable-* flag(s) agree (docker-compose.yml, ci.yml, check-reproducible.sh)"

# Comparing the three build-arg lists to each other only proves they agree; it
# says nothing about whether they still cover the options the build exposes.
# build.zig owns that list, and an architecture or backend whose ARG never
# reaches the Dockerfile keeps the build.zig default (on), so the image compiles
# in a model or backend nothing asked for and a "minimal build" quietly ships
# all of them. Compare the Dockerfile's ARGs against build.zig's own
# `b.option(bool, "enable-...")` spellings, slug to slug. A -Denable-* added to
# build.zig fails here until the Dockerfile (and the compose/CI arg lists the
# lines above) carry it.
dockerfile_slugs="$(
    sed -n 's/^ARG ENABLE_\([A-Z0-9_]*\)=.*/\1/p' Dockerfile |
        tr '[:upper:]' '[:lower:]' |
        LC_ALL=C sort
)"
build_slugs="$(
    sed -n 's/.*b\.option(bool, "enable-\([a-z0-9-]*\)".*/\1/p' build.zig |
        tr '-' '_' |
        LC_ALL=C sort
)"
if [[ -z "$dockerfile_slugs" || -z "$build_slugs" ]]; then
    echo "check-pins: could not parse the -Denable-* option list from build.zig or the ARG list from Dockerfile" >&2
    exit 1
fi
flag_gap="$(comm -3 <(printf '%s\n' "$dockerfile_slugs") <(printf '%s\n' "$build_slugs"))"
if [[ -n "$flag_gap" ]]; then
    echo "check-pins: -Denable-* coverage gap between build.zig and the Dockerfile ARG list" >&2
    # Both sides are folded to underscore slugs, so the flag name is rebuilt
    # from the slug (underscores become the -Denable-<slug> dashes) rather than
    # pasted after a literal prefix, which would drop a letter off a slug that
    # happens to start with one.
    while IFS= read -r slug; do
        if [[ "$slug" == $'\t'* ]]; then
            echo "  build.zig only:   -Denable-${slug:1}" | tr '_' '-' >&2
        else
            echo "  Dockerfile only:   -Denable-$slug" | tr '_' '-' >&2
        fi
    done <<<"$flag_gap"
    echo "check-pins: add the ARG to the Dockerfile, and the flag to docker-compose.yml, ci.yml and scripts/check-reproducible.sh" >&2
    exit 1
fi
echo "Image build flags cover build.zig: $(printf '%s\n' "$dockerfile_slugs" | wc -l | tr -d ' ') -Denable-* option(s) declared in the Dockerfile"

# The CI image must carry the real product version. LABEL cannot read files, so
# the Dockerfile falls back to "dev" unless AGAVE_VERSION is passed, and the
# only thing that passes it is the fmt-check job's output read from
# build.zig.zon. Two ways that wiring rots, both silent until someone inspects
# a published image: the docker-build job stops forwarding the output (the
# build still succeeds, the label is "dev"), or someone hardcodes the version
# in the workflow (the next product bump fails the docker build for a reason
# that has nothing to do with the change). Check the wiring, not the value.
# shellcheck disable=SC2016  # the ${{ }} below is the literal GitHub Actions expression, not a shell expansion
if ! grep -q 'AGAVE_VERSION=\${{ needs\.fmt-check\.outputs\.agave-version }}' .github/workflows/ci.yml; then
    echo "check-pins: ci.yml docker-build must pass AGAVE_VERSION from needs.fmt-check.outputs.agave-version" >&2
    echo "check-pins: LABEL cannot read files, so an image built without it ships version 'dev'" >&2
    exit 1
fi
# shellcheck disable=SC2016  # the ${{ }} below is the literal GitHub Actions expression, not a shell expansion
if ! grep -q 'agave-version: \${{ steps\.product-version\.outputs\.agave-version }}' .github/workflows/ci.yml; then
    echo "check-pins: ci.yml fmt-check must expose the .version of build.zig.zon as the agave-version job output" >&2
    exit 1
fi
# The smoke test reads the same value out of the image, so a missing label is a
# red docker-build rather than a mystery for whoever deploys it.
if ! grep -q 'org.opencontainers.image.version' scripts/check-docker-image.sh; then
    echo "check-pins: scripts/check-docker-image.sh must assert org.opencontainers.image.version" >&2
    exit 1
fi
# The job output is filled by the script, not by a sed pasted into the YAML, so
# the read lives in scripts/ where `zig build lint-shell` analyses it and there
# is one implementation to keep correct.
if ! grep -qF 'bash scripts/product-version.sh' .github/workflows/ci.yml; then
    echo "check-pins: ci.yml must read the product version with scripts/product-version.sh, not an inline run: block" >&2
    exit 1
fi
zon_version="$(sed -n 's/^[[:space:]]*\.version[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' build.zig.zon | head -n1)"
if [[ -z "$zon_version" || "$(bash scripts/product-version.sh)" != "$zon_version" ]]; then
    echo "check-pins: scripts/product-version.sh disagrees with build.zig.zon .version" >&2
    exit 1
fi
echo "Image version wiring OK: build.zig.zon .version -> product-version.sh -> fmt-check output -> AGAVE_VERSION -> label and /usr/share/agave/version"

# `zig fmt --check` and `zig build fmt-check` must cover the same files. A path
# added to build.zig's fmt_paths but not to the ci.yml step is formatted locally
# and shipped unformatted; the reverse is a file CI rejects that no local gate
# can reproduce. Neither side can see the other, so compare the two lists here.
# A ci.yml step that stops spelling the command out fails this check rather than
# quietly dropping the comparison.
ci_fmt="$(sed -n 's/^[[:space:]]*run: zig fmt --check \(.*\)$/\1/p' .github/workflows/ci.yml | head -n1)"
build_fmt_paths="$(sed -n 's/^.*const fmt_paths = \[_\]\[\]const u8{ \(.*\) };.*/\1/p' build.zig | head -n1)"
# Directories are spelled with a trailing slash on both sides ("src/" here,
# "src/" on the command line); bare file names must not gain one.
build_fmt="$(printf '%s\n' "$build_fmt_paths" |
    grep -oE '"[^"]+"' | tr -d '"' |
    awk '{ if ($0 ~ /\/$/) print; else print $0 }' |
    tr '\n' ' ' | tr -s '[:space:]' ' ' | sed 's/^ *//;s/ *$//')"
ci_fmt_norm="$(printf '%s\n' "$ci_fmt" | tr -s '[:space:]' ' ' | sed 's/^ *//;s/ *$//')"
if [[ -z "$ci_fmt_norm" || -z "$build_fmt" ]]; then
    echo "check-pins: could not parse the zig fmt path list from ci.yml fmt-check or build.zig fmt_paths" >&2
    echo "check-pins: ci_fmt='$ci_fmt_norm' build_fmt='$build_fmt'" >&2
    exit 1
fi
if [[ "$ci_fmt_norm" != "$build_fmt" ]]; then
    echo "check-pins: zig fmt path mismatch: ci.yml fmt-check checks '$ci_fmt_norm', build.zig fmt_paths checks '$build_fmt'" >&2
    exit 1
fi
echo "Zig fmt paths OK: $ci_fmt_norm (ci.yml fmt-check, build.zig fmt_paths)"

# ruff.toml owns the ruff version: required-version gates every run, and
# scripts/lint-python.sh resolves its uvx fetch from the same file. The CI job
# must call that script rather than spelling out its own invocation, otherwise a
# check added to the script passes locally and never runs remotely.
ruff_pin="$(sed -n 's/^[[:space:]]*required-version[[:space:]]*=[[:space:]]*"==\([^"]*\)".*/\1/p' ruff.toml | head -n1)"
if [[ -z "$ruff_pin" ]]; then
    echo "check-pins: could not parse required-version from ruff.toml" >&2
    exit 1
fi
# shellcheck disable=SC2016  # the ${PIN} below is the literal text being matched, not an expansion
if ! grep -qF 'ruff@${PIN}' scripts/lint-python.sh; then
    echo "check-pins: scripts/lint-python.sh must fetch the pinned ruff from ruff.toml (uvx ruff@\${PIN})" >&2
    exit 1
fi
if ! grep -q 'run: bash scripts/lint-python.sh' .github/workflows/ci.yml; then
    echo "check-pins: ci.yml lint-python must run 'bash scripts/lint-python.sh' (the single entry point)" >&2
    exit 1
fi
echo "Ruff pin OK: $ruff_pin (ruff.toml, scripts/lint-python.sh, ci.yml lint-python)"

# package.json packageManager is what scripts/lint-web.sh gates a local run on;
# ci.yml names the same version for setup-bun. If the two drift, CI lints with a
# different bun than the one a developer's `zig build lint-web` verified.
bun_pin="$(sed -n 's/.*"packageManager": "bun@\([^"]*\)".*/\1/p' package.json | head -n1)"
ci_bun_pin="$(sed -n 's/.*bun-version: "\([^"]*\)".*/\1/p' .github/workflows/ci.yml | head -n1)"
if [[ -z "$bun_pin" || -z "$ci_bun_pin" ]]; then
    echo "check-pins: could not parse packageManager bun@<version> from package.json and bun-version from ci.yml" >&2
    exit 1
fi
if [[ "$bun_pin" != "$ci_bun_pin" ]]; then
    echo "check-pins: package.json packageManager (bun@$bun_pin) != ci.yml setup-bun bun-version ($ci_bun_pin)" >&2
    exit 1
fi
engines_bun="$(sed -n 's/^[[:space:]]*"bun": "\([^"]*\)".*/\1/p' package.json | head -n1)"
if [[ "$engines_bun" != "$bun_pin" ]]; then
    echo "check-pins: package.json engines.bun ($engines_bun) != packageManager (bun@$bun_pin)" >&2
    exit 1
fi
# @types/bun is the type surface of one bun release, and tsconfig types every
# file against it: the two are the same version by construction, so they are one
# pin spelled twice. They agree today because one bump edited both. Bump
# packageManager alone and `bun install` still succeeds, `tsc` typechecks the UI
# against a bun API that the pinned runner no longer has, and nothing in the
# tree reports it. Same rule as the Zig pin (three files) and the ruff pin
# (ruff.toml and the uvx line): every spelling carries the number.
types_bun="$(sed -n '/"devDependencies"/,/^[[:space:]]*}/p' package.json |
    sed -n 's/^[[:space:]]*"@types\/bun": "\([^"]*\)".*/\1/p')"
if [[ -z "$types_bun" ]]; then
    echo "check-pins: could not parse the @types/bun pin from package.json devDependencies" >&2
    exit 1
fi
if [[ "$types_bun" != "$bun_pin" ]]; then
    echo "check-pins: package.json @types/bun ($types_bun) != the bun pin ($bun_pin)" >&2
    echo "check-pins: tsconfig types every file against @types/bun; bump both in the same change" >&2
    exit 1
fi
echo "Bun pin OK: $bun_pin (packageManager, engines.bun, @types/bun, ci.yml setup-bun)"

# Node floor: lint-web.sh owns it (oxlint RuleTester needs Node 22+ and
# refuses bun). The floor was spelled only there, so a clean clone gave
# nvm/fnm/volta nothing to read and a contributor on Node 20 learned of the
# floor halfway through lint-web, after bun install. engines.node and
# .nvmrc are the machine-readable spellings; reconcile all three here the
# same way as the bun pin, so bumping one without the others fails locally.
node_floor_major="$(sed -n 's/^readonly node_floor_major=//p' scripts/lint-web.sh | head -n1)"
engines_node="$(sed -n 's/^[[:space:]]*"node": "\([^"]*\)".*/\1/p' package.json | head -n1)"
nvmrc_node="$(tr -d '[:space:]' < .nvmrc 2>/dev/null || true)"
if [[ -z "$node_floor_major" || -z "$engines_node" || -z "$nvmrc_node" ]]; then
    echo "check-pins: could not parse the Node floor (lint-web.sh node_floor_major, package.json engines.node, .nvmrc)" >&2
    exit 1
fi
if [[ "$engines_node" != ">=$node_floor_major" ]]; then
    echo "check-pins: package.json engines.node ($engines_node) != >=$node_floor_major (scripts/lint-web.sh node_floor_major); bump both in the same change" >&2
    exit 1
fi
if [[ "$nvmrc_node" != "$node_floor_major" ]]; then
    echo "check-pins: .nvmrc ($nvmrc_node) != $node_floor_major (scripts/lint-web.sh node_floor_major); bump both in the same change" >&2
    exit 1
fi
echo "Node floor OK: >=$node_floor_major (lint-web.sh node_floor_major, package.json engines.node, .nvmrc)"

# Vendored third-party source has to be traceable too. tools/oxlint/anti-slop is
# a copy of dmmulroy/anti-slop, and the upstream commit it was copied from was
# never recorded, so the sha256 manifest is the only provenance anchor the tree
# has: a rule that no longer hashes to its recorded value is a local edit wearing
# third-party clothing, and the lint gate would load it as if it were upstream.
vendored_dir="tools/oxlint/anti-slop"
vendored_manifest="$vendored_dir/VENDORED.sha256"
if command -v sha256sum >/dev/null 2>&1; then
    sha_cmd=(sha256sum)
elif command -v shasum >/dev/null 2>&1; then
    # macOS ships no coreutils sha256sum; shasum is the same tool by another name.
    sha_cmd=(shasum -a 256)
else
    sha_cmd=()
fi
if [[ ${#sha_cmd[@]} -eq 0 ]]; then
    echo "check-pins: no sha256sum or shasum on PATH; install one and rerun (the vendored source manifest check needs it)" >&2
    exit 1
elif [[ ! -f "$vendored_manifest" ]]; then
    echo "check-pins: $vendored_manifest is missing; the vendored anti-slop copy must stay hash-anchored" >&2
    exit 1
else
    vendored_fail=0
    while read -r want rel; do
        [[ -n "$want" && -n "$rel" ]] || continue
        if [[ ! -f "$vendored_dir/$rel" ]]; then
            echo "check-pins: $vendored_manifest lists $rel, which is no longer in the tree" >&2
            vendored_fail=1
            continue
        fi
        got="$("${sha_cmd[@]}" "$vendored_dir/$rel" | cut -d' ' -f1)"
        if [[ "$got" != "$want" ]]; then
            echo "check-pins: $rel is not the vendored copy $vendored_manifest records ($got != $want)" >&2
            vendored_fail=1
        fi
    done <"$vendored_manifest"
    # The other direction: an unlisted .ts file loads as a rule nobody anchored.
    while read -r rel; do
        if ! grep -qF -- "  $rel" "$vendored_manifest"; then
            echo "check-pins: $rel is not in $vendored_manifest; re-vendor and regenerate it" >&2
            vendored_fail=1
        fi
    done < <(cd "$vendored_dir" && find . -type f -name '*.ts' | sed 's|^\./||' | LC_ALL=C sort)
    if [[ "$vendored_fail" -ne 0 ]]; then
        exit 1
    fi
    echo "Vendored source OK: $vendored_dir matches $vendored_manifest"
fi

# The bun patches are the same class of input, and the only one nothing hashes.
# `bun install` applies vendor/patches/*.patch to the resolved package on every
# install, from the working tree, before any script runs: an edit to that file
# rewrites node_modules/@rikalabs/oxlint-standards so the strict preset enables
# a different rule set, and package.json, bun.lock and the vendored manifest
# above all stay byte-identical, so nothing in the tree records the change.
# .oxlintrc.json extends that preset, so the edit decides which rules lint-web
# enforces against the whole src/web tree. A patch whose bytes drifted from
# VENDORED.sha256 is either a re-vendor nobody reviewed or a turn of the lint
# gate, and the manifest is where that shows up.
patches_dir="vendor/patches"
patches_manifest="$patches_dir/VENDORED.sha256"
if [[ ${#sha_cmd[@]} -eq 0 ]]; then
    echo "check-pins: no sha256sum or shasum on PATH; install one and rerun (the patch manifest check needs it)" >&2
    exit 1
elif [[ ! -f "$patches_manifest" ]]; then
    echo "check-pins: $patches_manifest is missing; the patches bun install applies must stay hash-anchored" >&2
    exit 1
else
    patches_fail=0
    while read -r want rel; do
        [[ -n "$want" && -n "$rel" ]] || continue
        if [[ ! -f "$patches_dir/$rel" ]]; then
            echo "check-pins: $patches_manifest lists $rel, which is no longer in the tree" >&2
            patches_fail=1
            continue
        fi
        got="$("${sha_cmd[@]}" "$patches_dir/$rel" | cut -d' ' -f1)"
        if [[ "$got" != "$want" ]]; then
            echo "check-pins: $rel is not the patch $patches_manifest records ($got != $want)" >&2
            echo "check-pins: bun install applies it to node_modules before any lint runs; regenerate the manifest deliberately" >&2
            patches_fail=1
        fi
    done <"$patches_manifest"
    # The other direction: an unlisted .patch is applied, or merely present with
    # nothing anchoring it, so a patchedDependencies entry can point at one
    # without any manifest change.
    while read -r rel; do
        if ! grep -qF -- "  $rel" "$patches_manifest"; then
            echo "check-pins: $rel is in $patches_dir but not in $patches_manifest; re-patch and regenerate it" >&2
            patches_fail=1
        fi
    done < <(cd "$patches_dir" && find . -type f -name '*.patch' | sed 's|^\./||' | LC_ALL=C sort)
    # A patchedDependencies entry whose patch is missing, or is not in the
    # manifest, is the same hole one level up: package.json then claims a
    # version is patched and the patch is unaccounted for. The value is the
    # path relative to the repo root, so it is both what the file is called on
    # disk and the name the manifest records.
    while read -r rel; do
        [[ -n "$rel" ]] || continue
        if [[ "$rel" != vendor/patches/* ]]; then
            echo "check-pins: package.json patchedDependencies points outside vendor/patches ($rel)" >&2
            patches_fail=1
        elif [[ ! -f "$ROOT/$rel" ]]; then
            echo "check-pins: package.json patchedDependencies patches $rel, which is not a file" >&2
            patches_fail=1
        elif ! grep -qF -- "${rel#vendor/patches/}" "$patches_manifest"; then
            echo "check-pins: package.json patchedDependencies patches $rel, which $patches_manifest does not record" >&2
            patches_fail=1
        fi
    done < <(sed -n '/"patchedDependencies"/,/^[[:space:]]*}/p' package.json |
        sed -n 's/^[[:space:]]*"[^"]*@[^"]*":[[:space:]]*"\([^"]*\)".*/\1/p')
    if [[ "$patches_fail" -ne 0 ]]; then
        exit 1
    fi
    echo "Patch source OK: $patches_dir matches $patches_manifest"
fi

# Every pyproject.toml that ships a uv.lock must have that lock agree with its
# pins. A lock written before a pin tightened (research/kernels/ once recorded
# "numpy" and "torch" with no specifier) resolves to versions the manifest no
# longer allows, and `uv sync --frozen` then installs what the lock says rather
# than what the manifest pins. `uv lock --check` re-resolves from the lock, so
# it needs no network.
uv_pin="0.13.15"
if ! command -v uv >/dev/null 2>&1; then
    # Fail closed. Skipping here made `zig build check` green without ever
    # checking a lockfile on any machine without uv, and the fmt-check job
    # installed no uv either, so CI skipped it too: a stale uv.lock shipped
    # silently. fmt-check now installs the pinned uv (setup-uv, version
    # checked below against ci.yml); a local run without uv fails naming the
    # install, exactly like lint-shell.sh fails without shellcheck.
    echo "check-pins: uv not on PATH; install uv ${uv_pin} and rerun (the uv.lock freshness check needs it)" >&2
    exit 1
else
    # Exact local pin, same rule lint-web applies to bun: a newer uv resolves
    # the same pyproject to different lock contents than the pinned CI uv
    # wrote, so `uv lock --check` passing locally proved nothing about CI.
    uv_got="$(uv --version 2>/dev/null | sed -n 's/^uv \([0-9][0-9.]*\).*/\1/p' | head -n1)"
    if [[ "$uv_got" != "$uv_pin" ]]; then
        echo "check-pins: uv ${uv_got:-unknown} != the uv pin (${uv_pin}); install uv ${uv_pin} (CI setup-uv installs it) and rerun" >&2
        exit 1
    fi
    # `uv lock --check` also wants a writable cache, and the failure it reports
    # for an unwritable one looks exactly like a stale lock. A sandbox or a
    # container running as a different user cannot open $HOME/.cache/uv, so the
    # second attempt moves the cache somewhere writable; only if that fails too
    # is the lock really out of date. Without the retry the check reports a
    # disagreement that does not exist, and a gate that cries wolf is ignored.
    uv_check_ok() {
        local cache
        if (cd "$1" && uv lock --check >/dev/null 2>&1); then return 0; fi
        cache="$(mktemp -d)"
        (cd "$1" && UV_CACHE_DIR="$cache" uv lock --check >/dev/null 2>&1)
        local status=$?
        rm -rf "$cache"
        return "$status"
    }
    for dir in tests research/kernels research/kernels/tilelang; do
        [[ -f "$dir/pyproject.toml" && -f "$dir/uv.lock" ]] || continue
        if ! uv_check_ok "$dir"; then
            echo "check-pins: $dir/uv.lock disagrees with $dir/pyproject.toml; run 'uv lock' in $dir" >&2
            exit 1
        fi
    done
    echo "uv lock OK: tests/uv.lock, research/kernels/uv.lock, research/kernels/tilelang/uv.lock match their pyproject.toml"
fi

# The one uv version, spelled the same way the bun pin is: setup-uv installs
# it in the lint-python and fmt-check jobs, and the two spellings must agree
# or CI freshness-checks locks with a different uv than the one that wrote
# them. setup-uv's `version:` cannot read ruff.toml, so the workflows
# themselves are the second spelling and this parse is the reconciliation:
# every setup-uv version line in every workflow must name the same pin. A
# spelling appearing later (a new job's setup-uv in ci.yml, docs-check.yml or
# golden_tests.yml) is checked by the same loop over .github/workflows/*.yml,
# not by adding a cell to a table someone must remember to extend. Parsing
# ci.yml alone left a setup-uv added to another workflow unchecked. uv_pin is
# defined above the local uv version gate and reused here.
uv_pins_found=0
for wf in .github/workflows/*.yml; do
    [[ -e "$wf" ]] || continue
    while IFS= read -r ci_pin; do
        [[ -n "$ci_pin" ]] || continue
        uv_pins_found=1
        if [[ "$ci_pin" != "$uv_pin" ]]; then
            echo "check-pins: $wf setup-uv version ($ci_pin) != the uv pin ($uv_pin); bump both in the same change" >&2
            exit 1
        fi
    done <<<"$(sed -n 's/^[[:space:]]*version: "\([^"]*\)".*/\1/p' "$wf")"
done
if ((uv_pins_found == 0)); then
    echo "check-pins: could not parse any setup-uv version from .github/workflows/*.yml" >&2
    exit 1
fi
echo "Uv pin OK: $uv_pin (setup-uv in every workflow job)"

# The CI Python interpreter is an exact patch pin, not the runner image's
# floating python3: every hosted job that invokes `python3 scripts/...`
# installs this release with `uv python install` first (ci.yml fmt-check and
# python-tests, docs-check.yml check-docs), and this check keeps every
# workflow spelling and the pin from drifting. A job that runs the bare
# runner python3 without installing the pin is the hole this closes: a
# runner image bump silently moves it to a new interpreter while the
# python-tests job stays pinned. (.python-version itself stays the local
# floor that doctor.sh and test-python.sh enforce; CI installs the exact
# patch above the floor so a runner image bump cannot move the suites
# silently.)
python_ci_pin="3.12.14"
for wf in .github/workflows/*.yml; do
    [[ -e "$wf" ]] || continue
    if grep -q 'python3 scripts/' "$wf"; then
        if ! grep -q "uv python install ${python_ci_pin}" "$wf"; then
            echo "check-pins: $wf runs 'python3 scripts/...' without 'uv python install ${python_ci_pin}'; install the pinned interpreter before the first python3 step, bump the pin in both files together" >&2
            exit 1
        fi
    fi
done
# Every `uv python install` spelling in every workflow must name this same
# pin, so a job cannot bump only its own interpreter silently.
for wf in .github/workflows/*.yml; do
    [[ -e "$wf" ]] || continue
    while IFS= read -r ci_py_pin; do
        [[ -n "$ci_py_pin" ]] || continue
        if [[ "$ci_py_pin" != "$python_ci_pin" ]]; then
            echo "check-pins: $wf uv python install ($ci_py_pin) != the Python pin ($python_ci_pin); bump both in the same change" >&2
            exit 1
        fi
    done <<<"$(sed -n 's/^[[:space:]]*run: uv python install \([0-9][0-9.]*\)[[:space:]]*$/\1/p' "$wf")"
done
echo "Python pin OK: $python_ci_pin (every workflow job running python3 scripts/... installs it via uv python install; .python-version remains the local floor)"

# glslangValidator pin for the committed SPIR-V set. SPIR-V word 2 embeds
# the generator, so the byte-compare in check-shader-artifacts.sh is only
# exact for the release that produced the committed .spv files (generator
# word 0x0008000b, tool version 11). The pin lives in that script as
# GLSLANG_PIN; docs/KERNELS.md restates it. Reconcile both here so a pin
# bump cannot leave the checker refusing the tool that regenerated the
# artifacts (or the docs naming a different release).
glslang_pin="$(sed -n 's/^GLSLANG_PIN="\([0-9][0-9]*\)".*/\1/p' scripts/check-shader-artifacts.sh | head -n1)"
if [[ -z "$glslang_pin" ]]; then
    echo "check-pins: could not parse GLSLANG_PIN default from scripts/check-shader-artifacts.sh" >&2
    exit 1
fi
if ! grep -q "glslangValidator (GLSLANG_PIN in the script, default ${glslang_pin}" docs/KERNELS.md; then
    echo "check-pins: docs/KERNELS.md glslangValidator pin != scripts/check-shader-artifacts.sh GLSLANG_PIN (${glslang_pin}); bump both in the same change" >&2
    exit 1
fi
# An env override that differs from the pin reopens the =skip hole: the
# SPIR-V leg compared against the wrong generator (or none) while
# exiting 0. The script must reject it outright, not honour it.
if ! grep -q 'GLSLANG_VERSION.*overrides the pinned major' scripts/check-shader-artifacts.sh; then
    echo "check-pins: scripts/check-shader-artifacts.sh must reject a GLSLANG_VERSION override of the pin; an ambient env var must not weaken the byte-compare" >&2
    exit 1
fi
echo "Glslang pin OK: $glslang_pin (scripts/check-shader-artifacts.sh, docs/KERNELS.md)"

# The golden-tests Vulkan leg installs the LunarG SDK in CI
# (scripts/install-vulkan-sdk.sh, called from golden_tests.yml). That pin is
# the only spelling of the SDK version, so nothing reconciles it: dropping
# the =${VULKAN_SDK_VERSION} suffix turns the leg back into a floating apt
# install with no red check, the same hole the Zig SHA and glslang pins
# above close for their tools. Require the one pinned assignment and the
# one pinned install line.
vulkan_sdk_pin="1.4.313.0~rc3-1lunarg24.04-1"
vulkan_sdk_assignments="$(grep -c '^VULKAN_SDK_VERSION="' scripts/install-vulkan-sdk.sh || true)"
vulkan_sdk_installs="$(grep -c 'vulkan-sdk=' scripts/install-vulkan-sdk.sh || true)"
if [[ "$vulkan_sdk_assignments" != "1" || "$vulkan_sdk_installs" != "1" ]]; then
    echo "check-pins: scripts/install-vulkan-sdk.sh must pin vulkan-sdk exactly once (found $vulkan_sdk_assignments assignment(s), $vulkan_sdk_installs pinned install line(s))" >&2
    echo "check-pins: an unpinned vulkan-sdk install follows whatever LunarG republishes that day" >&2
    exit 1
fi
vulkan_sdk_found="$(sed -n 's/^VULKAN_SDK_VERSION="\([^"]*\)".*/\1/p' scripts/install-vulkan-sdk.sh | head -n1)"
if [[ -z "$vulkan_sdk_found" ]]; then
    echo "check-pins: could not parse VULKAN_SDK_VERSION from scripts/install-vulkan-sdk.sh" >&2
    exit 1
fi
if [[ "$vulkan_sdk_found" != "$vulkan_sdk_pin" ]]; then
    echo "check-pins: scripts/install-vulkan-sdk.sh VULKAN_SDK_VERSION ($vulkan_sdk_found) != the pinned SDK ($vulkan_sdk_pin); bump both in the same change" >&2
    exit 1
fi
echo "Vulkan SDK pin OK: $vulkan_sdk_pin (scripts/install-vulkan-sdk.sh)"

# .python-version is the floor every Python gate reads (test-python.sh,
# doctor.sh, check-docs.py's guard), and the PEP 723 headers on the gate
# scripts restate it as requires-python. Nothing reconciled the restatements:
# bumping .python-version leaves check-docs.py guarding the old floor and the
# headers advertising it, so an interpreter at the old floor fails mid-import
# on a new-floor-only name instead of at the floor check. Require every
# spelling to name the .python-version value.
py_floor="$(tr -d '[:space:]' < .python-version)"
if [[ -z "$py_floor" ]]; then
    echo "check-pins: could not parse .python-version" >&2
    exit 1
fi
py_floor_minor="${py_floor#*.}"
py_floor_minor="${py_floor_minor%%.*}"
py_guard="(3, ${py_floor_minor#0})"
py_header=">=${py_floor}"
py_pin_fail=0
for py_file in scripts/check-docs.py scripts/check-third-party-notices.py scripts/perf-gate.py scripts/xctrace_report.py; do
    if ! grep -qF "# requires-python = \"${py_header}\"" "$py_file"; then
        echo "check-pins: $py_file requires-python must be \"${py_header}\" (.python-version)" >&2
        py_pin_fail=1
    fi
done
if ! grep -qF "$py_guard" scripts/check-docs.py; then
    echo "check-pins: scripts/check-docs.py version_info guard must name $py_guard (.python-version)" >&2
    py_pin_fail=1
fi
if ((py_pin_fail)); then
    exit 1
fi
echo "Python floor OK: $py_floor (.python-version, PEP 723 headers, check-docs.py guard)"

# Every external action is pinned to a full commit SHA, not a tag or branch.
# A tag is mutable upstream, so a `uses: actions/checkout@v7` step runs
# whatever the tag points at on the day, and a retag or a compromised release
# changes CI code without any diff in this tree. Dependabot's github-actions
# entry bumps the SHA and its `# vX` comment together, so the pin costs one
# bump. Local actions (`uses: ./...`) name this tree and are exempt. The
# composite action under .github/actions/ is scanned too: it wraps an
# external action, so an unpinned ref there would be invisible to a
# workflows-only scan. Nothing before this check required the SHA form, so a
# tag pin merged cleanly and only actionlint-style review could catch it.
action_pin_fail=0
for wf in .github/workflows/*.yml .github/actions/*/action.yml; do
    [[ -e "$wf" ]] || continue
    while IFS= read -r ref; do
        [[ -n "$ref" ]] || continue
        case "$ref" in
        ./*) continue ;;
        esac
        if [[ ! "$ref" =~ @[0-9a-f]{40}$ ]]; then
            echo "check-pins: $wf: action '$ref' is not pinned to a full 40-char commit SHA" >&2
            action_pin_fail=1
        fi
    done <<<"$(sed -n 's/^[[:space:]]*- *uses: *\([^[:space:]#]*\).*/\1/p; s/^[[:space:]]*uses: *\([^[:space:]#]*\).*/\1/p' "$wf")"
done
if ((action_pin_fail)); then
    exit 1
fi
echo "Action pins OK: every external action in .github/workflows and .github/actions is pinned to a full commit SHA"

# Token scope: every workflow must declare `permissions: contents: read` at
# the top level, and every actions/checkout must set persist-credentials:
# false. A missing top-level block inherits the repository default token
# scope, which historically is permissive (write to contents, actions,
# packages); a job that later needs one narrow grant (docker-build's
# actions: write for the GHA build cache) spells it per-job while the
# workflow default stays read-only. persist-credentials: false keeps the
# checkout token out of the runner's git config, so a compromised build
# step cannot reuse it after checkout. Both properties hold in every
# workflow today only because every author remembered them; nothing
# enforced them, so a new workflow copied from a tutorial would ship the
# defaults silently. Scan every workflow file, same loop as the action
# pins above, so a new file is covered without extending a list.
#
# Presence of `contents: read` alone is not the gate: a top-level block
# gains `contents: write` beside it and every presence test still passes.
# The read grant must be the only top-level grant (plus the scalar
# `permissions: read-all` spelling, which grants nothing more), and the
# one job-level widening this tree needs is named below so a second
# `*: write` grant added anywhere cannot pass by the same omission.
# Grants not listed for the docker-build job fail closed here.
gha_perm_fail=0
for wf in .github/workflows/*.yml; do
    [[ -e "$wf" ]] || continue
    if ! grep -q '^permissions:' "$wf"; then
        echo "check-pins: $wf has no top-level permissions: block; default token scope is repository-configured and may be writable" >&2
        gha_perm_fail=1
    elif grep -q '^permissions: read-all' "$wf"; then
        : # read-all grants read everywhere and nothing more; nothing to forbid
    elif ! grep -q '^permissions:$' "$wf"; then
        echo "check-pins: $wf top-level permissions must be the block form with contents: read (or read-all)" >&2
        gha_perm_fail=1
    elif ! sed -n '/^permissions:/,/^[^[:space:]]/p' "$wf" | grep -q '^[[:space:]]*contents: read'; then
        echo "check-pins: $wf top-level permissions must grant contents: read" >&2
        gha_perm_fail=1
    elif sed -n '/^permissions:/,/^[^[:space:]]/p' "$wf" | grep -qE '^[[:space:]]*[a-z-]+:[[:space:]]*(write|none)'; then
        extra_perm="$(sed -n '/^permissions:/,/^[^[:space:]]/p' "$wf" | grep -E '^[[:space:]]*[a-z-]+:[[:space:]]*(write|none)' | head -n1 | sed 's/^[[:space:]]*//')"
        echo "check-pins: $wf top-level permissions grant more than contents: read ($extra_perm); a write grant beside the read grant passed every presence test" >&2
        gha_perm_fail=1
    fi
    # Job-level blocks indent wider than the top level. The only one this
    # tree grants is ci.yml docker-build's actions: write (GHA build cache
    # export), beside contents: read. Any other write grant, and any job
    # block in any other workflow, fails here.
    while IFS= read -r job_perm; do
        [[ -n "$job_perm" ]] || continue
        case "$wf:$job_perm" in
        .github/workflows/ci.yml:actions:write) ;;
        *)
            echo "check-pins: $wf job-level permission '$job_perm' is not the one allowed grant (ci.yml docker-build actions: write)" >&2
            gha_perm_fail=1
            ;;
        esac
    done <<<"$(grep -E '^[[:space:]]{6,}[a-z-]+: write' "$wf" | sed 's/^[[:space:]]*//;s/: write$/:write/' | LC_ALL=C sort -u || true)"
    while IFS= read -r checkout_line; do
        [[ -n "$checkout_line" ]] || continue
        checkout_lineno="$(printf '%s' "$checkout_line" | cut -d: -f1)"
        if ! sed -n "${checkout_lineno},$((checkout_lineno + 3))p" "$wf" | grep -q 'persist-credentials: false'; then
            echo "check-pins: $wf:$checkout_lineno actions/checkout must set persist-credentials: false" >&2
            gha_perm_fail=1
        fi
    done <<<"$(grep -n 'uses: actions/checkout@' "$wf" || true)"
done
if ((gha_perm_fail)); then
    exit 1
fi
echo "Workflow token scope OK: every workflow is contents: read and every checkout sets persist-credentials: false"

# Network fetches that can hang must carry their own bound. The CI installs
# already do (ci.yml shellcheck fetch, install-vulkan-sdk.sh key fetch):
# --retry with --connect-timeout and --max-time, so a stalled host fails in
# seconds instead of holding the job to its timeout. fetch-changelogs.sh's
# changelog curl carried none of it, so a manual refresh could wait on a
# dead host indefinitely. Requiring the flags on every curl line in scripts/
# (the one shell tree lint-shell gates) keeps a future fetch from dropping
# them unnoticed; the workflow inline fetch and the Dockerfile toolchain
# fetch are checked beside them (the Dockerfile fetch builds the image the
# docker-build job ships, so a hung ziglang.org held that job for its full
# 60-minute timeout with no bound at all).
fetch_bounds_fail=0
for fetch_file in scripts/*.sh .github/workflows/ci.yml Dockerfile; do
    [[ -e "$fetch_file" ]] || continue
    while IFS= read -r curl_line; do
        [[ -n "$curl_line" ]] || continue
        curl_lineno="$(printf '%s' "$curl_line" | cut -d: -f1)"
        context="$(sed -n "${curl_lineno},$((curl_lineno + 2))p" "$fetch_file")"
        if ! grep -q -- '--max-time' <<<"$context" || ! grep -q -- '--connect-timeout' <<<"$context"; then
            echo "check-pins: $fetch_file:$curl_lineno curl without --connect-timeout/--max-time (bounded fetches only; a hung host holds the step)" >&2
            fetch_bounds_fail=1
        fi
    # Executable fetches only: an echo example or a comment naming curl is
    # not a fetch, and neither is this grep's own pattern line.
    done <<<"$(grep -nE '(^|[;&|[:space:]!])curl[[:space:]]+-' "$fetch_file" | grep -vE ':[[:space:]]*(#|echo |grep )' || true)"
done
if ((fetch_bounds_fail)); then
    exit 1
fi
echo "Network fetch bounds OK: every curl in scripts/, ci.yml and Dockerfile carries --connect-timeout and --max-time"

# Every third-party requirement names one version. A range ("torch>=2.10",
# "oxlint@^1.57.0", "~1.2") resolves to a different tree on every resolve, so
# the lock stops describing what anyone reviewed, and a compromised or merely
# surprising release lands without a manifest diff. Exact pins move by a
# deliberate commit (Dependabot opens one), which is the record the audit trail
# is made of. Both manifest dialects express that: npm/bun write a bare version
# ("oxlint": "1.57.0"), PEP 508 writes "==". Extras and environment markers are
# compared on the specifier text, not resolved.
#
# A `file:`/`link:` spec is exempt: it names a directory in this repository
# (`vendor/react` and `vendor/react-dom`, the preact/compat shims), so it is
# pinned by the commit, not by a version. Everything from a registry is checked.
exact_pin_fail=0
check_exact_pins() {
    local file=$1
    local spec
    while IFS= read -r spec; do
        [[ -n "$spec" ]] || continue
        if [[ "$spec" == file:* || "$spec" == link:* ]]; then
            continue
        fi
        if [[ ! "$spec" =~ ^[A-Za-z0-9._-]+(==)?[0-9][A-Za-z0-9._+-]*(\[[^]]+\])?(\;.*)?$ ]]; then
            echo "check-pins: $file: '$spec' does not pin one exact version" >&2
            exact_pin_fail=1
        fi
    done
}

# package.json dependencies and devDependencies (npm/bun semver) and
# pyproject dependencies (PEP 508) sit behind different syntaxes, so each is
# listed with its own parser rather than a regex that would have to cover both.
# Both package.json blocks are checked: a range in the production block reaches
# the shipped bundle. The range end is a bare closing brace, which no entry line
# ("name": "version") can contain.
for block in dependencies devDependencies; do
    check_exact_pins "package.json ${block}" < <(
        sed -n "/\"${block}\"/,/^[[:space:]]*}/p" package.json |
            sed -n 's/^[[:space:]]*"[^"]*"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p'
    )
done

# Every quoted requirement token inside a dependency array, optional extras
# and markers included. Only the arrays are read, so the quoted values of other
# fields (name, description, requires-python) cannot be mistaken for a pin.
# shellcheck disable=SC2016  # awk's $0 and /"[^"]+"/ below are the awk language, not the shell
check_exact_pins "pyproject dependencies" < <(
    # -exec ... + rather than -print0 | xargs -0: `-0` is a GNU xargs option
    # that BSD/macOS xargs rejects, and this runs on a macOS workstation too.
    find tests research -name pyproject.toml -not -path '*/.venv/*' -exec awk '
            /^[[:space:]]*(dependencies|\[project\.optional-dependencies\])/ { in_deps = 1 }
            in_deps {
                while (match($0, /"[^"]+"/)) {
                    print substr($0, RSTART + 1, RLENGTH - 2)
                    $0 = substr($0, RSTART + RLENGTH)
                }
                if ($0 ~ /\]/) { in_deps = 0 }
            }
        ' {} +
)

# A PEP 723 block (`# /// script`) turns any Python file in the tree into its own
# environment: `uv run scripts/brand-glyphs.py` resolves the requirements in its
# header against PyPI, with no lockfile in between. A range written there
# ("fonttools>=4.66") ships code from whatever satisfies it that day, and no
# other check here can see it, because the requirement is not in a pyproject.toml
# and not in any uv.lock. The header is the only manifest such a script has, so
# it is the only place the pin can be enforced; scripts/brand-glyphs.py
# (fonttools) and the two numpy scripts under research/ and tools/ name one.
#
# A `# dependencies = []` header is fine and carries no token, so the three
# stdlib-only scripts are skipped by the same parse. The list is read as a
# block from `dependencies = [` to the first line ending the list, not as one
# line: a header that wraps across lines is the same header to uv, so a
# single-line read would let a range through as soon as someone reformatted it.
pep723_fail=0
while IFS= read -r pep723_file; do
    # Collected into a variable rather than read from a second `< <(...)`:
    # bash 3.2, which is what /bin/bash still is on macOS, cannot parse a
    # process substitution nested inside the one driving the outer loop and
    # dies with "bad substitution: no closing `)'".
    # shellcheck disable=SC2016  # awk's $0 and /^# dependencies = \[/ are the awk language, not the shell
    pep723_specs="$(awk '
            /^# dependencies = \[/ { in_deps = 1 }
            in_deps {
                while (match($0, /"[^"]+"/)) {
                    print substr($0, RSTART + 1, RLENGTH - 2)
                    $0 = substr($0, RSTART + RLENGTH)
                }
                if ($0 ~ /\]/) { in_deps = 0 }
            }
        ' "$pep723_file")"
    [[ -n "$pep723_specs" ]] || continue
    while IFS= read -r spec; do
        [[ -n "$spec" ]] || continue
        if [[ ! "$spec" =~ ^[A-Za-z0-9._-]+(==)?[0-9][A-Za-z0-9._+-]*(\[[^]]+\])?(\;.*)?$ ]]; then
            echo "check-pins: $pep723_file (PEP 723 header): '$spec' does not pin one exact version" >&2
            pep723_fail=1
        fi
    done <<< "$pep723_specs"
done < <(find scripts tools tests research -name '*.py' -not -path '*/.venv/*' -exec grep -l '^# /// script' {} + | LC_ALL=C sort)

# A `bun add -g name@version` header line is the same class of manifest:
# docs/render-diagrams.mjs installs beautiful-mermaid and @resvg/resvg-js
# globally, outside package.json and bun.lock, so no lockfile records what
# a re-render resolves. A range there ("beautiful-mermaid@^1") would follow
# the registry on the day someone re-renders, with no manifest diff, and
# scripts/check-third-party-notices.py would then only record the floated
# version in THIRD_PARTY_NOTICES.md after the fact. Require the one exact
# form the notices script reads (`name@x.y.z`, scoped names included), in
# the same trees that script scans. The package.json exact-pin regex
# cannot be reused: it allows PEP 508 `==` and rejects the `@`.
bun_global_fail=0
while IFS= read -r bun_file; do
    bun_specs="$(grep -h 'bun add -g ' "$bun_file" | sed 's/.*bun add -g //; s/[[:space:]]*$//' || true)"
    [[ -n "$bun_specs" ]] || continue
    while IFS= read -r bun_line; do
        [[ -n "$bun_line" ]] || continue
        for spec in $bun_line; do
            if [[ ! "$spec" =~ ^(@[A-Za-z0-9._-]+/)?[A-Za-z0-9._-]+@[0-9][A-Za-z0-9._+-]*$ ]]; then
                echo "check-pins: $bun_file (bun add -g): '$spec' does not pin one exact version" >&2
                bun_global_fail=1
            fi
        done
    done <<< "$bun_specs"
done < <(grep -rl 'bun add -g ' scripts tools docs web src --include='*.mjs' --include='*.js' --include='*.ts' --include='*.tsx' 2>/dev/null | LC_ALL=C sort)

# A `uv tool install name==x.y.z` line in a doc setup block is the same
# class of manifest: docs/DS4_BENCHMARK.md installs the MLX comparison
# engine into uv's tool environment, outside every lockfile, so a range
# there would follow PyPI on the day a reader re-runs it. Require the one
# exact `name==version` form the notices script reads, in the markdown
# trees that script scans. The ruff fallback lines in scripts/lint-python.sh
# and scripts/doctor.sh carry the ruff.toml pin by construction
# (`ruff==${PIN}`), so they are not scanned here: the pin has one owner.
uv_tool_fail=0
while IFS= read -r uv_file; do
    uv_specs="$(grep -h 'uv tool install' "$uv_file" | sed 's/.*uv tool install[[:space:]][[:space:]]*//; s/[[:space:]]*$//; s/^"//; s/"$//' || true)"
    [[ -n "$uv_specs" ]] || continue
    while IFS= read -r spec; do
        [[ -n "$spec" ]] || continue
        if [[ ! "$spec" =~ ^[A-Za-z0-9._-]+==[0-9][A-Za-z0-9._+-]*$ ]]; then
            echo "check-pins: $uv_file (uv tool install): '$spec' does not pin one exact version" >&2
            uv_tool_fail=1
        fi
    done <<< "$uv_specs"
done < <(grep -rl 'uv tool install' research docs tools tests scripts --include='*.md' 2>/dev/null | LC_ALL=C sort)

# A quoted `uv pip install "name==x.y.z"` line in a doc setup block is the
# same class of manifest, one spelling over: research/kernels/tilelang/
# README.md installs a hand-built ROCm torch wheel outside every lockfile,
# so a range there would follow the index on the day a reader re-runs it.
# Require the one exact `name==version` form the notices script reads
# (MANUAL_PIP_INSTALL), in the markdown trees that script scans. The
# unquoted local-directory form (`uv pip install .`) names no requirement
# and is skipped, as is every other unquoted spelling.
uv_pip_fail=0
while IFS= read -r uv_pip_file; do
    uv_pip_specs="$(grep -h 'uv pip install "' "$uv_pip_file" | sed 's/.*uv pip install "//; s/".*//' || true)"
    [[ -n "$uv_pip_specs" ]] || continue
    while IFS= read -r spec; do
        [[ -n "$spec" ]] || continue
        if [[ ! "$spec" =~ ^[A-Za-z0-9._-]+==[0-9][A-Za-z0-9._+-]*$ ]]; then
            echo "check-pins: $uv_pip_file (uv pip install): '$spec' does not pin one exact version" >&2
            uv_pip_fail=1
        fi
    done <<< "$uv_pip_specs"
done < <(grep -rl 'uv pip install "' research docs tools tests scripts --include='*.md' 2>/dev/null | LC_ALL=C sort)

# A `brew install name@version` line in a doc setup block is the same class
# again, on macOS: docs/DS4_BENCHMARK.md installs the llama.cpp comparison
# engine by formula, outside every lockfile. Brew's pin spelling is the
# `@version` suffix, so require it in the form the notices script reads
# (BREW_INSTALL, folded there to `name==version`); a bare
# `brew install name` would follow the formula HEAD a reader gets.
# Scan fenced bash blocks only: a prose mention (docs/THREAT_MODEL.md names
# the BREW_INSTALL reader inside backticks) is not a setup command, and this
# grep+sed took its first token as a spec and failed the gate on a doc that
# installs nothing. The python readers already skip it (their regex needs
# whitespace after "install", which the backticked prose lacks).
brew_fail=0
while IFS= read -r brew_file; do
    brew_specs="$(awk 'BEGIN { in_fence = 0 } in_fence { if ($0 ~ /^```/) { in_fence = 0 } else { print } next } $0 ~ /^```bash/ { in_fence = 1 }' "$brew_file" | grep -h 'brew install' | sed 's/.*brew install[[:space:]][[:space:]]*//; s/[[:space:]]*$//; s/^"//; s/"$//; s/[[:space:]].*//' || true)"
    [[ -n "$brew_specs" ]] || continue
    while IFS= read -r spec; do
        [[ -n "$spec" ]] || continue
        if [[ ! "$spec" =~ ^[A-Za-z0-9._-]+@[A-Za-z0-9][A-Za-z0-9._+-]*$ ]]; then
            echo "check-pins: $brew_file (brew install): '$spec' does not pin one exact version (@version form)" >&2
            brew_fail=1
        fi
    done <<< "$brew_specs"
done < <(grep -rl 'brew install' research docs tools tests scripts --include='*.md' 2>/dev/null | LC_ALL=C sort)

# A clone-and-build setup line must pin what it checks out: a bare
# `git clone ... && make` builds whatever HEAD is that day, outside every
# pin this script reconciles, and no lockfile can name it. Require the
# checkout on the same line (docs/DS4_BENCHMARK.md pins ds4 through
# ${DS4_REF:?set DS4_REF ...}, which fails closed until a reader names
# the commit or tag to benchmark against).
clone_fail=0
while IFS= read -r clone_file; do
    clone_lines="$(grep -h 'git clone' "$clone_file" || true)"
    [[ -n "$clone_lines" ]] || continue
    while IFS= read -r line_text; do
        [[ -n "$line_text" ]] || continue
        if [[ "$line_text" != *"git checkout"* ]]; then
            echo "check-pins: $clone_file (git clone without a pinned checkout): '$line_text' must pin a commit or tag on the same line" >&2
            clone_fail=1
        fi
    done <<< "$clone_lines"
done < <(grep -rl 'git clone' research docs tools tests scripts --include='*.md' 2>/dev/null | LC_ALL=C sort)

if ((exact_pin_fail || pep723_fail || bun_global_fail || uv_tool_fail || uv_pip_fail || brew_fail || clone_fail)); then
    echo "check-pins: every third-party requirement must pin one exact version" >&2
    exit 1
fi
echo "Dependency pins OK: package.json dependencies, devDependencies, pyproject requirements, PEP 723 headers, bun add -g lines, uv tool install lines, uv pip install lines, brew install lines and pinned git clones are exact"

# Lifecycle scripts are install-time code execution. Bun runs none for a
# dependency that is not named in package.json trustedDependencies, so the
# allowlist is empty today: vnu-jar ships its jar in the tarball and
# @parcel/watcher ships prebuilt binaries (its install script only builds
# from source when npm_config_build_from_source=true). Adding a name here is
# granting that package arbitrary code execution on every install, so it
# needs a recorded reason in the same change, not a silent manifest edit.
# The key must exist: without it a differently configured machine default
# would decide which install scripts run.
if ! sed -n '/"trustedDependencies"/,/^[[:space:]]*]/p' package.json | grep -q '"trustedDependencies"'; then
    echo "check-pins: package.json has no trustedDependencies allowlist; Bun defaults would decide which install scripts run" >&2
    exit 1
fi
trusted_specs="$(sed -n '/"trustedDependencies"/,/^[[:space:]]*]/p' package.json | sed -n 's/^[[:space:]]*"\([^"]*\)"[[:space:]]*,\{0,1\}$/\1/p')"
if [[ -n "$trusted_specs" ]]; then
    echo "check-pins: package.json trustedDependencies is not empty ($trusted_specs); a lifecycle script grant needs a recorded reason" >&2
    exit 1
fi
echo "Install-script allowlist OK: package.json trustedDependencies is empty, no dependency lifecycle script runs on install"

# The Dockerfile syntax directive names the frontend BuildKit pulls before
# anything in the file runs. A bare floating frontend tag resolves to
# whatever is current that day; pin by exact version, like every other
# tool in this file.
syntax_pin="$(sed -n 's/^# syntax=docker\/dockerfile:\([^[:space:]]*\).*/\1/p' Dockerfile | head -n1)"
if [[ -z "$syntax_pin" ]]; then
    echo "check-pins: Dockerfile has no syntax directive; BuildKit would pull the floating frontend" >&2
    exit 1
fi
if [[ ! "$syntax_pin" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "check-pins: Dockerfile syntax frontend '$syntax_pin' is not an exact X.Y.Z pin" >&2
    exit 1
fi
echo "Dockerfile frontend OK: docker/dockerfile:$syntax_pin"

# Hardening and path-leak guard for the shipped binary. linkPlatform() sets
# PIE and stack-protector, and the ReleaseFast module strips, which is what
# keeps host absolute paths out of the artifact (see scripts/check-reproducible.sh).
# Nothing asserted those stay set: dropping pie, stack_protector, or strip in
# a build.zig refactor ships a non-PIE, unstripped binary that still passes
# every test. Assert the source spellings here so the regression is red in
# fmt-check beside the other pin checks. RELRO/BIND_NOW follow from PIE in
# Zig's ELF linker and are named so a future linker-flag change keeps them.
if ! grep -q 'mod\.stack_protector = true' build.zig; then
    echo "check-pins: build.zig linkPlatform must set mod.stack_protector = true; the shipped binary parses attacker-controlled GGUF headers without canaries otherwise" >&2
    exit 1
fi
if ! grep -q 'compile\.pie = true' build.zig; then
    echo "check-pins: build.zig linkPlatform must set compile.pie = true on Linux/macOS; a non-PIE ET_EXEC ships without ASLR" >&2
    exit 1
fi
if ! grep -q 'addCMacro("_FORTIFY_SOURCE", "2")' build.zig; then
    echo "check-pins: build.zig linkPlatform must set _FORTIFY_SOURCE=2; without it the shipped binary gets no checked lib calls for its bounds-checked C surface" >&2
    exit 1
fi
# Every ReleaseFast and ReleaseSmall module must stay stripped: an unstripped
# ELF embeds host paths and breaks the byte-identical rebuild gate. Check
# each such module block, not a global count, so dropping strip from the
# shipped agave module while bench or PTX keep theirs still fails here.
for mod_var in mod_rel mod_bench wasm_mod; do
    if ! grep -A4 "const $mod_var =" build.zig | grep -q '\.strip = true'; then
        echo "check-pins: build.zig $mod_var must keep .strip = true; unstripped binaries embed host paths" >&2
        exit 1
    fi
done
echo "Hardening OK: PIE + stack-protector + FORTIFY_SOURCE in linkPlatform, ReleaseFast/WASM stripped (RELRO/BIND_NOW follow from PIE in Zig's ELF linker)"

# Every Run step must inherit the pinned locale/timezone/color env, by the
# build.zig comment's own rule ("pin once, apply to every step"). The ROCm
# HSACO link step once ran unpinned: a host locale or FORCE_COLOR moved the
# committed artifact with no source change. FORCE_COLOR must be cleared,
# not merely NO_COLOR set: FORCE_COLOR overrides NO_COLOR in
# ruff/oxlint/tsc, so a host exporting it would still diverge from CI bytes.
run_create_count="$(grep -c 'Step\.Run\.create' build.zig || true)"
pin_sites="$(grep -c 'pinEnv(' build.zig || true)"
if ! grep -q 'removeEnvironmentVariable("FORCE_COLOR")' build.zig; then
    echo "check-pins: build.zig pinEnv must removeEnvironmentVariable FORCE_COLOR; NO_COLOR alone loses to FORCE_COLOR in ruff/oxlint/tsc and a host exporting it diverges from CI" >&2
    exit 1
fi
if ! grep -q 'pinEnv(link)' build.zig; then
    echo "check-pins: build.zig ROCm HSACO link step must call pinEnv(link); an unpinned Run step inherits locale/timezone/color from the caller" >&2
    exit 1
fi
printf '%s\n' "Run-step env pin OK: pinEnv applied to every Run step, FORCE_COLOR cleared (${run_create_count} Run.create site(s), ${pin_sites} pinEnv site(s))"

# ShellCheck is an exact pin in lint-shell.sh and an install step in ci.yml:
# omitting the install left the lint-shell job on whatever runner image
# shipped, so findings gated merges by runner version, not by this tree.
# lint-shell.sh owns the pin; reconciling the workflow spelling here keeps a
# version bump from editing one and not the other.
shellcheck_pin="$(sed -n 's/^readonly shellcheck_pin=\([^[:space:]]*\).*/\1/p' scripts/lint-shell.sh | head -n1)"
if [[ -z "$shellcheck_pin" ]]; then
    echo "check-pins: could not parse shellcheck_pin from scripts/lint-shell.sh; pin it there and rerun" >&2
    exit 1
fi
if ! grep -q "releases/download/v${shellcheck_pin}/shellcheck-v${shellcheck_pin}" .github/workflows/ci.yml; then
    echo "check-pins: ci.yml shellcheck install != the shellcheck pin (${shellcheck_pin} in scripts/lint-shell.sh); bump both in the same change" >&2
    exit 1
fi
echo "ShellCheck pin OK: ${shellcheck_pin} (scripts/lint-shell.sh, ci.yml lint-shell install)"

# Docker cache mounts: two parallel builds (different TARGETARCH or flag
# sets) sharing the default `sharing=shared` zig cache mount race each
# other, and the GHA `type=gha,mode=max` export captures whichever build
# wrote last, so a second architecture can inherit the first one's objects
# through the cache alone. Require `sharing=locked` on both mounts so the
# mount serializes instead of interleaving writes.
for cache_target in "/src/.zig-cache" "/root/.cache/zig"; do
    if ! grep -qF "target=${cache_target},sharing=locked" Dockerfile; then
        echo "check-pins: Dockerfile zig cache mount for ${cache_target} must use sharing=locked; the shared default lets parallel builds race and the GHA cache export capture the winner's objects" >&2
        exit 1
    fi
done
echo "Docker cache mount OK: zig cache mounts use sharing=locked (no cross-arch cache race)"

# `uv run` of a PEP 723 script must not discover an ambient project: without
# --no-project a stray pyproject.toml above the checkout (or the caller's cwd
# project) decides the environment the script runs in, outside every lockfile
# this tree pins. The five `--script` call sites and the brand glyphs call in
# build-brand.ts all resolve from the inline metadata alone; dropping the
# flag reopens the ambient-environment hole with no red check.
uv_run_fail=0
for uv_file in scripts/profile.sh scripts/profile-server.sh scripts/profile-analyze.sh scripts/profile-gpu.sh scripts/build-brand.ts; do
    while IFS= read -r uv_line; do
        [[ -n "$uv_line" ]] || continue
        case "$uv_line" in
        *"uv run --no-project"* | *"uv run -q --no-project"*) ;;
        *)
            echo "check-pins: $uv_file ('$uv_line') must run 'uv run --no-project' so an ambient project cannot decide the script environment" >&2
            uv_run_fail=1
            ;;
        esac
    done <<<"$(grep -h 'uv run' "$uv_file" || true)"
done
if ((uv_run_fail)); then
    exit 1
fi
echo "uv run pin OK: every PEP 723 script invocation uses --no-project (ambient project discovery disabled)"
