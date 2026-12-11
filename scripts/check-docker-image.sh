#!/usr/bin/env bash
# Smoke test the runtime image: the CLI runs, the container is not root, the
# healthcheck probes the ready endpoint, the GPL license ships, HOME is set,
# the OCI license label is right, and the binary is static musl.
# Canonical: bash scripts/check-docker-image.sh [image] (CI docker-build job).
#
# Kept in scripts/ rather than inline in the workflow so the blocking
# `zig build lint-shell` analyses the assertions; each of them is an `if` whose
# failure is the only thing standing between a broken image and a release.
set -euo pipefail
export LC_ALL=C TZ=UTC

image="${1:-agave:ci}"
copyright_path="/usr/share/doc/agave/copyright"

if ! command -v docker >/dev/null 2>&1; then
    echo "check-docker-image: docker not found. Install Docker, then rerun this script." >&2
    exit 1
fi

docker run --rm --entrypoint agave "$image" --help

# Runtime image must not run as root (Dockerfile USER agave, uid 10001).
uid="$(docker run --rm --entrypoint id "$image" -u)"
if [[ "$uid" != "10001" ]]; then
    echo "::error::Container uid=$uid; expected USER agave (uid 10001)"
    exit 1
fi
echo "Container uid=$uid (non-root ok)"

# HEALTHCHECK must probe /ready (not /health) so orchestrators do not route to
# degraded instances. One-shot CLI runs should pass --no-healthcheck.
hc="$(docker inspect --format='{{json .Config.Healthcheck.Test}}' "$image")"
if [[ "$hc" != *"/ready"* ]]; then
    echo "::error::Image HEALTHCHECK missing /ready probe: $hc"
    exit 1
fi
echo "HEALTHCHECK ok: $hc"

# GPL requires the license to accompany the binary.
if ! grep -q "GNU GENERAL PUBLIC LICENSE" < <(docker run --rm --entrypoint cat "$image" "$copyright_path"); then
    echo "::error::Runtime image missing GPL license at $copyright_path"
    exit 1
fi
echo "LICENSE ok: $copyright_path"

# The embedded web UI is a minified bundle, so its upstream license headers
# exist nowhere in the image. The notices file is the only record of the grant
# for the Preact and Radix code inside it.
notices_path="/usr/share/doc/agave/third-party-notices.md"
if ! grep -q 'lucide-react@' < <(docker run --rm --entrypoint cat "$image" "$notices_path"); then
    echo "::error::Runtime image missing third-party notices at $notices_path"
    exit 1
fi
echo "Third-party notices ok: $notices_path"

# The man page ships with the binary and has to match `agave --help`.
if ! grep -q '^\.TH AGAVE 1' < <(docker run --rm --entrypoint cat "$image" /usr/share/man/man1/agave.1); then
    echo "::error::Runtime image missing the man page at /usr/share/man/man1/agave.1"
    exit 1
fi
echo "Man page ok: /usr/share/man/man1/agave.1"

# The systemd units ship in the image at the same paths the prefix install
# uses under lib/systemd/system/, so `docker cp` extraction and a host
# prefix install deliver identical files.
for unit in agave.service agave-conv-store-backup.service agave-conv-store-backup.timer agave-backup-alert@.service; do
    if ! docker run --rm --entrypoint test "$image" -s "/usr/lib/systemd/system/$unit"; then
        echo "::error::Runtime image missing systemd unit at /usr/lib/systemd/system/$unit"
        exit 1
    fi
    echo "systemd unit ok: /usr/lib/systemd/system/$unit"
done

# HOME must be set in the image config (k8s/podman do not copy passwd HOME).
home="$(docker inspect --format='{{range .Config.Env}}{{println .}}{{end}}' "$image" | sed -n 's/^HOME=//p')"
if [[ "$home" != "/home/agave" ]]; then
    echo "::error::Image HOME='$home'; expected /home/agave"
    exit 1
fi
echo "HOME ok: $home"

lic="$(docker inspect --format='{{index .Config.Labels "org.opencontainers.image.licenses"}}' "$image")"
if [[ "$lic" != "GPL-3.0-or-later" ]]; then
    echo "::error::OCI licenses label is '$lic'; expected GPL-3.0-or-later"
    exit 1
fi
echo "OCI licenses ok: $lic"

# The version label and /usr/share/agave/version must be the same product
# version, and neither may be the "dev" fallback: LABEL cannot read files, so an
# image built without --build-arg AGAVE_VERSION ships "dev" in the label while
# the file says the real version, and a consumer that trusts the label cannot
# tell which build it has. CI passes the version from build.zig.zon through the
# fmt-check job's output.
want_version="$(sed -n 's/^[[:space:]]*\.version[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' "$(dirname "${BASH_SOURCE[0]}")/../build.zig.zon" | head -n1)"
if [[ -z "$want_version" ]]; then
    echo "::error::could not parse .version from build.zig.zon to check the image version" >&2
    exit 1
fi
label_version="$(docker inspect --format='{{index .Config.Labels "org.opencontainers.image.version"}}' "$image")"
if [[ "$label_version" != "$want_version" ]]; then
    echo "::error::OCI version label is '$label_version'; expected $want_version (pass --build-arg AGAVE_VERSION=$want_version)" >&2
    exit 1
fi
file_version="$(docker run --rm --entrypoint cat "$image" /usr/share/agave/version)"
if [[ "$file_version" != "$want_version" ]]; then
    echo "::error::/usr/share/agave/version is '$file_version'; expected $want_version" >&2
    exit 1
fi
echo "OCI version ok: $label_version (label and /usr/share/agave/version match build.zig.zon)"

# All dlopen backends disabled in the build above, so the Dockerfile must
# select a static musl binary. ldd exits nonzero on a static binary, which is
# the expected path, not a failure.
ldd_out="$(docker run --rm --entrypoint ldd "$image" /usr/local/bin/agave 2>&1 || true)"
echo "$ldd_out"
if grep -qiE '=>|libc\.so' <<<"$ldd_out"; then
    echo "::error::Expected static musl binary when CUDA/Vulkan/ROCm/WebGPU are disabled"
    exit 1
fi
if ! grep -qiE 'not a dynamic|statically linked' <<<"$ldd_out"; then
    echo "::error::Unexpected ldd output (expected static binary): $ldd_out"
    exit 1
fi
echo "Static musl binary ok"

# Hardening must hold in the emitted ELF, not only in the build.zig
# spellings check-pins greps for. A PIE regression that keeps those
# spellings ships a non-PIE binary while source checks stay green.
# Read program headers from the image binary: ET_DYN (PIE) on ELF only,
# GNU_RELRO segment, BIND_NOW flag, non-executable GNU_STACK.
# Mach-O carries no ELF headers, so this is skipped there; the release
# checksums cover those binaries instead.
# Host-side: the runtime image ships no binutils (test tooling stays out of
# every user image), so copy the binary out and readelf it on the runner.
# CI runners carry binutils; a missing host readelf fails closed.
if ! command -v readelf >/dev/null 2>&1; then
    echo "::error::host readelf not found; refusing to pass ELF hardening unverified (install binutils on the runner)" >&2
    exit 1
fi
elf_tmp="$(mktemp -d)"
trap 'rm -rf "$elf_tmp"' EXIT
cid="$(docker create "$image")"
docker cp "$cid:/usr/local/bin/agave" "$elf_tmp/agave" >/dev/null
docker rm -f "$cid" >/dev/null
elf_head="$(head -c 4 "$elf_tmp/agave" | od -An -tx1 | tr -d ' \n')"
if [[ "$elf_head" == "7f454c46" ]]; then
    machine="$(readelf -h "$elf_tmp/agave" 2>/dev/null || true)"
    if [[ -z "$machine" ]]; then
        echo "::error::host readelf failed on the copied binary; refusing to pass unverified" >&2
        exit 1
    fi
    if ! grep -q 'Type:.*DYN' <<<"$machine"; then
        echo "::error::Shipped binary is not PIE (ELF Type is not DYN)"
        exit 1
    fi
    prog="$(readelf -lW "$elf_tmp/agave" 2>/dev/null || true)"
    if ! grep -q 'GNU_RELRO' <<<"$prog"; then
        echo "::error::Shipped binary has no GNU_RELRO segment (partial RELRO at best)"
        exit 1
    fi
    if grep -qE 'GNU_STACK.*RWE' <<<"$prog"; then
        echo "::error::Shipped binary has an executable GNU_STACK"
        exit 1
    fi
    dyn="$(readelf -dW "$elf_tmp/agave" 2>/dev/null || true)"
    if ! grep -q 'BIND_NOW' <<<"$dyn"; then
        echo "::error::Shipped binary lacks BIND_NOW (full RELRO)"
        exit 1
    fi
    echo "Hardening ok: PIE + GNU_RELRO + BIND_NOW + non-exec stack (ELF headers, host readelf)"
fi
