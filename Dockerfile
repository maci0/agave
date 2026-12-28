# syntax=docker/dockerfile:1.28.0
# CA bundle for apt's first https fetch: the slim base has no ca-certificates,
# so apt could not reach the https snapshot to install it. Both stages copy this
# file to apt's default CA path, then install the snapshot's ca-certificates,
# which regenerates it. Digest-pinned: official Debian bookworm plus ca-certificates.
FROM buildpack-deps:bookworm-curl@sha256:47829a8a72a39ce95fd43d0676572a3e6b7488caa2d6cadae9fe90b0ff77e755 AS ca-bundle

# Pin to a dated Debian tag for reproducible builds (bump with dependabot/docker).
FROM --platform=$BUILDPLATFORM debian:bookworm-20261218-slim AS build

# Empty default: install the version pinned in .zigversion (single source of truth).
# Override with --build-arg ZIG_VERSION=x.y.z and matching ZIG_SHA256_* args.
ARG ZIG_VERSION=
ARG TARGETARCH

# Freeze apt to the same calendar day as the FROM tag. A dated image alone is not
# enough: `apt-get update` against deb.debian.org still floats package versions.
# Bump this when bumping debian:bookworm-YYYYMMDD-slim (CI checks they match).
ARG DEBIAN_SNAPSHOT=20261123T000000Z
# 2026-11-23 00:00:00 UTC; keep aligned with DEBIAN_SNAPSHOT / FROM tag day.
ARG SOURCE_DATE_EPOCH=1795392000

# Backend enable flags. Metal disabled by default (macOS-only, not usable in Docker).
ARG ENABLE_CPU=true
ARG ENABLE_METAL=false
ARG ENABLE_VULKAN=true
ARG ENABLE_CUDA=true
ARG ENABLE_ROCM=true
ARG ENABLE_WEBGPU=true
# Debug and bench binaries are not copied into the runtime image; skip compiling them.
ARG ENABLE_DEBUG=false
ARG ENABLE_BENCH=false

# Model enable flags (all enabled by default). Disable to reduce binary size.
ARG ENABLE_QWEN35=true
ARG ENABLE_QWEN4EXP=true
ARG ENABLE_QWEN4_EXP=true
ARG ENABLE_GEMMA4=true
ARG ENABLE_DIFFUSION_GEMMA=true
ARG ENABLE_DEEPSEEK4=true
ARG ENABLE_LLAMA4=true
ARG ENABLE_DFLASH2=true

ENV DEBIAN_FRONTEND=noninteractive \
    LC_ALL=C \
    TZ=UTC \
    SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH}

COPY --from=ca-bundle /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
RUN set -eux; \
    # Debian images ship a deb822 /etc/apt/sources.list.d/debian.sources pointing at
    # deb.debian.org. apt reads it alongside /etc/apt/sources.list, so leaving it in
    # place would keep floating live-repo versions in the build despite the pin.
    rm -f /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; \
    printf 'deb https://snapshot.debian.org/archive/debian/%s bookworm main\n' "$DEBIAN_SNAPSHOT" > /etc/apt/sources.list; \
    printf 'deb https://snapshot.debian.org/archive/debian-security/%s bookworm-security main\n' "$DEBIAN_SNAPSHOT" > /etc/apt/sources.list.d/security.list; \
    printf 'Acquire::Check-Valid-Until "false";\nAcquire::Retries "3";\n' > /etc/apt/apt.conf.d/99snapshot; \
    apt-get update; \
    apt-get install -y --no-install-recommends curl xz-utils ca-certificates; \
    rm -rf /var/lib/apt/lists/*

# Zig toolchain checksums (SHA256) and the release they were taken from.
# Bumping .zigversion without re-copying these values would still pass
# `zig build check` (nothing compares them) and would then fail the download
# verification below, mid-layer, only in the docker-build job. ZIG_CHECKSUMS_FOR
# names the release the hashes belong to so the mismatch is caught before the
# download, by this RUN and by scripts/check-pins.sh.
ARG ZIG_CHECKSUMS_FOR=0.17.1
ARG ZIG_SHA256_X86_64=3581863e3cbcfd0fce0efc682ce7e9e93da96668a977791d356a26d2a7e9b17a
ARG ZIG_SHA256_AARCH64=a1546d5646eb184437918d6635ca6b762a0e889eac09cef720ee7a1ed3fe7795

# Product SemVer for the OCI version label. Empty: derived from build.zig.zon
# (.version, single source of truth); an explicit override must match it or the
# build fails below. README shows how to stamp it from build.zig.zon.
ARG AGAVE_VERSION=

# Read pin before full COPY so the toolchain layer stays cacheable.
COPY --link .zigversion /tmp/agave.zigversion

RUN ZIG_VER="${ZIG_VERSION:-$(tr -d '[:space:]' </tmp/agave.zigversion)}" && \
    if [ "$ZIG_CHECKSUMS_FOR" != "$ZIG_VER" ]; then \
      echo "error: ZIG_SHA256_* were taken for Zig $ZIG_CHECKSUMS_FOR but this build wants $ZIG_VER" >&2; \
      echo "Update ZIG_CHECKSUMS_FOR and both ZIG_SHA256_* from https://ziglang.org/download/$ZIG_VER/shasum.txt" >&2; \
      exit 1; \
    fi && \
    ARCH=$(uname -m) && \
    ZIG_URL="https://ziglang.org/download/${ZIG_VER}/zig-${ARCH}-linux-${ZIG_VER}.tar.xz" && \
    if [ "$ARCH" = "x86_64" ]; then EXPECTED_SHA256="$ZIG_SHA256_X86_64"; \
    elif [ "$ARCH" = "aarch64" ]; then EXPECTED_SHA256="$ZIG_SHA256_AARCH64"; \
    else echo "Unsupported architecture: $ARCH" && exit 1; fi && \
    echo "Installing Zig ${ZIG_VER} (${ARCH})" && \
    curl -fsSL --retry 3 --retry-all-errors --connect-timeout 10 --max-time 300 "$ZIG_URL" -o /tmp/zig.tar.xz && \
    echo "${EXPECTED_SHA256}  /tmp/zig.tar.xz" | sha256sum -c - && \
    mkdir -p /usr/local/zig && \
    tar -xJf /tmp/zig.tar.xz -C /usr/local/zig --strip-components=1 --no-same-owner && \
    ln -s /usr/local/zig/zig /usr/local/bin/zig && \
    rm /tmp/zig.tar.xz

WORKDIR /src
COPY --link . .

# Default builds must match .zigversion and build.zig.zon. Explicit ZIG_VERSION
# overrides are for experiments only (also bump ZIG_SHA256_* when overriding).
RUN PIN=$(tr -d '[:space:]' < .zigversion) && \
    ZON=$(sed -n 's/^[[:space:]]*\.minimum_zig_version[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' build.zig.zon | head -n1) && \
    INSTALLED=$(zig version) && \
    if [ -z "$ZON" ]; then \
      echo "error: could not parse minimum_zig_version from build.zig.zon" >&2; exit 1; \
    fi && \
    if [ "$PIN" != "$ZON" ]; then \
      echo "error: .zigversion ($PIN) != build.zig.zon minimum_zig_version ($ZON)" >&2; exit 1; \
    fi && \
    if [ -z "$ZIG_VERSION" ]; then \
      if [ "$INSTALLED" != "$PIN" ]; then \
        echo "error: zig version $INSTALLED does not match .zigversion=$PIN" >&2; exit 1; \
      fi; \
    elif [ "$INSTALLED" != "$ZIG_VERSION" ]; then \
      echo "error: zig version $INSTALLED does not match ZIG_VERSION=$ZIG_VERSION" >&2; exit 1; \
    fi && \
    PRODUCT_VER=$(sed -n 's/^[[:space:]]*\.version[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' build.zig.zon | head -n1) && \
    if [ -z "$PRODUCT_VER" ]; then \
      echo "error: could not parse .version from build.zig.zon" >&2; exit 1; \
    fi && \
    if [ -n "$AGAVE_VERSION" ] && [ "$AGAVE_VERSION" != "$PRODUCT_VER" ]; then \
      echo "error: AGAVE_VERSION ($AGAVE_VERSION) != build.zig.zon .version ($PRODUCT_VER)" >&2; exit 1; \
    fi && \
    printf '%s\n' "$PRODUCT_VER" > /agave-version && \
    echo "Zig ok: $INSTALLED (pin=$PIN zon=$ZON${ZIG_VERSION:+ override=$ZIG_VERSION}) product=$PRODUCT_VER${AGAVE_VERSION:+ label=$AGAVE_VERSION}"

# Cross-compile for the target platform.
# Use glibc (-gnu) when any dlopen backend is enabled (CUDA/Vulkan/ROCm/WebGPU).
# Use musl when only CPU/Metal backends are active (smaller static binary).
# Cache mounts are `sharing=locked`: the zig cache is content-addressed, but
# the default `sharing=shared` lets two parallel builds of different
# TARGETARCH/flag sets write the same mount concurrently. Zig tolerates it,
# yet the GHA `type=gha,mode=max` export then captures whichever build won
# the race, so a second architecture can inherit the first one's objects
# through the cache alone. `locked` serializes the mount instead.
RUN --mount=type=cache,target=/src/.zig-cache,sharing=locked \
    --mount=type=cache,target=/root/.cache/zig,sharing=locked \
    ZIG_TARGET=$(case "$TARGETARCH" in \
        amd64) echo "x86_64-linux" ;; \
        arm64) echo "aarch64-linux" ;; \
        *) echo "error: unsupported TARGETARCH=$TARGETARCH (expected amd64 or arm64)" >&2; exit 1 ;; \
    esac) && \
    if [ "$ENABLE_CUDA" = "true" ] || [ "$ENABLE_VULKAN" = "true" ] || [ "$ENABLE_ROCM" = "true" ] || [ "$ENABLE_WEBGPU" = "true" ]; then \
        ZIG_TARGET="${ZIG_TARGET}-gnu"; \
    else \
        ZIG_TARGET="${ZIG_TARGET}-musl"; \
    fi && \
    zig build \
        -Dtarget="$ZIG_TARGET" \
        -Denable-cpu="$ENABLE_CPU" \
        -Denable-metal="$ENABLE_METAL" \
        -Denable-vulkan="$ENABLE_VULKAN" \
        -Denable-cuda="$ENABLE_CUDA" \
        -Denable-rocm="$ENABLE_ROCM" \
        -Denable-webgpu="$ENABLE_WEBGPU" \
        -Denable-debug="$ENABLE_DEBUG" \
        -Denable-bench="$ENABLE_BENCH" \
        -Denable-qwen35="$ENABLE_QWEN35" \
        -Denable-qwen4exp="$ENABLE_QWEN4EXP" \
        -Denable-qwen4-exp="$ENABLE_QWEN4_EXP" \
        -Denable-gemma4="$ENABLE_GEMMA4" \
        -Denable-diffusion-gemma="$ENABLE_DIFFUSION_GEMMA" \
        -Denable-deepseek4="$ENABLE_DEEPSEEK4" \
        -Denable-llama4="$ENABLE_LLAMA4" \
        -Denable-dflash2="$ENABLE_DFLASH2" \
        --prefix /out

# Runtime image: Debian for glibc dlopen compatibility.
# Musl static binaries also run fine on Debian.
# No --platform needed: under BuildKit each stage defaults to its own
# TARGETPLATFORM, regardless of the build stage's BUILDPLATFORM pin above.
FROM debian:bookworm-20261218-slim

# Keep in sync with the build stage (same FROM day / snapshot).
ARG DEBIAN_SNAPSHOT=20261123T000000Z
ARG SOURCE_DATE_EPOCH=1795392000

# Version label: build-arg validated against build.zig.zon in the build stage.
# LABEL cannot read files, so plain builds fall back to "dev"; the authoritative
# product version is always shipped at /usr/share/agave/version (parsed from
# build.zig.zon). Pass --build-arg AGAVE_VERSION=<semver> for release images.
ARG AGAVE_VERSION=dev

LABEL org.opencontainers.image.title="agave" \
      org.opencontainers.image.description="High-performance LLM inference engine" \
      org.opencontainers.image.url="https://github.com/maci0/agave" \
      org.opencontainers.image.source="https://github.com/maci0/agave" \
      org.opencontainers.image.documentation="https://github.com/maci0/agave/blob/main/README.md" \
      org.opencontainers.image.version="${AGAVE_VERSION}" \
      org.opencontainers.image.licenses="GPL-3.0-or-later"

ENV LC_ALL=C \
    TZ=UTC

# DEBIAN_FRONTEND and SOURCE_DATE_EPOCH are build-only: scoping them to the RUN
# keeps them out of the image env the inference process inherits. LC_ALL and
# TZ stay in ENV because the process needs them (log timestamps, sort order).
# curl is only used by HEALTHCHECK (not on the inference hot path). No
# binutils/readelf here: ELF hardening is verified host-side by
# scripts/check-docker-image.sh (docker cp + host readelf), so a test tool
# does not ship in every user's image.
# Pin UID/GID so compose tmpfs mounts (read_only root) can match ownership.
# Apt packages come from snapshot.debian.org (not live bookworm) for hermeticity.
COPY --from=ca-bundle /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
RUN set -eux; \
    # Prefixed, not `VAR=x set -eux`: the assignment must reach apt, which runs
    # in a later command of the same RUN.
    export DEBIAN_FRONTEND=noninteractive SOURCE_DATE_EPOCH; \
    # Drop the base image's deb822 debian.sources (live deb.debian.org) so the
    # snapshot pin below is the only configured source.
    rm -f /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; \
    printf 'deb https://snapshot.debian.org/archive/debian/%s bookworm main\n' "$DEBIAN_SNAPSHOT" > /etc/apt/sources.list; \
    printf 'deb https://snapshot.debian.org/archive/debian-security/%s bookworm-security main\n' "$DEBIAN_SNAPSHOT" > /etc/apt/sources.list.d/security.list; \
    printf 'Acquire::Check-Valid-Until "false";\nAcquire::Retries "3";\n' > /etc/apt/apt.conf.d/99snapshot; \
    apt-get update; \
    apt-get install -y --no-install-recommends ca-certificates curl; \
    rm -rf /var/lib/apt/lists/*; \
    groupadd -r -g 10001 agave; \
    useradd -r -u 10001 -g agave -d /home/agave -m -s /sbin/nologin agave; \
    mkdir -p /home/agave/.cache; \
    chown agave:agave /home/agave/.cache

COPY --link --from=build /out/bin/agave /usr/local/bin/agave
# Authoritative product version parsed from build.zig.zon (see build-stage check).
COPY --link --from=build /agave-version /usr/share/agave/version
# GPL-3.0-or-later: the notice must accompany the binary (keep LICENSE in context).
# The directories are created first: COPY --chmod stamps the parents it creates with
# the same mode, and a 0644 /usr/share/doc/agave is not traversable by the
# non-root runtime user (uid 10001), so `cat .../copyright` fails with EACCES.
# /usr/share/man/man1 gets the same guard: whether the slim base ships it is a
# property of the pinned tag, not of this file.
RUN mkdir -p -m 0755 /usr/share/doc/agave /usr/share/man/man1
COPY --link --chmod=0644 LICENSE /usr/share/doc/agave/copyright
# Notices for the third-party code bundled into the embedded web UI, which the
# minifier leaves headerless. Travels with the binary for the same reason.
COPY --link --chmod=0644 THIRD_PARTY_NOTICES.md /usr/share/doc/agave/third-party-notices.md
# Man page, generated from `agave --help` by scripts/gen-manpage.sh. The slim
# base ships no man binary, so this is for `docker cp` or a bind mount, not for
# `man` inside the container.
COPY --link --chmod=0644 man/agave.1 /usr/share/man/man1/agave.1
# Conversation-store backup/restore. Shipped so an operator can reach a store
# that lives only in a volume, without a checkout on the host.
# Run: docker run --rm --entrypoint conv-store-backup.sh \
#   -v agave-cache:/home/agave/.cache -v "$PWD/backups:/backups" \
#   -e AGAVE_BACKUP_DIR=/backups agave:local backup
COPY --link --chmod=0755 scripts/conv-store-backup.sh /usr/local/bin/conv-store-backup.sh
# The systemd units a prefix install ships under lib/systemd/system/ (the
# directory systemd searches for vendor units), so a host that extracts them
# from the image (docker cp) gets the same files `zig build --prefix
# /usr/local` installs on the host.
COPY --link --chmod=0644 scripts/systemd/agave.service /usr/lib/systemd/system/agave.service
COPY --link --chmod=0644 scripts/systemd/agave-conv-store-backup.service /usr/lib/systemd/system/agave-conv-store-backup.service
COPY --link --chmod=0644 scripts/systemd/agave-conv-store-backup.timer /usr/lib/systemd/system/agave-conv-store-backup.timer
COPY --link --chmod=0644 scripts/systemd/agave-backup-alert@.service /usr/lib/systemd/system/agave-backup-alert@.service

# Writable workdir for non-root runtime (logs, temp files, bind-mount targets).
WORKDIR /home/agave
USER agave

EXPOSE 49453
STOPSIGNAL SIGTERM

# Keep in sync with the process listen port (CLI --port or AGAVE_PORT).
# HOME: Hub pulls, Vulkan pipeline cache, and conversation store use ~/.cache.
# Set explicitly so Kubernetes/Podman (which do not copy passwd HOME) still work.
ENV AGAVE_PORT=49453 \
    HOME=/home/agave

# Shell form + $$ so AGAVE_PORT expands at container runtime (not image build).
# 49453 fallback matches the image ENV below and the compose healthcheck: with
# an empty AGAVE_PORT an unbraced $AGAVE_PORT collapses the URL to
# http://localhost/ready and the probe silently hits port 80.
# Use /ready (not /health): Docker HEALTHCHECK gates routing/depends_on, and
# /health returns 200 while degraded (KV pressure / high error rate).
# Probe assumes --serve. One-shot inference should pass --no-healthcheck.
# start-period covers slow model load before probes count as failures.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD curl -sf --connect-timeout 5 --max-time 10 http://localhost:$${AGAVE_PORT:-49453}/ready || exit 1

# Binds all interfaces for container networking. --serve requires AGAVE_API_KEY
# (or --api-key) because non-loopback binds are rejected without auth.
# Override listen port with -e AGAVE_PORT=<port> (and publish the same host port).
# Prefer docker compose (see docker-compose.yml) over ad-hoc runs for local serve.
ENTRYPOINT ["agave", "--host", "0.0.0.0"]
