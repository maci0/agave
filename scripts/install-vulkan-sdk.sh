#!/usr/bin/env bash
# Install the LunarG Vulkan SDK on a GitHub-hosted runner.
# Canonical: bash scripts/install-vulkan-sdk.sh (CI golden-tests job, Vulkan leg).
#
# GitHub-hosted runners have no Vulkan loader. A self-hosted runner supplies
# its own driver and SDK, so the workflow skips this step there. Kept in
# scripts/ rather than inline in the workflow so the blocking
# `zig build lint-shell` (scripts/*.sh) analyses it.
set -euo pipefail
export LC_ALL=C TZ=UTC

sudo install -dm755 /etc/apt/keyrings
# Pin LunarG archive key by fingerprint (avoid trusting a bare wget of the key URL alone).
KEY_URL="https://packages.lunarg.com/lunarg-signing-key-pub.asc"
EXPECTED_FP="03F5D621A3710FA95A93D89BAA8452080E383F7E"
# mktemp, not a fixed /tmp path: a predictable target lets a prior run (or
# another local user) pre-plant the file, and curl -o would follow it.
KEY_TMP="$(mktemp)"
trap 'rm -f "$KEY_TMP"' EXIT
# --retry/--max-time: a hung packages.lunarg.com otherwise holds the
# golden-tests Vulkan leg until its 45-minute job timeout instead of
# failing in seconds.
curl -fsSL --retry 3 --retry-all-errors --connect-timeout 10 --max-time 60 "$KEY_URL" -o "$KEY_TMP"
FP="$(gpg --show-keys --with-colons "$KEY_TMP" | awk -F: '/^fpr:/ {print $10; exit}')"
if [[ "$FP" != "$EXPECTED_FP" ]]; then
    echo "::error::LunarG apt key fingerprint mismatch: got $FP expected $EXPECTED_FP"
    exit 1
fi
sudo install -m644 "$KEY_TMP" /etc/apt/keyrings/lunarg-archive-keyring.asc
CODENAME=$(lsb_release -cs)
echo "deb [signed-by=/etc/apt/keyrings/lunarg-archive-keyring.asc] https://packages.lunarg.com/vulkan/ ${CODENAME} main" | sudo tee /etc/apt/sources.list.d/lunarg-vulkan.list > /dev/null
sudo apt-get update
# Pinned so a LunarG republish cannot silently change the golden Vulkan leg
# (same policy as the Zig/Debian pins in scripts/check-pins.sh, and the key
# fingerprint above). Bump in the same change as the CI golden leg, after
# confirming the SDK still satisfies the runner's Vulkan loader.
VULKAN_SDK_VERSION="1.4.313.0~rc3-1lunarg24.04-1"
sudo apt-get install -y --no-install-recommends "vulkan-sdk=${VULKAN_SDK_VERSION}"
