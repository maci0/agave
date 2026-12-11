//! Shared-secret authentication for distributed peer links.
//!
//! TP/PP/disagg ranks exchange activations and KV cache over TCP with no
//! native TLS. Before this module, any host on the LAN that could reach
//! the rank-0 port (or answer a UDP discovery beacon) was trusted as a
//! peer: it could inject activations or KV into a running inference.
//!
//! Both ranks carry the same operator-supplied token (`--peer-token` or
//! `AGAVE_PEER_TOKEN`). Discovery beacons/joins carry an HMAC tag over the
//! group fields; the TCP link runs a nonce challenge-response before any
//! payload byte. The token itself never crosses the wire. Shared-memory
//! transport is same-host IPC and does not use this module.

const std = @import("std");

/// Minimum token length. Short tokens are brute-forceable offline from a
/// captured discovery tag, so refuse them at startup instead of silently
/// accepting a weak secret.
pub const min_token_len: usize = 16;

/// Digest / tag size (HMAC-SHA256).
pub const tag_len: usize = 32;

/// Nonce size for the TCP challenge-response.
pub const nonce_len: usize = 16;

/// Magic prefix on every authenticated TCP handshake message.
pub const hello_magic = "AGAVE-PEER-AUTH-v1:";

/// True when `token` is present and long enough to use.
pub fn tokenUsable(token: ?[]const u8) bool {
    const t = token orelse return false;
    return std.mem.trim(u8, t, " \t\r\n").len >= min_token_len;
}

/// HMAC-SHA256 of `msg` under `token`, written to `out` (RFC 2104).
/// `std.crypto.hmac` is not reachable as `std.crypto.hmac` in this Zig
/// build (it lives under the auth submodule), so compose it from Sha256.
pub fn hmacTag(token: []const u8, msg: []const u8, out: *[tag_len]u8) void {
    const Sha256 = std.crypto.hash.sha2.Sha256;
    var key_block: [Sha256.block_length]u8 = @splat(0);
    if (token.len > Sha256.block_length) {
        Sha256.hash(token, key_block[0..tag_len], .{});
    } else {
        @memcpy(key_block[0..token.len], token);
    }
    var inner_pad: [Sha256.block_length]u8 = undefined;
    var outer_pad: [Sha256.block_length]u8 = undefined;
    for (0..Sha256.block_length) |i| {
        inner_pad[i] = key_block[i] ^ 0x36;
        outer_pad[i] = key_block[i] ^ 0x5c;
    }
    var inner = Sha256.init(.{});
    inner.update(&inner_pad);
    inner.update(msg);
    var inner_digest: [tag_len]u8 = undefined;
    inner.final(&inner_digest);
    var outer = Sha256.init(.{});
    outer.update(&outer_pad);
    outer.update(&inner_digest);
    outer.final(out);
}

/// Constant-time equality for tags in wire-size buffers (length is fixed
/// by the protocol, so the secret-length loop of server auth is unneeded).
/// Returns false on any length mismatch without reading past the shorter.
pub fn tagEql(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    var diff: u8 = 0;
    for (a, b) |x, y| diff |= x ^ y;
    return diff == 0;
}

/// Tag for a discovery beacon: HMAC over `port:world_size` under a
/// discovery-scoped label, so a tag captured for one group cannot be
/// replayed into the TCP handshake (different label, different message).
pub fn discoveryTag(token: []const u8, port: u16, world_size: u32, out: *[tag_len]u8) void {
    var buf: [64]u8 = undefined;
    const msg = std.mem.print(&buf, "discovery:{d}:{d}", .{ port, world_size }) catch unreachable;
    hmacTag(token, msg, out);
}

/// Tag for a worker join: HMAC over `port:world_size:rank`.
pub fn joinTag(token: []const u8, port: u16, world_size: u32, rank: u32, out: *[tag_len]u8) void {
    var buf: [64]u8 = undefined;
    const msg = std.mem.print(&buf, "join:{d}:{d}:{d}", .{ port, world_size, rank }) catch unreachable;
    hmacTag(token, msg, out);
}

/// Response to a TCP challenge: HMAC over `hello_magic || nonce || label`.
/// The label binds the response to one direction (rank 0 vs rank 1) so a
/// reflected response cannot authenticate the opposite side.
pub fn handshakeResponse(token: []const u8, nonce: *const [nonce_len]u8, label: []const u8, out: *[tag_len]u8) void {
    var msg: [128]u8 = undefined;
    var len: usize = 0;
    @memcpy(msg[len..][0..hello_magic.len], hello_magic);
    len += hello_magic.len;
    @memcpy(msg[len..][0..nonce_len], nonce);
    len += nonce_len;
    const use_label = if (label.len > msg.len - len) label[0 .. msg.len - len] else label;
    @memcpy(msg[len..][0..use_label.len], use_label);
    len += use_label.len;
    hmacTag(token, msg[0..len], out);
}

/// Fresh nonce from the OS CSPRNG (`/dev/urandom`). Returns false when
/// randomness is unavailable; the caller must fail closed rather than
/// reuse a nonce. `std.crypto.random` is not reachable in this Zig build,
/// so read the kernel source directly and require a full read.
pub fn freshNonce(out: *[nonce_len]u8) bool {
    const fd = std.c.open("/dev/urandom", .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return false;
    defer _ = std.c.close(fd);
    var got: usize = 0;
    while (got < nonce_len) {
        const n = std.c.read(fd, out.ptr + got, nonce_len - got);
        if (n <= 0) return false;
        got += @intCast(n);
    }
    return true;
}

test "tokenUsable enforces minimum length" {
    try std.testing.expect(!tokenUsable(null));
    try std.testing.expect(!tokenUsable(""));
    try std.testing.expect(!tokenUsable("short"));
    try std.testing.expect(tokenUsable("0123456789abcdef"));
    try std.testing.expect(tokenUsable("  0123456789abcdef  "));
}

test "hmac tags are deterministic and token-bound" {
    var a: [tag_len]u8 = undefined;
    var b: [tag_len]u8 = undefined;
    var c: [tag_len]u8 = undefined;
    discoveryTag("token-one-0123456789", 49454, 2, &a);
    discoveryTag("token-one-0123456789", 49454, 2, &b);
    discoveryTag("token-two-0123456789", 49454, 2, &c);
    try std.testing.expectEqualSlices(u8, &a, &b);
    try std.testing.expect(tagEql(&a, &b));
    try std.testing.expect(!tagEql(&a, &c));
    try std.testing.expect(!tagEql(&a, b[0..16])); // wrong length fails closed
}

test "discovery and join tags do not cross-bind" {
    var d: [tag_len]u8 = undefined;
    var j: [tag_len]u8 = undefined;
    discoveryTag("token-one-0123456789", 49454, 2, &d);
    joinTag("token-one-0123456789", 49454, 2, 1, &j);
    try std.testing.expect(!tagEql(&d, &j));
    var j2: [tag_len]u8 = undefined;
    joinTag("token-one-0123456789", 49454, 4, 1, &j2);
    try std.testing.expect(!tagEql(&j, &j2));
}

test "handshake responses are nonce- and label-bound" {
    const nonce: [nonce_len]u8 = @splat(1);
    const nonce2: [nonce_len]u8 = @splat(2);
    var r0: [tag_len]u8 = undefined;
    var r1: [tag_len]u8 = undefined;
    var r0b: [tag_len]u8 = undefined;
    handshakeResponse("token-one-0123456789", &nonce, "rank0", &r0);
    handshakeResponse("token-one-0123456789", &nonce, "rank1", &r1);
    handshakeResponse("token-one-0123456789", &nonce2, "rank0", &r0b);
    try std.testing.expect(!tagEql(&r0, &r1));
    try std.testing.expect(!tagEql(&r0, &r0b));
    var wrong: [tag_len]u8 = undefined;
    handshakeResponse("token-two-0123456789", &nonce, "rank0", &wrong);
    try std.testing.expect(!tagEql(&r0, &wrong));
}
