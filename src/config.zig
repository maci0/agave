//! Environment variable access, shared by every module that reads config.
//!
//! One place decides what an unset variable means, so a debug flag, a secret,
//! and a cache path cannot disagree about the same string. Readers go through
//! here: `src/pull.zig` (HF_TOKEN, HF_HOME, cache roots), `src/main.zig`
//! (AGAVE_* server settings, video frame temp root), `src/display.zig` (TERM,
//! NO_COLOR), `src/server/conv_store.zig` (store path), and
//! `src/parallel/transport.zig` (NCCL transport debug logging). Modules that
//! receive the parsed environment map from `main` (`g_environ`) read it there
//! instead of calling `getenv`, so both paths share `nonemptyEnv`.

const std = @import("std");
const builtin = @import("builtin");

/// Treat missing, empty, and whitespace-only values as unset.
///
/// Docker Compose forwards optional vars as empty strings (`${VAR:-}`), and
/// sourcing `.env.example` leaves `AGAVE_API_KEY=` until the operator fills it.
/// Callers must not treat those as configured secrets or paths.
pub fn nonemptyEnv(val: ?[]const u8) ?[]const u8 {
    const v = val orelse return null;
    const trimmed = std.mem.trim(u8, v, " \t\r\n");
    return if (trimmed.len == 0) null else trimmed;
}

/// True when a debug/feature env var is exactly `1` after trim.
/// Docs promise `=1`; `0`, empty, and other values stay off.
pub fn envFlagIsOne(val: ?[]const u8) bool {
    const v = nonemptyEnv(val) orelse return false;
    return std.mem.eql(u8, v, "1");
}

/// The value of a debug/feature env var that `envFlagIsOne` will not accept, or
/// null when the var is unset or already `1`.
///
/// `0` is accepted as a deliberate "off". Anything else (`true`, `yes`, `on`)
/// leaves the flag off by design, so callers pass the result to a warning to
/// keep a `.env` typo from silently disabling a debug switch.
pub fn unsupportedEnvFlagValue(val: ?[]const u8) ?[]const u8 {
    const v = nonemptyEnv(val) orelse return null;
    if (std.mem.eql(u8, v, "1") or std.mem.eql(u8, v, "0")) return null;
    return v;
}

/// Longest environment variable name `getenv` looks up; longer names are unset.
const max_env_name_len = 255;

/// Reservations for the fixed distributed-inference port block
/// (49454-49456). `tp_discovery_port`, `pp_discovery_port`, and
/// `disagg_default_port` in `main.zig` are the canonical definitions; this
/// predicate is the single decision point for HTTP-port collision checks.
/// Ports are reserved unconditionally so a clash fails at startup with a
/// named fix instead of surfacing as a mid-bind `AddressInUse` (see
/// `SECURITY.md` "nothing reserves 49454-49456").
pub fn isReservedDistributedPort(port: u16) bool {
    return port == 49454 or port == 49455 or port == 49456;
}

/// Get an environment variable through C getenv.
/// Empty and whitespace-only values are unset (see `nonemptyEnv`).
pub fn getenv(name: []const u8) ?[]const u8 {
    var buf: [max_env_name_len + 1]u8 = undefined;
    if (name.len >= buf.len) return null;
    @memcpy(buf[0..name.len], name);
    buf[name.len] = 0;
    const result = std.c.getenv(buf[0..name.len :0].ptr) orelse return null;
    return nonemptyEnv(std.mem.span(result));
}

/// Home directory for XDG-style cache fallbacks.
///
/// `%USERPROFILE%` is the Windows equivalent of `$HOME` (unset there); the
/// claimed platforms are Linux/macOS only, so this is a fallback for running
/// the POSIX binary under a Windows-hosted shell, not a Windows port.
pub fn homeDir() ?[]const u8 {
    return homeDirFrom(getenv("HOME"), getenv("USERPROFILE"));
}

/// Separated from the env reads so the preference order is testable without
/// mutating the process environment (which would leak across tests).
fn homeDirFrom(home: ?[]const u8, userprofile: ?[]const u8) ?[]const u8 {
    return home orelse userprofile;
}

/// Strip trailing path separators from `dir`, keeping a root-only value
/// intact (`/` stays `/`).
///
/// `HOME=/home/u/` and `XDG_CACHE_HOME=/x/cache/` are common shell habits.
/// Appending `/.cache` or `/agave/...` by concatenation then yields
/// `//.cache` and `/x/cache//agave/...`; a doubled leading separator is
/// implementation-defined on POSIX. Normalize at this one chokepoint so
/// every downstream join inherits a clean base.
pub fn trimTrailingSep(dir: []const u8) []const u8 {
    var end = dir.len;
    while (end > 1 and dir[end - 1] == std.Io.Dir.path.sep) : (end -= 1) {}
    return dir[0..end];
}

/// Format the cache base for `xdg`/`home` under `is_macos` into `buf`.
///
/// XDG spec: `XDG_CACHE_HOME` counts only when absolute; a relative or empty
/// value is ignored (the spec says implementations must ignore it, because a
/// relative cache root would track the process cwd). With no usable XDG
/// value the fallback is the platform cache dir: `~/Library/Caches` on
/// macOS, `~/.cache` elsewhere.
fn formatCacheDir(
    buf: []u8,
    xdg: ?[]const u8,
    home: ?[]const u8,
    is_macos: bool,
) ?[]u8 {
    if (xdg) |dir| {
        if (std.Io.Dir.path.isAbsolute(dir))
            return std.mem.print(buf, "{s}", .{trimTrailingSep(dir)}) catch null;
    }
    const h = home orelse return null;
    if (h.len == 0) return null;
    const clean = trimTrailingSep(h);
    if (std.mem.eql(u8, clean, "/")) {
        // Root home: `//.cache` would be implementation-defined on POSIX.
        if (is_macos)
            return std.mem.print(buf, "/Library/Caches", .{}) catch null;
        return std.mem.print(buf, "/.cache", .{}) catch null;
    }
    if (is_macos)
        return std.mem.print(buf, "{s}{c}Library{c}Caches", .{ clean, std.Io.Dir.path.sep, std.Io.Dir.path.sep }) catch null;
    return std.mem.print(buf, "{s}{c}.cache", .{ clean, std.Io.Dir.path.sep }) catch null;
}

/// Cache base directory: absolute `$XDG_CACHE_HOME`, else the platform
/// fallback under `$HOME` (`~/Library/Caches` on macOS, `~/.cache`
/// elsewhere). Null when neither names a directory. Separators come from
/// `std.Io.Dir.path.sep` and trailing separators on the source value are
/// trimmed, so a `HOME` or `XDG_CACHE_HOME` ending in `/` cannot produce
/// a doubled separator downstream.
pub fn cacheDir(buf: []u8) ?[]u8 {
    return formatCacheDir(buf, getenv("XDG_CACHE_HOME"), homeDir(), builtin.target.os.tag == .macos);
}

/// Join `base` and `rel` with the platform separator into `buf`, trimming a
/// trailing separator on `base` first. Returns null when `buf` is too small.
///
/// Fixed-format joins such as `"{s}/agave/conversations.json"` work on every
/// claimed platform (Linux, macOS) only because `/` is the separator there,
/// and they double the separator when `base` already ends with one. Callers
/// building paths under `cacheDir` go through here instead.
pub fn joinPath(buf: []u8, base: []const u8, rel: []const u8) ?[]u8 {
    const clean = trimTrailingSep(base);
    if (std.mem.eql(u8, clean, "/") or (clean.len == 1 and clean[0] == std.Io.Dir.path.sep))
        return std.mem.print(buf, "{c}{s}", .{ std.Io.Dir.path.sep, rel }) catch null;
    if (clean.len == 0) return std.mem.print(buf, "{s}", .{rel}) catch null;
    return std.mem.print(buf, "{s}{c}{s}", .{ clean, std.Io.Dir.path.sep, rel }) catch null;
}

test "nonemptyEnv treats empty and whitespace as unset" {
    try std.testing.expect(nonemptyEnv(null) == null);
    try std.testing.expect(nonemptyEnv("") == null);
    try std.testing.expect(nonemptyEnv("   ") == null);
    try std.testing.expect(nonemptyEnv("\t\n") == null);
    try std.testing.expectEqualStrings("abc", nonemptyEnv("abc").?);
    try std.testing.expectEqualStrings("abc", nonemptyEnv("  abc  ").?);
}

test "envFlagIsOne requires trimmed 1" {
    try std.testing.expect(!envFlagIsOne(null));
    try std.testing.expect(!envFlagIsOne(""));
    try std.testing.expect(!envFlagIsOne("0"));
    try std.testing.expect(!envFlagIsOne("true"));
    try std.testing.expect(!envFlagIsOne("yes"));
    try std.testing.expect(envFlagIsOne("1"));
    try std.testing.expect(envFlagIsOne(" 1 "));
}

test "getenv returns null for a variable that is not set" {
    try std.testing.expect(getenv("AGAVE_TEST_UNSET_ENV_VAR_12345") == null);
}

test "homeDir prefers HOME over USERPROFILE" {
    // The old form compared homeDir() against the same getenv chain it
    // wraps, so swapping the order (or dropping USERPROFILE) still passed.
    // Pin the order against fixed values instead, via the pure seam.
    try std.testing.expectEqualStrings("/home/u", homeDirFrom("/home/u", "/win/u").?);
    try std.testing.expectEqualStrings("/home/u", homeDirFrom("/home/u", null).?);
    try std.testing.expectEqualStrings("/win/u", homeDirFrom(null, "/win/u").?);
    try std.testing.expect(homeDirFrom(null, null) == null);
    // And the live wrapper agrees with that order on this process's env.
    try std.testing.expectEqual(homeDirFrom(getenv("HOME"), getenv("USERPROFILE")), homeDir());
}

test "unsupportedEnvFlagValue reports only values that leave the flag off" {
    try std.testing.expect(unsupportedEnvFlagValue(null) == null);
    try std.testing.expect(unsupportedEnvFlagValue("") == null);
    try std.testing.expect(unsupportedEnvFlagValue("  ") == null);
    try std.testing.expect(unsupportedEnvFlagValue("1") == null);
    try std.testing.expect(unsupportedEnvFlagValue(" 1 ") == null);
    try std.testing.expect(unsupportedEnvFlagValue("0") == null);
    try std.testing.expectEqualStrings("true", unsupportedEnvFlagValue("true").?);
    try std.testing.expectEqualStrings("yes", unsupportedEnvFlagValue(" yes ").?);
    try std.testing.expectEqualStrings("on", unsupportedEnvFlagValue("on").?);
    // Every value it reports is one envFlagIsOne rejects.
    for ([_][]const u8{ "true", "yes", "on", "2", "01", "TRUE" }) |bad| {
        try std.testing.expect(!envFlagIsOne(bad));
    }
}

test "formatCacheDir honours absolute XDG only" {
    var buf: [256]u8 = undefined;
    try std.testing.expectEqualStrings("/custom/cache", formatCacheDir(&buf, "/custom/cache", "/samples/user", false).?);
    try std.testing.expectEqualStrings("/custom/cache", formatCacheDir(&buf, "/custom/cache", "/Users/me", true).?);
    try std.testing.expectEqualStrings("/samples/user/.cache", formatCacheDir(&buf, "rel/cache", "/samples/user", false).?);
    try std.testing.expectEqualStrings("/Users/me/Library/Caches", formatCacheDir(&buf, "rel/cache", "/Users/me", true).?);
    try std.testing.expectEqualStrings("/samples/user/.cache", formatCacheDir(&buf, "", "/samples/user", false).?);
    try std.testing.expectEqualStrings("/Users/me/Library/Caches", formatCacheDir(&buf, null, "/Users/me", true).?);
    try std.testing.expect(formatCacheDir(&buf, null, null, false) == null);
    try std.testing.expect(formatCacheDir(&buf, "rel/cache", null, true) == null);
}

test "formatCacheDir trims trailing separators from env values" {
    var buf: [256]u8 = undefined;
    try std.testing.expectEqualStrings("/custom/cache", formatCacheDir(&buf, "/custom/cache/", "/samples/user", false).?);
    try std.testing.expectEqualStrings("/samples/user/.cache", formatCacheDir(&buf, null, "/samples/user/", false).?);
    try std.testing.expectEqualStrings("/Users/me/Library/Caches", formatCacheDir(&buf, null, "/Users/me/", true).?);
    try std.testing.expectEqualStrings("/.cache", formatCacheDir(&buf, null, "/", false).?);
    try std.testing.expectEqualStrings("/Library/Caches", formatCacheDir(&buf, null, "/", true).?);
    try std.testing.expectEqualStrings("/.cache", formatCacheDir(&buf, null, "//", false).?);
}

test "isReservedDistributedPort covers the fixed distributed block only" {
    try std.testing.expect(isReservedDistributedPort(49454));
    try std.testing.expect(isReservedDistributedPort(49455));
    try std.testing.expect(isReservedDistributedPort(49456));
    try std.testing.expect(!isReservedDistributedPort(49453));
    try std.testing.expect(!isReservedDistributedPort(49457));
    try std.testing.expect(!isReservedDistributedPort(0));
    try std.testing.expect(!isReservedDistributedPort(65535));
}

test "joinPath trims trailing separator and handles root base" {
    var buf: [256]u8 = undefined;
    try std.testing.expectEqualStrings("/a/b/c.json", joinPath(&buf, "/a/b", "c.json").?);
    try std.testing.expectEqualStrings("/a/b/c.json", joinPath(&buf, "/a/b/", "c.json").?);
    try std.testing.expectEqualStrings("/c.json", joinPath(&buf, "/", "c.json").?);
    try std.testing.expectEqualStrings("/a/b/agave/conversations.json", joinPath(&buf, "/a/b/", "agave/conversations.json").?);
}
