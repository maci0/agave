//! On-disk conversation store for the HTTP server web UI.
//!
//! JSON envelope (version 1):
//!   {"version":1,"active_id":N,"next_id":N,"conversations":[...]}
//!
//! Message content is user data, so every write here goes through
//! `durable_file.replacePrivate` (owner-only mode 0600): the store, the
//! quarantine copy, and the overflow sidecar never become readable to other
//! users of the host.
//!
//! Written with `durable_file.replace` so a crash cannot truncate the live
//! file. Load is best-effort: missing file starts empty; a corrupt file is
//! quarantined to `{path}.corrupt` so the next save cannot overwrite the
//! only remaining copy. A store larger than the load caps keeps its full
//! bytes at `{path}.overflow`, because the next save writes back only what
//! loaded. Both sidecars are the only copy of state the server does not hold,
//! so a second quarantine or overflow takes the next free `.corrupt.N` /
//! `.overflow.N` name instead of overwriting the first.
//!
//! Deleting a conversation or clearing the active one is the other way state
//! leaves the live path: the delete persists a store without those messages, so
//! the live file alone stops being a recovery path for them and only a backup
//! taken earlier still holds them. Every destructive mutation therefore copies
//! the store aside first, at `{path}.deleted[.N]` (`snapshotBeforeDelete`),
//! which the backup tier carries like the other sidecars.
//! That copy is personal data the user asked to erase, so it is kept only
//! inside `deleted_snapshot_retention_sec` (24 hours): load and every save
//! purge copies past that window (a server that never restarts would
//! otherwise keep them indefinitely), and a later deletion reuses the
//! oldest expired slot instead of letting erased content sit beside the
//! live store indefinitely.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const durable = @import("../durable_file.zig");
const sim_clock = @import("../sim_clock.zig");
const json = @import("json.zig");
const term = @import("../term.zig");
const Message = @import("../chat_template.zig").Message;
const Role = @import("../chat_template.zig").Role;
const config = @import("../config.zig");

/// Close a descriptor. `posix.system` is std.c under libc and the raw
/// syscall without it; a close failure leaves nothing to recover. Same
/// helper as `durable_file.zig` / `gguf.zig` / `safetensors.zig`.
fn closeFd(fd: std.posix.fd_t) void {
    _ = std.posix.system.close(fd);
}

/// Current on-disk schema. Bump when the envelope is no longer readable.
pub const format_version: u32 = 1;
/// Refuse to load a store larger than this (protects against a huge corrupt file).
const max_store_bytes: usize = 64 * 1024 * 1024;
/// Conversation-store limits. Owned here because persistence is what drops
/// the overflow; `server.zig` enforces the same caps in memory so a request
/// cannot admit more than the next save would keep.
pub const max_conversations: usize = 100;
pub const max_messages_per_conv: usize = 1000;
/// Cap on one conversation title, in UTF-8 bytes. Clipping is on a character
/// boundary (`term.utf8BytePrefix`), so a multi-byte title yields fewer visible
/// characters than this bound.
pub const max_title_len: usize = 48;

/// One conversation as loaded from disk. Contents are owned by `Snapshot`.
pub const LoadedConv = struct {
    id: u32,
    title: []u8,
    messages: []Message,
};

/// Free one loaded message: content and optional `tool_call_id`, both wiped
/// first because they hold user text. Every owner of a `[]Message` frees
/// through this so a path added later cannot skip the wipe or leave a field
/// behind.
pub fn freeMessages(allocator: Allocator, messages: []const Message) void {
    for (messages) |msg| {
        freeMessage(allocator, msg);
    }
}

/// Wipe and free one owned slice of user text (message content, title,
/// tool-call id). Every free of a slice that holds user text goes through here,
/// so no path leaves it in the allocator freelist.
fn wipeFree(allocator: Allocator, owned: []u8) void {
    @memset(owned, 0);
    allocator.free(owned);
}

/// Wipe and free one loaded message. See `freeMessages`.
pub fn freeMessage(allocator: Allocator, msg: Message) void {
    wipeFree(allocator, @constCast(msg.content));
    if (msg.tool_call_id) |tcid| wipeFree(allocator, @constCast(tcid));
}

/// Owned snapshot of the conversation list.
pub const Snapshot = struct {
    allocator: Allocator,
    active_id: u32,
    next_id: u32,
    conversations: []LoadedConv,

    /// Free titles, message contents, and the conversation slice. Titles are
    /// capped user-editable text from the store, so they are wiped like the
    /// messages.
    pub fn deinit(self: *Snapshot) void {
        for (self.conversations) |*conv| {
            wipeFree(self.allocator, conv.title);
            freeMessages(self.allocator, conv.messages);
            self.allocator.free(conv.messages);
        }
        self.allocator.free(self.conversations);
        self.conversations = &.{};
    }
};

/// View of one in-memory conversation for `save`.
pub const ConvView = struct {
    id: u32,
    title: []const u8,
    messages: []const Message,
};

/// Default path: `<cacheDir>/agave/conversations.json` where cacheDir is
/// `$XDG_CACHE_HOME` (absolute only), else `~/Library/Caches` on macOS,
/// else `$HOME/.cache`. Null if neither env var names a directory.
pub fn defaultPath(buf: []u8) ?[]u8 {
    var cache_buf: [512]u8 = undefined;
    const base = config.cacheDir(&cache_buf) orelse return null;
    return config.joinPath(buf, base, "agave/conversations.json");
}

/// Create parent directories of `path` (mkdir -p). Returns the first mkdir
/// failure so `save` can report the directory it could not create.
fn ensureParent(path: []const u8) !void {
    const parent = std.Io.Dir.path.dirname(path) orelse return;
    if (parent.len == 0) return;
    try mkdirP(parent);
}

const purge_interval_ms: i64 = 60_000;
var purge_cache_mu: std.atomic.Mutex = .unlocked;
var purge_cache_path: [std.Io.Dir.max_path_bytes]u8 = undefined;
var purge_cache_path_len: usize = 0;
var purge_cache_mono_ms: i64 = 0;
var purge_cache_valid: bool = false;

fn maybePurgeExpiredDeletedSnapshots(path: []const u8, force: bool) void {
    const now_mono = sim_clock.monoMilli();
    if (!force) {
        while (!purge_cache_mu.tryLock()) std.atomic.spinLoopHint();
        const fresh = purge_cache_valid and
            path.len == purge_cache_path_len and
            std.mem.eql(u8, purge_cache_path[0..purge_cache_path_len], path) and
            now_mono >= purge_cache_mono_ms and
            (now_mono - purge_cache_mono_ms) < purge_interval_ms;
        purge_cache_mu.unlock();
        if (fresh) return;
    }
    purgeExpiredDeletedSnapshots(path);
    while (!purge_cache_mu.tryLock()) std.atomic.spinLoopHint();
    if (path.len <= purge_cache_path.len) {
        @memcpy(purge_cache_path[0..path.len], path);
        purge_cache_path_len = path.len;
        purge_cache_mono_ms = now_mono;
        purge_cache_valid = true;
    } else {
        purge_cache_valid = false;
    }
    purge_cache_mu.unlock();
}

/// Serialize `convs` and atomically replace `path`.
pub fn save(
    allocator: Allocator,
    path: []const u8,
    active_id: u32,
    next_id: u32,
    convs: []const ConvView,
) !void {
    // A long-running server may never load again, so the retention purge
    // cannot wait for the next restart: rate-limited to once per 60s per path
    // so per-turn saves avoid 8 statx syscalls while keeping 24h retention.
    maybePurgeExpiredDeletedSnapshots(path, false);
    ensureParent(path) catch |err| {
        std.log.err("conversation store: could not create parent directory for {s}: {}", .{ path, err });
        return err;
    };
    const bytes = try encode(allocator, active_id, next_id, convs);
    defer wipeFree(allocator, bytes);
    try durable.replacePrivate(path, bytes);
}

/// Serialize a store envelope. The result is owned by the caller; every slice
/// of `convs` is only read, so a `Snapshot` can be written back without
/// copying it into a `ConvView` first.
pub fn encode(
    allocator: Allocator,
    active_id: u32,
    next_id: u32,
    convs: []const ConvView,
) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer {
        @memset(buf.items, 0);
        buf.deinit(allocator);
    }
    // Reserve ~1.125x raw size instead of 6x worst-case so 10 MiB history does
    // not allocate 60 MiB transiently; appendEscaped grows on demand.
    var estimated: usize = 256;
    for (convs) |conv| {
        estimated +|= conv.title.len +| (conv.title.len >> 3) +| 64;
        for (conv.messages) |msg| {
            estimated +|= msg.content.len +| (msg.content.len >> 3) +| 64;
            if (msg.tool_call_id) |tcid| estimated +|= tcid.len +| (tcid.len >> 3) +| 32;
        }
    }
    try buf.ensureTotalCapacity(allocator, estimated);

    try buf.appendSlice(allocator, "{\"version\":");
    try buf.print(allocator, "{d},\"active_id\":{d},\"next_id\":{d},\"conversations\":[", .{
        format_version, active_id, next_id,
    });

    for (convs, 0..) |conv, ci| {
        if (ci > 0) try buf.append(allocator, ',');
        try buf.appendSlice(allocator, "{\"id\":");
        try buf.print(allocator, "{d}", .{conv.id});
        try buf.appendSlice(allocator, ",\"title\":\"");
        try appendEscaped(allocator, &buf, conv.title);
        try buf.appendSlice(allocator, "\",\"messages\":[");
        for (conv.messages, 0..) |msg, mi| {
            if (mi > 0) try buf.append(allocator, ',');
            const role_str: []const u8 = switch (msg.role) {
                .user => "user",
                .assistant => "assistant",
                .tool => "tool",
            };
            try buf.appendSlice(allocator, "{\"role\":\"");
            try buf.appendSlice(allocator, role_str);
            try buf.appendSlice(allocator, "\",\"content\":\"");
            try appendEscaped(allocator, &buf, msg.content);
            try buf.appendSlice(allocator, "\"");
            if (msg.tool_call_id) |tcid| {
                try buf.appendSlice(allocator, ",\"tool_call_id\":\"");
                try appendEscaped(allocator, &buf, tcid);
                try buf.appendSlice(allocator, "\"");
            }
            try buf.appendSlice(allocator, "}");
        }
        try buf.appendSlice(allocator, "]}");
    }
    try buf.appendSlice(allocator, "]}");

    return buf.toOwnedSlice(allocator);
}

inline fn jsonEscapeByte(c: u8) ?[]const u8 {
    return switch (c) {
        '"' => "\\\"",
        '\\' => "\\\\",
        '\n' => "\\n",
        '\r' => "\\r",
        '\t' => "\\t",
        0x08 => "\\b",
        0x0C => "\\f",
        0x00 => "\\u0000",
        0x01 => "\\u0001",
        0x02 => "\\u0002",
        0x03 => "\\u0003",
        0x04 => "\\u0004",
        0x05 => "\\u0005",
        0x06 => "\\u0006",
        0x07 => "\\u0007",
        0x0B => "\\u000b",
        0x0E => "\\u000e",
        0x0F => "\\u000f",
        0x10 => "\\u0010",
        0x11 => "\\u0011",
        0x12 => "\\u0012",
        0x13 => "\\u0013",
        0x14 => "\\u0014",
        0x15 => "\\u0015",
        0x16 => "\\u0016",
        0x17 => "\\u0017",
        0x18 => "\\u0018",
        0x19 => "\\u0019",
        0x1A => "\\u001a",
        0x1B => "\\u001b",
        0x1C => "\\u001c",
        0x1D => "\\u001d",
        0x1E => "\\u001e",
        0x1F => "\\u001f",
        else => null,
    };
}

/// Append `src` JSON-escaped to `buf` in a single pass, copying contiguous
/// safe ASCII runs directly and replacing invalid UTF-8 with U+FFFD.
fn appendEscaped(allocator: Allocator, buf: *std.ArrayList(u8), src: []const u8) !void {
    const utf8_replacement = "\xef\xbf\xbd";
    var i: usize = 0;
    while (i < src.len) {
        const start = i;
        while (i < src.len) {
            const c = src[i];
            if (c >= 0x20 and c < 0x80 and c != '"' and c != '\\') {
                i += 1;
            } else {
                break;
            }
        }
        if (i > start) {
            try buf.appendSlice(allocator, src[start..i]);
            if (i >= src.len) break;
        }
        const c = src[i];
        if (jsonEscapeByte(c)) |rep| {
            try buf.appendSlice(allocator, rep);
            i += 1;
            continue;
        }
        // Non-ASCII byte: validate UTF-8 sequence, replace invalid with U+FFFD.
        const seq_len = std.unicode.utf8ByteSequenceLength(c) catch {
            try buf.appendSlice(allocator, utf8_replacement);
            i += 1;
            continue;
        };
        if (i + seq_len > src.len or !std.unicode.utf8ValidateSlice(src[i..][0..seq_len])) {
            try buf.appendSlice(allocator, utf8_replacement);
            i += 1;
            continue;
        }
        try buf.appendSlice(allocator, src[i..][0..seq_len]);
        i += seq_len;
    }
}

/// Load a store from `path`. FileNotFound if missing. Quarantines a corrupt
/// file to `{path}.corrupt` and returns error.CorruptStore. A store whose
/// version this build does not read returns error.UnsupportedVersion with the
/// live file left in place. OutOfMemory and I/O errors leave the live file in
/// place (error.QuarantineFailed if a corrupt file could not be preserved).
pub fn load(allocator: Allocator, path: []const u8) !Snapshot {
    maybePurgeExpiredDeletedSnapshots(path, true);
    purgeOrphanedTmps(path);
    restrictToOwner(path);
    const data = readFile(allocator, path) catch |err| {
        if (err == error.FileNotFound) return error.FileNotFound;
        return err;
    };
    defer wipeFree(allocator, data);

    const result = parse(allocator, data) catch |err| {
        // OOM is not corruption: quarantining would rename a valid store away
        // and the next save would replace it with an empty one.
        if (err == error.OutOfMemory) return err;
        // A store written by a newer agave is intact, just unreadable here.
        // Quarantining it would move the only copy aside and let the next save
        // write an empty store over the live path, so a downgrade destroys the
        // history the newer build wrote. Leave it and let the caller keep
        // persisting nowhere until a build that understands it runs.
        if (err == error.UnsupportedVersion) return err;
        quarantine(allocator, path, data) catch |qerr| {
            std.log.err("conversation store: failed to preserve {s} ({}, original {})", .{
                path, qerr, err,
            });
            return error.QuarantineFailed;
        };
        return err;
    };
    // The caps in parse dropped part of a file that parsed cleanly, and the
    // next save writes back only what loaded, so the dropped tail is destroyed
    // on the first save after this load. Keep the original bytes beside the
    // live path until then.
    if (result.truncated) preserveOverflow(allocator, path, data);
    return result.snap;
}

/// Drop any group or other bits a store written by an older agave still
/// carries. Best-effort: a mode that stays wide only widens who can read
/// user content that is already on disk, and the next save replaces the
/// inode at 0600 anyway. A filesystem without modes, or a path that is gone
/// by now, is not an error.
fn restrictToOwner(path: []const u8) void {
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    if (path.len >= path_buf.len) {
        std.log.warn("conversation store: path {s} is too long to tighten to owner-only; contents may be readable by other users", .{path});
        return;
    }
    @memcpy(path_buf[0..path.len], path);
    path_buf[path.len] = 0;
    if (std.c.chmod(@ptrCast(path_buf[0..path.len :0]), @as(std.c.mode_t, durable.private_file_mode)) != 0) {
        // ENOENT is the common fresh start: no store exists yet to tighten.
        if (std.c._errno().* != @as(c_int, @backingInt(std.posix.E.NOENT))) {
            std.log.warn("conversation store: could not tighten permissions on {s} to owner-only (errno={d}); contents may be readable by other users", .{ path, std.c._errno().* });
        }
    }
}

/// Write the full bytes of a store that `parse` capped to `{path}.overflow`.
/// Best-effort: the copy is a second chance, and the live file is still intact
/// at this point, so a failure here costs the sidecar, not the store.
fn preserveOverflow(allocator: Allocator, path: []const u8, data: []const u8) void {
    // Restart before first save re-runs load on identical truncated bytes;
    // a repeat must not burn next bounded slot on bytes already kept.
    if (sidecarBytesAlreadyKept(allocator, path, ".overflow", data)) return;
    var dest_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dest = freeSidecarPath(&dest_buf, path, ".overflow") orelse {
        std.log.err("conversation store: store at {s} exceeds the load caps and no free {s}.overflow[.n] name is left ({d} kept); the part past the caps is lost on the next save", .{ path, path, max_sidecar_copies });
        return;
    };
    durable.replacePrivate(dest, data) catch |err| {
        std.log.err("conversation store: failed to preserve {s} ({}); the part past the load caps is lost on the next save", .{ dest, err });
        return;
    };
    std.log.warn("conversation store: {s} exceeds the load caps; the full store is kept at {s} until the next save rewrites the live path", .{ path, dest });
}

/// Preserve the live store before a destructive mutation: deleting one
/// conversation (`POST /v1/conversations` with `action=delete`), or clearing
/// the active one (`/clear`, `/reset`). The mutation persists a store that no
/// longer holds those messages, so every in-process copy is wiped by it and the
/// next scheduled backup is the only thing that still has them. This keeps the
/// store as it is *now* beside the live path, where `backup` copies it with
/// the other sidecars and the runbook already knows how to install one:
/// `restore` takes any file that verifies, not only a dated copy.
///
/// Best-effort and never fatal: the deletion happens whether or not the
/// snapshot could be written. A missing live store has nothing to preserve, and
/// a failure is reported so an operator knows the recovery window is the
/// backup tier alone.
///
/// Same slot rule as a quarantine or an overflow (`freeSidecarPath`): each
/// deletion holds different history, so a second one takes `{path}.deleted.1`
/// instead of overwriting the first. A full set is reported rather than
/// dropping one still inside `deleted_snapshot_retention_sec`; past that
/// window the oldest copy is reused, so erased content is not retained
/// beside the live store indefinitely.
pub fn snapshotBeforeDelete(allocator: std.mem.Allocator, path: []const u8) void {
    const data = readFile(allocator, path) catch |err| switch (err) {
        // No store yet: there is nothing to preserve.
        error.FileNotFound => return,
        // Over the load cap: the server would not read it back anyway, and a
        // copy the server refuses to load is not a recovery path. The bytes
        // past the cap are already preserved at `{path}.overflow`.
        error.StoreTooLarge => {
            std.log.warn("conversation store: {s} is over the load cap; this deletion is recoverable only from the backup tier", .{path});
            return;
        },
        else => {
            std.log.err("conversation store: could not read {s} to snapshot before deleting ({}); this deletion is recoverable only from the backup tier", .{ path, err });
            return;
        },
    };
    defer wipeFree(allocator, data);

    // A retry of the same deletion reads the same live bytes the first run
    // already kept; taking the next slot would burn one of the bounded copies
    // on identical history and eventually leave a later, different deletion
    // with no slot. Treat the repeat as the no-op it is.
    if (sidecarBytesAlreadyKept(allocator, path, ".deleted", data)) return;

    var dest_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dest = freeSidecarPath(&dest_buf, path, ".deleted") orelse blk: {
        // Every slot holds a copy inside the retention window, or none could
        // be named at all. Reuse the oldest expired slot so erased content
        // does not accumulate without bound beside the live store.
        var expired_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        const expired = oldestExpiredDeletedSidecar(&expired_buf, path) orelse {
            std.log.warn("conversation store: no free {s}.deleted[.n] name is left that is past the {d}s retention window ({d} kept); this deletion is recoverable only from the backup tier", .{ path, deleted_snapshot_retention_sec, max_sidecar_copies });
            return;
        };
        std.log.warn("conversation store: reusing expired pre-deletion copy {s} (older than {d}s); its erased content is dropped", .{ expired, deleted_snapshot_retention_sec });
        @memcpy(dest_buf[0..expired.len], expired);
        break :blk dest_buf[0..expired.len];
    };
    durable.replacePrivate(dest, data) catch |err| {
        std.log.err("conversation store: failed to preserve {s} ({}); this deletion is recoverable only from the backup tier", .{ dest, err });
        return;
    };
    std.log.warn("conversation store: kept the store as it was before the deletion at {s}; delete it once the deletion is confirmed", .{dest});
}

/// Narrow a decoded JSON integer to the u32 the store keeps ids in.
/// `json.extractIntField` yields any `usize`, so a value past `maxInt(u32)`
/// means the file is corrupt: returning error.CorruptStore lets `load`
/// quarantine it, where an unchecked `@intCast` would panic on every start.
fn castId(raw: usize) !u32 {
    return std.math.cast(u32, raw) orelse error.CorruptStore;
}

/// Scan the `{...}` object whose opening brace is at `arr[idx.*]` and return its
/// body (between the braces), advancing `idx` past the closing brace. Braces
/// inside strings do not count. An object that runs to the end of the array
/// without closing is corruption: a truncated store must not load as if the
/// lost tail were complete, because the next save would then rewrite the file
/// without it.
fn scanObject(arr: []const u8, idx: *usize) ![]const u8 {
    std.debug.assert(idx.* < arr.len);
    std.debug.assert(arr[idx.*] == '{');
    const start = idx.* + 1;
    var depth: usize = 1;
    var i = start;
    while (i < arr.len and depth > 0) : (i += 1) {
        switch (arr[i]) {
            '{' => depth += 1,
            '}' => depth -= 1,
            '"' => {
                i += 1;
                while (i < arr.len and arr[i] != '"') : (i += 1) {
                    if (arr[i] == '\\' and i + 1 < arr.len) i += 1;
                }
            },
            else => {},
        }
    }
    if (depth != 0) return error.CorruptStore;
    idx.* = i;
    return arr[start .. i - 1];
}

/// A parsed store plus whether a cap dropped part of the file. The dropped
/// part is not recoverable from the Snapshot, so `load` preserves the original
/// bytes when this is set.
const ParseResult = struct {
    snap: Snapshot,
    truncated: bool,
};

fn parse(allocator: Allocator, data: []const u8) !ParseResult {
    const version = json.extractIntField(data, "version") orelse return error.CorruptStore;
    if (version != format_version) return error.UnsupportedVersion;
    // extractIntField rejects negatives but accepts values above u32 max; a
    // hand-edited or truncated store must not truncate into a colliding id.
    const active_id: u32 = try castId(json.extractIntField(data, "active_id") orelse 0);
    const next_id_raw = json.extractIntField(data, "next_id") orelse 1;
    const next_id: u32 = try castId(@max(next_id_raw, 1));

    const arr = json.extractObjectField(data, "conversations") orelse return error.CorruptStore;
    if (arr.len < 2 or arr[0] != '[') return error.CorruptStore;

    var convs: std.ArrayList(LoadedConv) = .empty;
    var truncated = false;
    // `id` is the store's primary key: the server looks a conversation up by
    // id, and a second record with the same id is unreachable behind the first
    // (a delete or select would only ever hit the first). Bound by
    // `max_conversations`, so a fixed table needs no allocation.
    var seen_ids: [max_conversations]u32 = undefined;
    var seen_len: usize = 0;
    errdefer {
        for (convs.items) |*conv| {
            wipeFree(allocator, conv.title);
            freeMessages(allocator, conv.messages);
            allocator.free(conv.messages);
        }
        convs.deinit(allocator);
    }

    var i: usize = 1;
    convs_loop: while (i < arr.len) {
        // The next save writes back only what loaded here, so hitting the cap
        // deletes the overflow with no record. Name it instead of dropping it.
        if (convs.items.len == max_conversations) {
            truncated = true;
            std.log.warn("conversation store: more than {d} conversations; the rest are dropped on the next save", .{max_conversations});
            break;
        }
        while (i < arr.len and (arr[i] == ' ' or arr[i] == '\n' or arr[i] == '\r' or arr[i] == '\t' or arr[i] == ',')) : (i += 1) {}
        if (i >= arr.len or arr[i] == ']') break;
        if (arr[i] != '{') return error.CorruptStore;

        const obj = try scanObject(arr, &i);

        const id_raw = json.extractIntField(obj, "id") orelse return error.CorruptStore;
        const id: u32 = try castId(id_raw);
        for (seen_ids[0..seen_len]) |seen| {
            if (seen != id) continue;
            // Same handling as a cap overflow: the record cannot be kept under
            // a key the first one already owns, and dropping it silently would
            // destroy it on the next save, so preserve the original bytes.
            truncated = true;
            std.log.warn("conversation store: conversation id {d} appears more than once; the later record is dropped on the next save", .{id});
            continue :convs_loop;
        }
        seen_ids[seen_len] = id;
        seen_len += 1;
        const title_raw = json.extractField(obj, "title") orelse "";
        const title_un = try json.jsonUnescapeOwned(allocator, title_raw);
        defer wipeFree(allocator, title_un);
        // The writer clips titles on a character boundary, but this file is
        // user-editable, so clip again on load: a hand-edited title over the
        // cap must not reach the UI as a half-encoded character.
        const title = try allocator.dupe(u8, term.utf8BytePrefix(title_un, max_title_len));
        errdefer allocator.free(title);

        var messages: []Message = &.{};
        if (json.extractObjectField(obj, "messages")) |msgs_arr| {
            messages = try parseMessages(allocator, msgs_arr, &truncated);
        }
        errdefer {
            freeMessages(allocator, messages);
            allocator.free(messages);
        }

        try convs.append(allocator, .{
            .id = id,
            .title = title,
            .messages = messages,
        });
    }

    return ParseResult{
        .snap = .{
            .allocator = allocator,
            .active_id = active_id,
            .next_id = next_id,
            .conversations = try convs.toOwnedSlice(allocator),
        },
        .truncated = truncated,
    };
}

fn parseMessages(allocator: Allocator, arr: []const u8, truncated: *bool) ![]Message {
    if (arr.len < 2 or arr[0] != '[') return error.CorruptStore;
    var list: std.ArrayList(Message) = .empty;
    errdefer {
        freeMessages(allocator, list.items);
        list.deinit(allocator);
    }

    var i: usize = 1;
    while (i < arr.len) {
        if (list.items.len == max_messages_per_conv) {
            truncated.* = true;
            std.log.warn("conversation store: more than {d} messages in one conversation; the rest are dropped on the next save", .{max_messages_per_conv});
            break;
        }
        while (i < arr.len and (arr[i] == ' ' or arr[i] == '\n' or arr[i] == '\r' or arr[i] == '\t' or arr[i] == ',')) : (i += 1) {}
        if (i >= arr.len or arr[i] == ']') break;
        if (arr[i] != '{') return error.CorruptStore;

        const obj = try scanObject(arr, &i);

        const role_str = json.extractField(obj, "role") orelse return error.CorruptStore;
        const role: Role = if (std.mem.eql(u8, role_str, "user"))
            .user
        else if (std.mem.eql(u8, role_str, "assistant"))
            .assistant
        else if (std.mem.eql(u8, role_str, "tool"))
            .tool
        else
            return error.CorruptStore;

        const content_raw = json.extractField(obj, "content") orelse "";
        var msg: Message = .{
            .role = role,
            .content = try json.jsonUnescapeOwned(allocator, content_raw),
        };
        // Not yet in `list`, so the errdefer above does not see it.
        errdefer freeMessage(allocator, msg);
        if (json.extractField(obj, "tool_call_id")) |tcid_raw| {
            msg.tool_call_id = try json.jsonUnescapeOwned(allocator, tcid_raw);
        }
        try list.append(allocator, msg);
    }
    return try list.toOwnedSlice(allocator);
}

fn readFile(allocator: Allocator, path: []const u8) ![]u8 {
    const fd = std.posix.openat(std.posix.AT.FDCWD, path, .{}, 0) catch |err| {
        if (err == error.FileNotFound) return error.FileNotFound;
        return err;
    };
    defer closeFd(fd);

    const fsize: usize = blk: {
        if (comptime builtin.target.os.tag == .linux) {
            var st: std.os.linux.Statx = undefined;
            const rc = std.os.linux.statx(fd, @ptrCast(""), std.os.linux.AT.EMPTY_PATH, std.os.linux.STATX{ .SIZE = true }, &st);
            if (rc != 0) return error.StatFailed;
            if (st.size < 0) return error.StatFailed;
            break :blk @intCast(st.size);
        } else {
            var st: std.c.Stat = undefined;
            if (std.c.fstat(fd, &st) != 0) return error.StatFailed;
            if (st.size < 0) return error.StatFailed;
            break :blk @intCast(st.size);
        }
    };
    if (fsize == 0) return error.CorruptStore;
    if (fsize > max_store_bytes) return error.StoreTooLarge;

    const buf = try allocator.alloc(u8, fsize);
    errdefer wipeFree(allocator, buf);
    var got: usize = 0;
    while (got < fsize) {
        const n = std.posix.read(fd, buf[got..]) catch return error.ReadFailed;
        if (n == 0) break;
        got += n;
    }
    if (got != fsize) return error.ReadFailed;
    return buf;
}

/// Distinct sidecar copies kept beside the live store. A quarantine or an
/// overflow preserves state the server does not hold, so a second event writes
/// a different file: a fixed name drops the first copy, which is the only copy
/// of that state. Bounded, and a full set is reported rather than overwritten.
const max_sidecar_copies: usize = 8;

/// Retention window for a pre-deletion copy, in seconds (24 hours). A
/// deletion is normally noticed within minutes of the request that caused it,
/// so a day covers the undo case with room to spare. Past the window the copy
/// is personal data the user asked to erase, kept indefinitely only by
/// accident, so the next deletion reuses its slot instead of piling up a new
/// one. The backup script rotates its own dated `conversations-deleted-*`
/// copies on `AGAVE_KEEP_SNAPSHOT`; this window is the live-sidecar half.
const deleted_snapshot_retention_sec: i64 = 24 * 60 * 60;

fn sidecarExists(path: []const u8) bool {
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    if (path.len >= buf.len) return false;
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;
    return std.c.access(@ptrCast(buf[0..path.len :0]), 0) == 0;
}

/// Modification time of `path` in Unix seconds, or null when it cannot be
/// stat'ed. Retention is wall-clock work (erasure deadlines are wall-clock),
/// so callers compare against `sim_clock.milliNow`, whose override drives
/// the tests. Monotonic time would be meaningless across restarts.
fn sidecarMtimeSec(path: []const u8) ?i64 {
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    if (path.len >= path_buf.len) return null;
    @memcpy(path_buf[0..path.len], path);
    path_buf[path.len] = 0;
    const c_path = path_buf[0..path.len :0];
    if (comptime builtin.target.os.tag == .linux) {
        var sx: std.os.linux.Statx = undefined;
        const rc = std.os.linux.statx(
            std.posix.AT.FDCWD,
            @ptrCast(c_path),
            std.os.linux.AT.EMPTY_PATH,
            std.os.linux.STATX{ .MTIME = true },
            &sx,
        );
        if (rc != 0) return null;
        return sx.mtime.sec;
    }
    var st: std.posix.Stat = undefined;
    if (std.c.fstatat(std.posix.AT.FDCWD, @ptrCast(c_path), &st, 0) != 0) return null;
    return st.mtime().sec;
}

/// Slot name of pre-deletion copy `n` for `path` ("{path}.deleted" for the
/// first, "{path}.deleted.{n}" after), written into `buf`. Null when the
/// name does not fit.
fn deletedSidecarName(buf: []u8, path: []const u8, n: usize) ?[]u8 {
    if (n == 0) return std.mem.print(buf, "{s}.deleted", .{path}) catch null;
    return std.mem.print(buf, "{s}.deleted.{d}", .{ path, n }) catch null;
}

/// Remove every pre-deletion copy past `deleted_snapshot_retention_sec`.
/// Slot reuse alone only drops an expired copy when a later deletion fills
/// every slot, so a single expired copy otherwise sits beside the live
/// store past its window. Best-effort: an unreadable mtime keeps the copy,
/// and a failed unlink is retried on the next load.
fn purgeExpiredDeletedSnapshots(path: []const u8) void {
    // Floor: mtime seconds are floor epoch seconds; truncating a
    // fractional pre-epoch `now` would read one second younger.
    const now = @divFloor(sim_clock.milliNow(), std.time.ms_per_s);
    for (0..max_sidecar_copies) |n| {
        var name_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        const name = deletedSidecarName(&name_buf, path, n) orelse continue;
        const mtime = sidecarMtimeSec(name) orelse continue;
        if (!retentionExpired(now, mtime, deleted_snapshot_retention_sec)) continue;
        if (unlinkPath(name)) {
            std.log.warn("conversation store: removed expired pre-deletion copy {s} (older than {d}s); its erased content is dropped", .{ name, deleted_snapshot_retention_sec });
        } else {
            std.log.warn("conversation store: could not remove expired pre-deletion copy {s} (older than {d}s); erased content retained, purge retried on next load", .{ name, deleted_snapshot_retention_sec });
        }
    }
}

/// Remove `durable_file` tmps a killed write left beside the live store
/// (`{path}.tmp.<pid>` and the counter form under a clock override). A tmp
/// was never renamed over the live path, so it is not a recovery copy: it
/// holds a torn snapshot of history at whatever mode the crash left, and
/// nothing else ever removes it (the write that would have cleaned its own
/// tmp died with it). Best-effort like the other purges: an unreadable
/// directory or a failed unlink is retried on the next load. A symlink is
/// never followed or unlinked here, matching `replaceWithMode`: unlinking
/// a name another local user planted in a shared cache dir would delete
/// their entry to serve our cleanup.
fn purgeOrphanedTmps(path: []const u8) void {
    const parent = std.Io.Dir.path.dirname(path) orelse ".";
    var parent_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    if (parent.len >= parent_buf.len) return;
    @memcpy(parent_buf[0..parent.len], parent);
    parent_buf[parent.len] = 0;
    const dirp = std.c.opendir(@ptrCast(parent_buf[0..parent.len :0])) orelse return;
    defer _ = std.c.closedir(dirp);
    const base = std.Io.Dir.path.basename(path);
    var prefix_buf: [128]u8 = undefined;
    const prefix = std.mem.print(&prefix_buf, "{s}.tmp.", .{base}) catch return;
    while (std.c.readdir(dirp)) |entry| {
        const name = std.mem.sliceTo(&entry.name, 0);
        if (!std.mem.startsWith(u8, name, prefix)) continue;
        var full_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        const full = config.joinPath(&full_buf, parent, name) orelse continue;
        var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        if (full.len >= path_buf.len) continue;
        @memcpy(path_buf[0..full.len], full);
        path_buf[full.len] = 0;
        const c_path = path_buf[0..full.len :0];
        // Regular files only, by the same lstat discipline as the write
        // path: a symlink or directory at a tmp name is not ours to remove.
        const is_reg: bool = if (comptime builtin.target.os.tag == .linux) blk: {
            var sx: std.os.linux.Statx = undefined;
            const rc = std.os.linux.statx(std.posix.AT.FDCWD, @ptrCast(c_path), std.os.linux.AT.SYMLINK_NOFOLLOW, std.os.linux.STATX{ .MODE = true }, &sx);
            break :blk rc == 0 and (sx.mode & 0o170000) == 0o100000;
        } else blk: {
            // No `std.c.lstat` on darwin in this Zig release; `fstatat` with
            // AT_SYMLINK_NOFOLLOW is the lstat equivalent there too.
            var st: std.posix.Stat = undefined;
            break :blk std.c.fstatat(std.posix.AT.FDCWD, @ptrCast(c_path), &st, std.c.AT.SYMLINK_NOFOLLOW) == 0 and (st.mode & 0o170000) == 0o100000;
        };
        if (!is_reg) continue;
        if (std.c.unlink(@ptrCast(c_path)) == 0) {
            std.log.warn("conversation store: removed orphaned tmp {s} left by a killed write; it was never published over the live store", .{full});
        } else {
            std.log.warn("conversation store: could not remove orphaned tmp {s}; purge retried on next load", .{full});
        }
    }
}

/// Unlink `path`, reporting whether the file is gone. False when the name
/// could not be unlinked (too long, or unlink itself failed), so callers
/// never log "removed" for a file still on disk.
fn unlinkPath(path: []const u8) bool {
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    if (path.len >= buf.len) return false;
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;
    return std.c.unlink(@ptrCast(buf[0..path.len :0])) == 0;
}

/// Unlink `path`. Best-effort: the caller owns any retry.
fn deleteSidecarFile(path: []const u8) void {
    _ = unlinkPath(path);
}

/// True when `now - mtime` has reached `retention_sec`, computed in i128.
/// Both stamps are whole epoch seconds, so a backward NTP step between the
/// file write and this read makes the gap negative (not expired: kept), and
/// an extreme stamp pair (a forged far-future mtime against a pre-epoch
/// override) must not wrap i64 into a false expiry that deletes the only
/// pre-deletion copy early.
fn retentionExpired(now: i64, mtime: i64, retention_sec: i64) bool {
    const gap: i128 = @as(i128, now) - @as(i128, mtime);
    return gap >= @as(i128, retention_sec);
}

/// Oldest pre-deletion copy past `deleted_snapshot_retention_sec`, named in
/// `buf`. Null when every kept copy is still inside the window. A copy whose
/// mtime cannot be read is treated as retained: overwriting data whose age is
/// unknown would trade a bounded leak for silent loss of the only copy.
fn oldestExpiredDeletedSidecar(buf: []u8, path: []const u8) ?[]u8 {
    const now = @divFloor(sim_clock.milliNow(), std.time.ms_per_s);
    var best_mtime: i64 = 0;
    var best_len: usize = 0;
    var found = false;
    for (0..max_sidecar_copies) |n| {
        var name_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        const name = deletedSidecarName(&name_buf, path, n) orelse continue;
        const mtime = sidecarMtimeSec(name) orelse continue;
        if (!retentionExpired(now, mtime, deleted_snapshot_retention_sec)) continue;
        if (found and mtime >= best_mtime) continue;
        if (name.len > buf.len) continue;
        @memcpy(buf[0..name.len], name);
        best_len = name.len;
        best_mtime = mtime;
        found = true;
    }
    return if (found) buf[0..best_len] else null;
}

/// Every kept copy of the live-store bytes `data` already reserves: true when
/// snapshotting `data` again would add no recovery information. A path that
/// does not fit the buffer is reported as kept (`true`): `freeSidecarPath`
/// will then also fail to name a slot, and callers log that failure loudly.
/// Returning `false` here instead would claim "not kept" and let the caller
/// burn the next slot on bytes that are already preserved: the failure looks
/// like progress while a later, different event loses its last copy.
fn sidecarBytesAlreadyKept(allocator: Allocator, path: []const u8, suffix: []const u8, data: []const u8) bool {
    // Same content: a different length can never match, so skip the
    // read+alloc for sidecars whose size differs from `data`.
    const keptMatches = struct {
        fn f(alloc: Allocator, source_path: []const u8, want: []const u8) bool {
            const kept = sidecarSize(source_path) orelse return false;
            if (kept != want.len) return false;
            const bytes = readFile(alloc, source_path) catch return false;
            defer alloc.free(bytes);
            return std.mem.eql(u8, bytes, want);
        }
    }.f;
    var first_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const first = std.mem.print(&first_buf, "{s}{s}", .{ path, suffix }) catch return true;
    if (keptMatches(allocator, first, data)) return true;
    var numbered: [std.Io.Dir.max_path_bytes]u8 = undefined;
    for (1..max_sidecar_copies) |n| {
        const candidate = std.mem.print(&numbered, "{s}{s}.{d}", .{ path, suffix, n }) catch continue;
        if (keptMatches(allocator, candidate, data)) return true;
    }
    return false;
}

/// File size of `path`, or null when it cannot be stat'ed.
fn sidecarSize(path: []const u8) ?usize {
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    if (path.len >= path_buf.len) return null;
    @memcpy(path_buf[0..path.len], path);
    path_buf[path.len] = 0;
    const c_path = path_buf[0..path.len :0];
    if (comptime builtin.target.os.tag == .linux) {
        var sx: std.os.linux.Statx = undefined;
        const rc = std.os.linux.statx(
            std.posix.AT.FDCWD,
            @ptrCast(c_path),
            std.os.linux.AT.EMPTY_PATH,
            std.os.linux.STATX{ .SIZE = true },
            &sx,
        );
        if (rc != 0 or sx.size < 0) return null;
        return @intCast(sx.size);
    }
    var st: std.posix.Stat = undefined;
    if (std.c.fstatat(std.posix.AT.FDCWD, @ptrCast(c_path), &st, 0) != 0) return null;
    if (st.size < 0) return null;
    return @intCast(st.size);
}

/// First free `{path}{suffix}`, then the first free `{path}{suffix}.{n}` up to
/// `max_sidecar_copies`. Null when the name does not fit or every slot is taken.
fn freeSidecarPath(buf: []u8, path: []const u8, suffix: []const u8) ?[]u8 {
    const first = std.mem.print(buf, "{s}{s}", .{ path, suffix }) catch return null;
    if (!sidecarExists(first)) return first;
    var numbered: [std.Io.Dir.max_path_bytes]u8 = undefined;
    for (1..max_sidecar_copies) |n| {
        const candidate = std.mem.print(&numbered, "{s}{s}.{d}", .{ path, suffix, n }) catch return null;
        if (sidecarExists(candidate)) continue;
        return std.mem.print(buf, "{s}", .{candidate}) catch null;
    }
    return null;
}

/// Name of sidecar slot `n`: the bare suffix for the first, `.N` after it.
fn sidecarIndexSuffix(n: usize, buf: []u8) ![]const u8 {
    if (n == 0) return buf[0..0];
    return std.mem.print(buf, ".{d}", .{n});
}

fn quarantine(allocator: Allocator, path: []const u8, data: []const u8) !void {
    // Restart/retry on identical corrupt bytes (e.g. a replica rewrites the
    // live path before the rename lands, or a crash leaves it in place):
    // the bytes are already kept, so vacate the live path without burning
    // another bounded slot. Same guard as overflow/deleted sidecars.
    if (sidecarBytesAlreadyKept(allocator, path, ".corrupt", data)) {
        if (unlinkPath(path)) {
            std.log.warn("conversation store: corrupt file at {s} already kept; vacated live path without a second copy", .{path});
        } else {
            std.log.err("conversation store: corrupt file at {s} already kept but the live path could not be vacated; it will be re-quarantined on next load", .{path});
        }
        return;
    }
    var dest_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dest = freeSidecarPath(&dest_buf, path, ".corrupt") orelse return error.TooManyQuarantines;
    durable.renameOver(path, dest) catch |err| {
        // Rename is preferred so the live path is vacated. If it fails, copy
        // the already-read bytes so the next save cannot destroy the only copy.
        std.log.warn("conversation store: rename {s} -> {s} failed ({}): writing copy", .{
            path, dest, err,
        });
        try durable.replacePrivate(dest, data);
    };
    // The rename (if it landed) moved the only copy beyond the live path;
    // sync the parent so a crash cannot resurrect the corrupt live path and
    // drop the quarantined entry. Best-effort either way: the fallback copy
    // already fsynced its own publish, and the live path is vacated.
    durable.syncParent(dest) catch |err| {
        std.log.warn("conversation store: could not fsync the directory holding {s} ({}); the quarantine rename may not survive a crash", .{ dest, err });
    };
    std.log.warn("conversation store: quarantined corrupt file to {s}", .{dest});
}

fn mkdirP(path: []const u8) !void {
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    if (path.len == 0) return;
    if (path.len >= buf.len) return error.NameTooLong;
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;
    // Walk components and mkdir each. EEXIST is success; any other errno is
    // propagated so `save` reports the directory it could not create.
    const errno_name = struct {
        fn f(e: @TypeOf(std.c.errno(0))) error{ MakeDirFailed, PermissionDenied, NoSpaceLeft, PathNotFound, NameTooLong } {
            return switch (e) {
                .PERM, .ACCES => error.PermissionDenied,
                .NOSPC => error.NoSpaceLeft,
                .NAMETOOLONG => error.NameTooLong,
                else => error.MakeDirFailed,
            };
        }
    }.f;
    var i: usize = if (path[0] == '/') 1 else 0;
    while (i <= path.len) : (i += 1) {
        if (i != path.len and path[i] != '/') continue;
        buf[i] = 0;
        const rc = std.c.mkdir(@ptrCast(buf[0..i :0]), 0o755);
        if (rc != 0) {
            const e = std.c.errno(rc);
            if (i < path.len) buf[i] = '/';
            if (e == .EXIST) continue;
            return errno_name(e);
        }
        if (i < path.len) buf[i] = '/';
    }
}

/// Pid-unique test path: test binaries run in parallel in one working
/// directory, so a shared name lets one truncate or quarantine another's
/// store mid-test.
fn testPath(buf: []u8, name: []const u8) []u8 {
    return std.mem.print(buf, "test_conv_store_{d}_{s}", .{ std.c.getpid(), name }) catch unreachable;
}

/// Suffix `durable_file.replace` appends to the live path for its sibling tmp.
fn tmpSuffix() []const u8 {
    return std.mem.print(&tmp_suffix_buf, ".tmp.{d}", .{std.c.getpid()}) catch unreachable;
}

var tmp_suffix_buf: [32]u8 = undefined;

fn testPathSuffix(buf: []u8, path: []const u8, suffix: []const u8) []u8 {
    return std.mem.print(buf, "{s}{s}", .{ path, suffix }) catch unreachable;
}

/// Permission bits of `path`, or `null` when it cannot be stat'ed.
fn testPathMode(path: []const u8) ?u32 {
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    if (path.len >= buf.len) return null;
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;
    if (comptime builtin.target.os.tag == .linux) {
        var st: std.os.linux.Statx = undefined;
        const rc = std.os.linux.statx(
            std.posix.AT.FDCWD,
            @ptrCast(&buf),
            std.os.linux.AT.EMPTY_PATH,
            std.os.linux.STATX{ .MODE = true },
            &st,
        );
        if (rc != 0) return null;
        return st.mode & 0o777;
    }
    // `std.c.stat` is not declared for arm64 darwin in this Zig release;
    // `std.c.fstatat` is declared there (and empty on Linux, hence the branch).
    var st: std.posix.Stat = undefined;
    if (std.c.fstatat(std.posix.AT.FDCWD, @ptrCast(&buf), &st, 0) != 0) return null;
    return @intCast(st.mode & 0o777);
}

test "a saved store is owner-only, and a store an older agave left wide is tightened on load" {
    const allocator = std.testing.allocator;
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = testPath(&path_buf, "mode.json");
    defer deleteSidecarFile(path);
    var suf_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    defer deleteSidecarFile(testPathSuffix(&suf_buf, path, ".corrupt"));

    const msgs = [_]Message{.{ .role = .user, .content = "my address is 1 Main St" }};
    const convs = [_]ConvView{.{ .id = 1, .title = "t", .messages = &msgs }};
    try save(allocator, path, 1, 2, &convs);
    // Message content is user data: no other user of the host may read it,
    // whatever umask the build or the operator runs with.
    try std.testing.expectEqual(@as(u32, 0), testPathMode(path).? & 0o077);

    // A store written before the mode existed loads, and is narrowed before
    // any other user can open it.
    try durable.replace(path, "{\"version\":1,\"active_id\":0,\"next_id\":1,\"conversations\":[]}");
    var snap = try load(allocator, path);
    snap.deinit();
    try std.testing.expectEqual(@as(u32, 0), testPathMode(path).? & 0o077);
}

test "load removes orphaned tmps from killed writes and keeps other files" {
    const allocator = std.testing.allocator;
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = testPath(&path_buf, "orphan.json");
    defer deleteSidecarFile(path);
    var tmp_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const tmp_path = testPathSuffix(&tmp_buf, path, ".tmp.424242");
    defer deleteSidecarFile(tmp_path);

    const msgs = [_]Message{.{ .role = .user, .content = "hi" }};
    const convs = [_]ConvView{.{ .id = 1, .title = "t", .messages = &msgs }};
    try save(allocator, path, 1, 2, &convs);
    // A killed write's tmp: torn history, never published, never cleaned by
    // the write that died. Load is the next thing that sees the directory.
    try durable.replace(tmp_path, "partial");
    try std.testing.expect(sidecarExists(tmp_path));

    var snap = try load(allocator, path);
    snap.deinit();
    try std.testing.expect(!sidecarExists(tmp_path));
    try std.testing.expect(sidecarExists(path));
}

test "defaultPath follows config.cacheDir" {
    // Layout is pinned in config.test.formatCacheDir; here the env-driven
    // composition must stay in step with config.cacheDir.
    var buf: [512]u8 = undefined;
    var cache_buf: [512]u8 = undefined;
    const base = config.cacheDir(&cache_buf) orelse {
        try std.testing.expect(defaultPath(&buf) == null);
        return;
    };
    try std.testing.expectEqualStrings(
        try std.mem.print(&buf, "{s}/agave/conversations.json", .{base}),
        defaultPath(&buf).?,
    );
    try std.testing.expect(std.mem.find(u8, defaultPath(&buf).?, "//") == null);
}

test "load caps conversations at the save cap instead of dropping silently" {
    const allocator = std.testing.allocator;
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = testPath(&path_buf, "capped.json");
    var suf_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    defer deleteSidecarFile(path);
    defer deleteSidecarFile(testPathSuffix(&suf_buf, path, ".corrupt"));
    defer deleteSidecarFile(testPathSuffix(&suf_buf, path, ".overflow"));

    // One more conversation than the server will ever write, as a hand-edited
    // or externally written store can carry.
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);
    try buf.appendSlice(allocator, "{\"version\":1,\"active_id\":0,\"next_id\":1,\"conversations\":[");
    for (0..max_conversations + 1) |n| {
        if (n > 0) try buf.append(allocator, ',');
        try buf.print(allocator, "{{\"id\":{d},\"title\":\"c{d}\",\"messages\":[]}}", .{ n, n });
    }
    try buf.appendSlice(allocator, "]}");
    try durable.replacePrivate(path, buf.items);

    var snap = try load(allocator, path);
    defer snap.deinit();
    // Capped, not rejected: the file is still usable and the overflow is
    // logged by parse.
    try std.testing.expectEqual(max_conversations, snap.conversations.len);

    // The next save writes back only these 100, so the conversation past the
    // cap is destroyed then. It has to be recoverable before that happens.
    const kept = try readFile(allocator, testPathSuffix(&suf_buf, path, ".overflow"));
    defer allocator.free(kept);
    try std.testing.expectEqualStrings(buf.items, kept);
}

test "load keeps conversation ids unique and preserves the dropped record" {
    const allocator = std.testing.allocator;
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = testPath(&path_buf, "dupid.json");
    var suf_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    defer deleteSidecarFile(path);
    defer deleteSidecarFile(testPathSuffix(&suf_buf, path, ".corrupt"));
    defer deleteSidecarFile(testPathSuffix(&suf_buf, path, ".overflow"));

    // A hand-edited store carrying the same id twice: the second record is
    // unreachable behind the first, so it cannot be kept.
    const raw =
        \\{"version":1,"active_id":2,"next_id":3,"conversations":[
        \\{"id":2,"title":"first","messages":[]},
        \\{"id":2,"title":"second","messages":[]},
        \\{"id":9,"title":"third","messages":[]}]}
    ;
    try durable.replacePrivate(path, raw);

    var snap = try load(allocator, path);
    defer snap.deinit();
    try std.testing.expectEqual(@as(usize, 2), snap.conversations.len);
    try std.testing.expectEqualStrings("first", snap.conversations[0].title);
    try std.testing.expectEqualStrings("third", snap.conversations[1].title);

    // The dropped record has to survive the next save somewhere.
    const kept = try readFile(allocator, testPathSuffix(&suf_buf, path, ".overflow"));
    defer allocator.free(kept);
    try std.testing.expectEqualStrings(raw, kept);
}

test "load run twice on a capped store keeps one overflow copy" {
    const allocator = std.testing.allocator;
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = testPath(&path_buf, "capped-twice.json");
    var first_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    var second_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const first_copy = std.mem.print(&first_buf, "{s}.overflow", .{path}) catch unreachable;
    const second_copy = std.mem.print(&second_buf, "{s}.overflow.1", .{path}) catch unreachable;
    defer deleteSidecarFile(path);
    defer deleteSidecarFile(first_copy);
    defer deleteSidecarFile(second_copy);
    const raw =
        \\{"version":1,"active_id":2,"next_id":3,"conversations":[
        \\{"id":2,"title":"first","messages":[]},
        \\{"id":2,"title":"second","messages":[]}]}
    ;
    try durable.replacePrivate(path, raw);
    deleteSidecarFile(first_copy);
    deleteSidecarFile(second_copy);
    var snap1 = try load(allocator, path);
    defer snap1.deinit();
    var snap2 = try load(allocator, path);
    defer snap2.deinit();
    try std.testing.expect(sidecarExists(first_copy));
    try std.testing.expect(!sidecarExists(second_copy));
    const kept = try readFile(allocator, first_copy);
    defer allocator.free(kept);
    try std.testing.expectEqualStrings(raw, kept);
}

test "load clips an over-long non-ASCII title on a character boundary" {
    const allocator = std.testing.allocator;
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = testPath(&path_buf, "utf8_title.json");
    var suf_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    defer deleteSidecarFile(path);
    defer deleteSidecarFile(testPathSuffix(&suf_buf, path, ".corrupt"));

    // 47 ASCII bytes then a 3-byte "世": the cap of 48 lands inside it.
    const raw = "{\"version\":1,\"active_id\":0,\"next_id\":1,\"conversations\":" ++
        "[{\"id\":0,\"title\":\"" ++ (&@as([47]u8, @splat(0x61))) ++ "\\u4e16 extra\",\"messages\":[]}]}";
    try durable.replacePrivate(path, raw);

    var snap = try load(allocator, path);
    defer snap.deinit();
    try std.testing.expectEqualStrings(&@as([47]u8, @splat(0x61)), snap.conversations[0].title);
    try std.testing.expect(std.unicode.utf8ValidateSlice(snap.conversations[0].title));
}

test "save/load round-trips conversations and tool ids" {
    const allocator = std.testing.allocator;
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = testPath(&path_buf, "roundtrip.json");
    var tmp_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    var corrupt_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    defer deleteSidecarFile(path);
    defer deleteSidecarFile(testPathSuffix(&tmp_buf, path, tmpSuffix()));
    defer deleteSidecarFile(testPathSuffix(&corrupt_buf, path, ".corrupt"));

    const msgs = [_]Message{
        .{ .role = .user, .content = "hello \"world\"" },
        .{ .role = .assistant, .content = "hi\nthere" },
        .{ .role = .tool, .content = "ok", .tool_call_id = "call_1" },
    };
    const convs = [_]ConvView{
        .{ .id = 3, .title = "Chat 3", .messages = &msgs },
    };
    try save(allocator, path, 3, 4, &convs);

    var snap = try load(allocator, path);
    defer snap.deinit();
    try std.testing.expectEqual(@as(u32, 3), snap.active_id);
    try std.testing.expectEqual(@as(u32, 4), snap.next_id);
    try std.testing.expectEqual(@as(usize, 1), snap.conversations.len);
    try std.testing.expectEqual(@as(u32, 3), snap.conversations[0].id);
    try std.testing.expectEqualStrings("Chat 3", snap.conversations[0].title);
    try std.testing.expectEqual(@as(usize, 3), snap.conversations[0].messages.len);
    try std.testing.expectEqualStrings("hello \"world\"", snap.conversations[0].messages[0].content);
    try std.testing.expectEqualStrings("hi\nthere", snap.conversations[0].messages[1].content);
    try std.testing.expectEqualStrings("ok", snap.conversations[0].messages[2].content);
    try std.testing.expectEqualStrings("call_1", snap.conversations[0].messages[2].tool_call_id.?);
}

test "load quarantines corrupt store" {
    const allocator = std.testing.allocator;
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = testPath(&path_buf, "corrupt.json");
    var suf_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    defer deleteSidecarFile(path);
    defer deleteSidecarFile(testPathSuffix(&suf_buf, path, ".corrupt"));

    try durable.replacePrivate(path, "{\"not\": \"a store\"}");
    try std.testing.expectError(error.CorruptStore, load(allocator, path));

    // Original should have been renamed away.
    _ = std.posix.openat(std.posix.AT.FDCWD, path, .{}, 0) catch |err| {
        try std.testing.expect(err == error.FileNotFound);
        return;
    };
    return error.CorruptNotQuarantined;
}

test "a second corrupt store does not overwrite the first quarantine" {
    const allocator = std.testing.allocator;
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = testPath(&path_buf, "recorrupt.json");
    var first_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    var second_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const first_copy = std.mem.print(&first_buf, "{s}.corrupt", .{path}) catch unreachable;
    const second_copy = std.mem.print(&second_buf, "{s}.corrupt.1", .{path}) catch unreachable;
    defer deleteSidecarFile(path);
    defer deleteSidecarFile(first_copy);
    defer deleteSidecarFile(second_copy);

    const first_raw = "{\"first\": 1}";
    try durable.replacePrivate(path, first_raw);
    try std.testing.expectError(error.CorruptStore, load(allocator, path));
    const first_kept = try readFile(allocator, first_copy);
    defer allocator.free(first_kept);
    try std.testing.expectEqualStrings(first_raw, first_kept);

    // A later corruption is a different file holding different history, so it
    // takes the next name rather than replacing the only copy of the first.
    const second_raw = "{\"second\": 2}";
    try durable.replacePrivate(path, second_raw);
    try std.testing.expectError(error.CorruptStore, load(allocator, path));
    const second_kept = try readFile(allocator, second_copy);
    defer allocator.free(second_kept);
    try std.testing.expectEqualStrings(second_raw, second_kept);
    const first_again = try readFile(allocator, first_copy);
    defer allocator.free(first_again);
    try std.testing.expectEqualStrings(first_raw, first_again);
}

test "quarantine run twice on identical corrupt bytes keeps one copy" {
    const allocator = std.testing.allocator;
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = testPath(&path_buf, "recorrupt-twice.json");
    var first_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    var second_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const first_copy = std.mem.print(&first_buf, "{s}.corrupt", .{path}) catch unreachable;
    const second_copy = std.mem.print(&second_buf, "{s}.corrupt.1", .{path}) catch unreachable;
    defer deleteSidecarFile(path);
    defer deleteSidecarFile(first_copy);
    defer deleteSidecarFile(second_copy);

    const raw = "{\"not\": \"a store\"}";
    // First corrupt load quarantines by rename, vacating the live path.
    try durable.replacePrivate(path, raw);
    try std.testing.expectError(error.CorruptStore, load(allocator, path));
    try std.testing.expect(sidecarExists(first_copy));

    // Restart/crash-retry: identical corrupt bytes rewritten at the live
    // path and loaded again. The bytes are already kept, so no second slot
    // is burned and the live file still vacates.
    try durable.replacePrivate(path, raw);
    try std.testing.expectError(error.CorruptStore, load(allocator, path));
    try std.testing.expect(sidecarExists(first_copy));
    try std.testing.expect(!sidecarExists(second_copy));
    _ = std.posix.openat(std.posix.AT.FDCWD, path, .{}, 0) catch |err| {
        try std.testing.expect(err == error.FileNotFound);
        return;
    };
    return error.CorruptNotQuarantined;
}

test "sidecar slots are bounded and never overwritten" {
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = testPath(&path_buf, "slots");
    var name_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    var index_buf: [16]u8 = undefined;
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    // Fill every slot: `.corrupt` plus `.corrupt.1` through `.corrupt.7`.
    for (0..max_sidecar_copies) |n| {
        const index = try sidecarIndexSuffix(n, &index_buf);
        const name = std.mem.print(&name_buf, "{s}.corrupt{s}", .{ path, index }) catch unreachable;
        try durable.replacePrivate(name, "x");
    }
    // Every slot holds a distinct copy, so the next event has nowhere to put
    // its own and is reported instead of dropping one of them.
    try std.testing.expect(freeSidecarPath(&buf, path, ".corrupt") == null);
    for (0..max_sidecar_copies) |n| {
        const index = try sidecarIndexSuffix(n, &index_buf);
        const name = std.mem.print(&name_buf, "{s}.corrupt{s}", .{ path, index }) catch unreachable;
        deleteSidecarFile(name);
    }
}

test "snapshotBeforeDelete keeps the store a deletion is about to destroy" {
    const allocator = std.testing.allocator;
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = testPath(&path_buf, "deleted.json");
    var first_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    var second_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const first_copy = std.mem.print(&first_buf, "{s}.deleted", .{path}) catch unreachable;
    const second_copy = std.mem.print(&second_buf, "{s}.deleted.1", .{path}) catch unreachable;
    defer deleteSidecarFile(path);
    defer deleteSidecarFile(first_copy);
    defer deleteSidecarFile(second_copy);

    const raw = "{\"version\":1,\"active_id\":1,\"next_id\":2,\"conversations\":[{\"id\":1,\"title\":\"doomed\",\"messages\":[{\"role\":\"user\",\"content\":\"keep me\"}]}]}";
    try durable.replacePrivate(path, raw);

    snapshotBeforeDelete(allocator, path);
    // Owner-only, like every other copy of user text.
    try std.testing.expectEqual(@as(?u32, 0o600), testPathMode(first_copy));
    const kept = try readFile(allocator, first_copy);
    defer allocator.free(kept);
    try std.testing.expectEqualStrings(raw, kept);

    // A second deletion holds different history, so it takes the next slot
    // rather than replacing the only copy of the first.
    try durable.replacePrivate(path, "{\"version\":1,\"active_id\":2,\"next_id\":3,\"conversations\":[]}");
    snapshotBeforeDelete(allocator, path);
    const kept_again = try readFile(allocator, first_copy);
    defer allocator.free(kept_again);
    try std.testing.expectEqualStrings(raw, kept_again);
    const second = try readFile(allocator, second_copy);
    defer allocator.free(second);
    try std.testing.expectEqualStrings("{\"version\":1,\"active_id\":2,\"next_id\":3,\"conversations\":[]}", second);
}

test "snapshotBeforeDelete run twice on the same store keeps one copy" {
    const allocator = std.testing.allocator;
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = testPath(&path_buf, "deleted-twice.json");
    var first_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    var second_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const first_copy = std.mem.print(&first_buf, "{s}.deleted", .{path}) catch unreachable;
    const second_copy = std.mem.print(&second_buf, "{s}.deleted.1", .{path}) catch unreachable;
    defer deleteSidecarFile(path);
    defer deleteSidecarFile(first_copy);
    defer deleteSidecarFile(second_copy);

    const raw = "{\"version\":1,\"active_id\":1,\"next_id\":2,\"conversations\":[{\"id\":1,\"title\":\"doomed\",\"messages\":[{\"role\":\"user\",\"content\":\"keep me\"}]}]}";
    try durable.replacePrivate(path, raw);

    // A retried deletion (double-click, client retry after a lost response)
    // reads the same live bytes the first run already copied, so the second
    // run must not burn the next bounded slot on identical history.
    deleteSidecarFile(first_copy);
    deleteSidecarFile(second_copy);
    snapshotBeforeDelete(allocator, path);
    snapshotBeforeDelete(allocator, path);
    try std.testing.expect(sidecarExists(first_copy));
    try std.testing.expect(!sidecarExists(second_copy));
    const kept = try readFile(allocator, first_copy);
    defer allocator.free(kept);
    try std.testing.expectEqualStrings(raw, kept);
}

/// Set `path` mtime `sec` seconds before `sim_clock.milliNow`, for the
/// retention tests. Linux uses utimensat; other targets use utime through
/// std.c. Best-effort: a failure leaves the file at its write time, and the
/// retention assertion then reports the mismatch instead of hiding it.
fn backdateForTest(path: []const u8, sec: i64) void {
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    if (path.len >= buf.len) return;
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;
    const now = @divFloor(sim_clock.milliNow(), std.time.ms_per_s);
    const then: i64 = now - sec;
    if (comptime builtin.target.os.tag == .linux) {
        const times = [_]std.os.linux.timespec{
            .{ .sec = then, .nsec = 0 },
            .{ .sec = then, .nsec = 0 },
        };
        _ = std.os.linux.syscall4(
            .utimensat,
            @as(usize, @bitCast(@as(i64, std.posix.AT.FDCWD))),
            @intFromPtr(&buf),
            @intFromPtr(&times),
            0,
        );
        return;
    }
    const times: [2]std.c.timespec = .{
        .{ .sec = @intCast(then), .nsec = 0 },
        .{ .sec = @intCast(then), .nsec = 0 },
    };
    _ = std.c.utimensat(std.c.AT.FDCWD, @ptrCast(&buf), &times, 0);
}

test "snapshotBeforeDelete reuses the oldest expired slot past the retention window" {
    const allocator = std.testing.allocator;
    sim_clock.setOverrideMs(sim_clock.milliNow());
    defer sim_clock.setOverrideMs(null);
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = testPath(&path_buf, "deleted-retention.json");
    defer deleteSidecarFile(path);
    var name_bufs: [max_sidecar_copies][std.Io.Dir.max_path_bytes]u8 = undefined;
    var names: [max_sidecar_copies][]u8 = undefined;
    for (0..max_sidecar_copies) |n| {
        names[n] = deletedSidecarName(&name_bufs[n], path, n).?;
    }
    defer for (names) |name| deleteSidecarFile(name);
    // Fill every slot with distinct history, all fresh: no slot is free and
    // none is expired, so a new snapshot must be refused.
    try durable.replacePrivate(path, "{\"version\":1,\"active_id\":0,\"next_id\":1,\"conversations\":[]}");
    for (names, 0..) |name, n| {
        var raw_buf: [128]u8 = undefined;
        const raw = try std.mem.print(&raw_buf, "{{\"version\":1,\"active_id\":0,\"next_id\":1,\"conversations\":[{{\"id\":9,\"title\":\"old-{d}\",\"messages\":[]}}]}}", .{n});
        try durable.replacePrivate(name, raw);
    }
    snapshotBeforeDelete(allocator, path);
    {
        var expect_buf: [128]u8 = undefined;
        const expect = try std.mem.print(&expect_buf, "{{\"version\":1,\"active_id\":0,\"next_id\":1,\"conversations\":[{{\"id\":9,\"title\":\"old-0\",\"messages\":[]}}]}}", .{});
        const kept = try readFile(allocator, names[0]);
        defer allocator.free(kept);
        try std.testing.expectEqualStrings(expect, kept);
    }
    // Age the first copy past the retention window and advance the clock so
    // the comparison in `oldestExpiredDeletedSidecar` sees it as expired.
    backdateForTest(names[0], deleted_snapshot_retention_sec + 3600);
    sim_clock.advanceMs(3600 * 1000);
    snapshotBeforeDelete(allocator, path);
    const reused = try readFile(allocator, names[0]);
    defer allocator.free(reused);
    try std.testing.expectEqualStrings("{\"version\":1,\"active_id\":0,\"next_id\":1,\"conversations\":[]}", reused);
}

test "load purges expired pre-deletion copies and keeps fresh ones" {
    const allocator = std.testing.allocator;
    sim_clock.setOverrideMs(sim_clock.milliNow());
    defer sim_clock.setOverrideMs(null);
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = testPath(&path_buf, "deleted-purge.json");
    defer deleteSidecarFile(path);
    var old_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    var fresh_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const old_copy = deletedSidecarName(&old_buf, path, 0).?;
    const fresh_copy = deletedSidecarName(&fresh_buf, path, 1).?;
    defer deleteSidecarFile(old_copy);
    defer deleteSidecarFile(fresh_copy);
    try durable.replacePrivate(path, "{\"version\":1,\"active_id\":0,\"next_id\":1,\"conversations\":[]}");
    try durable.replacePrivate(old_copy, "{\"version\":1,\"active_id\":0,\"next_id\":1,\"conversations\":[]}");
    try durable.replacePrivate(fresh_copy, "{\"version\":1,\"active_id\":0,\"next_id\":1,\"conversations\":[]}");
    backdateForTest(old_copy, deleted_snapshot_retention_sec + 3600);
    var snap = try load(allocator, path);
    defer snap.deinit();
    try std.testing.expectEqual(@as(?u32, null), testPathMode(old_copy));
    try std.testing.expect(testPathMode(fresh_copy) != null);
}

test "save purges expired pre-deletion copies without a load" {
    // A server that stays up past the window (no restart, so no load)
    // must still drop erased content on its next persistence moment.
    const allocator = std.testing.allocator;
    sim_clock.setOverrideMs(sim_clock.milliNow());
    defer sim_clock.setOverrideMs(null);
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = testPath(&path_buf, "deleted-save-purge.json");
    defer deleteSidecarFile(path);
    var old_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const old_copy = deletedSidecarName(&old_buf, path, 0).?;
    defer deleteSidecarFile(old_copy);
    try durable.replacePrivate(old_copy, "{\"version\":1,\"active_id\":0,\"next_id\":1,\"conversations\":[]}");
    backdateForTest(old_copy, deleted_snapshot_retention_sec + 3600);
    try save(allocator, path, 0, 1, &.{});
    try std.testing.expectEqual(@as(?u32, null), testPathMode(old_copy));
}

test "retentionExpired handles backward steps and extreme stamps" {
    // Exactly at the window: expired. One second inside: kept.
    try std.testing.expect(retentionExpired(1_700_000_000 + deleted_snapshot_retention_sec, 1_700_000_000, deleted_snapshot_retention_sec));
    try std.testing.expect(!retentionExpired(1_700_000_000 + deleted_snapshot_retention_sec - 1, 1_700_000_000, deleted_snapshot_retention_sec));
    // Future mtime (clock stepped backward after the write): negative gap,
    // kept, and the i64 subtraction must not wrap into a false expiry.
    try std.testing.expect(!retentionExpired(1_700_000_000, 1_700_000_000 + 3600, deleted_snapshot_retention_sec));
    try std.testing.expect(!retentionExpired(std.math.minInt(i64), std.math.maxInt(i64), deleted_snapshot_retention_sec));
    try std.testing.expect(retentionExpired(std.math.maxInt(i64), std.math.minInt(i64), deleted_snapshot_retention_sec));
}

test "snapshotBeforeDelete on a missing store writes nothing and does not fail" {
    const allocator = std.testing.allocator;
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = testPath(&path_buf, "nosnapshot.json");
    var copy_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const copy = std.mem.print(&copy_buf, "{s}.deleted", .{path}) catch unreachable;
    defer deleteSidecarFile(copy);

    // Nothing to preserve, so this is a no-op rather than a failure the
    // delete path has to handle.
    snapshotBeforeDelete(allocator, path);
    try std.testing.expectEqual(@as(?u32, null), testPathMode(copy));
}

test "a deleted conversation survives in the pre-deletion snapshot" {
    // The delete path end to end: snapshot, then persist a store without the
    // conversation. The sidecar is the only remaining copy of those messages
    // until the next backup, so it has to be a loadable store after the
    // mutation, not a copy of one.
    const allocator = std.testing.allocator;
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = testPath(&path_buf, "afterdelete.json");
    var copy_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const copy = std.mem.print(&copy_buf, "{s}.deleted", .{path}) catch unreachable;
    defer deleteSidecarFile(path);
    defer deleteSidecarFile(copy);

    try save(allocator, path, 1, 2, &.{
        .{ .id = 1, .title = "gone", .messages = &.{.{ .role = .user, .content = "why" }} },
    });
    snapshotBeforeDelete(allocator, path);
    try save(allocator, path, 1, 2, &.{});

    var after = try load(allocator, path);
    defer after.deinit();
    try std.testing.expectEqual(@as(usize, 0), after.conversations.len);

    var snap = try load(allocator, copy);
    defer snap.deinit();
    try std.testing.expectEqual(@as(usize, 1), snap.conversations.len);
    try std.testing.expectEqualStrings("why", snap.conversations[0].messages[0].content);
}

test "load quarantines a store whose ids overflow u32" {
    const allocator = std.testing.allocator;
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = testPath(&path_buf, "wideid.json");
    var suf_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    defer deleteSidecarFile(path);
    defer deleteSidecarFile(testPathSuffix(&suf_buf, path, ".corrupt"));

    // extractIntField yields any usize, so a hand-edited store decodes this
    // cleanly. It must be treated as corruption, not truncated or @intCast.
    try durable.replacePrivate(path,
        \\{"version": 1, "active_id": 0, "next_id": 2, "conversations": [{"id": 4294967296, "title": "x", "messages": []}]}
    );
    try std.testing.expectError(error.CorruptStore, load(allocator, path));
}

test "load quarantines a store truncated mid-object" {
    const allocator = std.testing.allocator;
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = testPath(&path_buf, "truncated.json");
    var suf_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    defer deleteSidecarFile(path);
    defer deleteSidecarFile(testPathSuffix(&suf_buf, path, ".corrupt"));

    // The array closes but the conversation object before it never does:
    // loading that as a whole conversation would let the next save rewrite the
    // file without the lost tail.
    try durable.replacePrivate(path,
        \\{"version": 1, "active_id": 0, "next_id": 2, "conversations": [{"id": 1, "title": "x", "messages": []
    );
    try std.testing.expectError(error.CorruptStore, load(allocator, path));
}

test "load missing file is FileNotFound" {
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    try std.testing.expectError(error.FileNotFound, load(std.testing.allocator, testPath(&path_buf, "missing.json")));
}

test "load leaves a newer store in place instead of quarantining it" {
    const allocator = std.testing.allocator;
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = testPath(&path_buf, "future.json");
    var suf_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    defer deleteSidecarFile(path);
    defer deleteSidecarFile(testPathSuffix(&suf_buf, path, ".corrupt"));

    const future = "{\"version\": 99, \"active_id\": 0, \"next_id\": 2, \"conversations\": []}";
    try durable.replace(path, future);
    try std.testing.expectError(error.UnsupportedVersion, load(allocator, path));

    // The file a newer agave wrote is intact, not renamed aside: the next save
    // must not be able to replace it with an empty store.
    const kept = try std.posix.openat(std.posix.AT.FDCWD, path, .{}, 0);
    defer _ = std.posix.system.close(kept);
}

test "load OOM does not quarantine a valid store" {
    const allocator = std.testing.allocator;
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = testPath(&path_buf, "oom.json");
    var suf_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    defer deleteSidecarFile(path);
    defer deleteSidecarFile(testPathSuffix(&suf_buf, path, ".corrupt"));

    const msgs = [_]Message{
        .{ .role = .user, .content = "keep me" },
    };
    const convs = [_]ConvView{
        .{ .id = 1, .title = "Keep", .messages = &msgs },
    };
    try save(allocator, path, 1, 2, &convs);

    // One allocation is the file buffer in readFile; the next (parse) must fail.
    var fail = FailAfterN{ .parent = allocator, .remaining = 1 };
    try std.testing.expectError(error.OutOfMemory, load(fail.allocator(), path));

    const fd = std.posix.openat(std.posix.AT.FDCWD, path, .{}, 0) catch return error.StoreDeletedOnOom;
    _ = std.posix.system.close(fd);

    _ = std.posix.openat(std.posix.AT.FDCWD, testPathSuffix(&suf_buf, path, ".corrupt"), .{}, 0) catch |err| {
        try std.testing.expect(err == error.FileNotFound);
        return;
    };
    return error.QuarantinedOnOom;
}

test "fuzz: store parse caps, and a load/save round trip preserves what loaded" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const allocator = std.testing.allocator;

            // A body spliced between the envelope fields so the parser sees
            // structurally plausible stores, not only unrelated bytes.
            var body: [256]u8 = undefined;
            smith.bytesWithHash(&body, 0);
            const body_len = smith.indexWithHash(body.len + 1, 1);
            var envelope: [512]u8 = undefined;
            const data = std.mem.print(&envelope, "{{\"version\":1,\"active_id\":{d},\"next_id\":{d},\"conversations\":{s}", .{
                smith.indexWithHash(8, 2),
                @as(u32, @intCast(smith.indexWithHash(8, 3))) + 1,
                body[0..body_len],
            }) catch return;

            const result = parse(allocator, data) catch return;
            var snap = result.snap;
            defer snap.deinit();

            try std.testing.expect(snap.conversations.len <= max_conversations);
            try std.testing.expect(snap.next_id >= 1);
            for (snap.conversations) |conv| {
                try std.testing.expect(conv.title.len <= max_title_len);
                try std.testing.expect(conv.messages.len <= max_messages_per_conv);
            }

            // Pair assertion across the persistence boundary: what load
            // accepted must come back byte-identical through the writer, or
            // the next save silently rewrites the user's conversations.
            const views = try allocator.alloc(ConvView, snap.conversations.len);
            defer allocator.free(views);
            for (snap.conversations, views) |conv, *view| {
                view.* = .{ .id = conv.id, .title = conv.title, .messages = conv.messages };
            }
            const encoded = try encode(allocator, snap.active_id, snap.next_id, views);
            defer allocator.free(encoded);

            const reloaded = parse(allocator, encoded) catch |err| {
                // The writer emits what the reader accepts, so a store it
                // cannot read back is a writer bug, not bad input.
                std.debug.print("store the writer emitted did not parse: {t}\n{any}\n", .{ err, encoded });
                return err;
            };
            var again = reloaded.snap;
            defer again.deinit();

            try std.testing.expectEqual(snap.active_id, again.active_id);
            try std.testing.expectEqual(snap.next_id, again.next_id);
            try std.testing.expectEqual(snap.conversations.len, again.conversations.len);
            for (snap.conversations, again.conversations) |a, b| {
                try std.testing.expectEqual(a.id, b.id);
                try std.testing.expectEqualStrings(a.title, b.title);
                try std.testing.expectEqual(a.messages.len, b.messages.len);
                for (a.messages, b.messages) |ma, mb| {
                    try std.testing.expectEqual(ma.role, mb.role);
                    try std.testing.expectEqualStrings(ma.content, mb.content);
                    if (ma.tool_call_id) |tcid| {
                        try std.testing.expectEqualStrings(tcid, mb.tool_call_id.?);
                    } else {
                        try std.testing.expect(mb.tool_call_id == null);
                    }
                }
            }
        }
    }.f, .{});
}

const FailAfterN = struct {
    parent: Allocator,
    remaining: usize,

    fn allocator(self: *FailAfterN) Allocator {
        return .{
            .ptr = self,
            .vtable = &.{
                .alloc = alloc,
                .resize = resize,
                .remap = remap,
                .free = free,
            },
        };
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *FailAfterN = @ptrCast(@alignCast(ctx));
        if (self.remaining == 0) return null;
        self.remaining -= 1;
        return self.parent.rawAlloc(len, alignment, ret_addr);
    }

    fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *FailAfterN = @ptrCast(@alignCast(ctx));
        return self.parent.rawResize(memory, alignment, new_len, ret_addr);
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *FailAfterN = @ptrCast(@alignCast(ctx));
        return self.parent.rawRemap(memory, alignment, new_len, ret_addr);
    }

    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *FailAfterN = @ptrCast(@alignCast(ctx));
        self.parent.rawFree(memory, alignment, ret_addr);
    }
};
