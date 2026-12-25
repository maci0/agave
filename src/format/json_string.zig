//! JSON and HTML string escaping and unescaping.
//! Low-level codec shared by the HTTP server, the SafeTensors header
//! parser (`format/safetensors.zig`), and the CLI/benchmark output paths
//! (`main.zig`, `micro_bench.zig`). Lives under `format/` (not `server/`)
//! so lower layers do not depend on the transport layer: `server/json.zig`
//! owns field extraction and request parsing and re-exports this codec.
//! Pure functions, no server or format state.

const std = @import("std");
const Allocator = std.mem.Allocator;

/// U+FFFD as UTF-8. Substituted for invalid byte sequences so JSON stays well-formed.
pub const utf8_replacement = "\xef\xbf\xbd";

/// Extra bytes reserved above `input.len` when escaping allocates.
const escape_initial_headroom: usize = 16;

/// One escape step: bytes to emit and source bytes consumed.
const EscapeStep = struct { out: []const u8, n: usize };

/// Comptime lookup table marking ASCII bytes that need no escaping.
/// Non-ASCII bytes (0x80..0xFF) are always false so they route through UTF-8 validation.
fn safeAsciiTable(comptime escape_fn: fn (u8) ?[]const u8) [256]bool {
    var tbl: [256]bool = @splat(false);
    for (0..0x80) |b| {
        tbl[b] = escape_fn(@intCast(b)) == null;
    }
    return tbl;
}

/// Return the end index of the contiguous safe ASCII run starting at `start`.
fn scanSafeAscii(src: []const u8, start: usize, comptime escape_fn: fn (u8) ?[]const u8) usize {
    const safe = comptime safeAsciiTable(escape_fn);
    var i = start;
    while (i < src.len and safe[src[i]]) : (i += 1) {}
    return i;
}

/// Pass-through step for `src[i]`: the valid UTF-8 sequence starting at `i`,
/// or U+FFFD consuming one byte when `i` does not start a valid sequence
/// that fits in `src`. Shared by the HTML and JSON escape steps, which
/// differed only in which bytes they escape before delegating here.
fn utf8PassthroughStep(src: []const u8, i: usize) EscapeStep {
    std.debug.assert(i < src.len);
    const c = src[i];
    if (c < 0x80) return .{ .out = src[i .. i + 1], .n = 1 };
    const seq_len = std.unicode.utf8ByteSequenceLength(c) catch
        return .{ .out = utf8_replacement, .n = 1 };
    if (i + seq_len > src.len)
        return .{ .out = utf8_replacement, .n = 1 };
    if (!std.unicode.utf8ValidateSlice(src[i..][0..seq_len]))
        return .{ .out = utf8_replacement, .n = 1 };
    return .{ .out = src[i .. i + seq_len], .n = seq_len };
}

/// Escape `input` using `escape_fn`, replacing invalid UTF-8 with U+FFFD.
/// Returns the input pointer unchanged (no allocation) when no escaping is needed.
/// Callers must compare `result.ptr != input.ptr` before freeing the result.
fn escapeWith(allocator: Allocator, input: []const u8, comptime escape_fn: fn (u8) ?[]const u8) ![]u8 {
    var i: usize = 0;
    while (i < input.len) {
        const run_end = scanSafeAscii(input, i, escape_fn);
        if (run_end > i) {
            i = run_end;
            continue;
        }
        if (escape_fn(input[i]) != null) break;
        const step = utf8PassthroughStep(input, i);
        // Valid UTF-8 passes through unchanged; invalid UTF-8 expands to U+FFFD.
        if (step.out.len != step.n) break;
        i += step.n;
    }
    // Escapes and U+FFFD replacement always expand, so reaching the end means a
    // byte-identical copy of valid UTF-8 with no specials.
    if (i == input.len) return @constCast(input);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, input.len +| escape_initial_headroom);
    try out.appendSlice(allocator, input[0..i]);

    while (i < input.len) {
        const run_end = scanSafeAscii(input, i, escape_fn);
        if (run_end > i) {
            try out.appendSlice(allocator, input[i..run_end]);
            i = run_end;
            continue;
        }
        const c = input[i];
        const step: EscapeStep = if (escape_fn(c)) |rep|
            .{ .out = rep, .n = 1 }
        else
            utf8PassthroughStep(input, i);
        try out.appendSlice(allocator, step.out);
        i += step.n;
    }
    return try out.toOwnedSlice(allocator);
}

/// One JSON-escape step at `src[i]`: the bytes to emit and how many source bytes
/// were consumed. Invalid UTF-8 is replaced with U+FFFD rather than copied raw
/// (raw invalid bytes make the whole JSON document illegal).
fn jsonEscapeStep(src: []const u8, i: usize) EscapeStep {
    const c = src[i];
    if (jsonEscapeChar(c)) |rep| return .{ .out = rep, .n = 1 };
    return utf8PassthroughStep(src, i);
}

/// Bounded JSON escape into a fixed buffer, for callers with no allocator
/// in scope (benchmark telemetry). Whole steps only: a step that does not
/// fit is dropped whole, so output never ends mid-escape or mid-character.
/// Control bytes become `\u00XX` and invalid UTF-8 becomes U+FFFD. Returns
/// the filled prefix of `buf`.
pub fn jsonEscapeBounded(src: []const u8, buf: []u8) []const u8 {
    var pos: usize = 0;
    var i: usize = 0;
    while (i < src.len and pos < buf.len) {
        const run_end = scanSafeAscii(src, i, jsonEscapeChar);
        if (run_end > i) {
            const n = @min(run_end - i, buf.len - pos);
            @memcpy(buf[pos..][0..n], src[i..][0..n]);
            pos += n;
            i += n;
            continue;
        }
        const step = jsonEscapeStep(src, i);
        if (step.out.len > buf.len - pos) break;
        @memcpy(buf[pos..][0..step.out.len], step.out);
        pos += step.out.len;
        i += step.n;
    }
    return buf[0..pos];
}

fn jsonEscapeChar(c: u8) ?[]const u8 {
    return switch (c) {
        '"' => "\\\"",
        '\\' => "\\\\",
        '\n' => "\\n",
        '\r' => "\\r",
        '\t' => "\\t",
        0x08 => "\\b",
        0x0C => "\\f",
        // All control chars (0x00-0x1F) handled here via fixed \\uXXXX table.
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

fn htmlEscapeChar(c: u8) ?[]const u8 {
    return switch (c) {
        '<' => "&lt;",
        '>' => "&gt;",
        '&' => "&amp;",
        '"' => "&quot;",
        '\'' => "&#39;",
        else => null,
    };
}

/// Escape a string for safe embedding in JSON (quotes, backslashes, control chars).
/// Invalid UTF-8 is replaced with U+FFFD so the result is always well-formed JSON.
/// Returns the input pointer unchanged (no allocation) when no escaping is needed.
/// Callers must compare `result.ptr != input.ptr` before freeing the result.
pub fn jsonEscape(allocator: Allocator, input: []const u8) ![]u8 {
    return escapeWith(allocator, input, jsonEscapeChar);
}

/// Escape `src` for safe embedding in JSON into `dst` without allocating.
/// Returns the escaped slice within `dst`, or null when it would not fit
/// (escaped output can be up to 6× the input length for control chars).
/// Truncation is all-or-nothing like `jsonEscape`: `dst` gets a valid
/// prefix only when the whole escaped form fits, never a cut that could
/// split a multi-byte sequence or a `\u00XX` escape (callers treat null
/// as "use the allocating path").
pub fn jsonEscapeInto(dst: []u8, src: []const u8) ?[]const u8 {
    var pos: usize = 0;
    var i: usize = 0;
    while (i < src.len) {
        const run_end = scanSafeAscii(src, i, jsonEscapeChar);
        if (run_end > i) {
            const n = run_end - i;
            if (n > dst.len - pos) return null;
            @memcpy(dst[pos..][0..n], src[i..][0..n]);
            pos += n;
            i = run_end;
            continue;
        }
        const step = jsonEscapeStep(src, i);
        if (step.out.len > dst.len - pos) return null;
        @memcpy(dst[pos..][0..step.out.len], step.out);
        pos += step.out.len;
        i += step.n;
    }
    return dst[0..pos];
}

/// Escape `src` for a Prometheus label value into `dst` without allocating
/// (quote -> backslash-quote, backslash -> doubled, newline -> backslash-n).
/// Returns the escaped slice within `dst`, or null when it would not fit.
/// Unlike `jsonEscapeBounded` the fit is all-or-nothing: callers fall back
/// to a plain number instead of emitting a half-escaped label that an
/// attacker can close early.
pub fn promLabelEscapeInto(dst: []u8, src: []const u8) ?[]const u8 {
    var pos: usize = 0;
    var i: usize = 0;
    while (i < src.len) {
        const c = src[i];
        const rep: []const u8 = switch (c) {
            '"' => "\\\"",
            '\\' => "\\\\",
            '\n' => "\\n",
            '\r' => " ",
            else => if (c < 0x20 or c == 0x7F) " " else src[i .. i + 1],
        };
        if (pos + rep.len > dst.len) return null;
        @memcpy(dst[pos..][0..rep.len], rep);
        pos += rep.len;
        i += 1;
    }
    return dst[0..pos];
}

/// Decode JSON escape sequences from `src` into `dst` without allocating.
/// Returns the decoded slice within `dst`, or null when the decoded form does
/// not fit. Output is never longer than input.
pub fn jsonUnescapeInto(dst: []u8, src: []const u8) ?[]const u8 {
    var out: usize = 0;
    var i: usize = 0;

    while (i < src.len) {
        if (src[i] == '\\' and i + 1 < src.len) {
            i += 1;
            switch (src[i]) {
                '"', '\\', '/' => {
                    if (out + 1 > dst.len) return null;
                    dst[out] = src[i];
                    out += 1;
                    i += 1;
                },
                'n' => {
                    if (out + 1 > dst.len) return null;
                    dst[out] = '\n';
                    out += 1;
                    i += 1;
                },
                'r' => {
                    if (out + 1 > dst.len) return null;
                    dst[out] = '\r';
                    out += 1;
                    i += 1;
                },
                't' => {
                    if (out + 1 > dst.len) return null;
                    dst[out] = '\t';
                    out += 1;
                    i += 1;
                },
                'b' => {
                    if (out + 1 > dst.len) return null;
                    dst[out] = 0x08;
                    out += 1;
                    i += 1;
                },
                'f' => {
                    if (out + 1 > dst.len) return null;
                    dst[out] = 0x0C;
                    out += 1;
                    i += 1;
                },
                'u' => {
                    if (i + 5 <= src.len) {
                        const cp = std.fmt.parseInt(u21, src[i + 1 .. i + 5], 16) catch {
                            if (out + 2 > dst.len) return null;
                            dst[out] = '\\';
                            out += 1;
                            dst[out] = 'u';
                            out += 1;
                            i += 1;
                            continue;
                        };
                        // Handle UTF-16 surrogates (CWE-176): decode surrogate
                        // pairs into a valid codepoint; emit U+FFFD for lone surrogates.
                        if (cp >= 0xD800 and cp <= 0xDFFF) {
                            if (cp <= 0xDBFF and i + 11 <= src.len and src[i + 5] == '\\' and src[i + 6] == 'u') {
                                // High surrogate, try to read low surrogate
                                const lo = std.fmt.parseInt(u21, src[i + 7 .. i + 11], 16) catch 0;
                                if (lo >= 0xDC00 and lo <= 0xDFFF) {
                                    // Valid surrogate pair, decode to codepoint (U+10000..U+10FFFF)
                                    const full: u21 = 0x10000 + (@as(u21, cp - 0xD800) << 10) + (lo - 0xDC00);
                                    if (out + 4 > dst.len) return null;
                                    dst[out] = @intCast(0xF0 | (full >> 18));
                                    dst[out + 1] = @intCast(0x80 | ((full >> 12) & 0x3F));
                                    dst[out + 2] = @intCast(0x80 | ((full >> 6) & 0x3F));
                                    dst[out + 3] = @intCast(0x80 | (full & 0x3F));
                                    out += 4;
                                    i += 11;
                                    continue;
                                }
                            }
                            // Lone surrogate, emit U+FFFD replacement character
                            if (out + 3 > dst.len) return null;
                            dst[out] = 0xEF;
                            dst[out + 1] = 0xBF;
                            dst[out + 2] = 0xBD;
                            out += 3;
                            i += 5;
                            continue;
                        }
                        const cp_len: usize = if (cp < 0x80) 1 else if (cp < 0x800) 2 else 3;
                        if (out + cp_len > dst.len) return null;
                        if (cp < 0x80) {
                            dst[out] = @intCast(cp);
                            out += 1;
                        } else if (cp < 0x800) {
                            dst[out] = @intCast(0xC0 | (cp >> 6));
                            dst[out + 1] = @intCast(0x80 | (cp & 0x3F));
                            out += 2;
                        } else {
                            dst[out] = @intCast(0xE0 | (cp >> 12));
                            dst[out + 1] = @intCast(0x80 | ((cp >> 6) & 0x3F));
                            dst[out + 2] = @intCast(0x80 | (cp & 0x3F));
                            out += 3;
                        }
                        i += 5;
                    } else {
                        if (out + 2 > dst.len) return null;
                        dst[out] = '\\';
                        out += 1;
                        dst[out] = 'u';
                        out += 1;
                        i += 1;
                    }
                },
                else => {
                    if (out + 2 > dst.len) return null;
                    dst[out] = '\\';
                    out += 1;
                    dst[out] = src[i];
                    out += 1;
                    i += 1;
                },
            }
        } else {
            if (out >= dst.len) return null;
            dst[out] = src[i];
            out += 1;
            i += 1;
        }
    }

    return dst[0..out];
}

/// Decode JSON string escape sequences (\\n → newline, \\\" → quote, etc.).
/// Returns the input unchanged (via @constCast) when no escapes are present.
/// Caller must check ptr equality to determine if the result was allocated.
pub fn jsonUnescape(allocator: Allocator, input: []const u8) ![]u8 {
    if (std.mem.find(u8, input, "\\") == null) return @constCast(input);

    // Decoded output is never longer than input, so input.len always fits.
    const buf = try allocator.alloc(u8, input.len);
    errdefer allocator.free(buf);
    const decoded = jsonUnescapeInto(buf, input) orelse unreachable;

    if (decoded.len == input.len) {
        allocator.free(buf);
        return @constCast(input);
    }

    return try allocator.realloc(buf, decoded.len);
}

/// Unescape a JSON string and return an owned copy (always allocated).
/// Caller must always free the result.
/// A leading U+FEFF (UTF-8 BOM, or a \uFEFF escape) is dropped, matching the
/// CLI prompt path in main.zig: a BOM-writing client would otherwise have
/// U+FEFF tokenized as content and persisted in the conversation store.
pub fn jsonUnescapeOwned(allocator: Allocator, input: []const u8) ![]u8 {
    const unescaped = try jsonUnescape(allocator, input);
    const stripped = if (std.mem.startsWith(u8, unescaped, "\xef\xbb\xbf"))
        unescaped["\xef\xbb\xbf".len..]
    else
        unescaped;
    if (stripped.len == unescaped.len) {
        // No BOM stripped. jsonUnescape returns the input unchanged (borrowed)
        // when nothing needed decoding, so dupe; otherwise it is owned.
        if (unescaped.ptr == input.ptr) return try allocator.dupe(u8, stripped);
        return unescaped;
    }
    // BOM stripped: copy the kept tail. Free the decoded buffer only when
    // jsonUnescape owned it; a borrowed input must not be freed.
    const kept = allocator.dupe(u8, stripped) catch |err| {
        if (unescaped.ptr != input.ptr) allocator.free(unescaped);
        return err;
    };
    if (unescaped.ptr != input.ptr) allocator.free(unescaped);
    return kept;
}

/// Append JSON-unescaped `src` to `out`, dropping a leading U+FEFF exactly
/// like `jsonUnescapeOwned`. `out` must have at least `src.len` spare
/// capacity (decoded output is never longer than input); returns false
/// without appending when that does not hold. Lets join loops decode each
/// part straight into the result instead of alloc + copy + free per part.
pub fn jsonUnescapeAppendBOMStripped(out: *std.ArrayList(u8), src: []const u8) bool {
    var rest = src;
    if (std.mem.startsWith(u8, rest, "\xef\xbb\xbf")) {
        rest = rest["\xef\xbb\xbf".len..];
    } else if (rest.len >= 6 and rest[0] == '\\' and rest[1] == 'u') {
        // `\uFEFF` in any hex case decodes to the BOM bytes above.
        if (std.fmt.parseInt(u21, rest[2..6], 16) catch 0xFFFF == 0xFEFF) rest = rest[6..];
    }
    if (out.capacity - out.items.len < rest.len) return false;
    const dst = out.allocatedSlice()[out.items.len..out.capacity];
    const decoded = jsonUnescapeInto(dst, rest) orelse return false;
    out.items.len += decoded.len;
    return true;
}

/// Escape a string for safe embedding in HTML (`<`, `>`, `&`, `"`).
/// Returns the input pointer unchanged (no allocation) when no escaping is needed.
/// Callers must compare `result.ptr != input.ptr` before freeing the result.
pub fn htmlEscape(allocator: Allocator, input: []const u8) ![]u8 {
    return escapeWith(allocator, input, htmlEscapeChar);
}

test "fuzz: json_string escape/unescape over hostile bytes" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const allocator = std.testing.allocator;

            // Raw hostile bytes cover invalid UTF-8, which the escapers must
            // replace with U+FFFD, never emit raw.
            var buf: [256]u8 = undefined;
            smith.bytesWithHash(&buf, 0);
            const len = smith.indexWithHash(buf.len + 1, 1);
            const input = buf[0..len];

            // Allocating escape: output is valid UTF-8, no raw controls.
            const escaped = jsonEscape(allocator, input) catch return;
            defer if (escaped.ptr != input.ptr) allocator.free(escaped);
            try std.testing.expect(std.unicode.utf8ValidateSlice(escaped));
            for (escaped) |c| try std.testing.expect(c >= 0x20);

            // Bounded escape: whole steps only, valid UTF-8 prefix.
            var bounded_buf: [512]u8 = undefined;
            const bounded = jsonEscapeBounded(input, &bounded_buf);
            try std.testing.expect(std.unicode.utf8ValidateSlice(bounded));
            var prefix_buf: [512]u8 = undefined;
            const prefix = jsonEscapeBounded(input, prefix_buf[0..bounded.len]);
            try std.testing.expectEqualSlices(u8, bounded, prefix);

            // Fixed-buffer escape: agrees with allocating escape when it fits.
            var into_buf: [1024]u8 = undefined;
            if (jsonEscapeInto(&into_buf, input)) |into| {
                try std.testing.expectEqualSlices(u8, escaped, into);
            }

            // Allocating + fixed-buffer unescape agree; output never longer.
            const unescaped = jsonUnescape(allocator, input) catch return;
            defer if (unescaped.ptr != input.ptr) allocator.free(unescaped);
            try std.testing.expect(unescaped.len <= input.len);
            var unesc_buf: [256]u8 = undefined;
            if (jsonUnescapeInto(&unesc_buf, input)) |into_un| {
                try std.testing.expectEqualSlices(u8, unescaped, into_un);
            } else {
                // dst.len == input.len always fits (output <= input), so null
                // here is a contract break, not a size outcome.
                try std.testing.expect(false);
            }

            // Owned unescape: always allocated, never longer, BOM dropped.
            const owned = jsonUnescapeOwned(allocator, input) catch return;
            defer allocator.free(owned);
            try std.testing.expect(owned.len <= input.len);
            try std.testing.expect(!std.mem.startsWith(u8, owned, "\xef\xbb\xbf"));

            // Round-trip on the escaped form: unescape(escape(x)) decodes back
            // to x with invalid UTF-8 normalised to U+FFFD. Re-escape must be
            // a fixed point, which catches split escapes a length check misses.
            const roundtrip = jsonUnescape(allocator, escaped) catch return;
            defer if (roundtrip.ptr != escaped.ptr) allocator.free(roundtrip);
            try std.testing.expect(std.unicode.utf8ValidateSlice(roundtrip));
            const reescaped = jsonEscape(allocator, roundtrip) catch return;
            defer if (reescaped.ptr != roundtrip.ptr) allocator.free(reescaped);
            try std.testing.expectEqualSlices(u8, escaped, reescaped);

            // HTML escape: valid UTF-8, no raw markup metacharacters.
            const html = htmlEscape(allocator, input) catch return;
            defer if (html.ptr != input.ptr) allocator.free(html);
            try std.testing.expect(std.unicode.utf8ValidateSlice(html));
            for (html) |c| try std.testing.expect(c != '<' and c != '>');

            // \uXXXX-focused second slice: splice an escape-shaped prefix so
            // surrogate-pair and truncated-\u paths in jsonUnescapeInto run
            // every iteration, not only when random bytes happen to form one.
            var esc_buf: [64]u8 = undefined;
            @memcpy(esc_buf[0..6], "\\uD83D");
            smith.bytesWithHash(esc_buf[6..], 2);
            const esc_len = 6 + smith.indexWithHash(esc_buf.len - 6 + 1, 3);
            const esc_input = esc_buf[0..esc_len];
            const esc_out = jsonUnescapeOwned(allocator, esc_input) catch return;
            defer allocator.free(esc_out);
            try std.testing.expect(esc_out.len <= esc_input.len);
            try std.testing.expect(std.unicode.utf8ValidateSlice(esc_out));
        }
    }.f, .{});
}

test "jsonUnescapeAppendBOMStripped matches jsonUnescapeOwned" {
    const allocator = std.testing.allocator;
    const cases = [_][]const u8{ "hello", "\xef\xbb\xbfhello", "\\uFEFFhello", "\\ufeffa\\nb", "a\xef\xbb\xbfb", "\\uD83D\\uDE00x", "" };
    for (cases) |input| {
        const want = try jsonUnescapeOwned(allocator, input);
        defer allocator.free(want);
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(allocator);
        try out.ensureTotalCapacity(allocator, input.len);
        try std.testing.expect(jsonUnescapeAppendBOMStripped(&out, input));
        try std.testing.expectEqualSlices(u8, want, out.items);
        // Too-small reserve: refuses and appends nothing. Exact capacity
        // (ensureTotalCapacity may round up past the request).
        if (input.len > 0) {
            var small: std.ArrayList(u8) = .empty;
            defer small.deinit(allocator);
            const exact = try allocator.alloc(u8, input.len);
            small.items = exact[0..0];
            small.capacity = exact.len;
            var grown = try allocator.alloc(u8, input.len + 1);
            defer allocator.free(grown);
            @memcpy(grown[0..input.len], input);
            grown[input.len] = 'x';
            // A leading BOM is stripped before the capacity check, so the
            // oversized case only refuses when no BOM was dropped.
            const bom_dropped = input.len - want.len > 0 and std.mem.startsWith(u8, input[0..@min(3, input.len)], "\xef\xbb\xbf");
            if (!bom_dropped and !std.mem.startsWith(u8, input, "\\uFEFF") and !std.mem.startsWith(u8, input, "\\ufeff")) {
                try std.testing.expect(!jsonUnescapeAppendBOMStripped(&small, grown));
                try std.testing.expectEqual(@as(usize, 0), small.items.len);
            }
        }
    }
}

test "promLabelEscapeInto escapes quote backslash newline, rejects overflow" {
    var buf: [64]u8 = undefined;
    // A crafted backend name must not close the label or forge a new line.
    try std.testing.expectEqualStrings("cpu\\\"x\\nforged", promLabelEscapeInto(&buf, "cpu\"x\nforged").?);
    try std.testing.expectEqualStrings("a\\\\b", promLabelEscapeInto(&buf, "a\\b").?);
    try std.testing.expect(promLabelEscapeInto(buf[0..2], "a\"b") == null);
}

test "escapeWith preserves zero-alloc passthrough, control table, and UTF-8 handling" {
    const allocator = std.testing.allocator;

    // Pure safe ASCII and valid multi-byte UTF-8 must not allocate.
    const plain = "plain ASCII 0123456789 \x7f caf\xc3\xa9 \xe2\x9c\x93";
    const json_plain = try jsonEscape(allocator, plain);
    try std.testing.expectEqual(plain.ptr, json_plain.ptr);
    const html_plain = try htmlEscape(allocator, plain);
    try std.testing.expectEqual(plain.ptr, html_plain.ptr);

    // Control byte 0x00..0x1F table + quotes + backslash + valid UTF-8 + invalid UTF-8.
    const mixed = "prefix\x00\x08\x09\x0a\x0b\x0c\x0d\x1f\"\\ok\xc3\xa9\xff\x80tail";
    const want_json = "prefix\\u0000\\b\\t\\n\\u000b\\f\\r\\u001f\\\"\\\\ok\xc3\xa9\xef\xbf\xbd\xef\xbf\xbdtail";
    const got_json = try jsonEscape(allocator, mixed);
    defer if (got_json.ptr != mixed.ptr) allocator.free(got_json);
    try std.testing.expectEqualStrings(want_json, got_json);

    var into_buf: [256]u8 = undefined;
    try std.testing.expectEqualStrings(want_json, jsonEscapeInto(&into_buf, mixed).?);
    try std.testing.expectEqualStrings(want_json, jsonEscapeBounded(mixed, &into_buf));

    // HTML escapes markup chars and invalid UTF-8, leaves control bytes untouched.
    const html_in = "a\x01<b>\"c'&d\xc3\xa9\xff";
    const want_html = "a\x01&lt;b&gt;&quot;c&#39;&amp;d\xc3\xa9\xef\xbf\xbd";
    const got_html = try htmlEscape(allocator, html_in);
    defer if (got_html.ptr != html_in.ptr) allocator.free(got_html);
    try std.testing.expectEqualStrings(want_html, got_html);
}
