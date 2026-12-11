//! Line editor with history, reverse search (Ctrl-R), and Unicode support.
//! Supports Ctrl-C (double-tap to quit), Ctrl-L (clear screen), and Ctrl-D (EOF).
//! Uses the self-contained term module for input parsing, key matching, and text editing.

const std = @import("std");
const posix = std.posix;
const term = @import("term.zig");
const sim_clock = @import("sim_clock.zig");
const Key = term.Key;
const TextInput = term.TextInput;

const max_history = 256;
const search_buf_size = 256;
const leftover_buf_size = 128;
const input_read_buf_size = 256;
const ctrl_c_double_tap_ms: i64 = 1000;

/// Millisecond timestamp for the Ctrl-C double-tap interval.
/// Routes through sim_clock's MONOTONIC timeline: the interval must not jump
/// on manual clock or NTP step changes, and a test/sim override can drive the
/// 1000 ms double-tap window without waiting on wall-clock time.
fn milliTimestamp() i64 {
    return sim_clock.monoMilli();
}
const cursor_buf_size = 32;
/// Longest line readSimple accepts from a pipe or file.
const max_simple_line_bytes = 1024 * 1024;
/// ASCII control character boundaries for ANSI escape sequence parsing.
const ascii_printable_start: u8 = 0x20; // Space, first printable character
const ascii_intermediate_end: u8 = 0x40; // '@', start of ANSI final byte range
const ascii_escape: u8 = 0x1b; // ESC, start of ANSI escape sequences

/// Interactive line editor with history and reverse-search (Ctrl-R).
pub const LineEditor = struct {
    history: [max_history][]const u8 = undefined,
    hist_len: usize = 0,
    allocator: std.mem.Allocator,
    fd: posix.fd_t,
    orig_termios: ?posix.termios = null,
    last_ctrl_c_ms: i64 = 0,

    /// Create a line editor backed by stdin with empty history.
    pub fn init(allocator: std.mem.Allocator) LineEditor {
        return .{ .allocator = allocator, .fd = posix.STDIN_FILENO };
    }

    /// Free all owned history entries.
    pub fn deinit(self: *LineEditor) void {
        self.clearHistory();
    }

    /// Drop every history entry. Lines are whatever the user typed, so they
    /// are user content: wipe each one before the free rather than leaving the
    /// text in the allocator freelist. `/clear` calls this so erasing the
    /// conversation also erases the prompts that recalled it.
    pub fn clearHistory(self: *LineEditor) void {
        for (self.history[0..self.hist_len]) |h| {
            const owned = @constCast(h);
            @memset(owned, 0);
            self.allocator.free(owned);
        }
        self.hist_len = 0;
    }

    /// Append a line to history (deduplicates consecutive entries).
    pub fn addHistory(self: *LineEditor, line: []const u8) void {
        if (line.len == 0) return;
        if (self.hist_len > 0 and std.mem.eql(u8, self.history[self.hist_len - 1], line)) return;

        const dupe = self.allocator.dupe(u8, line) catch return;
        if (self.hist_len < max_history) {
            self.history[self.hist_len] = dupe;
            self.hist_len += 1;
        } else {
            const evicted = @constCast(self.history[0]);
            @memset(evicted, 0);
            self.allocator.free(evicted);
            @memmove(self.history[0 .. max_history - 1], self.history[1..max_history]);
            self.history[max_history - 1] = dupe;
        }
    }

    /// Read a line with editing support. Returns owned slice or null on EOF/Ctrl-D.
    pub fn readline(self: *LineEditor, prompt: []const u8) ?[]const u8 {
        if (!self.isTty()) return self.readSimple();

        self.enableRaw() catch return self.readSimple();
        defer self.disableRaw();

        var input = TextInput.init(self.allocator);
        defer input.deinit();

        var hist_idx: usize = self.hist_len;
        var saved_text: ?[]const u8 = null;
        defer if (saved_text) |s| self.allocator.free(s);

        var searching = false;
        var search_buf: [search_buf_size]u8 = undefined;
        var search_len: usize = 0;
        var search_match: ?usize = null;

        const prompt_w = displayWidth(prompt);
        self.writeAll(prompt);

        var parser: term.Parser = .{};
        var leftover: [leftover_buf_size]u8 = undefined;
        var leftover_len: usize = 0;

        while (true) {
            var read_buf: [input_read_buf_size]u8 = undefined;
            @memcpy(read_buf[0..leftover_len], leftover[0..leftover_len]);
            const n = posix.read(self.fd, read_buf[leftover_len..]) catch return null;
            if (n == 0) {
                if (input.buf.realLength() == 0) return null;
                break;
            }
            const total = leftover_len + n;
            leftover_len = 0;

            var i: usize = 0;
            while (i < total) {
                const result = parser.parse(read_buf[i..total], null) catch {
                    // Possibly incomplete UTF-8 at end of buffer
                    const remaining = total - i;
                    if (remaining < 4 and i > 0) {
                        @memcpy(leftover[0..remaining], read_buf[i..total]);
                        leftover_len = remaining;
                        break;
                    }
                    i += 1;
                    continue;
                };
                if (result.n == 0) {
                    const remaining = total - i;
                    if (remaining > leftover.len) {
                        // Discard excess data to prevent overflow
                        @memcpy(leftover[0..leftover.len], read_buf[i..][0..leftover.len]);
                        leftover_len = leftover.len;
                    } else {
                        @memcpy(leftover[0..remaining], read_buf[i..total]);
                        leftover_len = remaining;
                    }
                    break;
                }
                i += result.n;

                const event = result.event orelse continue;
                switch (event) {
                    .key_press => |key| {
                        if (searching) {
                            self.handleSearch(key, &searching, &search_buf, &search_len, &search_match, &input, prompt, prompt_w);
                            continue;
                        }

                        if (key.codepoint != 'c' or !key.mods.ctrl) self.last_ctrl_c_ms = 0;

                        if (key.matches(Key.enter, .{})) {
                            self.writeAll("\r\n");
                            return input.toOwnedSlice() catch null;
                        }
                        if (key.matches('d', .{ .ctrl = true })) {
                            if (input.buf.realLength() == 0) return null;
                            input.update(.{ .key_press = key }) catch {}; // best-effort: OOM drops this action
                            self.refreshLine(prompt, prompt_w, &input);
                            continue;
                        }
                        if (key.matches('c', .{ .ctrl = true })) {
                            const now = milliTimestamp();
                            if (self.last_ctrl_c_ms != 0 and now - self.last_ctrl_c_ms < ctrl_c_double_tap_ms) {
                                self.writeAll("\r\n");
                                return null;
                            }
                            self.last_ctrl_c_ms = now;
                            input.clearRetainingCapacity();
                            self.clearLine();
                            self.writeAll("Press Ctrl+C again to quit, or Ctrl+D on an empty line");
                            _ = self.pollInput(ctrl_c_double_tap_ms);
                            self.clearLine();
                            self.writeAll(prompt);
                            continue;
                        }
                        if (key.matches('l', .{ .ctrl = true })) {
                            self.writeAll("\x1b[2J\x1b[H");
                            self.refreshLine(prompt, prompt_w, &input);
                            continue;
                        }
                        if (key.matches('r', .{ .ctrl = true })) {
                            searching = true;
                            search_len = 0;
                            search_match = null;
                            self.showSearch(search_buf[0..0], null);
                            continue;
                        }
                        if (key.matches(Key.up, .{})) {
                            if (hist_idx > 0) {
                                if (hist_idx == self.hist_len) {
                                    if (saved_text) |s| self.allocator.free(s);
                                    saved_text = input.toOwnedSlice() catch null;
                                }
                                hist_idx -= 1;
                                input.clearRetainingCapacity();
                                input.insertSliceAtCursor(self.history[hist_idx]) catch {}; // best-effort: OOM drops history recall
                                self.refreshLine(prompt, prompt_w, &input);
                            }
                            continue;
                        }
                        if (key.matches(Key.down, .{})) {
                            if (hist_idx < self.hist_len) {
                                hist_idx += 1;
                                input.clearRetainingCapacity();
                                if (hist_idx == self.hist_len) {
                                    if (saved_text) |s| {
                                        input.insertSliceAtCursor(s) catch {}; // best-effort: OOM drops saved text restore
                                        self.allocator.free(s);
                                        saved_text = null;
                                    }
                                } else {
                                    input.insertSliceAtCursor(self.history[hist_idx]) catch {}; // best-effort: OOM drops history recall
                                }
                                self.refreshLine(prompt, prompt_w, &input);
                            }
                            continue;
                        }

                        // All other keys, delegate to TextInput (handles cursor movement,
                        // word-wise ops, kill-line, backspace, delete, text insertion, etc.)
                        input.update(.{ .key_press = key }) catch {}; // best-effort: OOM drops this keystroke
                        self.refreshLine(prompt, prompt_w, &input);
                    },
                }
            }
        }

        return input.toOwnedSlice() catch null;
    }

    // ── Search ──────────────────────────────────────────────────

    fn handleSearch(
        self: *LineEditor,
        key: Key,
        searching: *bool,
        search_buf: *[search_buf_size]u8,
        search_len: *usize,
        search_match: *?usize,
        input: *TextInput,
        prompt: []const u8,
        prompt_w: usize,
    ) void {
        if (key.matches('r', .{ .ctrl = true })) {
            if (search_match.*) |mi| {
                search_match.* = self.searchBack(search_buf[0..search_len.*], if (mi > 0) mi - 1 else null);
            }
            self.showSearch(search_buf[0..search_len.*], search_match.*);
            return;
        }
        if (key.matches('c', .{ .ctrl = true }) or key.matches('g', .{ .ctrl = true }) or key.matches(Key.escape, .{})) {
            searching.* = false;
            self.refreshLine(prompt, prompt_w, input);
            return;
        }
        if (key.matches(Key.enter, .{})) {
            searching.* = false;
            if (search_match.*) |mi| {
                input.clearRetainingCapacity();
                input.insertSliceAtCursor(self.history[mi]) catch {}; // best-effort: OOM drops search result paste
            }
            self.refreshLine(prompt, prompt_w, input);
            return;
        }
        if (key.matches(Key.backspace, .{})) {
            if (search_len.* > 0) {
                // Delete one grapheme cluster, as TextInput does: subtracting
                // one byte strands a dangling combining mark or half a flag
                // in the query, where it writes invalid UTF-8 to the terminal
                // and can never match history.
                var start: usize = 0;
                var i: usize = 0;
                while (i < search_len.*) {
                    start = i;
                    i = term.nextCluster(search_buf[0..search_len.*], i).end;
                }
                search_len.* = start;
            }
            search_match.* = self.searchBack(search_buf[0..search_len.*], null);
            self.showSearch(search_buf[0..search_len.*], search_match.*);
            return;
        }
        if (key.text) |text| {
            if (text.len > 0 and text[0] >= ascii_printable_start and search_len.* + text.len <= search_buf.len) {
                @memcpy(search_buf[search_len.*..][0..text.len], text);
                search_len.* += text.len;
                search_match.* = self.searchBack(search_buf[0..search_len.*], null);
                self.showSearch(search_buf[0..search_len.*], search_match.*);
            }
        }
    }

    fn showSearch(self: *LineEditor, query: []const u8, match_idx: ?usize) void {
        self.clearLine();
        self.writeAll("(reverse-i-search)`");
        self.writeAll(query);
        self.writeAll("': ");
        if (match_idx) |mi| {
            self.writeAll(self.history[mi]);
        }
    }

    fn searchBack(self: *LineEditor, query: []const u8, start: ?usize) ?usize {
        if (query.len == 0 or self.hist_len == 0) return null;
        var i: usize = start orelse self.hist_len - 1;
        while (true) {
            if (std.mem.find(u8, self.history[i], query) != null) return i;
            if (i == 0) break;
            i -= 1;
        }
        return null;
    }

    // ── Rendering ───────────────────────────────────────────────

    fn refreshLine(self: *LineEditor, prompt: []const u8, prompt_w: usize, input: *TextInput) void {
        // Erase downward as well as to-end-of-line: a line that wrapped keeps
        // its tail on the next row, and `\x1b[K` alone leaves that row behind
        // to render as if it were typed text.
        self.writeAll("\r\x1b[J");
        self.writeAll(prompt);
        self.writeAll(input.buf.firstHalf());
        self.writeAll(input.buf.secondHalf());
        const cursor_w = displayWidth(input.buf.firstHalf());
        // Position when the prompt plus text before the cursor wrapped: the
        // caret sits `rows` below the prompt row and `col` past its start.
        // Moving right by the flat width clamps at the right edge, so the
        // caret landed inside the wrapped tail.
        const cols = self.termCols();
        const total = prompt_w + cursor_w;
        if (cols == 0 or total < cols) {
            self.moveCursorTo(total);
            return;
        }
        const rows = total / cols;
        const col = total % cols;
        var rbuf: [cursor_buf_size]u8 = undefined;
        if (std.mem.print(&rbuf, "\x1b[{d}A\r\x1b[{d}C", .{ rows, col })) |seq| {
            self.writeAll(seq);
        } else |_| {
            self.moveCursorTo(total);
        }
    }

    /// Terminal width in columns, or 0 when it cannot be told (no tty, or a
    /// width the caller should treat as unbounded rather than guess).
    fn termCols(self: *LineEditor) usize {
        var ws: posix.winsize = undefined;
        const rc = posix.system.ioctl(self.fd, posix.T.IOCGWINSZ, @intFromPtr(&ws));
        if (rc != 0 or ws.col == 0) return 0;
        return ws.col;
    }

    fn clearLine(self: *LineEditor) void {
        self.writeAll("\r\x1b[K");
    }

    fn moveCursorTo(self: *LineEditor, col: usize) void {
        if (col == 0) {
            self.writeAll("\r");
            return;
        }
        var cbuf: [cursor_buf_size]u8 = undefined;
        const s = std.mem.print(&cbuf, "\r\x1b[{d}C", .{col}) catch return;
        self.writeAll(s);
    }

    /// Write data to stdout via posix syscall.
    fn writeAll(_: *LineEditor, data: []const u8) void {
        _ = posix.system.write(posix.STDOUT_FILENO, data.ptr, data.len);
    }

    // ── Terminal ────────────────────────────────────────────────

    /// Read one line from a non-terminal fd (a pipe or file). A line longer
    /// than `max_simple_line_bytes` is drained, reported and skipped, never
    /// split into several prompts. Returns null on EOF, a read error or OOM.
    fn readSimple(self: *LineEditor) ?[]const u8 {
        var line: std.ArrayList(u8) = .empty;
        defer line.deinit(self.allocator); // empty after toOwnedSlice
        var too_long = false;
        while (true) {
            var b: [1]u8 = undefined;
            const nr = posix.read(self.fd, &b) catch return null;
            const at_eof = nr == 0;
            if (at_eof or b[0] == '\n') {
                if (too_long) {
                    std.log.err("input line longer than {d} bytes skipped", .{max_simple_line_bytes});
                    if (at_eof) return null;
                    too_long = false;
                    line.clearRetainingCapacity();
                    continue;
                }
                if (at_eof and line.items.len == 0) return null;
                return line.toOwnedSlice(self.allocator) catch null;
            }
            if (too_long) continue;
            if (line.items.len == max_simple_line_bytes) {
                too_long = true;
                continue;
            }
            line.append(self.allocator, b[0]) catch return null;
        }
    }

    /// Check if the fd refers to a terminal. Uses tcgetattr (posix, no libc).
    fn isTty(self: *LineEditor) bool {
        _ = posix.tcgetattr(self.fd) catch return false;
        return true;
    }

    fn enableRaw(self: *LineEditor) !void {
        self.orig_termios = try posix.tcgetattr(self.fd);
        var raw = self.orig_termios.?;
        raw.lflag.ECHO = false;
        raw.lflag.ICANON = false;
        raw.lflag.ISIG = false;
        raw.lflag.IEXTEN = false;
        raw.iflag.IXON = false;
        raw.iflag.ICRNL = false;
        raw.cc[@backingInt(posix.system.V.MIN)] = 1;
        raw.cc[@backingInt(posix.system.V.TIME)] = 0;
        try posix.tcsetattr(self.fd, .FLUSH, raw);
    }

    fn disableRaw(self: *LineEditor) void {
        if (self.orig_termios) |orig| {
            posix.tcsetattr(self.fd, .FLUSH, orig) catch |err| {
                std.log.warn("tcsetattr restore failed: {t}", .{err});
            };
        }
    }

    /// Poll stdin for input with a timeout in milliseconds. Returns true if input is available.
    fn pollInput(self: *LineEditor, timeout_ms: i32) bool {
        var fds = [1]posix.pollfd{.{
            .fd = self.fd,
            .events = posix.POLL.IN,
            .revents = 0,
        }};
        const nr = posix.poll(&fds, timeout_ms) catch return false;
        return nr > 0;
    }

    /// Display width with ANSI escape sequence filtering.
    /// Uses the self-contained term module for Unicode width calculation.
    /// Also used by tests in this file.
    fn displayWidth(s: []const u8) usize {
        // Filter out ANSI escape sequences for prompt width calculation
        var cols: usize = 0;
        var i: usize = 0;
        while (i < s.len) {
            if (s[i] == ascii_escape) {
                i += 1;
                if (i < s.len and s[i] == '[') {
                    i += 1;
                    while (i < s.len and s[i] >= ascii_printable_start and s[i] < ascii_intermediate_end) i += 1;
                    if (i < s.len) i += 1;
                }
            } else if (s[i] < ascii_printable_start) {
                i += 1;
            } else {
                // Measure the next grapheme cluster as the terminal renders it
                const cluster = term.nextCluster(s, i);
                cols += cluster.width;
                i = cluster.end;
            }
        }
        return cols;
    }
};

// ── Tests ────────────────────────────────────────────────────

test "readSimple returns a piped line longer than one read buffer whole" {
    var fds: [2]posix.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&fds));
    defer _ = std.c.close(fds[0]);
    const long_len = 5000;
    const long: [long_len]u8 = @splat('a');
    {
        defer _ = std.c.close(fds[1]);
        try std.testing.expectEqual(@as(isize, long_len), std.c.write(fds[1], &long, long_len));
        try std.testing.expectEqual(@as(isize, 4), std.c.write(fds[1], "\nok\n", 4));
    }
    var ed = LineEditor.init(std.testing.allocator);
    defer ed.deinit();
    ed.fd = fds[0];
    const first = ed.readSimple() orelse return error.TestUnexpectedResult;
    defer std.testing.allocator.free(first);
    try std.testing.expectEqualStrings(&long, first);
    const second = ed.readSimple() orelse return error.TestUnexpectedResult;
    defer std.testing.allocator.free(second);
    try std.testing.expectEqualStrings("ok", second);
    try std.testing.expect(ed.readSimple() == null);
}

test "init and deinit empty" {
    var editor = LineEditor.init(std.testing.allocator);
    defer editor.deinit();

    try std.testing.expectEqual(@as(usize, 0), editor.hist_len);
}

test "addHistory basic" {
    var editor = LineEditor.init(std.testing.allocator);
    defer editor.deinit();

    editor.addHistory("hello");
    try std.testing.expectEqual(@as(usize, 1), editor.hist_len);
    try std.testing.expectEqualStrings("hello", editor.history[0]);

    editor.addHistory("world");
    try std.testing.expectEqual(@as(usize, 2), editor.hist_len);
    try std.testing.expectEqualStrings("world", editor.history[1]);
}

test "addHistory deduplicates consecutive" {
    var editor = LineEditor.init(std.testing.allocator);
    defer editor.deinit();

    editor.addHistory("hello");
    editor.addHistory("hello");
    try std.testing.expectEqual(@as(usize, 1), editor.hist_len);

    // Different entry should be added
    editor.addHistory("world");
    try std.testing.expectEqual(@as(usize, 2), editor.hist_len);

    // Same as last should be deduplicated
    editor.addHistory("world");
    try std.testing.expectEqual(@as(usize, 2), editor.hist_len);
}

test "addHistory ignores empty" {
    var editor = LineEditor.init(std.testing.allocator);
    defer editor.deinit();

    editor.addHistory("");
    try std.testing.expectEqual(@as(usize, 0), editor.hist_len);
}

test "addHistory evicts oldest when full" {
    var editor = LineEditor.init(std.testing.allocator);
    defer editor.deinit();

    // Fill history to max
    for (0..max_history) |i| {
        var buf: [32]u8 = undefined;
        const s = std.mem.print(&buf, "entry-{d}", .{i}) catch unreachable;
        editor.addHistory(s);
    }
    try std.testing.expectEqual(max_history, editor.hist_len);

    // Adding one more should evict the oldest ("entry-0")
    editor.addHistory("overflow");
    try std.testing.expectEqual(max_history, editor.hist_len);
    try std.testing.expectEqualStrings("overflow", editor.history[max_history - 1]);
    // First entry should now be "entry-1" (entry-0 was evicted)
    try std.testing.expectEqualStrings("entry-1", editor.history[0]);
}

test "searchBack finds match" {
    var editor = LineEditor.init(std.testing.allocator);
    defer editor.deinit();

    editor.addHistory("foo bar");
    editor.addHistory("baz qux");
    editor.addHistory("foo baz");

    // Search for "foo", should find last match (index 2)
    const result = editor.searchBack("foo", null);
    try std.testing.expectEqual(@as(?usize, 2), result);

    // Search for "qux", should find index 1
    const result2 = editor.searchBack("qux", null);
    try std.testing.expectEqual(@as(?usize, 1), result2);
}

test "searchBack reverse iteration" {
    var editor = LineEditor.init(std.testing.allocator);
    defer editor.deinit();

    editor.addHistory("alpha");
    editor.addHistory("beta");
    editor.addHistory("alpha again");

    // Start from last, find "alpha", should match index 2
    const first = editor.searchBack("alpha", null);
    try std.testing.expectEqual(@as(?usize, 2), first);

    // Continue searching from before that match, should find index 0
    const second = editor.searchBack("alpha", 1);
    try std.testing.expectEqual(@as(?usize, 0), second);
}

test "searchBack no match" {
    var editor = LineEditor.init(std.testing.allocator);
    defer editor.deinit();

    editor.addHistory("hello");
    const result = editor.searchBack("xyz", null);
    try std.testing.expect(result == null);
}

test "clearHistory drops the prompts a /clear is meant to erase" {
    var editor = LineEditor.init(std.testing.allocator);
    defer editor.deinit();

    editor.addHistory("my address is 1 Main St");
    editor.addHistory("and my phone is 555-0100");
    try std.testing.expectEqual(@as(usize, 2), editor.hist_len);

    editor.clearHistory();
    try std.testing.expectEqual(@as(usize, 0), editor.hist_len);
    // Nothing left to recall, and deinit above stays leak-free.
    try std.testing.expect(editor.searchBack("Main St", null) == null);
    try std.testing.expect(editor.searchBack("555-0100", null) == null);

    // Usable again after a clear.
    editor.addHistory("next");
    try std.testing.expectEqual(@as(usize, 1), editor.hist_len);
    try std.testing.expectEqualStrings("next", editor.history[0]);
}

test "searchBack empty query" {
    var editor = LineEditor.init(std.testing.allocator);
    defer editor.deinit();

    editor.addHistory("hello");
    const result = editor.searchBack("", null);
    try std.testing.expect(result == null);
}

test "searchBack empty history" {
    var editor = LineEditor.init(std.testing.allocator);
    defer editor.deinit();

    const result = editor.searchBack("hello", null);
    try std.testing.expect(result == null);
}

test "displayWidth plain ascii" {
    try std.testing.expectEqual(@as(usize, 5), LineEditor.displayWidth("hello"));
    try std.testing.expectEqual(@as(usize, 0), LineEditor.displayWidth(""));
}

test "displayWidth strips ANSI escape sequences" {
    // Bold "hi", ESC[1m + hi + ESC[m should be 2 columns
    try std.testing.expectEqual(@as(usize, 2), LineEditor.displayWidth("\x1b[1mhi\x1b[m"));
    // Color sequence, ESC[31m + abc + ESC[0m should be 3 columns
    try std.testing.expectEqual(@as(usize, 3), LineEditor.displayWidth("\x1b[31mabc\x1b[0m"));
}

test "displayWidth skips control characters" {
    // Tab and other control characters should not add width
    try std.testing.expectEqual(@as(usize, 2), LineEditor.displayWidth("a\x01b"));
    try std.testing.expectEqual(@as(usize, 2), LineEditor.displayWidth("a\tb"));
}

test "displayWidth multibyte UTF-8" {
    // "café", e + combining acute = 4 visible columns
    // Actually: c(1) + a(1) + f(1) + e(1) + combining(0) = 4
    try std.testing.expectEqual(@as(usize, 4), LineEditor.displayWidth("caf\xc3\xa9"));
}

test "fuzz: LineEditor addHistory searchBack displayWidth" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            var editor = LineEditor.init(std.testing.allocator);
            defer editor.deinit();

            // Generate a few random history entries.
            var entry_buf: [64]u8 = undefined;
            smith.bytesWithHash(&entry_buf, 0);
            // Use first byte as length, rest as data. Clamp to printable ASCII.
            const entry_len = (entry_buf[0] % 32) + 1;
            for (entry_buf[1 .. entry_len + 1]) |*c| {
                if (c.* < 0x20 or c.* > 0x7E) c.* = 'a';
            }
            const entry = entry_buf[1 .. entry_len + 1];

            editor.addHistory(entry);
            // Invariant: non-empty entry is always added (first one, no dedup).
            try std.testing.expect(editor.hist_len >= 1);

            // addHistory dedup: adding same entry again should not increase count.
            const prev_len = editor.hist_len;
            editor.addHistory(entry);
            try std.testing.expectEqual(prev_len, editor.hist_len);

            // searchBack: search for a substring of the entry we just added.
            const search_len = @min(entry_len, 4);
            const search_str = entry[0..search_len];
            const result = editor.searchBack(search_str, null);
            // Must find a match since we just added an entry containing this substring.
            try std.testing.expect(result != null);

            // displayWidth: random string must not crash.
            var dw_buf: [128]u8 = undefined;
            smith.bytesWithHash(&dw_buf, 1);
            const dw_len = dw_buf[0] % 64;
            const width = LineEditor.displayWidth(dw_buf[1 .. dw_len + 1]);
            // Width must not exceed byte length * 2 (CJK chars are max 2 columns).
            try std.testing.expect(width <= dw_len * 2);
        }
    }.f, .{});
}
