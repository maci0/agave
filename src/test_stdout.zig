//! Test-only helper: point fd 1 at /dev/null around code that prints to stdout.
//!
//! The main suite runs under Zig's server-mode test runner (see `build.zig`),
//! where fd 1 carries the length-prefixed protocol between the test binary and
//! the build runner. A test that writes plain text there desynchronizes the
//! stream, the build runner stops recognizing headers, and `zig build test`
//! blocks forever instead of failing. Wrap such calls in a `Silencer`.

const std = @import("std");
const posix = std.posix;

/// fd 1 restored on `release()`. Not reentrant and not thread-safe: it swaps a
/// process-wide file descriptor, so hold at most one at a time and keep the
/// window free of other threads writing to stdout.
pub const Silencer = struct {
    saved: c_int,

    /// Points fd 1 at /dev/null and saves the original. Errors when /dev/null cannot be opened or the dup fails.
    pub fn init() !Silencer {
        const devnull = try posix.openatZ(posix.AT.FDCWD, "/dev/null", .{ .ACCMODE = .WRONLY }, 0);
        defer _ = std.c.close(devnull);

        const saved = std.c.dup(posix.STDOUT_FILENO);
        if (saved < 0) return error.DupFailed;
        errdefer _ = std.c.close(saved);

        if (std.c.dup2(devnull, posix.STDOUT_FILENO) < 0) return error.DupFailed;
        return .{ .saved = saved };
    }

    /// Restore the original fd 1. Failure here would leave the protocol stream
    /// pointed at /dev/null, which reads as a silent hang, so it panics.
    pub fn release(self: Silencer) void {
        if (std.c.dup2(self.saved, posix.STDOUT_FILENO) < 0) @panic("test_stdout: could not restore stdout");
        _ = std.c.close(self.saved);
    }
};

/// Redirects fd 1 to a pipe so a test can assert on stdout output instead
/// of discarding it via `Silencer` (which proves only that printing did
/// not crash, never what it printed). Same contract as `Silencer`: not
/// reentrant, not thread-safe, one per process at a time. Call
/// `restore` before reading: it puts fd 1 back first, then collects the
/// drained pipe contents allocated from `allocator`.
pub const Capturer = struct {
    saved: c_int,
    read_fd: c_int,

    /// Points fd 1 at a fresh pipe and saves the original fd 1.
    pub fn init() !Capturer {
        var fds: [2]c_int = undefined;
        if (std.c.pipe(&fds) != 0) return error.DupFailed;
        errdefer {
            _ = std.c.close(fds[0]);
            _ = std.c.close(fds[1]);
        }
        const saved = std.c.dup(posix.STDOUT_FILENO);
        if (saved < 0) return error.DupFailed;
        errdefer _ = std.c.close(saved);
        if (std.c.dup2(fds[1], posix.STDOUT_FILENO) < 0) return error.DupFailed;
        _ = std.c.close(fds[1]);
        // The write end survives only as fd 1; closing it in `restore`
        // after dup2-ing fd 1 back gives the reader EOF.
        return .{ .saved = saved, .read_fd = fds[0] };
    }

    /// Restores fd 1, closes the pipe write end, and returns everything
    /// written to stdout while captured. Allocates; caller frees.
    pub fn restore(self: Capturer, allocator: std.mem.Allocator) ![]u8 {
        if (std.c.dup2(self.saved, posix.STDOUT_FILENO) < 0) @panic("test_stdout: could not restore stdout");
        _ = std.c.close(self.saved);
        defer _ = std.c.close(self.read_fd);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        var buf: [512]u8 = undefined;
        while (true) {
            const n = std.c.read(self.read_fd, &buf, buf.len);
            if (n < 0) {
                if (.INTR == std.posix.errno(@as(c_int, @intCast(n)))) continue;
                return error.ReadFailed;
            }
            if (n == 0) break;
            try out.appendSlice(allocator, buf[0..@intCast(n)]);
        }
        return out.toOwnedSlice(allocator);
    }
};

test "capturer collects stdout writes verbatim and restores fd 1" {
    const cap = try Capturer.init();
    _ = posix.system.write(posix.STDOUT_FILENO, "captured line\n", 14);
    const got = try cap.restore(std.testing.allocator);
    defer std.testing.allocator.free(got);
    try std.testing.expectEqualStrings("captured line\n", got);
    try std.testing.expectEqual(@as(isize, 0), @as(isize, @intCast(posix.system.write(posix.STDOUT_FILENO, "", 0))));
}

test "silencer swallows stdout writes and restores fd 1" {
    const before = std.c.dup(posix.STDOUT_FILENO);
    try std.testing.expect(before >= 0);
    defer _ = std.c.close(before);

    const s = try Silencer.init();
    _ = posix.system.write(posix.STDOUT_FILENO, "this must not reach the test runner\n", 36);
    s.release();

    // fd 1 is usable again: a zero-length write to a live descriptor returns 0.
    try std.testing.expectEqual(@as(isize, 0), @as(isize, @intCast(posix.system.write(posix.STDOUT_FILENO, "", 0))));
}
