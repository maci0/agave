//! Display module: types and output formatting for the Agave inference engine.
//! Provides TTY-aware output (banner, stats, progress) and JSON serialization.
//! Single source of truth for all display-related types used across main.zig and server.zig.

const std = @import("std");
const Io = std.Io;
const posix = std.posix;
const term = @import("term.zig");
const config = @import("config.zig");

/// ANSI escape: erase from cursor to end of line (EL0).
const erase_line = "\x1b[K";

/// Engine version string, shared across all output modes.
/// Single source of truth: `build.zig.zon` `.version`, injected via `build_options`.
pub const version = @import("build_options").version;

/// Build mode of this binary (`@import("builtin").mode`), named the way
/// `zig build` spells it. A timing figure is meaningless without it: the
/// shipped `agave` is ReleaseFast, `agave-debug` is ReleaseSafe, and a
/// figure recorded from either was previously indistinguishable from the
/// other in version output and benchmark JSON. `builtin.mode` is a
/// compile-time constant, so this costs nothing at runtime.
pub const build_mode: []const u8 = switch (@import("builtin").mode) {
    .debug => "Debug",
    .safe => "ReleaseSafe",
    .fast => "ReleaseFast",
    .small => "ReleaseSmall",
};

/// True only for the shipped optimization mode. Timing paths
/// (`--benchmark`, `--frontier-bench`, `agave-bench`) warn when this is
/// false, because a figure from any other mode does not predict the
/// shipped binary and must not be read as if it did.
pub fn isShippedMode() bool {
    return @import("builtin").mode == .fast;
}

/// Brand emoji for version/banner output (🌵).
pub const cactus = "\xf0\x9f\x8c\xb5";

const stderr_file = Io.File.stderr();
const stdout_file = Io.File.stdout();

/// Check if a file descriptor refers to a terminal. Uses tcgetattr (posix, no libc).
fn isTty(fd: posix.fd_t) bool {
    _ = posix.tcgetattr(fd) catch return false;
    return true;
}

/// Write bytes to stderr via posix syscall.
fn writeStderr(text: []const u8) void {
    _ = posix.system.write(stderr_file.handle, text.ptr, text.len);
}

/// Write bytes to stdout via posix syscall.
fn writeStdout(text: []const u8) void {
    _ = posix.system.write(stdout_file.handle, text.ptr, text.len);
}

/// True when `val` is the literal terminal type `dumb` (no ANSI, no emoji).
/// Unset, empty, whitespace-only, and any other TERM value are not dumb.
/// Values go through `config.nonemptyEnv` so the parsed-environment path in
/// `main` and the `config.getenv` path agree on what "unset" means.
pub fn termIsDumbValue(val: ?[]const u8) bool {
    const v = config.nonemptyEnv(val) orelse return false;
    return std.mem.eql(u8, v, "dumb");
}

/// True when NO_COLOR is present and non-empty (https://no-color.org).
/// `NO_COLOR=` and whitespace-only values keep auto behavior, matching
/// `config.getenv` (which trims) on the parsed-environment path too.
pub fn noColorValue(val: ?[]const u8) bool {
    return config.nonemptyEnv(val) != null;
}

/// Whether `--version` should include the cactus emoji.
/// TTY + a non-dumb TERM, unless NO_COLOR is set.
pub fn versionDecorate(tty: bool, term_val: ?[]const u8, no_color: ?[]const u8) bool {
    return tty and !termIsDumbValue(term_val) and !noColorValue(no_color);
}

fn getenvTerm() ?[]const u8 {
    return config.getenv("TERM");
}

fn getenvNoColor() ?[]const u8 {
    return config.getenv("NO_COLOR");
}

/// Print version to stdout. Cactus emoji only when `decorate` is true.
/// The build mode rides along (`agave 0.16.1 (ReleaseFast)`) so a version
/// line copied into a bench log, bug report or baseline names its mode.
pub fn printVersionWith(decorate: bool) void {
    const text = if (decorate)
        cactus ++ " agave " ++ version ++ " (" ++ build_mode ++ ")\n"
    else
        "agave " ++ version ++ " (" ++ build_mode ++ ")\n";
    writeStdout(text);
}

/// Print version to stdout. Cactus emoji only on a TTY whose TERM is not dumb
/// and NO_COLOR is unset.
pub fn printVersion() void {
    printVersionWith(versionDecorate(isTty(stdout_file.handle), getenvTerm(), getenvNoColor()));
}

/// Bits per byte, used for bits-per-weight (bpw) calculation.
const bits_per_byte: f32 = 8.0;
/// Same constant in f64, for the KV byte estimate which stays in f64.
const bits_per_byte_f64: f64 = 8.0;
/// Show available memory when available is less than this percentage of total.
const avail_display_threshold_pct: usize = 98;
/// Maximum number of content lines in the TTY banner box.
const max_content_lines: usize = 6;
/// Milliseconds per second, used for tok/s calculations.
const ms_per_second: f32 = 1000.0;
/// Bytes per GiB (binary gigabyte).
const bytes_per_gib: usize = 1024 * 1024 * 1024;
/// Bytes per MiB (binary megabyte).
const bytes_per_mib: usize = 1024 * 1024;
/// Buffer size for per-line content in TTY banner and progress bar.
const line_buf_size: usize = 256;
/// Buffer size for JSON prompt output (must hold full response text + metadata).
/// 32 KB handles up to ~4096 tokens (the gen_ids_buf limit) comfortably.
const json_out_buf_size: usize = 32768;
/// Maximum length of a sanitized metadata string.
const max_meta_len: usize = 256;
/// Duration threshold (ms) above which seconds are shown without fraction.
const duration_whole_seconds_threshold: u64 = 10_000;
/// Divisor for extracting tenths-of-a-second from a millisecond remainder.
const duration_tenths_divisor: u64 = 100;
/// Default terminal width when ioctl is unavailable.
const default_terminal_width: usize = 80;
/// Horizontal margin (chars) subtracted from terminal width for box rendering.
const box_horizontal_margin: usize = 4;
/// Padding (chars) added on each side of box content.
const box_side_padding: usize = 2;
/// Buffer size for human-readable file size formatting.
const file_size_buf_size: usize = 32;

// ── Public Types ─────────────────────────────────────────────────

/// Metadata about the loaded model, displayed in banner and JSON output.
pub const ModelInfo = struct {
    name: []const u8,
    arch_name: []const u8,
    quant: []const u8,
    be_name: []const u8,
    n_layers: u32,
    n_embed: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    ff_dim: u32,
    vocab_size: u32,
    ctx_size: u32,
    kv_type_name: []const u8 = "F32",
    kv_bpe: f32 = 32.0,
    /// Buffer for asymmetric KV type display string (e.g. "Q8_0-K / TURBO4-V").
    kv_asym_name_buf: [64]u8 = @splat(0),
    kv_asym_name_len: usize = 0,
    rope_theta: f32,
    n_params: u64,
    n_experts: u32,
    n_experts_used: u32,
    file_size_bytes: usize,
    load_ms: u64,
    warmup_ms: u64,
    system_mem: usize = 0, // Available system memory in bytes
    // Optional extended info
    format_name: []const u8 = "", // "GGUF v3", "SafeTensors"
    mtp_depth: u32 = 0,
    has_vision: bool = false,
    /// GGUF `tokenizer.ggml.pre`, "" when absent. Borrowed from the format.
    tokenizer_pre: []const u8 = "",
    /// GPU device that answered, "" when unknown. Beside timing fields in
    /// prompt JSON so a tok/s figure names its key, as --benchmark does.
    device_name: []const u8 = "",
    /// Driver/API version beside `device_name`; "" when unknown.
    driver_version: []const u8 = "",

    /// Bits per weight: file_size * 8 / n_params. Returns 0 when n_params is 0.
    pub fn bitsPerWeight(self: ModelInfo) f32 {
        if (self.n_params == 0) return 0;
        return @as(f32, @floatFromInt(self.file_size_bytes)) * bits_per_byte / @as(f32, @floatFromInt(self.n_params));
    }
};

/// Re-export BackendInfo from backend.zig for display consumers.
pub const BackendInfo = @import("backend/backend.zig").BackendInfo;

/// Technical details about the model loading process.
pub const LoadInfo = struct {
    /// Number of tensors in the model file.
    n_tensors: u64 = 0,
    /// Tokenizer type name (e.g., "bpe", "spm", "spm_no_dummy").
    tok_kind: []const u8 = "",
    /// Vocabulary size.
    vocab_size: u32 = 0,
    /// EOS token ID.
    eos_id: u32 = 0,
    /// BOS token ID.
    bos_id: u32 = 0,
    /// Number of additional EOG token IDs (beyond EOS).
    n_eog: usize = 0,
    /// Chat template name (e.g., "chatml", "gemma4", "qwen35", "deepseek4").
    template_name: []const u8 = "",
    /// Model format ("GGUF v3", "SafeTensors").
    format_name: []const u8 = "",
    /// Model init time in milliseconds.
    init_ms: u64 = 0,
};

/// Generation statistics collected after a generation run.
pub const GenStats = struct {
    token_count: u32,
    gen_ms: u64,
    prefill_token_count: u32,
    prefill_ms: u64,

    /// Tokens per second during decode (generation phase).
    /// Returns 0.0 if gen_ms is zero to avoid division by zero.
    pub fn tokPerSec(self: GenStats) f32 {
        if (self.gen_ms == 0) return 0.0;
        return @as(f32, @floatFromInt(self.token_count)) / (@as(f32, @floatFromInt(self.gen_ms)) / ms_per_second);
    }

    /// Tokens per second during prefill.
    /// Returns 0.0 if prefill_ms is zero to avoid division by zero.
    pub fn prefillTokPerSec(self: GenStats) f32 {
        if (self.prefill_ms == 0) return 0.0;
        return @as(f32, @floatFromInt(self.prefill_token_count)) / (@as(f32, @floatFromInt(self.prefill_ms)) / ms_per_second);
    }
};

/// Output mode for all display operations.
pub const OutputMode = enum {
    tty,
    plain,
    json,
};

/// Human-friendly file size with unit string.
pub const FormattedSize = struct {
    val: f64,
    unit: []const u8,
};

/// Product of `factors`, or null when it overflows. Used for sizes derived
/// from model metadata, where a wrapped product reads as a plausible but
/// wrong number rather than failing.
fn mulAll(factors: []const u64) ?u64 {
    var acc: u64 = 1;
    for (factors) |f| acc = std.math.mul(u64, acc, f) catch return null;
    return acc;
}

// ── Public Functions ─────────────────────────────────────────────

/// Formats a byte count into a human-readable size with appropriate unit.
/// Uses binary (1024-based) thresholds: returns "GiB" for >= 1 GiB, "MiB" for >= 1 MiB, "KiB" otherwise.
pub fn formatSize(size: usize) FormattedSize {
    if (size >= bytes_per_gib) return .{ .val = @as(f64, @floatFromInt(size)) / @as(f64, @floatFromInt(bytes_per_gib)), .unit = "GiB" };
    if (size >= bytes_per_mib) return .{ .val = @as(f64, @floatFromInt(size)) / @as(f64, @floatFromInt(bytes_per_mib)), .unit = "MiB" };
    return .{ .val = @as(f64, @floatFromInt(size)) / 1024.0, .unit = "KiB" };
}

/// Formats a large number compactly: 152064 → "152K", 1000000 → "1M", 9200000000 → "9.2B".
fn fmtCompact(buf: *[16]u8, n: u64) []const u8 {
    if (n >= 1_000_000_000) {
        const b = n / 1_000_000_000;
        const frac = (n % 1_000_000_000) / 100_000_000;
        if (frac > 0) return std.mem.print(buf, "{d}.{d}B", .{ b, frac }) catch "";
        return std.mem.print(buf, "{d}B", .{b}) catch "";
    }
    if (n >= 1_000_000) {
        const m = n / 1_000_000;
        const frac = (n % 1_000_000) / 100_000;
        if (frac > 0) return std.mem.print(buf, "{d}.{d}M", .{ m, frac }) catch "";
        return std.mem.print(buf, "{d}M", .{m}) catch "";
    }
    if (n >= 1_000) {
        return std.mem.print(buf, "{d}K", .{n / 1_000}) catch "";
    }
    return std.mem.print(buf, "{d}", .{n}) catch "";
}

/// Formats milliseconds as duration: 21515 → "21.5s", 800 → "800ms".
fn fmtDuration(buf: *[16]u8, ms: u64) []const u8 {
    if (ms >= duration_whole_seconds_threshold) {
        return std.mem.print(buf, "{d}s", .{ms / 1000}) catch "";
    }
    if (ms >= 1_000) {
        return std.mem.print(buf, "{d}.{d}s", .{ ms / 1000, (ms % 1000) / duration_tenths_divisor }) catch "";
    }
    return std.mem.print(buf, "{d}ms", .{ms}) catch "";
}

/// Append formatted text to a position-tracked buffer. Silently truncates on overflow.
fn bufAppend(b: []u8, p: *usize, comptime fmt_str: []const u8, args: anytype) void {
    const s = std.mem.print(b[p.*..], fmt_str, args) catch return;
    p.* += s.len;
}

// ── Internal Helpers ─────────────────────────────────────────────

/// Returns a byte-slice prefix of `s` whose display width does not exceed `max_cols`.
/// Cuts on grapheme cluster boundaries, so a truncated emoji sequence or a
/// multi-byte character is dropped whole rather than left half-encoded.
fn truncateToWidth(s: []const u8, max_cols: usize) []const u8 {
    var cols: usize = 0;
    var i: usize = 0;
    while (i < s.len) {
        const cluster = term.nextCluster(s, i);
        if (cols + cluster.width > max_cols) break;
        cols += cluster.width;
        i = cluster.end;
    }
    return s[0..i];
}

/// Strip control characters (including ANSI escapes) from untrusted metadata.
/// Replaces C0 controls, DEL, and the C1 range (U+0080..U+009F, whose UTF-8
/// form is two ordinary-looking bytes a byte filter passes) with '?' to
/// prevent terminal injection via crafted GGUF model metadata (CWE-150).
/// Invalid UTF-8 bytes become '?' one at a time, so the result is always
/// valid UTF-8 and never splits a trailing character at the buffer limit.
fn sanitizeMetadata(buf: *[max_meta_len]u8, s: []const u8) []const u8 {
    return sanitizeInto(buf, s);
}

/// Sanitize a user-supplied path for a log or error line: same control and
/// invalid-UTF-8 replacement as `sanitizeMetadata`, sized for a full path.
/// A path from argv can carry terminal escapes (a file named with a CSI
/// sequence), and a log line interpolating it raw would execute them on the
/// operator's terminal (CWE-117). Returns a slice of `buf`.
pub fn sanitizePathForLog(buf: *[max_path_log_len]u8, s: []const u8) []const u8 {
    return sanitizeInto(buf, s);
}

/// Maximum length of a sanitized path in a log line.
pub const max_path_log_len: usize = 1024;

fn sanitizeInto(buf: []u8, s: []const u8) []const u8 {
    var i: usize = 0;
    var out: usize = 0;
    while (i < s.len) {
        const seq_len = std.unicode.utf8ByteSequenceLength(s[i]) catch {
            if (out < buf.len) {
                buf[out] = '?';
                out += 1;
            }
            i += 1;
            continue;
        };
        if (i + seq_len > s.len or !std.unicode.utf8ValidateSlice(s[i..][0..seq_len])) {
            if (out < buf.len) {
                buf[out] = '?';
                out += 1;
            }
            i += 1;
            continue;
        }
        if (out + seq_len > buf.len) break;
        var it = std.unicode.Utf8View.initUnchecked(s[i..][0..seq_len]).iterator();
        const cp = it.nextCodepoint().?;
        const is_control = cp < 0x20 or cp == 0x7F or (cp >= 0x80 and cp <= 0x9F);
        if (is_control) {
            buf[out] = '?';
            out += 1;
        } else {
            @memcpy(buf[out..][0..seq_len], s[i..][0..seq_len]);
            out += seq_len;
        }
        i += seq_len;
    }
    return buf[0..out];
}

// ── Display Struct ───────────────────────────────────────────────

/// Main display controller. Dispatches all output through the selected
/// OutputMode (tty, plain, json). No allocator needed, uses only
/// stack-buffered writes to stderr/stdout.
pub const Display = struct {
    mode: OutputMode,
    verbose: bool,

    /// Buffer size for formatted output.
    const out_buf_size: usize = 8192;

    /// Initialize a Display with the given output mode and verbosity.
    /// No allocator required, all output is stack-buffered.
    pub fn init(mode: OutputMode, verbose: bool) Display {
        return .{ .mode = mode, .verbose = verbose };
    }

    // ── Banner ───────────────────────────────────────────────

    /// Print the model banner, dispatching to TTY or plain format.
    pub fn printBanner(self: Display, info: ModelInfo) void {
        switch (self.mode) {
            .tty => self.printBannerTty(info),
            .plain => self.printBannerPlain(info),
            .json => {}, // JSON mode prints nothing for banner
        }
    }

    /// Plain-text single-line banner written to stderr.
    /// Verbose mode appends full model dimensions and timing.
    pub fn printBannerPlain(self: Display, info: ModelInfo) void {
        const fsize = formatSize(info.file_size_bytes);
        // Sanitize model name, GGUF metadata is untrusted (CWE-150).
        var name_san_buf: [max_meta_len]u8 = undefined;
        const safe_name = sanitizeMetadata(&name_san_buf, info.name);
        var buf: [out_buf_size]u8 = undefined;
        const text = if (self.verbose)
            std.mem.print(&buf, "agave {s} \xc2\xb7 {s} \xc2\xb7 {s} \xc2\xb7 {d:.1}{s} \xc2\xb7 {s} \xc2\xb7 {d}L/{d}E/{d}FFN/{d}H/{d}KV/hd{d} ({d}+{d}ms)\n", .{
                safe_name,
                info.arch_name,
                info.quant,
                fsize.val,
                fsize.unit,
                info.be_name,
                info.n_layers,
                info.n_embed,
                info.ff_dim,
                info.n_heads,
                info.n_kv_heads,
                info.head_dim,
                info.load_ms,
                info.warmup_ms,
            }) catch return
        else
            std.mem.print(&buf, "agave {s} \xc2\xb7 {s} \xc2\xb7 {s} \xc2\xb7 {d:.1}{s} \xc2\xb7 {s}\n", .{
                safe_name,
                info.arch_name,
                info.quant,
                fsize.val,
                fsize.unit,
                info.be_name,
            }) catch return;
        writeStderr(text);
    }

    /// TTY banner with box drawing characters and ANSI colors.
    /// Compact 3-line box: model name, quant/size/arch, backend/timing.
    pub fn printBannerTty(_: Display, info: ModelInfo) void {
        const fsize = formatSize(info.file_size_bytes);

        const ctl = term.ctlseqs;
        const cyan = comptime std.fmt.comptimePrint(ctl.fg_base, .{6});
        const bold = ctl.bold_set;
        const dim = ctl.dim_set;
        const reset = ctl.sgr_reset;

        // Box drawing
        const tl = "\xe2\x95\xad"; // ╭
        const tr = "\xe2\x95\xae"; // ╮
        const bl = "\xe2\x95\xb0"; // ╰
        const br = "\xe2\x95\xaf"; // ╯
        const hz = "\xe2\x94\x80"; // ─
        const vt = "\xe2\x94\x82"; // │

        // Build content lines
        var line_bufs: [max_content_lines][line_buf_size]u8 = undefined;
        var lines: [max_content_lines][]const u8 = undefined;
        var n_lines: usize = 0;

        // Line 0: model name (sanitized, metadata is untrusted)
        var name_san_buf: [max_meta_len]u8 = undefined;
        lines[n_lines] = sanitizeMetadata(&name_san_buf, info.name);
        n_lines += 1;

        // Line 1: arch · quant · params · size · bits/weight
        if (info.n_params > 0) {
            var pb: [16]u8 = undefined;
            const ps = fmtCompact(&pb, info.n_params);
            lines[n_lines] = std.mem.print(&line_bufs[n_lines], "{s} \xc2\xb7 {s} \xc2\xb7 {s} params \xc2\xb7 {d:.1}{s} \xc2\xb7 {d:.1} bits/weight", .{
                info.arch_name, info.quant, ps, fsize.val, fsize.unit, info.bitsPerWeight(),
            }) catch "";
        } else {
            lines[n_lines] = std.mem.print(&line_bufs[n_lines], "{s} \xc2\xb7 {s} \xc2\xb7 {d:.1}{s}", .{
                info.arch_name, info.quant, fsize.val, fsize.unit,
            }) catch "";
        }
        n_lines += 1;

        // Line 2: layers · embed [· ffn] · heads (kv) · head_dim [· experts]
        {
            const has_ff = info.ff_dim > 0;
            const has_exp = info.n_experts > 0;
            if (has_ff and has_exp) {
                lines[n_lines] = std.mem.print(&line_bufs[n_lines], "{d} layers \xc2\xb7 embed {d} \xc2\xb7 FFN {d} \xc2\xb7 {d} heads ({d} KV) \xc2\xb7 dim {d} \xc2\xb7 {d}/{d} experts", .{
                    info.n_layers, info.n_embed, info.ff_dim, info.n_heads, info.n_kv_heads, info.head_dim, info.n_experts_used, info.n_experts,
                }) catch "";
            } else if (has_ff) {
                lines[n_lines] = std.mem.print(&line_bufs[n_lines], "{d} layers \xc2\xb7 embed {d} \xc2\xb7 FFN {d} \xc2\xb7 {d} heads ({d} KV) \xc2\xb7 dim {d}", .{
                    info.n_layers, info.n_embed, info.ff_dim, info.n_heads, info.n_kv_heads, info.head_dim,
                }) catch "";
            } else if (has_exp) {
                lines[n_lines] = std.mem.print(&line_bufs[n_lines], "{d} layers \xc2\xb7 embed {d} \xc2\xb7 {d} heads ({d} KV) \xc2\xb7 dim {d} \xc2\xb7 {d}/{d} experts", .{
                    info.n_layers, info.n_embed, info.n_heads, info.n_kv_heads, info.head_dim, info.n_experts_used, info.n_experts,
                }) catch "";
            } else {
                lines[n_lines] = std.mem.print(&line_bufs[n_lines], "{d} layers \xc2\xb7 embed {d} \xc2\xb7 {d} heads ({d} KV) \xc2\xb7 dim {d}", .{
                    info.n_layers, info.n_embed, info.n_heads, info.n_kv_heads, info.head_dim,
                }) catch "";
            }
        }
        n_lines += 1;

        // Line 3: vocab · context · kv cache · rope theta (only if any value is present)
        {
            var p: usize = 0;
            const sep: []const u8 = " \xc2\xb7 ";
            if (info.vocab_size > 0) {
                var nb: [16]u8 = undefined;
                const ns = fmtCompact(&nb, info.vocab_size);
                const s = std.mem.print(line_bufs[n_lines][p..], "{s} vocab", .{ns}) catch "";
                p += s.len;
            }
            if (info.ctx_size > 0) {
                if (p > 0) {
                    if (p + sep.len <= line_bufs[n_lines].len) {
                        @memcpy(line_bufs[n_lines][p..][0..sep.len], sep);
                        p += sep.len;
                    }
                }
                var nb: [16]u8 = undefined;
                const ns = fmtCompact(&nb, info.ctx_size);
                // Estimate KV cache memory: ctx * n_kv_heads * head_dim * n_layers * 2 (K and V) * bytes_per_elem
                // Every factor comes from the model header, so the product is
                // checked: a crafted file wraps it and the banner would print a
                // size orders of magnitude off (or drop the KV line).
                const kv_elems: ?u64 = mulAll(&[_]u64{ info.ctx_size, info.n_kv_heads, info.head_dim, info.n_layers, 2 });
                // kv_bpe can exceed bits_per_byte (quantized KV), so the float
                // scaling is a second multiply that mulAll cannot bound.
                const kv_bytes: u64 = if (kv_elems) |e| blk: {
                    const scaled = @as(f64, @floatFromInt(e)) * @as(f64, info.kv_bpe) / bits_per_byte_f64;
                    break :blk if (scaled >= @as(f64, @floatFromInt(std.math.maxInt(u64)))) 0 else @intFromFloat(@floor(scaled));
                } else 0;
                if (kv_elems != null and kv_bytes > 0) {
                    const kvs = formatSize(kv_bytes);
                    const kv_label = info.kv_type_name;
                    const s = std.mem.print(line_bufs[n_lines][p..], "{s} context \xc2\xb7 KV cache {s} ({d:.1}{s})", .{ ns, kv_label, kvs.val, kvs.unit }) catch "";
                    p += s.len;
                } else if (kv_elems == null) {
                    const s = std.mem.print(line_bufs[n_lines][p..], "{s} context \xc2\xb7 KV cache n/a (size overflows)", .{ns}) catch "";
                    p += s.len;
                } else {
                    const s = std.mem.print(line_bufs[n_lines][p..], "{s} context", .{ns}) catch "";
                    p += s.len;
                }
            }
            if (info.rope_theta > 0 and std.math.isFinite(info.rope_theta) and info.rope_theta < 1.0e18) {
                if (p > 0) {
                    if (p + sep.len <= line_bufs[n_lines].len) {
                        @memcpy(line_bufs[n_lines][p..][0..sep.len], sep);
                        p += sep.len;
                    }
                }
                var nb: [16]u8 = undefined;
                const ns = fmtCompact(&nb, @as(u64, @intFromFloat(info.rope_theta)));
                const s = std.mem.print(line_bufs[n_lines][p..], "RoPE \xce\xb8={s}", .{ns}) catch "";
                p += s.len;
            }
            if (p > 0) {
                lines[n_lines] = line_bufs[n_lines][0..p];
                n_lines += 1;
            }
        }

        // Line 4: backend · timing
        {
            if (info.warmup_ms > 0) {
                var db: [16]u8 = undefined;
                const ds = fmtDuration(&db, info.warmup_ms);
                lines[n_lines] = std.mem.print(&line_bufs[n_lines], "{s} \xc2\xb7 {d}ms load + {s} warmup", .{
                    info.be_name, info.load_ms, ds,
                }) catch "";
            } else {
                lines[n_lines] = std.mem.print(&line_bufs[n_lines], "{s} \xc2\xb7 loaded in {d}ms", .{
                    info.be_name, info.load_ms,
                }) catch "";
            }
            n_lines += 1;
        }

        // Find max display width, capped to terminal width
        var max_width: usize = 0;
        for (lines[0..n_lines]) |line| {
            const w = term.displayWidth(line);
            if (w > max_width) max_width = w;
        }

        // Query terminal width, default to 80 if unavailable
        const term_cols: usize = blk: {
            var ws: posix.winsize = undefined;
            const rc = posix.system.ioctl(stderr_file.handle, posix.T.IOCGWINSZ, @intFromPtr(&ws));
            if (rc == 0 and ws.col > 0) break :blk @as(usize, ws.col);
            break :blk default_terminal_width;
        };
        if (max_width + box_horizontal_margin > term_cols) max_width = term_cols -| box_horizontal_margin;

        const box_w = max_width + box_side_padding; // 1 char padding each side

        var out_buf: [out_buf_size]u8 = undefined;
        var out_pos: usize = 0;

        const append = struct {
            fn f(buf: *[out_buf_size]u8, pos: *usize, s: []const u8) void {
                // Clip on a character boundary: a byte cap inside a
                // multi-byte sequence (box parts, model name) would emit
                // invalid UTF-8 to the terminal.
                const n = term.utf8BytePrefix(s, buf.len - pos.*).len;
                @memcpy(buf[pos.*..][0..n], s[0..n]);
                pos.* += n;
            }
        }.f;

        // Banner: ╭─ 🌵 agave v<build_options.version> ──────╮
        const green = comptime std.fmt.comptimePrint(ctl.fg_base, .{2});
        const title = " agave v" ++ version ++ " ";
        const title_w = term.displayWidth(cactus) + term.displayWidth(title); // 🌵 + title text
        const rule_after = if (box_w > title_w + 1) box_w - title_w - 1 else 0;

        append(&out_buf, &out_pos, cyan);
        append(&out_buf, &out_pos, tl);
        append(&out_buf, &out_pos, hz);
        append(&out_buf, &out_pos, reset);
        append(&out_buf, &out_pos, green);
        append(&out_buf, &out_pos, cactus);
        append(&out_buf, &out_pos, reset);
        append(&out_buf, &out_pos, bold ++ cyan);
        append(&out_buf, &out_pos, title);
        append(&out_buf, &out_pos, reset ++ cyan);
        for (0..rule_after) |_| append(&out_buf, &out_pos, hz);
        append(&out_buf, &out_pos, tr);
        append(&out_buf, &out_pos, reset);
        append(&out_buf, &out_pos, "\n");

        // Content lines
        for (lines[0..n_lines], 0..) |line, i| {
            const lw = term.displayWidth(line);
            const cw = @min(lw, max_width);
            const pad = box_w - cw;

            const content = if (lw > max_width) truncateToWidth(line, max_width) else line;

            append(&out_buf, &out_pos, cyan);
            append(&out_buf, &out_pos, vt);
            append(&out_buf, &out_pos, reset);
            append(&out_buf, &out_pos, " ");

            if (i == 0) {
                append(&out_buf, &out_pos, bold);
            } else {
                append(&out_buf, &out_pos, dim);
            }
            append(&out_buf, &out_pos, content);
            append(&out_buf, &out_pos, reset);

            for (0..pad - 1) |_| append(&out_buf, &out_pos, " ");

            append(&out_buf, &out_pos, cyan);
            append(&out_buf, &out_pos, vt);
            append(&out_buf, &out_pos, reset);
            append(&out_buf, &out_pos, "\n");
        }

        // ╰──────────────────────╯
        append(&out_buf, &out_pos, cyan);
        append(&out_buf, &out_pos, bl);
        for (0..box_w) |_| append(&out_buf, &out_pos, hz);
        append(&out_buf, &out_pos, br);
        append(&out_buf, &out_pos, reset);
        append(&out_buf, &out_pos, "\n");

        writeStderr(out_buf[0..out_pos]);
    }

    // ── System Info ──────────────────────────────────────────

    /// Print system/backend information after the banner.
    /// Shows platform, device, VRAM, loaded libraries, kernel count, and threads.
    pub fn printSystemInfo(self: Display, info: BackendInfo) void {
        if (self.mode == .json) return;
        const ctl = term.ctlseqs;
        const is_tty = self.mode == .tty;
        var buf: [out_buf_size]u8 = undefined;
        var pos: usize = 0;

        if (is_tty) bufAppend(&buf, &pos, "{s}", .{ctl.dim_set});
        if (info.os_version.len > 0) {
            bufAppend(&buf, &pos, "system: {s} ({s})", .{ info.os_version, info.arch });
        } else {
            bufAppend(&buf, &pos, "system: {s}/{s}", .{ info.arch, info.os });
        }
        bufAppend(&buf, &pos, " \xc2\xb7 {s}", .{info.name});
        if (info.device_name.len > 0) bufAppend(&buf, &pos, " \xc2\xb7 {s}", .{info.device_name});
        if (info.compute_cap.len > 0) bufAppend(&buf, &pos, " ({s})", .{info.compute_cap});
        if (info.total_mem > 0) {
            const total = formatSize(info.total_mem);
            const is_gpu = info.n_gpu_kernels > 0;
            const label: []const u8 = if (info.is_uma) "unified" else if (is_gpu) "VRAM" else "RAM";
            if (info.avail_mem > 0 and @as(u128, info.avail_mem) * 100 < @as(u128, info.total_mem) * avail_display_threshold_pct) {
                const avail = formatSize(info.avail_mem);
                bufAppend(&buf, &pos, " \xc2\xb7 {d:.1}/{d:.1}{s} {s}", .{ avail.val, total.val, total.unit, label });
            } else {
                bufAppend(&buf, &pos, " \xc2\xb7 {d:.1}{s} {s}", .{ total.val, total.unit, label });
            }
        }
        if (info.n_gpu_kernels > 0 and !info.is_uma and info.system_mem > 0) {
            const sys_total = formatSize(info.system_mem);
            if (info.system_avail > 0 and @as(u128, info.system_avail) * 100 < @as(u128, info.system_mem) * avail_display_threshold_pct) {
                const sys_avail = formatSize(info.system_avail);
                bufAppend(&buf, &pos, " \xc2\xb7 {d:.1}/{d:.1}{s} RAM", .{ sys_avail.val, sys_total.val, sys_total.unit });
            } else {
                bufAppend(&buf, &pos, " \xc2\xb7 {d:.1}{s} RAM", .{ sys_total.val, sys_total.unit });
            }
        }
        if (info.l2_cache > 0) {
            if (info.l1_cache > 0) {
                const l1 = formatSize(info.l1_cache);
                bufAppend(&buf, &pos, " \xc2\xb7 L1 {d:.0}{s}", .{ l1.val, l1.unit });
            }
            const l2 = formatSize(info.l2_cache);
            bufAppend(&buf, &pos, " \xc2\xb7 L2 {d:.0}{s}", .{ l2.val, l2.unit });
            if (info.l3_cache > 0) {
                const l3 = formatSize(info.l3_cache);
                bufAppend(&buf, &pos, " \xc2\xb7 L3 {d:.0}{s}", .{ l3.val, l3.unit });
            }
        }
        if (info.lib_name.len > 0) bufAppend(&buf, &pos, " \xc2\xb7 {s}", .{info.lib_name});
        if (info.driver_version.len > 0) bufAppend(&buf, &pos, " \xc2\xb7 {s}", .{info.driver_version});
        if (info.n_gpu_kernels > 0) bufAppend(&buf, &pos, " \xc2\xb7 {d} {s} kernels", .{ info.n_gpu_kernels, info.kernel_type });
        if (info.n_threads > 0) bufAppend(&buf, &pos, " \xc2\xb7 {d} threads", .{info.n_threads});
        if (is_tty) bufAppend(&buf, &pos, "{s}", .{ctl.sgr_reset});
        bufAppend(&buf, &pos, "\n", .{});

        writeStderr(buf[0..pos]);
    }

    // ── Load Info ────────────────────────────────────────────

    /// Print technical loading details (tensors, tokenizer, template, init time).
    pub fn printLoadInfo(self: Display, info: LoadInfo) void {
        if (self.mode == .json) return;
        const ctl = term.ctlseqs;
        const is_tty = self.mode == .tty;
        var buf: [out_buf_size]u8 = undefined;
        var pos: usize = 0;

        if (is_tty) bufAppend(&buf, &pos, "{s}", .{ctl.dim_set});
        bufAppend(&buf, &pos, "loaded:", .{});
        if (info.format_name.len > 0) bufAppend(&buf, &pos, " {s}", .{info.format_name});
        if (info.n_tensors > 0) bufAppend(&buf, &pos, " \xc2\xb7 {d} tensors", .{info.n_tensors});
        if (info.tok_kind.len > 0) bufAppend(&buf, &pos, " \xc2\xb7 {s} tokenizer", .{info.tok_kind});
        if (info.vocab_size > 0) {
            var nb: [16]u8 = undefined;
            const ns = fmtCompact(&nb, info.vocab_size);
            bufAppend(&buf, &pos, " \xc2\xb7 {s} vocab", .{ns});
        }
        bufAppend(&buf, &pos, " \xc2\xb7 eos={d} bos={d}", .{ info.eos_id, info.bos_id });
        if (info.n_eog > 1) bufAppend(&buf, &pos, " (+{d} eog)", .{info.n_eog - 1});
        if (info.template_name.len > 0) bufAppend(&buf, &pos, " \xc2\xb7 {s} template", .{info.template_name});
        if (info.init_ms > 0) bufAppend(&buf, &pos, " \xc2\xb7 init {d}ms", .{info.init_ms});
        if (is_tty) bufAppend(&buf, &pos, "{s}", .{ctl.sgr_reset});
        bufAppend(&buf, &pos, "\n", .{});

        writeStderr(buf[0..pos]);
    }

    // ── Prefill Progress ─────────────────────────────────────

    /// Show a prefill-in-progress message on stderr.
    pub fn showPrefillStart(self: Display, token_count: usize) void {
        if (self.mode == .json) return;
        var buf: [out_buf_size]u8 = undefined;
        const text = std.mem.print(&buf, "prefill {d} tokens...", .{token_count}) catch return;
        writeStderr(text);
    }

    /// Clear the prefill progress message (carriage return + erase line).
    pub fn clearPrefillProgress(self: Display) void {
        if (self.mode == .tty) {
            writeStderr("\r" ++ erase_line);
        } else if (self.mode == .plain) {
            writeStderr("\r");
        }
    }

    // ── Generation Progress ──────────────────────────────────

    // ── Stats ────────────────────────────────────────────────

    /// Print generation statistics, dispatching to TTY or plain format.
    pub fn printStats(self: Display, stats: GenStats) void {
        switch (self.mode) {
            .tty, .plain => self.printStatsPlain(stats),
            .json => {}, // JSON stats are printed via printJsonPrompt
        }
    }

    /// Plain-text stats written to stderr.
    pub fn printStatsPlain(self: Display, stats: GenStats) void {
        var buf: [out_buf_size]u8 = undefined;
        const text = if (self.verbose)
            std.mem.print(&buf, "{d} tok \xc2\xb7 {d:.1} tok/s \xc2\xb7 prefill {d} tok in {d}ms ({d:.0} tok/s)\n", .{
                stats.token_count,
                stats.tokPerSec(),
                stats.prefill_token_count,
                stats.prefill_ms,
                stats.prefillTokPerSec(),
            }) catch return
        else
            std.mem.print(&buf, "{d} tok \xc2\xb7 {d:.1} tok/s \xc2\xb7 {d}ms prefill\n", .{
                stats.token_count,
                stats.tokPerSec(),
                stats.prefill_ms,
            }) catch return;
        writeStderr(text);
    }

    // ── JSON Output ──────────────────────────────────────────

    /// Print full JSON output for a prompt response (model info + generated text + stats).
    /// A response that does not fit the fixed buffer is reported on stderr
    /// instead of leaving stdout empty, so a caller reading stdout sees a
    /// failure rather than a blank document.
    pub fn printJsonPrompt(_: Display, info: ModelInfo, output_text: []const u8, stats: GenStats) void {
        emitJsonPrompt(info, output_text, stats) catch |err| {
            var buf: [256]u8 = undefined;
            const msg = std.mem.print(&buf, "Error: --json output was not written ({t}); the response text and metadata exceed the {d} byte JSON buffer. Re-run with a smaller --max-tokens.\n", .{ err, json_out_buf_size }) catch return;
            writeStderr(msg);
        };
    }

    fn emitJsonPrompt(info: ModelInfo, output_text: []const u8, stats: GenStats) !void {
        var buf: [json_out_buf_size]u8 = undefined;
        var writer = Io.Writer.fixed(&buf);
        var jw: std.json.Stringify = .{ .writer = &writer };
        try jw.beginObject();

        // Model info
        try jw.objectField("model");
        try jw.write(info.name);
        try jw.objectField("arch");
        try jw.write(info.arch_name);
        try jw.objectField("quant");
        try jw.write(info.quant);
        try jw.objectField("backend");
        try jw.write(info.be_name);
        try jw.objectField("version");
        try jw.write(version);

        // Output
        try jw.objectField("output");
        try jw.write(output_text);

        // Stats. build_mode rides beside the timing fields so a recorded
        // tok/s figure names the mode that produced it, as --benchmark
        // JSON and agave-bench JSON already do; a reader gating on
        // tok_per_sec can refuse a non-shipped build instead of trusting
        // its name.
        try jw.objectField("build_mode");
        try jw.write(build_mode);
        // Key fields: a recorded tok/s without device/driver/clock cannot
        // be told apart from one taken on another GPU at another clock
        // level. "unpinned" matches --benchmark/agave-bench: no clock
        // level is held anywhere in this codebase.
        try jw.objectField("device_name");
        try jw.write(info.device_name);
        try jw.objectField("driver_version");
        try jw.write(info.driver_version);
        try jw.objectField("clock_level");
        try jw.write("unpinned");
        try jw.objectField("tokens");
        try jw.write(stats.token_count);
        try jw.objectField("tok_per_sec");
        try jw.write(stats.tokPerSec());
        try jw.objectField("prefill_tokens");
        try jw.write(stats.prefill_token_count);
        try jw.objectField("prefill_ms");
        try jw.write(stats.prefill_ms);
        try jw.objectField("prefill_tok_per_sec");
        try jw.write(stats.prefillTokPerSec());
        try jw.objectField("gen_ms");
        try jw.write(stats.gen_ms);

        try jw.endObject();

        const written = writer.buffer[0..writer.end];
        writeStdout(written);
        writeStdout("\n");
    }

    /// Print JSON model info (for --model-info --json).
    pub fn printJsonModelInfo(_: Display, info: ModelInfo) void {
        emitJsonModelInfo(info) catch |err| {
            var buf: [256]u8 = undefined;
            const msg = std.mem.print(&buf, "Error: --model-info --json was not written ({t}); the metadata exceeds the {d} byte JSON buffer.\n", .{ err, out_buf_size }) catch return;
            writeStderr(msg);
        };
    }

    fn emitJsonModelInfo(info: ModelInfo) !void {
        const fsize = formatSize(info.file_size_bytes);
        var buf: [out_buf_size]u8 = undefined;
        var writer = Io.Writer.fixed(&buf);
        var jw: std.json.Stringify = .{ .writer = &writer };
        try jw.beginObject();

        try jw.objectField("version");
        try jw.write(version);
        try jw.objectField("name");
        try jw.write(info.name);
        try jw.objectField("arch");
        try jw.write(info.arch_name);
        try jw.objectField("quant");
        try jw.write(info.quant);
        try jw.objectField("backend");
        try jw.write(info.be_name);
        if (info.format_name.len > 0) {
            try jw.objectField("format");
            try jw.write(info.format_name);
        }
        try jw.objectField("layers");
        try jw.write(info.n_layers);
        try jw.objectField("embed");
        try jw.write(info.n_embed);
        try jw.objectField("heads");
        try jw.write(info.n_heads);
        try jw.objectField("kv_heads");
        try jw.write(info.n_kv_heads);
        try jw.objectField("head_dim");
        try jw.write(info.head_dim);
        try jw.objectField("ff_dim");
        try jw.write(info.ff_dim);
        try jw.objectField("vocab_size");
        try jw.write(info.vocab_size);
        try jw.objectField("ctx_size");
        try jw.write(info.ctx_size);
        try jw.objectField("rope_theta");
        if (std.math.isFinite(info.rope_theta)) try jw.write(info.rope_theta) else try jw.write(null);
        try jw.objectField("n_params");
        try jw.write(info.n_params);
        if (info.n_params > 0) {
            try jw.objectField("bpw");
            try jw.write(info.bitsPerWeight());
        }
        if (info.n_experts > 0) {
            try jw.objectField("n_experts");
            try jw.write(info.n_experts);
            try jw.objectField("n_experts_used");
            try jw.write(info.n_experts_used);
        }
        try jw.objectField("file_size");
        try jw.write(info.file_size_bytes);
        try jw.objectField("file_size_human");
        // Format as "1.2GiB"
        {
            var sbuf: [file_size_buf_size]u8 = undefined;
            const stxt = std.mem.print(&sbuf, "{d:.1}{s}", .{ fsize.val, fsize.unit }) catch "?";
            try jw.write(stxt);
        }
        try jw.objectField("load_ms");
        try jw.write(info.load_ms);
        try jw.objectField("warmup_ms");
        try jw.write(info.warmup_ms);
        if (info.system_mem > 0) {
            try jw.objectField("system_mem_bytes");
            try jw.write(info.system_mem);
        }
        try jw.objectField("mtp_depth");
        try jw.write(info.mtp_depth);
        try jw.objectField("vision");
        try jw.write(info.has_vision);

        try jw.endObject();

        const written = writer.buffer[0..writer.end];
        writeStdout(written);
        writeStdout("\n");
    }

    // ── Human-Readable Model Info ────────────────────────────

    /// Print human-readable model information (for --model-info and REPL /model).
    pub fn printModelInfo(_: Display, info: ModelInfo) void {
        const fsize = formatSize(info.file_size_bytes);
        var buf: [out_buf_size]u8 = undefined;
        var pos: usize = 0;

        // general.name is untrusted file metadata: strip control bytes before the terminal sees it.
        var name_san_buf: [max_meta_len]u8 = undefined;
        bufAppend(&buf, &pos, "  Model:    {s}\n", .{sanitizeMetadata(&name_san_buf, info.name)});
        bufAppend(&buf, &pos, "  Arch:     {s}\n", .{info.arch_name});
        bufAppend(&buf, &pos, "  Quant:    {s}\n", .{info.quant});
        if (info.n_params > 0) {
            var pb: [16]u8 = undefined;
            const ps = fmtCompact(&pb, info.n_params);
            bufAppend(&buf, &pos, "  Params:   {d} ({s}, {d:.2} bpw)\n", .{ info.n_params, ps, info.bitsPerWeight() });
        }
        bufAppend(&buf, &pos, "  Backend:  {s}\n", .{info.be_name});
        if (info.format_name.len > 0) bufAppend(&buf, &pos, "  Format:   {s}\n", .{info.format_name});
        bufAppend(&buf, &pos, "  Layers:   {d}\n", .{info.n_layers});
        bufAppend(&buf, &pos, "  Embed:    {d}\n", .{info.n_embed});
        if (info.ff_dim > 0) bufAppend(&buf, &pos, "  FFN:      {d}\n", .{info.ff_dim});
        bufAppend(&buf, &pos, "  Heads:    {d} ({d} KV, GQA {d}:1)\n", .{ info.n_heads, info.n_kv_heads, if (info.n_kv_heads > 0) info.n_heads / info.n_kv_heads else 0 });
        bufAppend(&buf, &pos, "  Head dim: {d}\n", .{info.head_dim});
        if (info.n_experts > 0) bufAppend(&buf, &pos, "  Experts:  {d} used / {d} total\n", .{ info.n_experts_used, info.n_experts });
        if (info.vocab_size > 0) bufAppend(&buf, &pos, "  Vocab:    {d}\n", .{info.vocab_size});
        if (info.ctx_size > 0) bufAppend(&buf, &pos, "  Context:  {d}\n", .{info.ctx_size});
        bufAppend(&buf, &pos, "  KV type:  {s}\n", .{info.kv_type_name});
        if (info.rope_theta > 0 and std.math.isFinite(info.rope_theta) and info.rope_theta < 1.0e18) bufAppend(&buf, &pos, "  RoPE:     {d}\n", .{@as(u64, @intFromFloat(info.rope_theta))});
        if (info.mtp_depth > 0) bufAppend(&buf, &pos, "  MTP:      {d} head(s)\n", .{info.mtp_depth});
        if (info.has_vision) bufAppend(&buf, &pos, "  Vision:   yes\n", .{});
        bufAppend(&buf, &pos, "  Size:     {d:.1} {s}\n", .{ fsize.val, fsize.unit });
        bufAppend(&buf, &pos, "  Loaded:   {d}ms\n", .{info.load_ms});
        if (info.warmup_ms > 0) bufAppend(&buf, &pos, "  Warmup:   {d}ms\n", .{info.warmup_ms});

        writeStdout(buf[0..pos]);
    }
};

// ── Tests ────────────────────────────────────────────────────────

test "GenStats tok/s calculation" {
    const stats = GenStats{
        .token_count = 100,
        .gen_ms = 2000,
        .prefill_token_count = 50,
        .prefill_ms = 500,
    };
    // 100 tokens / 2.0 seconds = 50.0 tok/s
    try std.testing.expectApproxEqAbs(@as(f32, 50.0), stats.tokPerSec(), 0.01);
    // 50 tokens / 0.5 seconds = 100.0 tok/s
    try std.testing.expectApproxEqAbs(@as(f32, 100.0), stats.prefillTokPerSec(), 0.01);
}

test "GenStats zero ms" {
    const stats = GenStats{
        .token_count = 10,
        .gen_ms = 0,
        .prefill_token_count = 5,
        .prefill_ms = 0,
    };
    try std.testing.expectEqual(@as(f32, 0.0), stats.tokPerSec());
    try std.testing.expectEqual(@as(f32, 0.0), stats.prefillTokPerSec());
}

test "formatSize" {
    const kb = formatSize(512);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), kb.val, 0.01);
    try std.testing.expectEqualStrings("KiB", kb.unit);

    const mb = formatSize(5 * 1024 * 1024);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), mb.val, 0.01);
    try std.testing.expectEqualStrings("MiB", mb.unit);

    const gb = formatSize(3 * 1024 * 1024 * 1024);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), gb.val, 0.01);
    try std.testing.expectEqualStrings("GiB", gb.unit);
}

test "mulAll reports overflow instead of wrapping" {
    try std.testing.expectEqual(@as(?u64, 2048 * 4 * 64 * 27 * 2), mulAll(&.{ 2048, 4, 64, 27, 2 }));
    // 2^32 * 2^32 wraps to 0 unchecked.
    try std.testing.expectEqual(@as(?u64, null), mulAll(&.{ @as(u64, 1) << 32, @as(u64, 1) << 32 }));
    // A zero factor is a valid product, not an overflow.
    try std.testing.expectEqual(@as(?u64, 0), mulAll(&.{ 2048, 0, 64 }));
}

test "displayWidth ascii" {
    try std.testing.expectEqual(@as(usize, 5), term.displayWidth("hello"));
}

test "displayWidth middot" {
    // "a · b", the middot (U+00B7) is 2 bytes in UTF-8 but occupies 1 terminal column
    try std.testing.expectEqual(@as(usize, 5), term.displayWidth("a \xc2\xb7 b"));
}

test "displayWidth CJK double-width" {
    // "世界", two CJK characters, each 3 bytes UTF-8, each 2 terminal columns
    try std.testing.expectEqual(@as(usize, 4), term.displayWidth("世界"));
    // Mixed ASCII + CJK: "hi世界" = 2 + 4 = 6
    try std.testing.expectEqual(@as(usize, 6), term.displayWidth("hi世界"));
}

test "displayWidth empty" {
    try std.testing.expectEqual(@as(usize, 0), term.displayWidth(""));
}

test "bitsPerWeight calculation" {
    const info = ModelInfo{ .name = "test", .arch_name = "test", .quant = "Q4", .be_name = "CPU", .n_layers = 1, .n_embed = 256, .n_heads = 4, .n_kv_heads = 4, .head_dim = 64, .ff_dim = 512, .vocab_size = 1000, .ctx_size = 2048, .rope_theta = 10000, .n_params = 1_000_000_000, .n_experts = 0, .n_experts_used = 0, .file_size_bytes = 1_000_000_000, .load_ms = 0, .warmup_ms = 0 };
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), info.bitsPerWeight(), 0.001);
}

test "bitsPerWeight zero params" {
    const info = ModelInfo{ .name = "test", .arch_name = "test", .quant = "Q4", .be_name = "CPU", .n_layers = 1, .n_embed = 256, .n_heads = 4, .n_kv_heads = 4, .head_dim = 64, .ff_dim = 512, .vocab_size = 1000, .ctx_size = 2048, .rope_theta = 10000, .n_params = 0, .n_experts = 0, .n_experts_used = 0, .file_size_bytes = 100, .load_ms = 0, .warmup_ms = 0 };
    try std.testing.expectEqual(@as(f32, 0.0), info.bitsPerWeight());
}

test "formatSize edge cases" {
    const gb = formatSize(1024 * 1024 * 1024);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), gb.val, 0.01);
    try std.testing.expectEqualStrings("GiB", gb.unit);
    const small = formatSize(512);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), small.val, 0.01);
}

test "GenStats prefill calculation" {
    const s = GenStats{ .token_count = 50, .gen_ms = 1000, .prefill_ms = 500, .prefill_token_count = 100 };
    try std.testing.expectApproxEqAbs(@as(f32, 50.0), s.tokPerSec(), 0.1);
    try std.testing.expectApproxEqAbs(@as(f32, 200.0), s.prefillTokPerSec(), 0.1);
}

test "fmtCompact billions" {
    var buf: [16]u8 = undefined;
    try std.testing.expectEqualStrings("9.2B", fmtCompact(&buf, 9_200_000_000));
}

test "fmtCompact millions" {
    var buf: [16]u8 = undefined;
    try std.testing.expectEqualStrings("1M", fmtCompact(&buf, 1_000_000));
    var buf2: [16]u8 = undefined;
    try std.testing.expectEqualStrings("1.5M", fmtCompact(&buf2, 1_500_000));
}

test "fmtCompact thousands" {
    var buf: [16]u8 = undefined;
    try std.testing.expectEqualStrings("152K", fmtCompact(&buf, 152_000));
}

test "fmtCompact small" {
    var buf: [16]u8 = undefined;
    try std.testing.expectEqualStrings("42", fmtCompact(&buf, 42));
}

test "fmtDuration milliseconds" {
    var buf: [16]u8 = undefined;
    try std.testing.expectEqualStrings("500ms", fmtDuration(&buf, 500));
}

test "fmtDuration seconds with fraction" {
    var buf: [16]u8 = undefined;
    try std.testing.expectEqualStrings("2.5s", fmtDuration(&buf, 2500));
}

test "fmtDuration whole seconds" {
    var buf: [16]u8 = undefined;
    // >= 10000ms shows whole seconds
    try std.testing.expectEqualStrings("21s", fmtDuration(&buf, 21515));
}

test "truncateToWidth ascii" {
    const result = truncateToWidth("hello world", 5);
    try std.testing.expectEqualStrings("hello", result);
}

test "truncateToWidth full string fits" {
    const result = truncateToWidth("hi", 10);
    try std.testing.expectEqualStrings("hi", result);
}

test "truncateToWidth empty" {
    const result = truncateToWidth("", 5);
    try std.testing.expectEqualStrings("", result);
}

test "sanitizeMetadata strips control characters" {
    var buf: [max_meta_len]u8 = undefined;
    // "hello\x1b[31mworld\x00!" = 5 + 1 + 1 + 1 + 1 + 1 + 5 + 1 + 1 = 17 bytes
    const input = "hello\x1b[31mworld\x00!";
    const result = sanitizeMetadata(&buf, input);
    try std.testing.expectEqual(input.len, result.len);
    // ESC (0x1b) at index 5 should be replaced with '?'
    try std.testing.expectEqual(@as(u8, '?'), result[5]);
    // NUL (0x00) at index 15 should be replaced with '?'
    try std.testing.expectEqual(@as(u8, '?'), result[15]);
    // Regular chars preserved
    try std.testing.expectEqual(@as(u8, 'h'), result[0]);
}

test "sanitizeMetadata does not split a trailing UTF-8 character" {
    var buf: [max_meta_len]u8 = undefined;
    // 86 CJK chars = 258 bytes; max_meta_len is 256, which splits the last 世.
    const input = comptime blk: {
        const u: [86][3]u8 = @splat("\xe4\xb8\x96".*);
        break :blk std.mem.sliceAsBytes(&u);
    };
    const result = sanitizeMetadata(&buf, input);
    try std.testing.expect(std.unicode.utf8ValidateSlice(result));
    try std.testing.expectEqual(@as(usize, 255), result.len);
}

test "sanitizePathForLog strips escapes from a path" {
    var buf: [max_path_log_len]u8 = undefined;
    const result = sanitizePathForLog(&buf, "/tmp/a\x1b[31m\xc2\x9bb\xff.png");
    try std.testing.expectEqualStrings("/tmp/a?[31m?b?.png", result);
    try std.testing.expect(std.unicode.utf8ValidateSlice(result));
}

test "sanitizeMetadata replaces C1 controls and invalid bytes" {
    var buf: [max_meta_len]u8 = undefined;
    // U+0085 (NEL, C2 85) and U+009B (CSI, C2 9B) must not reach the terminal;
    // a lone 0xFF is not valid UTF-8 and becomes '?'. Output stays valid UTF-8.
    const result = sanitizeMetadata(&buf, "a\xc2\x85b\xc2\x9bc\xffd");
    try std.testing.expectEqualStrings("a?b?c?d", result);
    try std.testing.expect(std.unicode.utf8ValidateSlice(result));
}

test "version is non-empty semver-shaped product string" {
    // Full MAJOR.MINOR.PATCH shape, not just a dot somewhere: "...." and
    // "x.y" both passed the old len+dot check while printing garbage in
    // --version and benchmark JSON. Numeric components only, with an
    // optional -prerelease and +build suffix per SemVer.
    try std.testing.expect(version.len >= 5);
    var it = std.mem.splitScalar(u8, version, '.');
    const major = it.next() orelse return error.TestUnexpectedResult;
    const minor = it.next() orelse return error.TestUnexpectedResult;
    const patch_and_rest = it.next() orelse return error.TestUnexpectedResult;
    try std.testing.expect(it.next() == null);
    try std.testing.expect(major.len > 0);
    try std.testing.expect(minor.len > 0);
    try std.testing.expect(patch_and_rest.len > 0);
    for (major) |c| try std.testing.expect(std.ascii.isDigit(c));
    for (minor) |c| try std.testing.expect(std.ascii.isDigit(c));
    var patch_end: usize = 0;
    while (patch_end < patch_and_rest.len and std.ascii.isDigit(patch_and_rest[patch_end])) : (patch_end += 1) {}
    try std.testing.expect(patch_end > 0);
    if (patch_end < patch_and_rest.len) {
        try std.testing.expect(patch_and_rest[patch_end] == '-' or patch_and_rest[patch_end] == '+');
    }
}

test "Display.init" {
    const d = Display.init(.tty, true);
    try std.testing.expectEqual(OutputMode.tty, d.mode);
    try std.testing.expect(d.verbose);
    const d2 = Display.init(.plain, false);
    try std.testing.expectEqual(OutputMode.plain, d2.mode);
    try std.testing.expect(!d2.verbose);
}

test "OutputMode enum variants" {
    // Distinct tags (a collapsed alias would silently merge modes), and the
    // wire labels stay distinct: a renamed tag would change CLI output.
    try std.testing.expectEqual(@as(usize, 3), @typeInfo(OutputMode).@"enum".field_names.len);
    try std.testing.expectEqualStrings("tty", @tagName(OutputMode.tty));
    try std.testing.expectEqualStrings("plain", @tagName(OutputMode.plain));
    try std.testing.expectEqualStrings("json", @tagName(OutputMode.json));
}

test "formatSize zero" {
    const result = formatSize(0);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), result.val, 0.01);
    try std.testing.expectEqualStrings("KiB", result.unit);
}

test "formatSize just below each threshold stays in the lower unit" {
    // Boundary: 1 MiB - 1 and 1 GiB - 1 must not round up into MB/GB.
    const just_below_mb = formatSize(bytes_per_mib - 1);
    try std.testing.expectEqualStrings("KiB", just_below_mb.unit);
    try std.testing.expectApproxEqAbs(@as(f64, @floatFromInt(bytes_per_mib - 1)) / 1024.0, just_below_mb.val, 0.01);

    const just_below_gb = formatSize(bytes_per_gib - 1);
    try std.testing.expectEqualStrings("MiB", just_below_gb.unit);
    try std.testing.expectApproxEqAbs(@as(f64, @floatFromInt(bytes_per_gib - 1)) / @as(f64, @floatFromInt(bytes_per_mib)), just_below_gb.val, 0.01);
}

test "termIsDumbValue only matches dumb" {
    try std.testing.expect(!termIsDumbValue(null));
    try std.testing.expect(!termIsDumbValue(""));
    try std.testing.expect(!termIsDumbValue("  "));
    try std.testing.expect(!termIsDumbValue("xterm-256color"));
    try std.testing.expect(!termIsDumbValue("vt100"));
    try std.testing.expect(termIsDumbValue("dumb"));
    try std.testing.expect(termIsDumbValue(" dumb "));
}

test "noColorValue follows no-color.org" {
    try std.testing.expect(!noColorValue(null));
    try std.testing.expect(!noColorValue(""));
    try std.testing.expect(!noColorValue("  "));
    try std.testing.expect(noColorValue("1"));
    try std.testing.expect(noColorValue("true"));
}

test "versionDecorate respects TTY, TERM=dumb, and NO_COLOR" {
    try std.testing.expect(versionDecorate(true, "xterm", null));
    try std.testing.expect(versionDecorate(true, "xterm", ""));
    try std.testing.expect(!versionDecorate(false, "xterm", null));
    try std.testing.expect(!versionDecorate(true, "dumb", null));
    try std.testing.expect(!versionDecorate(true, "xterm", "1"));
    try std.testing.expect(!versionDecorate(true, "xterm", "true"));
}

test "build_mode names the compile mode and only ReleaseFast is shipped" {
    // A timing figure must be able to name its mode, and the shipped-mode
    // predicate must agree with the name: ReleaseFast is the only mode
    // `agave` ships in, so any other spelling is a non-shipped build.
    const expected: []const u8 = switch (@import("builtin").mode) {
        .debug => "Debug",
        .safe => "ReleaseSafe",
        .fast => "ReleaseFast",
        .small => "ReleaseSmall",
    };
    try std.testing.expectEqualStrings(expected, build_mode);
    try std.testing.expect(isShippedMode() == std.mem.eql(u8, build_mode, "ReleaseFast"));
}

test "fuzz: all display functions" {
    const test_stdout = @import("test_stdout.zig");
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            // printVersion and the json/model printers write to fd 1, which is the
            // test-runner protocol pipe under the server-mode runner. Plain text
            // there desynchronizes the stream and wedges the build runner.
            const silencer = try test_stdout.Silencer.init();
            defer silencer.release();

            // ── pub constants ──
            _ = version;
            _ = cactus;
            _ = termIsDumbValue(null);
            _ = termIsDumbValue("dumb");
            _ = noColorValue(null);
            _ = noColorValue("1");
            _ = versionDecorate(true, "xterm", null);
            _ = versionDecorate(false, "dumb", "1");

            // ── pub fn formatSize ──
            const size_val = smith.valueWithHash(usize, 0);
            const fs = formatSize(size_val);
            try std.testing.expect(std.math.isFinite(fs.val));
            try std.testing.expect(fs.unit.len > 0);

            // ── pub fn printVersion / printVersionWith ──
            // Writes to stdout (silenced above); verify it does not crash.
            printVersion();
            printVersionWith(false);
            printVersionWith(true);

            // ── ModelInfo.bitsPerWeight ──
            const n_params = smith.valueWithHash(u64, 1);
            const file_size = smith.valueWithHash(usize, 2);
            const mi = ModelInfo{
                .name = "fuzz",
                .arch_name = "fuzz",
                .quant = "Q4",
                .be_name = "CPU",
                .n_layers = smith.valueWithHash(u32, 3),
                .n_embed = smith.valueWithHash(u32, 4),
                .n_heads = smith.valueWithHash(u32, 5),
                .n_kv_heads = smith.valueWithHash(u32, 6) | 1, // avoid zero for GQA div
                .head_dim = smith.valueWithHash(u32, 7),
                .ff_dim = smith.valueWithHash(u32, 8),
                .vocab_size = smith.valueWithHash(u32, 9),
                .ctx_size = smith.valueWithHash(u32, 10),
                .rope_theta = @bitCast(smith.valueWithHash(u32, 11)),
                .n_params = n_params,
                .n_experts = smith.valueWithHash(u32, 12),
                .n_experts_used = smith.valueWithHash(u32, 13),
                .file_size_bytes = file_size,
                .load_ms = smith.valueWithHash(u64, 14),
                .warmup_ms = smith.valueWithHash(u64, 15),
            };
            const bpw = mi.bitsPerWeight();
            try std.testing.expect(std.math.isFinite(bpw) or bpw == 0);

            // ── GenStats.tokPerSec / prefillTokPerSec ──
            const gs = GenStats{
                .token_count = smith.valueWithHash(u32, 16),
                .gen_ms = smith.valueWithHash(u64, 17),
                .prefill_token_count = smith.valueWithHash(u32, 18),
                .prefill_ms = smith.valueWithHash(u64, 19),
            };
            const tps = gs.tokPerSec();
            try std.testing.expect(std.math.isFinite(tps) or tps == 0);
            const ptps = gs.prefillTokPerSec();
            try std.testing.expect(std.math.isFinite(ptps) or ptps == 0);

            // ── OutputMode enum ──
            const mode_idx = smith.valueWithHash(u8, 20) % 3;
            const mode: OutputMode = @fromBackingInt(@intCast(mode_idx));
            _ = mode;

            // ── FormattedSize struct ──
            const fmts = FormattedSize{ .val = @bitCast(smith.valueWithHash(u64, 21)), .unit = "MB" };
            _ = fmts;

            // ── Display.init ──
            const verbose = (smith.valueWithHash(u8, 22) & 1) != 0;
            // .json mode: printBanner/printStats are no-ops, the json printers write to fd 1
            const d = Display.init(.json, verbose);

            // ── Display.printBanner ──
            d.printBanner(mi);

            // ── Display.printBannerPlain (json mode = no-op for printBanner, call plain directly on a plain display) ──
            // Use a separate display to exercise printBannerPlain (writes to stderr, safe)
            const d_plain = Display.init(.plain, verbose);
            d_plain.printBannerPlain(mi);

            // ── Display.printBannerTty (writes to stderr, safe) ──
            const d_tty = Display.init(.tty, verbose);
            d_tty.printBannerTty(mi);

            // ── Display.printSystemInfo ──
            const bi = BackendInfo{};
            d.printSystemInfo(bi);
            d_plain.printSystemInfo(bi);

            // ── Display.printLoadInfo ──
            const li = LoadInfo{
                .n_tensors = smith.valueWithHash(u64, 23),
                .vocab_size = smith.valueWithHash(u32, 24),
                .eos_id = smith.valueWithHash(u32, 25),
                .bos_id = smith.valueWithHash(u32, 26),
                .n_eog = smith.valueWithHash(usize, 27),
                .init_ms = smith.valueWithHash(u64, 28),
            };
            d.printLoadInfo(li);
            d_plain.printLoadInfo(li);

            // ── Display.showPrefillStart ──
            const pfx_count = smith.valueWithHash(usize, 29);
            d.showPrefillStart(pfx_count);
            d_plain.showPrefillStart(pfx_count);

            // ── Display.clearPrefillProgress ──
            d.clearPrefillProgress();
            d_tty.clearPrefillProgress();
            d_plain.clearPrefillProgress();

            // ── Display.printStats ──
            d.printStats(gs);
            d_plain.printStats(gs);

            // ── Display.printStatsPlain ──
            d_plain.printStatsPlain(gs);

            // ── Display.printJsonPrompt ──
            d.printJsonPrompt(mi, "fuzz output", gs);

            // ── Display.printJsonModelInfo ──
            d.printJsonModelInfo(mi);

            // ── Display.printModelInfo ──
            d.printModelInfo(mi);
        }
    }.f, .{});
}
