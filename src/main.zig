//! CLI entry point for the Agave LLM inference engine.
//! Parses command-line arguments, loads a GGUF model or SafeTensors directory,
//! auto-detects the architecture, and runs interactive generation, one-shot prompts,
//! or an HTTP server.

const std = @import("std");
const Io = std.Io;
const build_options = @import("build_options");
const cli_mod = @import("cli.zig");
const backend_mod = @import("backend/backend.zig");
const format_mod = @import("format/format.zig");
const model_mod = @import("models/model.zig");
const spec_decode = @import("spec/spec_decode.zig");
const spec_caps = @import("spec/caps.zig");
const ngram_mod = @import("spec/ngram.zig");
const tok_mod = @import("tokenizer/tokenizer.zig");
const server = @import("server/server.zig");
const lora_mod = @import("lora.zig");
const display_mod = @import("display.zig");
const clispec = @import("clispec.zig");
const Display = display_mod.Display;
const chat_tmpl_mod = @import("chat_template.zig");
const ChatTemplate = chat_tmpl_mod.ChatTemplate;
const Message = chat_tmpl_mod.Message;
const arch_mod = @import("arch.zig");
const Arch = arch_mod.Arch;
const TokenizerKind = tok_mod.TokenizerKind;
const Recipe = @import("recipe.zig").Recipe;
const DirectionalSteering = @import("steering.zig").DirectionalSteering;
const ExpertCache = @import("expert_cache.zig").ExpertCache;

const Backend = backend_mod.Backend;
const BackendState = backend_mod.BackendState;
const BackendChoice = backend_mod.BackendChoice;
const TransportChoice = enum { auto, tcp, shm, nccl };
const ThreadPool = @import("thread_pool.zig").ThreadPool;
const Format = format_mod.Format;
const GGUFFile = format_mod.GGUFFile;
const SafeTensorsDir = format_mod.SafeTensorsDir;
const Model = model_mod.Model;
const ModelStorage = model_mod.ModelStorage;
const BpeTokenizer = @import("tokenizer/bpe.zig").BpeTokenizer;
const LineEditor = @import("readline.zig").LineEditor;
const KvQuantType = @import("ops/kv_quant.zig").KvQuantType;
const math_ops = @import("ops/math.zig");
const kv_evict = @import("ops/kv_evict.zig");
const grammar_mod = @import("grammar.zig");
const TieredKvCache = @import("kvcache/tiered.zig").TieredKvCache;
const pull = @import("pull.zig");
const config = @import("config.zig");
const image = @import("image.zig");
const sim_clock = @import("sim_clock.zig");

const stdout_file = Io.File.stdout();
const stderr_file = Io.File.stderr();
const stdin_file = Io.File.stdin();

/// Longest panic line composed before the process dies.
const panic_log_buf_size = 512;

/// Buffer for the panic line when the formatted message does not fit; the
/// request ID alone still names the request that took the process down.
const panic_log_fallback = "agave: panic\n";

/// Panic handler: name the request that was in flight on this thread, then hand
/// off to the default handler for the message and stack trace. A panic aborts
/// the process, so without the ID the access log holds a `req=<n>` line with no
/// `-> ...` completion line and nothing ties the crash to a request. The ID is
/// 0 outside a request (startup, shutdown, background workers).
fn logRequestPanic(msg: []const u8, ra: ?usize) noreturn {
    var buf: [panic_log_buf_size]u8 = undefined;
    const line = std.mem.print(&buf, "agave: panic req={d}: {s}\n", .{ server.currentRequestId(), msg }) catch panic_log_fallback;
    _ = std.posix.system.write(stderr_file.handle, line.ptr, line.len);
    std.debug.defaultPanic(msg, ra);
}

pub const panic = std.debug.FullPanic(logRequestPanic);

/// Last-resort base for extracted video frames when no env var resolves one.
const default_tmp_base = "/tmp";
/// Mode for the extracted-frame directory: owner-only, holding personal
/// data (video frames) for the run's duration.
const video_frame_dir_mode: std.posix.mode_t = 0o700;
/// Buffer size for composing the video frame directory path.
const tmp_path_buf_size = 256;

/// Resolve the base directory for extracted video frames, writing into `buf`.
///
/// Order matches `pull.hfCacheDir`: TMPDIR (an explicit operator choice) wins,
/// then config.cacheDir (absolute XDG_CACHE_HOME, else the platform cache
/// dir). The default is a disk-backed cache dir rather than `/tmp` because
/// `/tmp` is tmpfs on most Linux distributions, where a minute of frames at
/// 2fps would sit in RAM until the process exits.
/// Returns a slice of `buf` or a static string; the caller owns neither.
fn videoFrameBase(buf: []u8) []const u8 {
    return videoFrameBaseFor(buf, config.getenv("TMPDIR"));
}

/// TMPDIR resolution for `videoFrameBase`, split out so tests can pin the
/// absolute-only rule without mutating the process environment.
/// TMPDIR must be absolute, like XDG_CACHE_HOME: a relative value would
/// make frames track the process cwd, so it falls through to the cache
/// dir instead of silently winning.
fn videoFrameBaseFor(buf: []u8, tmpdir: ?[]const u8) []const u8 {
    if (tmpdir) |dir| {
        // Trim a trailing separator so the frame-dir join below cannot
        // double it; a copied value is required because `buf` may overlap.
        if (std.Io.Dir.path.isAbsolute(dir)) {
            const clean = config.trimTrailingSep(dir);
            if (clean.len <= buf.len) {
                @memcpy(buf[0..clean.len], clean);
                return buf[0..clean.len];
            }
            return dir;
        }
    }
    return config.cacheDir(buf) orelse default_tmp_base;
}

/// Monotonic milliseconds for interval math (model load, preload, prefill,
/// generation durations). Wall-clock reads would report negative or inflated
/// durations after an NTP step or manual clock change mid-run; same convention
/// as server.zig's interval clock.
fn milliTimestamp() i64 {
    return sim_clock.monoMilli();
}

/// Nanoseconds since epoch (wall clock): PRNG seed derivation under a
/// pinned clock, and process-unique tags where cross-process uniqueness
/// matters. Live seeds draw OS entropy instead (see `autoSeed`).
fn nanoTimestamp() i96 {
    return sim_clock.nanoNow();
}

/// Automatic `--seed` when the user omitted one.
///
/// OS entropy, not the wall clock: a wall-clock seed repeats exactly
/// after an NTP step backward revisits a nanosecond, and is guessable
/// across processes launched in the same instant. The effective seed is
/// printed (`[seed] ... (auto; pass --seed to reproduce)`), so a run
/// stays replayable by passing it back. Under `--sim-clock-ms` the
/// virtual value seeds alone, so one simulated timeline replays
/// byte-identically.
fn autoSeed() u64 {
    if (sim_clock.isOverridden()) {
        return @as(u64, @truncate(@as(u96, @bitCast(nanoTimestamp()))));
    }
    var buf: [8]u8 = undefined;
    g_io.random(&buf);
    return std.mem.readInt(u64, &buf, .little);
}

/// Elapsed microseconds between two `sim_clock.monoNano()` samples.
fn elapsedUs(t0_ns: i96, t1_ns: i96) i64 {
    return @intCast(@divTrunc(t1_ns - t0_ns, 1000));
}

/// Read all piped stdin into an allocated buffer.
fn readStdinAll(allocator: std.mem.Allocator, max_size: usize) ?[]const u8 {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator); // empty after toOwnedSlice
    var read_buf: [4096]u8 = undefined;
    while (true) {
        const n = std.posix.read(stdin_file.handle, &read_buf) catch |err| {
            eprint("Error: reading piped input failed after {d} bytes: {t}\n", .{ buf.items.len, err });
            failureExit();
        };
        if (n == 0) break;
        if (buf.items.len + n > max_size) {
            eprint("Error: piped input exceeds {d} MB limit\n", .{max_size / (1024 * 1024)});
            failureExit();
        }
        buf.appendSlice(allocator, read_buf[0..n]) catch {
            eprint("Error: out of memory reading piped input ({d} bytes read)\n", .{buf.items.len});
            failureExit();
        };
    }
    if (buf.items.len == 0) return null;
    return buf.toOwnedSlice(allocator) catch {
        eprint("Error: out of memory finalizing piped input ({d} bytes)\n", .{buf.items.len});
        failureExit();
    };
}

const version = display_mod.version;

// ── Generation constants ────────────────────────────────────────

/// Buffer for formatting print/eprint output.
const print_buf_size: usize = 8192;
/// Maximum token IDs buffered during generation.
const gen_ids_buf_size: usize = 4096;
/// Number of consecutive identical tokens before halting generation.
const repeat_halt_threshold: u32 = 6;
/// Batch size for TTY streaming (smaller = more responsive).
const tty_batch_size: u32 = 4;
/// Batch size for piped/file output (larger = fewer decode+write calls).
const pipe_batch_size: u32 = 32;
/// Maximum bytes to read from piped stdin as a prompt.
const max_stdin_prompt_size: usize = 1024 * 1024;
/// Default HTTP server port.
const default_port: u16 = 49453;
/// Default UDP port for tensor-parallel peer discovery.
const tp_discovery_port: u16 = 49454;
/// Default UDP port for pipeline-parallel peer discovery.
const pp_discovery_port: u16 = 49455;
/// Default TCP port for disaggregated prefill/decode transport.
const disagg_default_port: u16 = 49456;
/// Default maximum tokens to generate per request.
const default_max_tokens: u32 = 512;
/// Hard cap on `--max-tokens`. Equal to `gen_ids_buf_size`: the generation
/// buffer cannot hold more tokens than this, so a larger budget would hit
/// the `token_count >= gen_ids_buf.len` break silently. Rejecting at parse
/// time is cheaper than accepting a budget the engine will not honor.
const max_tokens_cap: u32 = 4096;
/// Default KV cache context size when user/recipe doesn't specify.
/// 4096 balances memory usage with practical conversation length.
const default_ctx_size: u32 = 4096;
/// Percent of the usable-memory budget that `--ctx-size auto` may spend on the
/// KV cache. The remainder covers the resident weights and runtime overhead.
const auto_ctx_kv_percent: usize = 80;
/// Auto ctx-size ceiling for a model that reports no native context length.
const auto_ctx_max_without_native: usize = 131072;
/// System memory above which --ssd-streaming mlocks the shared-expert and
/// router weights: at or below it, mlock costs more page cache than it saves.
const auto_pin_min_system_mem: usize = 64 * gib_bytes;
/// Experts per layer admitted to the LRU cache from --expert-profile-in.
const prepin_experts_per_layer: u32 = 8;
/// Experts per layer whose weights are mlocked from --expert-profile-in.
const mlock_experts_per_layer: u32 = 6;
/// Expert budget for a suffix-decoding fallback forward with no draft.
const suffix_fallback_expert_budget: u32 = 3;
/// Expert budget during suffix-decoding verification (MoE-Spec, arXiv 2602.16052).
const suffix_verify_expert_budget: u32 = 4;
/// History tokens the global n-gram pool matches against.
const ngram_pool_tail_len: usize = 10;
/// History tokens lookahead decoding matches its branches against.
const lookahead_context_len: usize = 8;
/// Rounds between verbose speculative-acceptance log lines.
const spec_log_interval_rounds: u32 = 10;
/// Per-token KV footprint above which the model metadata is treated as
/// degenerate rather than large, and the auto-fit falls back to the default
/// context. No real model comes close: this is 1 MiB of KV per token.
const max_kv_bytes_per_token: usize = 1 << 20;
/// Default prefill chunk size (tokens per batch).
const default_chunk_size: u32 = 512;
/// Milliseconds per second, used for tok/s calculations.
const ms_per_second: f32 = 1000.0;
/// Minimum prompt tokens before showing prefill progress indicator.
const prefill_progress_threshold: usize = 50;
/// Default free RAM estimate when platform detection is not implemented (16 GB).
const default_free_ram: usize = 16 * 1024 * 1024 * 1024;
/// Minimum pages between progress reports during model preloading.
const min_report_pages: usize = 256;
/// Default tiered KV cache SSD budget when unspecified (GB).
const default_ssd_budget_gb: usize = 10;
/// Bytes per GiB (2^30) for memory budget calculations.
const gib_bytes: usize = 1024 * 1024 * 1024;
/// Block size for tiered KV cache block allocation.
const tiered_kv_block_size: u16 = 16;
/// Number of KV tensors per position (key + value).
const kv_tensors_per_position: usize = 2;
/// Fraction of free RAM to allocate for KV cache (N=2 means 1/2 = 50%).
const ram_budget_divisor: usize = 2;
/// Buffer size for warmup progress bar formatting.
const warmup_buf_size: usize = 256;
const max_eog_ids = arch_mod.max_eog_ids;
/// Valid KV cache quantization type names (shared across all --kv-type* validation).
const kv_valid_types = "f32, f16, q8_0/q8, int8/i8, fp8/fp8_e4m3, nvfp4/fp4, nvfp4_ds_mla, turbo2/tq2, turbo3/tq3, turbo4/tq4, planar2/pq2, planar3/pq3, planar4/pq4, iso2/iq2, iso3/iq3, iso4/iq4, rotor2/rq2, rotor3/rq3, rotor4/rq4, turbo (preset: K=q8_0, V=turbo4)";

// ── Output control ──────────────────────────────────────────────

var g_color: bool = true;
var g_quiet: bool = false;
var g_tty: bool = true;
var g_debug: bool = false;
var g_verbose: bool = false;
var g_io: Io = undefined;
var init_args: std.process.Args = undefined;
var g_environ: *std.process.Environ.Map = undefined;

fn print(comptime fmt: []const u8, args: anytype) void {
    var buf: [print_buf_size]u8 = undefined;
    const text = std.mem.print(&buf, fmt, args) catch return;
    _ = std.posix.system.write(stdout_file.handle, text.ptr, text.len);
}

fn eprint(comptime fmt: []const u8, args: anytype) void {
    var buf: [print_buf_size]u8 = undefined;
    const text = std.mem.print(&buf, fmt, args) catch return;
    // Wipe controls from interpolated argv/env values (CWE-117), keeping
    // literal progress controls: a leading `\r` or `\x1b[K` erase prefix
    // and trailing `\n` line endings written by format literals.
    var head: usize = 0;
    if (text.len > 0 and text[0] == '\r') head = 1;
    var tail: usize = 0;
    while (tail < text.len - head and text[text.len - 1 - tail] == '\n') tail += 1;
    const body_end = text.len - tail;
    var clean_buf: [print_buf_size]u8 = undefined;
    @memcpy(clean_buf[0..head], text[0..head]);
    const avail = print_buf_size - head;
    const cap: usize = @min(display_mod.max_path_log_len, avail);
    var path_buf: [display_mod.max_path_log_len]u8 = undefined;
    const cleaned_full = display_mod.sanitizePathForLog(&path_buf, text[head..body_end]);
    const cleaned = cleaned_full[0..@min(cleaned_full.len, cap)];
    @memcpy(clean_buf[head..][0..cleaned.len], cleaned);
    const clean_len = cleaned.len;
    @memcpy(clean_buf[head + clean_len ..][0..tail], text[body_end..][0..tail]);
    _ = std.posix.system.write(stderr_file.handle, clean_buf[0 .. head + clean_len + tail].ptr, head + clean_len + tail);
}

/// Rank 1+ of a TP/PP pair still runs the decode loop (NCCL lockstep) but must
/// not write tokens; rank 0 is the only stdout owner.
fn emitGeneratedTokens(cli: *const CliArgs) bool {
    return cli.tp_rank == 0 or (cli.tp_degree <= 1 and cli.pp_degree <= 1);
}

/// True when two ranks share one generate loop over the pair transport.
/// Draft/sample RNG would desync the pair; greedy argmax keeps lockstep.
fn distributedLockstep(cli: *const CliArgs) bool {
    return cli.tp_degree > 1 or cli.pp_degree > 1;
}

/// Debug output. Only printed when --debug is active.
fn dbg(comptime fmt: []const u8, args: anytype) void {
    if (!g_debug) return;
    eprint("[dbg] " ++ fmt ++ "\n", args);
}

/// True when the effective seed must be printed. Auto-derived seeds are
/// always surfaced: they come from sim_clock and a failure is otherwise
/// unreplayable. Explicit `--seed` is already in argv, so it is echoed
/// only under --verbose.
fn shouldNoteSeed(seed_explicit: bool, verbose: bool) bool {
    return !seed_explicit or verbose;
}

/// Surface the effective sampling seed. When --seed is omitted the seed
/// derives from sim_clock, so echoing it is what makes a sampled run
/// replayable byte-for-byte.
fn noteSeed(cli: *const CliArgs) void {
    if (!shouldNoteSeed(cli.seed_explicit, g_verbose)) return;
    if (cli.seed_explicit) {
        eprint("[seed] {d}\n", .{cli.seed});
    } else {
        eprint("[seed] {d} (auto; pass --seed to reproduce)\n", .{cli.seed});
    }
}

/// Reject an unsupported `--color` value. Both the `--version` fast path and
/// the full parse call it so a bad mode fails the same way either way.
fn colorModeOrExit(mode: []const u8) void {
    if (isColorMode(mode)) return;
    eprint("Error: unknown --color value '{s}'\n", .{mode});
    eprint("  Valid options: auto, always, never\n", .{});
    usageExit();
}

/// True when `s` is one of the accepted `--color` modes.
fn isColorMode(s: []const u8) bool {
    return std.mem.eql(u8, s, "auto") or
        std.mem.eql(u8, s, "always") or
        std.mem.eql(u8, s, "never");
}

/// Parse a KV quantization type from an optional per-component override and
/// a shared --kv-type fallback. Exits on unrecognized values.
fn kvTypeOrExit(s: []const u8, flag_name: []const u8) KvQuantType {
    return KvQuantType.fromString(s) orelse {
        eprint("Error: unknown {s} value '{s}'\n", .{ flag_name, s });
        eprint("  Valid options: " ++ kv_valid_types ++ "\n", .{});
        usageExit();
    };
}

/// Detect free system RAM in bytes.
/// Delegates to backend_mod.detectAvailMem(); falls back to default_free_ram.
fn detectFreeRam() usize {
    const avail = backend_mod.detectAvailMem();
    return if (avail > 0) avail else default_free_ram;
}

/// Estimate bytes per single MoE expert (gate + up + down projections).
fn estimateExpertBytes(fmt: Format, n_experts: u32) usize {
    // Use layer 3 (first learned-routed layer) as representative
    const gate = fmt.getTensor("blk.3.ffn_gate_exps.weight") orelse return 0;
    const gate_total = gate.dataByteLen();
    const per_expert_gate = gate_total / @as(usize, n_experts);

    const up = fmt.getTensor("blk.3.ffn_up_exps.weight") orelse return per_expert_gate;
    const per_expert_up = up.dataByteLen() / @as(usize, n_experts);

    const down = fmt.getTensor("blk.3.ffn_down_exps.weight") orelse return per_expert_gate + per_expert_up;
    const per_expert_down = down.dataByteLen() / @as(usize, n_experts);

    return per_expert_gate + per_expert_up + per_expert_down;
}

/// Report a model dimension `--kv-tiers` cannot size its cache without.
/// Returns false so the caller can `return tieredMetaMissing(...)`.
fn tieredMetaMissing(comptime key: []const u8) bool {
    eprint("Error: --kv-tiers needs " ++ key ++ " in the model metadata\n", .{});
    return false;
}

/// Lowest token id diffusion noise samples: ids below are special tokens.
const diffusion_noise_min_token: u32 = 4;
/// Exclusive upper bound on diffusion noise token ids.
const diffusion_noise_max_token: u32 = 32000;

/// RAM held back from the expert page-cache estimate for the OS, KV, and scratch.
const ssd_cache_ram_overhead: usize = 8 * gib_bytes;
/// Smallest auto-sized expert cache.
const ssd_cache_min_auto_slots: u32 = 256;
/// Expert cache size when the expert tensors cannot be measured.
const ssd_cache_fallback_slots: u32 = 1024;

/// Expert cache slots for `--ssd-streaming`: `explicit` when given, else as
/// many (layer, expert) pairs as the page cache can keep warm in `total_ram`.
/// The cache tracks metadata only; expert weights stay in the mmap'd file.
fn ssdCacheSlots(explicit: ?u32, total_ram: usize, expert_bytes: usize) u32 {
    if (explicit) |n| return n;
    if (expert_bytes == 0) return ssd_cache_fallback_slots;
    // Total, not free, RAM: mmap pages are reclaimable.
    const page_cache = if (total_ram > ssd_cache_ram_overhead) total_ram - ssd_cache_ram_overhead else total_ram / 2;
    const capped = @min(page_cache / expert_bytes, ExpertCache.max_cache_slots);
    return @intCast(@max(capped, ssd_cache_min_auto_slots));
}

// ── Preload (fault-in mmap'd pages) ─────────────────────────────

/// Touch every page of a mmap'd region to fault it into RAM.
/// This eliminates page-fault stalls during inference by paying the I/O
/// cost upfront during model load. Uses madvise(SEQUENTIAL) to hint
/// kernel readahead, then switches to RANDOM after pages are resident.
fn preloadRegion(data: []align(std.heap.page_size_min) const u8) void {
    const MADV = std.posix.MADV;
    // Best-effort OS hint, failure is harmless
    std.posix.madvise(@alignCast(@constCast(data.ptr)), data.len, MADV.SEQUENTIAL) catch {};

    // Touch one byte per page to force all pages into RAM
    const page_size = std.heap.page_size_min;
    var offset: usize = 0;
    while (offset < data.len) : (offset += page_size) {
        _ = @as(*const volatile u8, @ptrCast(&data[offset])).*;
    }

    // Best-effort OS hint, failure is harmless
    std.posix.madvise(@alignCast(@constCast(data.ptr)), data.len, MADV.RANDOM) catch {};
}

/// Progress bar width for warmup display.
const warmup_bar_width: u32 = 30;

/// Preload all mmap'd model data into RAM with progress bar.
fn preloadModel(gguf: ?*GGUFFile, st: ?*SafeTensorsDir, quiet: bool, tty: bool, total_bytes: usize) u64 {
    const start = milliTimestamp();
    if (quiet or (gguf == null and st == null)) {
        // Still preload, just don't show progress
        if (gguf) |g| preloadRegion(g.mapped_data);
        if (st) |s| for (s.shard_data) |shard| preloadRegion(shard.data);
        return elapsedMs(start);
    }

    const fsize = display_mod.formatSize(total_bytes);

    if (tty) {
        // TTY: progress bar with percentage
        var loaded: usize = 0;
        if (gguf) |g| {
            preloadRegionProgress(g.mapped_data, &loaded, total_bytes, fsize);
        }
        if (st) |s| {
            for (s.shard_data) |shard| {
                preloadRegionProgress(shard.data, &loaded, total_bytes, fsize);
            }
        }
        eprint("\r\x1b[K", .{}); // clear progress line
    } else {
        // Non-TTY: simple start/done message
        eprint("loading {d:.1} {s}...", .{ fsize.val, fsize.unit });
        if (gguf) |g| preloadRegion(g.mapped_data);
        if (st) |s| for (s.shard_data) |shard| preloadRegion(shard.data);
        eprint(" done ({d}ms)\n", .{elapsedMs(start)});
    }
    return elapsedMs(start);
}

/// Touch every page with progress reporting. Updates `loaded` bytes counter
/// and prints a progress bar to stderr at ~1% intervals (at least min_report_pages apart).
fn preloadRegionProgress(data: []align(std.heap.page_size_min) const u8, loaded: *usize, total_bytes: usize, fsize: display_mod.FormattedSize) void {
    const MADV = std.posix.MADV;
    // Best-effort OS hint, failure is harmless
    std.posix.madvise(@alignCast(@constCast(data.ptr)), data.len, MADV.SEQUENTIAL) catch {};

    const page_size = std.heap.page_size_min;
    // Report progress every ~1% of total, but no more frequently than min_report_pages
    const report_interval = @max(total_bytes / 100, page_size * min_report_pages);
    var last_report: usize = loaded.*;
    var offset: usize = 0;
    while (offset < data.len) : (offset += page_size) {
        _ = @as(*const volatile u8, @ptrCast(&data[offset])).*;
        loaded.* += page_size;

        if (loaded.* - last_report >= report_interval or offset + page_size >= data.len) {
            last_report = loaded.*;
            const pct: u32 = if (total_bytes > 0) @intCast(@min(@as(u128, @intCast(loaded.*)) * 100 / @as(u128, @intCast(total_bytes)), 100)) else 100;
            const filled: u32 = @intCast(@min(@as(u64, pct) * warmup_bar_width / 100, warmup_bar_width));
            var buf: [warmup_buf_size]u8 = undefined;
            var pos: usize = 0;
            const append = struct {
                fn f(b: []u8, p: *usize, s: []const u8) void {
                    const n = @min(s.len, b.len - p.*);
                    @memcpy(b[p.*..][0..n], s[0..n]);
                    p.* += n;
                }
            }.f;
            if (g_color) {
                append(&buf, &pos, "\r\x1b[2m\xe2\x96\x90"); // CR + dim + ▐
            } else {
                append(&buf, &pos, "\r\xe2\x96\x90"); // CR + ▐
            }
            for (0..warmup_bar_width) |i| {
                if (i < filled) {
                    append(&buf, &pos, "\xe2\x96\x88"); // █
                } else {
                    append(&buf, &pos, "\xe2\x96\x91"); // ░
                }
            }
            append(&buf, &pos, "\xe2\x96\x8c "); // ▌ + space
            const text = if (g_color)
                std.mem.print(buf[pos..], "loading {d:.1} {s} ({d}%)\x1b[0m", .{ fsize.val, fsize.unit, pct }) catch ""
            else
                std.mem.print(buf[pos..], "loading {d:.1} {s} ({d}%)", .{ fsize.val, fsize.unit, pct }) catch "";
            pos += text.len;
            _ = std.posix.system.write(stderr_file.handle, buf[0..pos].ptr, pos);
        }
    }

    // Best-effort OS hint, failure is harmless
    std.posix.madvise(@alignCast(@constCast(data.ptr)), data.len, MADV.RANDOM) catch {};
}

// ── REPL help (shared between --help and /help) ─────────────────

const repl_help =
    \\  /clear, /reset      Clear conversation, line history, and KV cache (stay in chat)
    \\  /context, /ctx      Show context window usage (tokens used / max)
    \\  /system <text>      Set system prompt (clears conversation)
    \\  /system             Show current system prompt
    \\  /stats              Toggle generation stats
    \\  /verbose            Toggle technical details
    \\  /debug              Toggle debug logging
    \\  /model              Show model info
    \\  /help               Show this help
    \\  /quit, /exit, /q    Exit interactive mode
    \\  Ctrl+C              Cancel input (double-tap to quit)
    \\  Ctrl+D              Quit (on empty line)
    \\  Ctrl+L              Clear screen
    \\  Ctrl+R              Reverse search history
    \\  Up/Down             Navigate history
    \\
;

/// REPL slash commands and aliases, for "did you mean" on a mistyped command.
const repl_command_names = [_][]const u8{
    "/clear",   "/reset", "/context", "/ctx",  "/system", "/stats",
    "/verbose", "/debug", "/model",   "/help", "/quit",   "/exit",
    "/q",
};

/// Closest REPL command to `cmd`, or null when none is close. A prefix of a
/// longer command ("cont" for "/context") is the common truncation, so it
/// suggests directly; an edit distance over 2 never suggests, or unrelated
/// input ("xyz") reads as a typo of something. An exact command never
/// reaches this path, so it must not match itself.
fn suggestReplCommand(cmd: []const u8) ?[]const u8 {
    // Two characters or fewer ("/", "/m", "/x") cannot say which command was
    // meant: "/" prefixes them all and "/x" is one edit from "/q", so either
    // suggestion sends the reader to a command they did not ask for.
    if (cmd.len <= 2) return null;
    for (repl_command_names) |name| {
        if (std.mem.eql(u8, cmd, name)) continue;
        if (std.mem.startsWith(u8, name, cmd)) return name;
    }
    for (repl_command_names) |name| {
        if (closeMatch(cmd, name)) return name;
    }
    return null;
}

// ── CLI definition ───────────────────────────────────────────────

const cli_specs = [_]cli_mod.ArgSpec{
    // General
    .{ .long = "help", .short = 'h', .help = "Show this help message and exit." },
    .{ .long = "version", .short = 'v', .help = "Print version and exit." },
    .{ .long = "quiet", .short = 'q', .help = "Suppress banner and stats (raw output only)." },
    .{ .long = "color", .kind = .option, .help = "Color mode: auto, always, never [default: auto]." },
    .{ .long = "no-color", .help = "Disable colored output (same as --color=never)." },
    // Generation
    .{ .long = "max-tokens", .short = 'n', .kind = .option, .help = "Maximum tokens to generate [default: 512]." },
    .{ .long = "temperature", .short = 't', .kind = .option, .help = "Sampling temperature, 0 = greedy [default: 0]." },
    .{ .long = "top-p", .kind = .option, .help = "Nucleus sampling threshold [default: 1.0]." },
    .{ .long = "top-k", .kind = .option, .help = "Top-k sampling, 0 = disabled, max 1024 [default: 0]." },
    .{ .long = "min-p", .kind = .option, .help = "Min-p sampling threshold [default: 0]." },
    .{ .long = "repeat-penalty", .kind = .option, .help = "Repetition penalty [default: 1.0]." },
    .{ .long = "dry-multiplier", .kind = .option, .help = "DRY n-gram repetition penalty multiplier [default: 0]." },
    .{ .long = "dry-length", .kind = .option, .help = "DRY minimum n-gram length to penalize, 1..16 [default: 2]." },
    .{ .long = "xtc-probability", .kind = .option, .help = "XTC exclude-top-choices probability [default: 0]." },
    .{ .long = "xtc-threshold", .kind = .option, .help = "XTC probability threshold for exclusion [default: 0.1]." },
    .{ .long = "mirostat-mode", .kind = .option, .help = "Mirostat mode: 0=disabled, 2=Mirostat 2.0 [default: 0]." },
    .{ .long = "mirostat-tau", .kind = .option, .help = "Mirostat target entropy [default: 5.0]." },
    .{ .long = "mirostat-eta", .kind = .option, .help = "Mirostat learning rate [default: 0.1]." },
    .{ .long = "seed", .kind = .option, .help = "Random seed for sampling [default: random]." },
    .{ .long = "grammar", .kind = .option, .help = "GBNF grammar file for constrained decoding." },
    .{ .long = "grammar-string", .kind = .option, .help = "Inline GBNF grammar string." },
    .{ .long = "json-output", .help = "Constrain generation to valid JSON via grammar (not output format; see --json)." },
    .{ .long = "json-schema", .kind = .option, .help = "Inline JSON schema string (not a file) for constrained decoding (converts to GBNF grammar)." },
    .{ .long = "system", .kind = .option, .help = "System prompt for chat formatting." },
    // Backend & model
    .{ .long = "backend", .kind = .option, .help = "Compute backend: auto, cpu, metal, vulkan, cuda, rocm, webgpu [default: auto]." },
    .{ .long = "device", .kind = .option, .help = "GPU device index for CUDA/ROCm/Vulkan [default: 0]. Use --list-devices to see available." },
    .{ .long = "list-devices", .help = "List available compute devices and exit." },
    .{ .long = "disagg", .help = "Disaggregated inference: rank 0 prefills, sends KV to rank 1 for decode." },
    .{ .long = "tp", .kind = .option, .help = "Tensor parallelism degree [default: 1]." },
    .{ .long = "pp", .kind = .option, .help = "Pipeline parallelism stages [default: 1]." },
    .{ .long = "peers", .kind = .option, .help = "TP peer addresses for distributed inference (e.g. 192.168.0.212:9999)." },
    .{ .long = "peer-token", .kind = .option, .help = "Shared secret authenticating TP/PP/disagg peers over TCP (prefer AGAVE_PEER_TOKEN; at least 16 chars)." },
    .{ .long = "rank", .kind = .option, .help = "This node's rank for TP/PP/disagg [default: 0]." },
    .{ .long = "transport", .kind = .option, .help = "IPC transport: auto, tcp, shm, nccl [default: auto]." },
    .{ .long = "ctx-size", .kind = .option, .help = "Context window size; 0 = full, auto = fit to memory [default: 4096 or model limit, whichever is smaller]." },
    .{ .long = "allow-cpu-fallback", .help = "Accepted for compatibility; not implemented. GPU backends fail closed on missing kernels (the flag only warns)." },
    .{ .long = "mmap", .help = "Skip the eager page-in warmup; weights stay mmap'd either way." },
    .{ .long = "prefill-batch-size", .kind = .option, .help = "Prefill chunk size in tokens [default: 512]." },
    // KV cache
    .{ .long = "no-kv-cache", .help = "Disable KV cache allocation (prefill-only / embedding use cases). Prevents any decode-phase caching." },
    .{ .long = "kv-type", .kind = .option, .help = "KV cache quantization [default: f16]." },
    .{ .long = "kv-type-k", .kind = .option, .help = "KV cache key quantization (overrides --kv-type for keys)." },
    .{ .long = "kv-type-v", .kind = .option, .help = "KV cache value quantization (overrides --kv-type for values)." },
    .{ .long = "cache-type-k", .kind = .option, .help = "Alias for --kv-type-k." },
    .{ .long = "cache-type-v", .kind = .option, .help = "Alias for --kv-type-v." },
    .{ .long = "kv-tiers", .kind = .option, .help = "Enable tiered KV cache: vram+ram, vram+ram+ssd, unified-memory backends only [default: off]." },
    .{ .long = "kv-ram-budget", .kind = .option, .help = "RAM tier budget, integer GB, requires --kv-tiers [default: 50% of free RAM]." },
    .{ .long = "kv-ssd-path", .kind = .option, .help = "SSD tier file path, requires --kv-tiers with ssd." },
    .{ .long = "kv-ssd-budget", .kind = .option, .help = "SSD tier budget, integer GB, requires --kv-tiers with ssd [default: 10]." },
    .{ .long = "kv-eviction", .kind = .option, .help = "KV eviction policy: none, norm, tri [default: none]. Only Gemma 4 implements eviction; other architectures ignore it." },
    .{ .long = "kv-budget", .kind = .option, .help = "Max KV positions to keep during eviction [default: 80% of ctx-size]. Requires --kv-eviction on a Gemma 4 model." },
    // Server
    .{ .long = "serve", .short = 's', .help = "Start HTTP server (OpenAI + Anthropic API)." },
    .{ .long = "port", .short = 'p', .kind = .option, .help = "Server port [default: 49453]. Falls back to AGAVE_PORT." },
    .{ .long = "host", .kind = .option, .help = "Server bind address: IPv4, localhost, 0.0.0.0, or 0 [default: 127.0.0.1]. Falls back to AGAVE_HOST." },
    .{ .long = "api-key", .kind = .option, .help = "API key for server auth. Prefer AGAVE_API_KEY (avoids process-list exposure; env wins if both set)." },
    .{ .long = "sleep-after", .kind = .option, .help = "Enter sleep mode after N seconds of server inactivity (0 = disabled). Signals /health sleeping:true; wakes on next request." },
    .{ .long = "max-batch-size", .kind = .option, .help = "Max concurrent requests per scheduler cycle [default: 8]. Capped by how many KV sequences the model holds: Gemma 4 gives each request its own, architectures with a single cache still run one at a time." },
    .{ .long = "rate-limit-rpm", .kind = .option, .help = "Server max requests per minute (0 = unlimited). Enables token-bucket rate limiting when set with or without --rate-limit-tpm." },
    .{ .long = "rate-limit-tpm", .kind = .option, .help = "Server max prompt tokens per minute (0 = unlimited). Enables token-bucket rate limiting when set with or without --rate-limit-rpm." },
    .{ .long = "conv-store", .kind = .option, .help = "Path to persist web-UI conversations as JSON [default: <cache>/agave/conversations.json]." },
    .{ .long = "no-conv-store", .help = "Do not persist or restore web-UI conversations (in-memory only)." },
    // LoRA
    .{ .long = "lora", .kind = .option, .help = "Path to LoRA adapter GGUF file. Merged at load time into the base model weights." },
    // Multimodal
    .{ .long = "mmproj", .kind = .option, .help = "Path to vision projector GGUF (mmproj file)." },
    .{ .long = "image", .kind = .option, .help = "Path to image file for multimodal inference (PNG or PPM P6)." },
    .{ .long = "video", .kind = .option, .help = "Path to video file for multimodal inference. Extracts frames via ffmpeg and feeds them to the vision encoder. Use --video-fps to control sampling rate." },
    .{ .long = "video-fps", .kind = .option, .help = "Frames per second to sample from video (default: 1). Higher FPS = more visual tokens." },
    // Speculative decoding
    .{ .long = "draft-model", .kind = .option, .help = "Path to draft model for speculative decoding." },
    .{ .long = "mtp-model", .kind = .option, .help = "Path to MTP weight file (safetensors) for multi-token prediction speculative decoding." },
    .{ .long = "spec-tokens", .short = 'K', .kind = .option, .help = "Draft tokens per speculation round [default: 5]." },
    .{ .long = "tree-budget", .kind = .option, .help = "DDTree node budget [default: 64]." },
    .{ .long = "spec-mode", .kind = .option, .help = "Speculative mode: auto, none, standard, ddtree, self, ngram, suffix, lookahead, mtp, medusa, eagle, eagle3, mlp, pflash, dspark, dflash2, dflash [default: ddtree with --draft-model]." },
    .{ .long = "spec-token-map", .kind = .option, .help = "FR-Spec token frequency map file (one token ID per line). Restricts draft to high-frequency tokens for improved acceptance rate." },
    .{ .long = "draft-layers", .kind = .option, .help = "Layers for self-speculative draft [default: auto]." },
    .{ .long = "pflash-alpha", .kind = .option, .help = "PFlash block selection threshold (0.0-2.0) [default: 0.85]." },
    .{ .long = "pflash-block-size", .kind = .option, .help = "PFlash scoring block size in tokens [default: 64]." },
    .{ .long = "pflash-scorer", .kind = .option, .help = "Separate model for PFlash block importance scoring (defaults to --draft-model)." },
    // Diffusion generation
    .{ .long = "diffusion-steps", .kind = .option, .help = "Max denoising iterations for DiffusionGemma [default: 16]." },
    .{ .long = "diffusion-canvas", .kind = .option, .help = "Canvas size (tokens per generation block) for DiffusionGemma [default: 256]." },
    .{ .long = "diffusion-confidence", .kind = .option, .help = "Token acceptance confidence threshold for diffusion (0.0-1.0) [default: 0.5]." },
    // Diagnostics
    .{ .long = "verbose", .short = 'V', .help = "Show technical details (params, load times, EOG)." },
    .{ .long = "debug", .short = 'd', .help = "Enable debug logging (token IDs with top-2 logprobs, layer timing); implies --verbose." },
    .{ .long = "json", .help = "Output results as JSON (implies --quiet). Same as --output json." },
    .{ .long = "output", .short = 'o', .kind = .option, .help = "Output format: auto, text, or json [default: auto]. auto stays text when piped. Place it before the command." },
    .{ .long = "model-info", .help = "Print model metadata and exit (supports --json)." },
    .{ .long = "megakernel", .help = "Enable fused FFN megakernels (3→1 dispatch per layer)." },
    .{ .long = "profile", .help = "Profile per-op timing (halves throughput)." },
    .{ .long = "dir-steering-file", .kind = .option, .help = "Directional steering f32 vector file (n_layers × n_embd floats)." },
    .{ .long = "dir-steering-ffn", .kind = .option, .help = "Steering scale for FFN outputs [default: 1.0 when file provided]." },
    .{ .long = "dir-steering-attn", .kind = .option, .help = "Steering scale for attention outputs [default: 0]." },
    .{ .long = "benchmark", .help = "Run decode benchmark: prefill + decode, print stats (supports --json)." },
    // SSD expert streaming (MoE models)
    .{ .long = "ssd-streaming", .help = "Enable SSD expert streaming for large MoE models that don't fit in RAM/VRAM. Uses demand-paged LRU expert cache." },
    .{ .long = "vram-budget-policy", .kind = .option, .help = "Eviction order when the weight budget is full: mru (default) or lru. A dense model scans its layers cyclically, where lru evicts exactly what the next layer needs; lru suits skewed reuse such as routed MoE experts." },
    .{ .long = "vram-budget", .kind = .option, .help = "Cap GPU memory held by cached weights: GiB (e.g. 20, or 0.5), or 'auto' to size it from free VRAM. Weights beyond the cap are evicted according to --vram-budget-policy (default mru) and re-uploaded on demand, which is what lets a model larger than VRAM run [default: unlimited]." },
    .{ .long = "ssd-cache-slots", .kind = .option, .help = "Number of expert slots to keep resident in the SSD expert cache [default: sized from RAM, at least 256]. Higher = fewer SSD reads, more RAM." },
    .{ .long = "expert-profile-out", .kind = .option, .help = "Write expert activation profile JSON to this path after inference (for hotlist pre-pinning on future runs)." },
    .{ .long = "expert-profile-in", .kind = .option, .help = "Load expert activation profile JSON and pre-pin top experts into the SSD cache before inference starts." },
    // Deterministic replay
    .{ .long = "sim-clock-ms", .kind = .option, .help = "Pin every clock read to a virtual start time in epoch milliseconds, so a run replays from one value: measured durations read 0 and sleeps advance virtual time instead of blocking. Pair with --seed to replay a whole run [default: real clock]." },
    // Power throttling
    .{ .long = "power", .kind = .option, .help = "Target GPU utilisation percent (1-100). Inserts inter-layer sleeps to reduce heat and fan noise without changing outputs [default: 100 = no throttle]." },
    // Frontier benchmarking
    .{ .long = "frontier-bench", .help = "Frontier benchmark: snapshot KV at each context length in --frontier-ctx, report prefill+generation t/s per frontier." },
    .{ .long = "frontier-ctx", .kind = .option, .help = "Comma-separated context lengths for frontier benchmark, e.g. 1024,4096,16384 [default: 512,2048,8192]." },
};

/// Speculative decoding strategy. CLI aliases (e.g. `medusa` → `mtp`) normalize at
/// parse time so call sites never branch on synonym variants.
const SpecMode = spec_caps.SpecMode;

const CliArgs = struct {
    model_path: []const u8,
    prompt: ?[]const u8,
    serve: bool,
    port: u16,
    max_tokens: u32,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    min_p: f32,
    repeat_penalty: f32,
    dry_multiplier: f32 = 0,
    dry_length: u32 = 2,
    xtc_probability: f32 = 0,
    xtc_threshold: f32 = 0.1,
    mirostat_mode: u32 = 0,
    mirostat_tau: f32 = 5.0,
    mirostat_eta: f32 = 0.1,
    grammar_path: ?[]const u8,
    grammar_string: ?[]const u8,
    json_schema: ?[]const u8,
    json_output: bool,
    system_prompt: ?[]const u8,
    backend_choice: BackendChoice,
    device_id: u32,
    ctx_size: u32,
    /// --no-kv-cache: disable KV cache allocation (prefill-only / embedding mode).
    no_kv_cache: bool = false,
    kv_type_k: KvQuantType,
    kv_type_v: KvQuantType,
    /// Number of boundary layers (first N + last N) that use f16 for V cache
    /// instead of the configured kv_type_v. Protects attention quality at
    /// layer boundaries where compression is most harmful. 0 = disabled.
    kv_boundary_v: u32 = 0,
    seed: u64,
    /// True when --seed was given explicitly; false means clock-derived
    /// (sim_clock.nanoNow), so the effective seed must be surfaced for replay.
    seed_explicit: bool = false,
    // Tiered KV cache CLI options
    kv_tiers: ?[]const u8 = null,
    kv_ram_budget: ?u32 = null,
    kv_ssd_path: ?[]const u8 = null,
    kv_ssd_budget: ?u32 = null,
    kv_eviction: enum { none, norm, tri } = .none,
    kv_budget: u32 = 0,
    host: [4]u8 = .{ 127, 0, 0, 1 },
    api_key: ?[]const u8 = null,
    debug: bool,
    /// Dump DFlash2 speculation-round traces. Set from AGAVE_DF2_DEBUG=1 at parse
    /// time (not getenv in the generate loop).
    df2_debug: bool = false,
    json: bool,
    model_info: bool,
    benchmark: bool = false,
    profile: bool,
    use_mmap: bool,
    prefill_batch_size: u32,
    /// True when the user passed --prefill-batch-size, so the per-backend default defers to them.
    prefill_batch_size_explicit: bool = false,
    /// Path to LoRA adapter GGUF. Applied at load time (merged into base weights as F32).
    lora_path: ?[]const u8 = null,
    /// Path to vision projector GGUF (mmproj file) for multimodal inference.
    mmproj: ?[]const u8 = null,
    /// Path to image file (PNG or PPM P6) for multimodal inference.
    image: ?[]const u8 = null,
    /// Path to video file for multimodal inference (requires ffmpeg).
    video: ?[]const u8 = null,
    /// Frames per second to sample from video (default: 1).
    video_fps: f32 = 1.0,
    /// Enable fused megakernel for single-dispatch forward pass.
    megakernel: bool = false,
    /// Tensor parallelism degree (split weights across ranks).
    tp_degree: u32 = 1,
    tp_rank: u32 = 0,
    tp_peers: ?[]const u8 = null,
    /// Shared secret for TCP peer authentication (env `AGAVE_PEER_TOKEN` wins).
    peer_token: []const u8 = "",
    transport: TransportChoice = .auto,
    pp_degree: u32 = 1,
    disagg: bool = false,
    /// Sleep mode: enter sleep after N seconds of server inactivity (0 = disabled).
    sleep_after_s: u32 = 0,
    /// Maximum concurrent requests to batch together per scheduler cycle (default 8).
    max_batch_size: u32 = 8,
    /// Server rate limit: max requests per minute (0 = unlimited / disabled).
    rate_limit_rpm: u32 = 0,
    /// Server rate limit: max prompt tokens per minute (0 = unlimited / disabled).
    rate_limit_tpm: u32 = 0,
    /// Explicit conversation store path (null = default `<cache>/agave/conversations.json`, see `config.cacheDir`).
    conv_store_path: ?[]const u8 = null,
    /// Disable conversation persist/restore.
    no_conv_store: bool = false,
    // Speculative decoding
    draft_model_path: ?[]const u8 = null,
    /// Path to MTP weight file (safetensors) for multi-token prediction.
    mtp_model_path: ?[]const u8 = null,
    spec_tokens: u32 = 5,
    tree_budget: u32 = 64,
    spec_mode: SpecMode = .none,
    draft_layers: ?u32 = null,
    spec_token_map: ?[]const u8 = null,
    // PFlash speculative prefill
    pflash_alpha: f32 = 0.85,
    pflash_block_size: u32 = 64,
    /// Separate model for PFlash block scoring (optional; defaults to --draft-model).
    pflash_scorer_path: ?[]const u8 = null,
    // Directional steering
    dir_steering_file: ?[]const u8 = null,
    dir_steering_ffn: f32 = 0,
    dir_steering_attn: f32 = 0,
    // Diffusion generation (DiffusionGemma)
    /// Maximum denoising steps for block diffusion (default 16).
    diffusion_steps: u32 = 16,
    /// Number of tokens in the generation canvas per diffusion block (default 256).
    diffusion_canvas: u32 = 256,
    /// Confidence threshold: tokens above this probability are accepted (default 0.5).
    diffusion_confidence: f32 = 0.5,
    // SSD expert streaming
    /// Demand-paged LRU expert cache for large MoE models.
    ssd_streaming: bool = false,
    /// Expert slots to keep resident; null auto-sizes from RAM (ssdCacheSlots).
    ssd_cache_slots: ?u32 = null,
    /// Bytes of GPU memory cached weights may hold. 0 = unlimited (every weight
    /// stays resident once uploaded), which is correct whenever the model fits.
    /// `vram_budget_auto` derives it from the device's reported memory instead.
    vram_budget_bytes: usize = 0,
    vram_budget_auto: bool = false,
    /// Eviction order for the weight budget. See --vram-budget-policy.
    vram_budget_policy: backend_mod.WeightPolicy = .mru,
    /// Write expert activation profile JSON after inference.
    expert_profile_out: ?[]const u8 = null,
    /// Load expert profile JSON and pre-pin top experts before inference.
    expert_profile_in: ?[]const u8 = null,
    // Power throttling
    /// Target GPU utilisation percent (1-100). 100 = no throttle.
    power_pct: u32 = 100,
    // Frontier benchmarking
    /// Run frontier benchmark.
    frontier_bench: bool = false,
    /// Comma-separated context lengths for frontier benchmark.
    frontier_ctx: []const u8 = default_frontier_ctx,
    /// Tracks which CLI args the user explicitly set (so recipes don't override them).
    user_set: Recipe.Overrides = .{},
};

/// Subcommands that `agave help <topic>` documents, in the order the topic
/// list is printed. Keeps `agave help <topic>` and the "Available help topics"
/// line in `agave help <bad>` from drifting apart.
const help_topics = [_]struct { name: []const u8, usage: *const fn () void }{
    .{ .name = "pull", .usage = pull.printUsage },
    .{ .name = "calibrate", .usage = @import("calibrate.zig").printUsage },
    .{ .name = "update", .usage = @import("update.zig").printUsage },
    .{ .name = "schema", .usage = clispec.printSchemaUsage },
    .{ .name = "version", .usage = clispec.printVersionUsage },
};

/// Print the usage of the help topic named `sub`. Returns false when `sub` is
/// not a known topic.
fn helpTopicPrintUsage(sub: []const u8) bool {
    for (help_topics) |topic| {
        if (std.mem.eql(u8, sub, topic.name)) {
            topic.usage();
            return true;
        }
    }
    return false;
}

fn usageExit() noreturn {
    clispec.writeError(init_args, "usage", "invalid arguments");
    std.process.exit(2);
}

fn failureExit() noreturn {
    clispec.writeError(init_args, "failure", "command failed");
    std.process.exit(1);
}

fn outputSelectsJson(res: *const cli_mod.ParseResult) bool {
    if (res.option("output")) |raw| {
        // `-o=json`: the short-option parser keeps the `=`, clispec strips it.
        const value = if (raw.len > 0 and raw[0] == '=') raw[1..] else raw;
        if (!std.mem.eql(u8, value, "auto") and !std.mem.eql(u8, value, "text") and !std.mem.eql(u8, value, "json")) {
            eprint("agave: --output requires auto, text, or json\n", .{});
            eprint("Run 'agave --help' for more information.\n", .{});
            usageExit();
        }
        return std.mem.eql(u8, value, "json");
    }
    return res.flag("json");
}

/// Validate `--color` values in the prefix before the subcommand word.
/// `commandWord` skips `--color <mode>` so the subcommand is found, but
/// nothing downstream re-validates the prefix: `version` only checks
/// trailing args, and pull/calibrate/update parse their own argv. A bad
/// prefix mode (`--color bogus version`) therefore exited 0 where
/// `--color bogus --version` exits 2. Scans tokens up to the first bare
/// word (the command), consuming `--color`/`-o` values the same way
/// `clispec.scan` does.
fn validatePrefixColor() void {
    var iter = init_args.iterate();
    _ = iter.next();
    while (iter.next()) |arg| {
        if (std.mem.eql(u8, arg, "--")) return;
        if (std.mem.eql(u8, arg, "--color")) {
            const val = iter.next() orelse return;
            colorModeOrExit(val);
            continue;
        }
        if (std.mem.startsWith(u8, arg, "--color=")) {
            colorModeOrExit(arg["--color=".len..]);
            continue;
        }
        if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output")) {
            _ = iter.next();
            continue;
        }
        if (arg.len > 0 and arg[0] != '-') return;
    }
}

/// Check if the first positional arg is a subcommand (e.g. "pull").
/// Returns true if a subcommand was handled (caller should return).
fn checkSubcommand(allocator: std.mem.Allocator) bool {
    if (clispec.badOutput(init_args)) |msg| {
        eprint("{s}\n", .{msg});
        eprint("Run 'agave --help' for more information.\n", .{});
        usageExit();
    }
    if (clispec.hasColorConflict(init_args)) {
        eprint("Error: conflicting --color and --no-color; use only one\n", .{});
        eprint("Run 'agave --help' for more information.\n", .{});
        usageExit();
    }
    validatePrefixColor();
    const first = clispec.commandWord(init_args) orelse return false;
    if (std.mem.eql(u8, first, "schema")) {
        const code = clispec.schemaMain(init_args);
        if (code == 2) usageExit();
        if (code != 0) failureExit();
        return true;
    }
    if (std.mem.eql(u8, first, "version")) {
        // `version` takes no arguments after the output-format flags that
        // precede it (`-o json`, `--json`, `--color`, `--no-color`).
        // Reject trailing words/flags like pull/update/schema do, instead
        // of silently printing the version for `version --bogus`.
        // `--help`/`-h`/`help` prints version usage (exit 0), like every
        // sibling subcommand; the error hint below points at `version
        // --help`, so that spelling must work.
        var ver_iter = init_args.iterate();
        clispec.skipThrough(&ver_iter, "version");
        var past_dashdash = false;
        while (ver_iter.next()) |extra| {
            if (past_dashdash) {
                eprint("Error: unexpected argument '{s}'\n", .{extra});
                eprint("Run 'agave version --help' for more information.\n", .{});
                usageExit();
            }
            if (std.mem.eql(u8, extra, "--help") or std.mem.eql(u8, extra, "-h") or std.mem.eql(u8, extra, "help")) {
                clispec.printVersionUsage();
                return true;
            }
            if (std.mem.eql(u8, extra, "--output") or std.mem.eql(u8, extra, "-o")) {
                const val = ver_iter.next() orelse {
                    eprint("agave: --output requires auto, text, or json\n", .{});
                    eprint("Run 'agave --help' for more information.\n", .{});
                    usageExit();
                };
                const v = if (val.len > 0 and val[0] == '=') val[1..] else val;
                if (!std.mem.eql(u8, v, "auto") and !std.mem.eql(u8, v, "text") and !std.mem.eql(u8, v, "json")) {
                    eprint("agave: --output requires auto, text, or json\n", .{});
                    eprint("Run 'agave --help' for more information.\n", .{});
                    usageExit();
                }
                continue;
            }
            if (std.mem.startsWith(u8, extra, "--output=")) {
                const v = extra["--output=".len..];
                if (!std.mem.eql(u8, v, "auto") and !std.mem.eql(u8, v, "text") and !std.mem.eql(u8, v, "json")) {
                    eprint("agave: --output requires auto, text, or json\n", .{});
                    eprint("Run 'agave --help' for more information.\n", .{});
                    usageExit();
                }
                continue;
            }
            if (extra.len > 2 and extra[0] == '-' and extra[1] == 'o') {
                var v = extra[2..];
                if (v.len > 0 and v[0] == '=') v = v[1..];
                if (!std.mem.eql(u8, v, "auto") and !std.mem.eql(u8, v, "text") and !std.mem.eql(u8, v, "json")) {
                    eprint("agave: --output requires auto, text, or json\n", .{});
                    eprint("Run 'agave --help' for more information.\n", .{});
                    usageExit();
                }
                continue;
            }
            if (std.mem.eql(u8, extra, "--")) {
                past_dashdash = true;
                continue;
            }
            if (std.mem.eql(u8, extra, "--json") or std.mem.eql(u8, extra, "--no-color")) {
                continue;
            }
            if (std.mem.eql(u8, extra, "--color")) {
                const val = ver_iter.next() orelse {
                    eprint("Error: --color requires a value\n", .{});
                    eprint("Run 'agave --help' for more information.\n", .{});
                    usageExit();
                };
                colorModeOrExit(val);
                continue;
            }
            if (std.mem.startsWith(u8, extra, "--color=")) {
                colorModeOrExit(extra["--color=".len..]);
                continue;
            }
            eprint("Error: unexpected argument '{s}'\n", .{extra});
            eprint("Run 'agave version --help' for more information.\n", .{});
            usageExit();
        }
        clispec.printVersionCommand(init_args);
        return true;
    }
    if (std.mem.eql(u8, first, "--version") or std.mem.eql(u8, first, "-v")) {
        // Let parseCli validate the whole argv (unknown options, bad
        // --color/--output values) before printing. commandWord returned
        // the version flag itself, so fall through by returning false;
        // parseCli's --version branch then runs the same checks.
        return false;
    }
    if (std.mem.eql(u8, first, "pull")) {
        const exit_code = pull.run(allocator, init_args, g_io);
        if (exit_code == 2) usageExit();
        if (exit_code != 0) failureExit();
        return true;
    }
    if (std.mem.eql(u8, first, "calibrate")) {
        const calibrate = @import("calibrate.zig");
        const exit_code = calibrate.run(allocator, init_args, g_io);
        if (exit_code == 2) usageExit();
        if (exit_code != 0) failureExit();
        return true;
    }
    if (std.mem.eql(u8, first, "update")) {
        const update = @import("update.zig");
        const exit_code = update.run(allocator, init_args, g_io);
        if (exit_code == 2) usageExit();
        if (exit_code != 0) failureExit();
        return true;
    }
    // Support `agave help [subcommand]` (git convention)
    if (std.mem.eql(u8, first, "help")) {
        var args_iter = init_args.iterate();
        clispec.skipThrough(&args_iter, "help");
        const sub = args_iter.next() orelse {
            printUsage();
            return true;
        };
        // Reject extra args before printing usage, so stdout stays clean
        // on the error path (mirrors pull/update/schema errors).
        var is_topic = false;
        for (help_topics) |topic| {
            if (std.mem.eql(u8, sub, topic.name)) is_topic = true;
        }
        if (is_topic) {
            if (args_iter.next()) |extra| {
                eprint("Error: unexpected argument '{s}'\n", .{extra});
                eprint("Run 'agave --help' for more information.\n", .{});
                usageExit();
            }
            _ = helpTopicPrintUsage(sub);
            return true;
        }
        // Handle flags and self-referential "help help" gracefully
        if (std.mem.eql(u8, sub, "help") or
            std.mem.eql(u8, sub, "--help") or
            std.mem.eql(u8, sub, "-h"))
        {
            printUsage();
            return true;
        }
        if (std.mem.eql(u8, sub, "--version") or std.mem.eql(u8, sub, "-v")) {
            // `help --version extra` behaves like `version extra`.
            if (args_iter.next()) |extra| {
                eprint("Error: unexpected argument '{s}'\n", .{extra});
                eprint("Run 'agave help --help' for more information.\n", .{});
                usageExit();
            }
            if (clispec.versionMain(init_args) == 2) usageExit();
            return true;
        }
        eprint("Error: no help available for '{s}'\n", .{sub});
        for (help_topics) |topic| {
            if (closeMatch(sub, topic.name)) {
                eprint("  Did you mean 'agave help {s}'?\n", .{topic.name});
                break;
            }
        }
        eprint("Available help topics: ", .{});
        for (help_topics, 0..) |topic, i| {
            if (i > 0) eprint(", ", .{});
            eprint("{s}", .{topic.name});
        }
        eprint("\n", .{});
        eprint("Run 'agave --help' for more information.\n", .{});
        usageExit();
    }
    return false;
}

/// Parses command-line arguments into a `CliArgs` struct, returning `null` on `--help`/`--version` or invalid input.
fn parseCli(allocator: std.mem.Allocator) ?CliArgs {
    var res = cli_mod.parse(allocator, init_args, &cli_specs) catch {
        eprint("Error: out of memory parsing arguments\n", .{});
        failureExit();
    };
    defer res.deinit();

    // Validate --color before --help/--version short-circuit, so a bad mode
    // fails the same way (`--color bogus --help` must not exit 0).
    if (res.option("color")) |cm| colorModeOrExit(cm);

    // Reject unknown options / boolean-flag values before --help/--version
    // short-circuit, so `agave --bogus --help` exits 2 instead of printing
    // help to stdout with exit 0 (same order pull/calibrate use). Known
    // flags with --help/--version (e.g. `--quiet --help`, `-qv`) still work.
    if (res.flag("help") or res.flag("version")) {
        if (res.option("color") != null and res.flag("no-color")) {
            eprint("Error: conflicting --color and --no-color; use only one\n", .{});
            eprint("Run 'agave --help' for more information.\n", .{});
            usageExit();
        }
        if (res.option("output")) |raw| {
            const value = if (raw.len > 0 and raw[0] == '=') raw[1..] else raw;
            if (!std.mem.eql(u8, value, "auto") and !std.mem.eql(u8, value, "text") and !std.mem.eql(u8, value, "json")) {
                eprint("agave: --output requires auto, text, or json\n", .{});
                eprint("Run 'agave --help' for more information.\n", .{});
                usageExit();
            }
        }
        if (res.missing_value != null and std.mem.eql(u8, res.missing_value.?, "output")) {
            eprint("agave: --output requires auto, text, or json\n", .{});
            eprint("Run 'agave --help' for more information.\n", .{});
            usageExit();
        }
        rejectEqualsOnFlag(&res);
        rejectUnknownOptions(&res);
        rejectUnknownShortPositionals(&res);
    }

    if (res.flag("help")) {
        printUsage();
        return null;
    }

    if (res.flag("version")) {
        // Like `version extra` and `--list-devices extra`: a stray positional
        // is a usage error, not silently dropped with exit 0 on stdout.
        if (res.positionals.items.len > 0) {
            eprint("Error: unexpected argument '{s}'\n", .{res.positionals.items[0]});
            eprint("Run 'agave --help' for more information.\n", .{});
            usageExit();
        }
        if (outputSelectsJson(&res)) {
            clispec.printVersionCommand(init_args);
            return null;
        }
        const decorate = blk: {
            if (res.flag("no-color")) break :blk false;
            if (res.option("color")) |cm| {
                colorModeOrExit(cm);
                if (std.mem.eql(u8, cm, "never")) break :blk false;
                if (std.mem.eql(u8, cm, "always")) break :blk true;
            }
            break :blk display_mod.versionDecorate(
                stdout_file.isTty(g_io) catch false,
                g_environ.get("TERM"),
                g_environ.get("NO_COLOR"),
            );
        };
        display_mod.printVersionWith(decorate);
        return null;
    }

    // Error on options that appeared at end of args without a value
    if (res.missing_value) |name| {
        eprint("Error: --{s} requires a value\n", .{name});
        eprint("Run 'agave --help' for more information.\n", .{});
        usageExit();
    }

    // Reject --flag=value on boolean flags (parser stores them in options).
    rejectEqualsOnFlag(&res);

    // Reject unknown flags (catches typos like --temeprature); matches pull/calibrate.
    rejectUnknownOptions(&res);

    // Reject when a known flag was consumed as another option's value.
    // Example: `--system --serve` sets system prompt to "--serve" and loses --serve.
    rejectFlagAsValue(&res);

    // Reject unknown short options that the parser treated as positionals (e.g. -z, -qv).
    // Letter-only forms only so numeric prompts like "-5" still work. Use -- for odd paths.
    rejectUnknownShortPositionals(&res);

    // Pin the clock before anything reads it, so a pinned run is virtual from
    // the first log line and every later duration comes from the same timeline.
    applySimClockOverride(res.option("sim-clock-ms"));

    // Auto-detect TTY: disable color when stdout is not a terminal
    g_tty = stdout_file.isTty(g_io) catch false;
    g_color = blk: {
        // Conflicting pair: require a single explicit choice.
        if (res.option("color") != null and res.flag("no-color")) {
            eprint("Error: conflicting --color and --no-color; use only one\n", .{});
            eprint("Run 'agave --help' for more information.\n", .{});
            usageExit();
        }
        // --color=always|never|auto takes precedence
        if (res.option("color")) |cm| {
            colorModeOrExit(cm);
            if (std.mem.eql(u8, cm, "always")) break :blk true;
            if (std.mem.eql(u8, cm, "never")) break :blk false;
        }
        // --no-color flag
        if (res.flag("no-color")) break :blk false;
        // NO_COLOR env var (https://no-color.org): present and non-empty
        if (display_mod.noColorValue(g_environ.get("NO_COLOR"))) break :blk false;
        // TERM=dumb: no ANSI / TTY decorations even when stdout is a TTY
        if (display_mod.termIsDumbValue(g_environ.get("TERM"))) break :blk false;
        // Auto: color only on TTY
        break :blk g_tty;
    };
    g_quiet = res.flag("quiet");
    g_debug = res.flag("debug");
    g_verbose = res.flag("verbose") or g_debug;

    const json_mode = outputSelectsJson(&res);
    if (json_mode) {
        g_quiet = true;
    }

    // --list-devices: enumerate and print available compute devices.
    // Takes no positional: `agave --list-devices model.gguf` must not
    // silently drop the model and exit 0 like `version extra` would.
    if (res.flag("list-devices")) {
        if (res.positionals.items.len > 0) {
            eprint("Error: unexpected argument '{s}'\n", .{res.positionals.items[0]});
            eprint("Run 'agave --help' for more information.\n", .{});
            usageExit();
        }
        const discovery = @import("devices/discovery.zig");
        const device_list = discovery.enumerate();
        if (json_mode) {
            discovery.printDeviceJson(&device_list);
        } else {
            discovery.printDeviceTable(&device_list);
        }
        return null;
    }

    const n_positionals = res.positionals.items.len;

    const backend_choice: BackendChoice = blk: {
        const be_str = res.option("backend") orelse "auto";
        break :blk std.meta.stringToEnum(BackendChoice, be_str) orelse {
            eprint("Error: unknown backend '{s}'\n", .{be_str});
            eprint("  Valid options: auto, cpu, metal, vulkan, cuda, rocm, webgpu\n", .{});
            usageExit();
        };
    };
    const device_id: u32 = if (res.option("device")) |d| std.fmt.parseInt(u32, d, 10) catch {
        eprint("Error: invalid value for --device: '{s}' is not a valid integer\n", .{d});
        usageExit();
    } else 0;

    const temperature = parseF32(res.option("temperature"), "temperature") orelse 0.0;
    const top_p = parseF32(res.option("top-p"), "top-p") orelse 1.0;
    const repeat_penalty = parseF32(res.option("repeat-penalty"), "repeat-penalty") orelse 1.0;
    const grammar_path = res.option("grammar");
    const grammar_string = res.option("grammar-string");
    const json_schema = res.option("json-schema");

    // Validate sampling parameter ranges
    if (temperature < 0) {
        eprint("Error: --temperature must be >= 0 (got {d:.2})\n", .{temperature});
        usageExit();
    }
    if (top_p <= 0 or top_p > 1.0) {
        eprint("Error: --top-p must be in (0, 1.0] (got {d:.2})\n", .{top_p});
        usageExit();
    }
    if (repeat_penalty <= 0) {
        eprint("Error: --repeat-penalty must be > 0 (got {d:.2})\n", .{repeat_penalty});
        usageExit();
    }
    const min_p = parseF32(res.option("min-p"), "min-p") orelse 0.0;
    if (min_p < 0 or min_p > 1.0) {
        eprint("Error: --min-p must be in [0, 1.0] (got {d:.2})\n", .{min_p});
        usageExit();
    }
    const dry_multiplier = parseF32(res.option("dry-multiplier"), "dry-multiplier") orelse 0;
    if (dry_multiplier < 0) {
        eprint("Error: --dry-multiplier must be >= 0 (got {d:.2})\n", .{dry_multiplier});
        usageExit();
    }
    const xtc_probability = parseF32(res.option("xtc-probability"), "xtc-probability") orelse 0;
    if (xtc_probability < 0 or xtc_probability > 1.0) {
        eprint("Error: --xtc-probability must be in [0, 1.0] (got {d:.2})\n", .{xtc_probability});
        usageExit();
    }
    const xtc_threshold = parseF32(res.option("xtc-threshold"), "xtc-threshold") orelse 0.1;
    if (xtc_threshold < 0 or xtc_threshold > 1.0) {
        eprint("Error: --xtc-threshold must be in [0, 1.0] (got {d:.2})\n", .{xtc_threshold});
        usageExit();
    }
    const mirostat_tau = parseF32(res.option("mirostat-tau"), "mirostat-tau") orelse 5.0;
    if (mirostat_tau <= 0) {
        eprint("Error: --mirostat-tau must be > 0 (got {d:.2})\n", .{mirostat_tau});
        usageExit();
    }
    const mirostat_eta = parseF32(res.option("mirostat-eta"), "mirostat-eta") orelse 0.1;
    if (mirostat_eta <= 0) {
        eprint("Error: --mirostat-eta must be > 0 (got {d:.2})\n", .{mirostat_eta});
        usageExit();
    }

    // Validate --kv-tiers value (mutable copy needed for "off" → null conversion)
    var kv_tiers_val = res.option("kv-tiers");
    if (kv_tiers_val) |tiers_str| {
        if (std.mem.eql(u8, tiers_str, "off")) {
            // "off" is the documented default, treat as if the flag was not passed
            kv_tiers_val = null;
        } else if (!std.mem.eql(u8, tiers_str, "vram+ram") and !std.mem.eql(u8, tiers_str, "vram+ram+ssd")) {
            eprint("Error: unknown --kv-tiers value '{s}'\n", .{tiers_str});
            eprint("  Valid options: off, vram+ram, vram+ram+ssd\n", .{});
            usageExit();
        }
    }

    // Warn about KV tier flags that have no effect without --kv-tiers
    if (kv_tiers_val == null) {
        if (res.option("kv-ram-budget") != null)
            eprint("Warning: --kv-ram-budget has no effect without --kv-tiers\n", .{});
        if (res.option("kv-ssd-budget") != null)
            eprint("Warning: --kv-ssd-budget has no effect without --kv-tiers\n", .{});
        if (res.option("kv-ssd-path") != null)
            eprint("Warning: --kv-ssd-path has no effect without --kv-tiers\n", .{});
    } else if (kv_tiers_val) |tiers_str| {
        // Warn about SSD flags when --kv-tiers doesn't include ssd
        if (std.mem.find(u8, tiers_str, "ssd") == null) {
            if (res.option("kv-ssd-path") != null)
                eprint("Warning: --kv-ssd-path has no effect without ssd in --kv-tiers\n", .{});
            if (res.option("kv-ssd-budget") != null)
                eprint("Warning: --kv-ssd-budget has no effect without ssd in --kv-tiers\n", .{});
        }
    }

    // Validate --kv-eviction value
    if (res.option("kv-eviction")) |ev_str| {
        if (!std.mem.eql(u8, ev_str, "none") and !std.mem.eql(u8, ev_str, "norm") and !std.mem.eql(u8, ev_str, "tri")) {
            eprint("Error: unknown --kv-eviction value '{s}'\n", .{ev_str});
            eprint("  Valid options: none, norm, tri\n", .{});
            usageExit();
        }
    }

    // Warn about --kv-budget without --kv-eviction
    if (res.option("kv-budget") != null) {
        const has_eviction = if (res.option("kv-eviction")) |e| (!std.mem.eql(u8, e, "none")) else false;
        if (!has_eviction)
            eprint("Warning: --kv-budget has no effect without --kv-eviction\n", .{});
    }

    // Warn about --kv-type having no effect when both per-component types are set
    if (res.option("kv-type") != null) {
        const has_k = res.option("kv-type-k") != null or res.option("cache-type-k") != null;
        const has_v = res.option("kv-type-v") != null or res.option("cache-type-v") != null;
        if (has_k and has_v)
            eprint("Warning: --kv-type has no effect when both --kv-type-k and --kv-type-v are set\n", .{});
    }

    // Validate max-tokens
    if (parseU32(res.option("max-tokens"), "max-tokens")) |mt| {
        if (mt == 0 or mt > max_tokens_cap) {
            eprint("Error: --max-tokens must be between 1 and {d}\n", .{max_tokens_cap});
            usageExit();
        }
    }

    // Validate prefill batch size
    if (parseU32(res.option("prefill-batch-size"), "prefill-batch-size")) |pbs| {
        if (pbs == 0) {
            eprint("Error: --prefill-batch-size must be >= 1\n", .{});
            usageExit();
        }
    }

    // Validate mirostat-mode (only 0 and 2 are supported)
    if (parseU32(res.option("mirostat-mode"), "mirostat-mode")) |mm| {
        if (mm != 0 and mm != 2) {
            eprint("Error: --mirostat-mode must be 0 (disabled) or 2 (Mirostat 2.0), got {d}\n", .{mm});
            usageExit();
        }
    }

    // Validate DRY minimum n-gram length (0 would match everything)
    if (parseU32(res.option("dry-length"), "dry-length")) |dl| {
        if (dl == 0 or dl > math_ops.max_dry_length) {
            eprint("Error: --dry-length must be 1..{d}\n", .{math_ops.max_dry_length});
            usageExit();
        }
    }
    if (parseU32(res.option("top-k"), "top-k")) |k| {
        if (k > math_ops.max_top_k) {
            eprint("Error: --top-k must be 0..{d}\n", .{math_ops.max_top_k});
            usageExit();
        }
    }

    // Validate parallelism degrees (must be >= 1)
    if (parseU32(res.option("tp"), "tp")) |tp| {
        if (tp == 0) {
            eprint("Error: --tp must be >= 1\n", .{});
            usageExit();
        }
        // Transport is a fixed rank-0 ↔ rank-1 pair (NCCL unique-id exchange,
        // shm names, tcp_fds[0]). Same cap as --pp.
        if (tp > 2) {
            eprint("Error: --tp > 2 is not supported yet (transport is a 2-rank pair only)\n", .{});
            eprint("  Use --tp 2 with --transport nccl (CUDA) or tcp/shm, or run a single rank.\n", .{});
            usageExit();
        }
    }
    if (parseU32(res.option("pp"), "pp")) |pp| {
        if (pp == 0) {
            eprint("Error: --pp must be >= 1\n", .{});
            usageExit();
        }
        // Transport is a fixed rank-0 ↔ rank-1 pair (shm names, tcp_fds[0],
        // sendBuf peer). Multi-stage rings are not implemented yet.
        if (pp > 2) {
            eprint("Error: --pp > 2 is not supported yet (transport is a 2-rank pair only)\n", .{});
            eprint("  Use --pp 2, or run a single stage (--pp 1).\n", .{});
            usageExit();
        }
    }
    {
        const tp = parseU32(res.option("tp"), "tp") orelse 1;
        const pp = parseU32(res.option("pp"), "pp") orelse 1;
        if ((tp > 1 or pp > 1) and temperature > 0) {
            eprint("Warning: --temperature ignored with --tp/--pp (greedy lockstep)\n", .{});
        }
    }
    if (parseU32(res.option("rank"), "rank")) |rank| {
        const pp = parseU32(res.option("pp"), "pp") orelse 1;
        const tp = parseU32(res.option("tp"), "tp") orelse 1;
        const world = @max(pp, tp);
        // Single-rank (world 1) admits only rank 0: `--rank 1` with no
        // --tp/--pp must not silently run as rank 0.
        if (rank >= world) {
            eprint("Error: --rank {d} is out of range for world size {d} (valid: 0..{d})\n", .{ rank, world, world - 1 });
            usageExit();
        }
    }

    // Validate speculative decoding parameters
    if (parseU32(res.option("spec-tokens"), "spec-tokens")) |st| {
        if (st == 0) {
            eprint("Error: --spec-tokens must be >= 1\n", .{});
            usageExit();
        }
    }
    if (parseU32(res.option("tree-budget"), "tree-budget")) |tb| {
        if (tb == 0) {
            eprint("Error: --tree-budget must be >= 1\n", .{});
            usageExit();
        }
    }

    // Validate port range (1-65535, u16 parse already enforces upper bound).
    // CLI --port wins over AGAVE_PORT. Empty AGAVE_PORT is unset (Compose `${VAR:-}`).
    // Without --serve the port is never used: a stale or mistyped AGAVE_PORT
    // in a sourced environment must not kill one-shot inference that only
    // warns "has no effect without --serve" below.
    const port_cli = res.option("port");
    const port_env = config.nonemptyEnv(g_environ.get("AGAVE_PORT"));
    const port_raw = if (res.flag("serve")) port_cli orelse port_env else port_cli;
    const port_label: []const u8 = if (port_cli != null) "--port" else "AGAVE_PORT";
    const parsed_port: u16 = blk: {
        const p = parseUintLabel(u16, port_raw, port_label) orelse break :blk default_port;
        if (p == 0) {
            eprint("Error: {s} must be in range 1-65535\n", .{port_label});
            usageExit();
        }
        if (config.isReservedDistributedPort(p)) {
            eprint("Error: {s} {d} is reserved for distributed inference (TP discovery 49454, PP discovery 49455, disagg transport 49456)\n", .{ port_label, p });
            eprint("  Pick a different --port (default 49453) or unset AGAVE_PORT.\n", .{});
            usageExit();
        }
        break :blk p;
    };

    // Debug-flag warnings already ran in `main` before subcommand dispatch;
    // `parseCli` runs after, so a second pass would double-print.

    // Validate max-batch-size (0 would silently fall back inside the server)
    if (parseU32(res.option("max-batch-size"), "max-batch-size")) |mbs| {
        if (mbs == 0) {
            eprint("Error: --max-batch-size must be >= 1\n", .{});
            usageExit();
        }
    }

    // Validate --video-fps early so bad values are reported before "missing model path"
    if (parseF32(res.option("video-fps"), "video-fps")) |v| {
        if (v <= 0) {
            eprint("Error: --video-fps must be > 0 (got {d:.2})\n", .{v});
            usageExit();
        }
    }

    // Require model after option values are validated so typos like
    // --temperature=abc report the bad value instead of "missing model path".
    if (n_positionals == 0) {
        eprint("Error: missing model path\n", .{});
        eprint("Usage: agave <model.gguf|model-dir/> [prompt]\n", .{});
        eprint("Run 'agave --help' for more information.\n", .{});
        usageExit();
    }

    // Extra positional arguments (e.g. unquoted multi-word prompt) are a
    // usage error, matching every subcommand's trailing-argument rejection.
    // Warning and continuing dropped prompt words with exit 0.
    if (n_positionals > 2) {
        eprint("Error: unexpected argument '{s}' (did you forget to quote the prompt?)\n", .{res.positionals.items[2]});
        eprint("  Usage: agave model.gguf \"multi word prompt\"\n", .{});
        eprint("Run 'agave --help' for more information.\n", .{});
        usageExit();
    }

    // Warn about server-only flags/env that have no effect without --serve
    if (!res.flag("serve")) {
        if (res.option("port") != null) {
            eprint("Warning: --port has no effect without --serve\n", .{});
        } else if (port_env != null) {
            eprint("Warning: AGAVE_PORT has no effect without --serve\n", .{});
        }
        if (res.option("host") != null) {
            eprint("Warning: --host has no effect without --serve\n", .{});
        } else if (config.nonemptyEnv(g_environ.get("AGAVE_HOST")) != null) {
            eprint("Warning: AGAVE_HOST has no effect without --serve\n", .{});
        }
        if (res.option("api-key") != null) {
            eprint("Warning: --api-key has no effect without --serve\n", .{});
        } else if (config.nonemptyEnv(g_environ.get("AGAVE_API_KEY")) != null) {
            eprint("Warning: AGAVE_API_KEY has no effect without --serve\n", .{});
        }
        if (res.option("rate-limit-rpm") != null or res.option("rate-limit-tpm") != null) {
            eprint("Warning: --rate-limit-rpm/--rate-limit-tpm have no effect without --serve\n", .{});
        }
        if (res.option("conv-store") != null or res.flag("no-conv-store")) {
            eprint("Warning: --conv-store/--no-conv-store have no effect without --serve\n", .{});
        }
    } else {
        // Warn about flags ignored in server mode (early, before model loading)
        if (n_positionals > 1)
            eprint("Warning: prompt ignored in server mode (--serve)\n", .{});
        if (res.option("system") != null)
            eprint("Warning: --system ignored in server mode (system prompt comes from API request)\n", .{});
        if (res.option("image") != null)
            eprint("Warning: --image ignored in server mode (images come from API request)\n", .{});
        if (res.flag("benchmark"))
            eprint("Warning: --benchmark exits before server starts; remove --serve or --benchmark\n", .{});
        if (res.flag("model-info"))
            eprint("Warning: --model-info exits before server starts; remove --serve or --model-info\n", .{});
        // --api-key appears in `ps`/`/proc/*/cmdline`; nonempty AGAVE_API_KEY wins when both are set.
        if (res.option("api-key") != null and config.nonemptyEnv(g_environ.get("AGAVE_API_KEY")) != null) {
            eprint("Warning: both --api-key and AGAVE_API_KEY set; using AGAVE_API_KEY (CLI value ignored)\n", .{});
        } else if (res.option("api-key") != null) {
            eprint("Warning: --api-key is visible in process listings; prefer AGAVE_API_KEY\n", .{});
        }
        // The image ENTRYPOINT is `agave --host 0.0.0.0`, so AGAVE_HOST set
        // alongside it loses silently. Name the winner for --host and --port.
        if (res.option("host") != null and config.nonemptyEnv(g_environ.get("AGAVE_HOST")) != null) {
            eprint("Warning: both --host and AGAVE_HOST set; using --host (AGAVE_HOST ignored)\n", .{});
        }
        if (port_cli != null and port_env != null) {
            if (!portValueUsable(port_env.?)) {
                eprint("Warning: AGAVE_PORT='{s}' is not a valid port and is ignored (--port wins)\n", .{port_env.?});
            } else {
                eprint("Warning: both --port and AGAVE_PORT set; using --port {d} (AGAVE_PORT ignored)\n", .{parsed_port});
            }
        }
    }

    // Warn about conflicting exit-early flags (--model-info runs first, --benchmark skipped)
    if (res.flag("model-info") and res.flag("benchmark"))
        eprint("Warning: --model-info and --benchmark both exit early; only --model-info will run\n", .{});

    // Warn about --profile with --benchmark (profile halves throughput, skewing benchmark results)
    if (res.flag("profile") and res.flag("benchmark"))
        eprint("Warning: --profile halves throughput; benchmark results will be misleading\n", .{});

    // Warn about --mmap with --benchmark (lazy mmap means page faults during benchmark)
    if (res.flag("mmap") and res.flag("benchmark"))
        eprint("Warning: --mmap with --benchmark includes page fault overhead in timing\n", .{});

    // Warn about prompt with --benchmark (benchmark uses a fixed prompt, user prompt is ignored)
    if (res.flag("benchmark") and n_positionals > 1 and !res.flag("serve"))
        eprint("Warning: --benchmark uses a fixed prompt; your prompt will be ignored\n", .{});

    // A timing figure from a non-shipped build does not predict the shipped
    // agave (ReleaseFast): safety checks and unoptimized codegen change
    // both the work done and its speed. Warn where the figure is produced
    // so it cannot be recorded as a shipped-mode result by oversight. The
    // JSON records carry `build_mode` alongside the numbers (see
    // runBenchmark/runFrontierBench), and --version prints it too.
    if ((res.flag("benchmark") or res.flag("frontier-bench") or res.flag("profile")) and !display_mod.isShippedMode()) {
        eprint("Warning: this binary is built {s}, not ReleaseFast; timing figures will not match the shipped agave\n", .{display_mod.build_mode});
    }

    // Warn about --allow-cpu-fallback: not wired into GPU backends yet (they fail closed).
    if (res.flag("allow-cpu-fallback"))
        eprint("Warning: --allow-cpu-fallback is not implemented; GPU backends fail closed on missing kernels\n", .{});
    if (res.flag("allow-cpu-fallback") and backend_choice == .cpu)
        eprint("Warning: --allow-cpu-fallback has no effect with --backend cpu\n", .{});

    // Warn about --device with CPU backend (CPU ignores device index)
    if (res.option("device") != null and backend_choice == .cpu)
        eprint("Warning: --device has no effect with --backend cpu\n", .{});

    // Warn about --disagg without --peers (disagg requires a peer to send/receive KV)
    if (res.flag("disagg") and res.option("peers") == null)
        eprint("Warning: --disagg has no effect without --peers\n", .{});

    // Warn about --tp > 1 without --peers (need peers for tensor parallelism)
    if ((parseU32(res.option("tp"), "tp") orelse 1) > 1 and res.option("peers") == null)
        eprint("Warning: --tp > 1 has no effect without --peers (peer discovery only works for --pp)\n", .{});

    // Warn about speculative decoding flags that have no effect without a spec mode
    {
        const has_spec = res.option("draft-model") != null or res.option("spec-mode") != null;
        if (!has_spec) {
            if (res.option("spec-tokens") != null)
                eprint("Warning: --spec-tokens has no effect without --draft-model or --spec-mode\n", .{});
            if (res.option("tree-budget") != null)
                eprint("Warning: --tree-budget has no effect without --draft-model or --spec-mode\n", .{});
        }
        if (res.option("draft-layers") != null) {
            const sm = res.option("spec-mode");
            if (sm == null or !std.mem.eql(u8, sm.?, "self"))
                eprint("Warning: --draft-layers only applies to --spec-mode self\n", .{});
        }
        // Warn about --spec-mode standard/ddtree without a draft model (self-draft still works).
        if (res.option("spec-mode")) |sm| {
            if (res.option("draft-model") == null and
                (std.mem.eql(u8, sm, "standard") or std.mem.eql(u8, sm, "ddtree")))
                eprint("Warning: --spec-mode {s} has no --draft-model (using self-draft)\n", .{sm});
        }
    }

    // Warn about conflicting constrained-decoding flags (only one takes effect)
    {
        const json_out = res.flag("json-output");
        const has_schema = json_schema != null;
        const has_grammar_s = grammar_string != null;
        const has_grammar_f = grammar_path != null;
        const constraint_count = @as(u32, @intFromBool(json_out)) + @as(u32, @intFromBool(has_schema)) +
            @as(u32, @intFromBool(has_grammar_s)) + @as(u32, @intFromBool(has_grammar_f));
        if (constraint_count > 1) {
            if (json_out)
                eprint("Warning: --json-output active; --grammar/--grammar-string/--json-schema ignored\n", .{})
            else if (has_schema)
                eprint("Warning: --json-schema active; --grammar/--grammar-string ignored\n", .{})
            else
                eprint("Warning: both --grammar and --grammar-string given; only --grammar-string takes effect\n", .{});
        }
    }

    // Warn when draft model is the same as target model (likely copy-paste mistake)
    if (res.option("draft-model")) |dm| {
        if (n_positionals > 0 and std.mem.eql(u8, dm, res.positional(0).?))
            eprint("Warning: --draft-model is the same file as the target model\n", .{});
    }

    // Warn about --mmproj without image/video in non-server mode (loads but never uses vision)
    if (res.option("mmproj") != null and res.option("image") == null and res.option("video") == null and !res.flag("serve"))
        eprint("Warning: --mmproj has no effect without --image, --video, or --serve\n", .{});

    // Warn about --video-fps without --video
    if (res.option("video-fps") != null and res.option("video") == null)
        eprint("Warning: --video-fps has no effect without --video\n", .{});

    // Warn about directional steering scales without a vector file
    if (res.option("dir-steering-file") == null) {
        if (res.option("dir-steering-ffn") != null)
            eprint("Warning: --dir-steering-ffn has no effect without --dir-steering-file\n", .{});
        if (res.option("dir-steering-attn") != null)
            eprint("Warning: --dir-steering-attn has no effect without --dir-steering-file\n", .{});
    }

    // Early file existence checks, fail fast before slow model loading
    if (grammar_path) |p| validateFileExists(p, "--grammar");
    if (res.option("image")) |p| validateFileExists(p, "--image");
    if (res.option("video")) |p| validateFileExists(p, "--video");
    if (res.option("lora")) |p| validateFileExists(p, "--lora");
    if (res.option("mmproj")) |p| validateFileExists(p, "--mmproj");
    if (res.option("draft-model")) |p| validateFileExists(p, "--draft-model");
    if (res.option("pflash-scorer")) |p| validateFileExists(p, "--pflash-scorer");
    if (res.option("spec-token-map")) |p| validateFileExists(p, "--spec-token-map");
    if (res.option("dir-steering-file")) |p| validateFileExists(p, "--dir-steering-file");
    if (res.option("expert-profile-in")) |p| validateFileExists(p, "--expert-profile-in");

    // Build the constraint that takes effect (same precedence as the warning
    // above) before the model loads: generation otherwise reports the parse
    // error and then runs unconstrained.
    if (!res.flag("json-output")) {
        if (json_schema) |s| {
            checkGrammar("--json-schema", grammar_mod.Grammar.fromJsonSchema(allocator, s));
        } else if (grammar_string) |gs| {
            checkGrammar("--grammar-string", grammar_mod.Grammar.parse(allocator, gs));
        } else if (grammar_path) |p| {
            const src = Io.Dir.cwd().readFileAlloc(g_io, p, allocator, .limited(grammar_mod.max_grammar_input_size)) catch |err| {
                eprint("Error: could not read --grammar file '{s}': {t}\n", .{ p, err });
                usageExit();
            };
            defer allocator.free(src);
            checkGrammar("--grammar", grammar_mod.Grammar.parse(allocator, src));
        }
    }

    // JSON mode + interactive REPL would corrupt the JSON output stream.
    // --benchmark / --frontier-bench / --model-info / --serve don't need a prompt.
    if (json_mode and jsonNeedsPrompt(
        res.flag("model-info"),
        res.flag("serve"),
        res.flag("benchmark"),
        res.flag("frontier-bench"),
        n_positionals,
    )) {
        if ((stdin_file.isTty(g_io) catch false)) {
            eprintJsonRequiresPrompt();
            usageExit();
        }
    }

    // Resolve bind address before auth checks so loopback uses the parsed octets
    // (entire 127.0.0.0/8), not only the string forms "127.0.0.1"/"localhost".
    // CLI --host wins over AGAVE_HOST. Empty AGAVE_HOST is unset. Without
    // --serve AGAVE_HOST is never read (same rule as AGAVE_PORT above): a
    // stale value in a sourced environment warns below, it does not fail.
    const bind_host: [4]u8 = blk: {
        const host_env = if (res.flag("serve")) config.nonemptyEnv(g_environ.get("AGAVE_HOST")) else null;
        const host_str = res.option("host") orelse host_env orelse break :blk [4]u8{ 127, 0, 0, 1 };
        if (std.mem.eql(u8, host_str, "0.0.0.0") or std.mem.eql(u8, host_str, "0")) break :blk [4]u8{ 0, 0, 0, 0 };
        if (std.mem.eql(u8, host_str, "127.0.0.1") or std.mem.eql(u8, host_str, "localhost")) break :blk [4]u8{ 127, 0, 0, 1 };
        var parts: [4]u8 = undefined;
        if (!peer_link.parseIpv4(host_str, &parts)) {
            const host_label: []const u8 = if (res.option("host") != null) "--host" else "AGAVE_HOST";
            eprint("Error: invalid host address '{s}' from {s} (expected IPv4, 'localhost', '0.0.0.0', or '0')\n", .{ host_str, host_label });
            usageExit();
        }
        break :blk parts;
    };
    const api_key: ?[]const u8 = blk: {
        // Prefer nonempty AGAVE_API_KEY over --api-key so the active secret is not
        // taken from process listings when both are present. Empty env is unset so
        // a sourced `.env.example` (`AGAVE_API_KEY=`) does not override --api-key
        // or fail loopback --serve.
        const key = preferredSecret(g_environ.get("AGAVE_API_KEY"), res.option("api-key"));
        // Non-loopback bind without a key exposes the full inference API.
        const is_loopback = bind_host[0] == 127;
        if (res.flag("serve") and !is_loopback and key == null) {
            const host_str = res.option("host") orelse config.nonemptyEnv(g_environ.get("AGAVE_HOST")) orelse "127.0.0.1";
            eprint("Error: --host {s} requires --api-key (or AGAVE_API_KEY) for non-loopback binds\n", .{host_str});
            eprint("  Use --host 127.0.0.1 for local-only access without auth.\n", .{});
            usageExit();
        }
        // Empty/whitespace --api-key would satisfy "key present" checks while accepting any empty header.
        if (key) |k| {
            const trimmed = std.mem.trim(u8, k, " \t\r\n");
            if (trimmed.len == 0) {
                eprint("Error: --api-key (or AGAVE_API_KEY) must be non-empty\n", .{});
                usageExit();
            }
            break :blk trimmed;
        }
        break :blk null;
    };

    // TCP peer links (TP/PP/disagg, and SHM-to-TCP fallback) authenticate
    // with a shared token; fail fast here with the remedy named. Pure SHM
    // (`--transport shm`) is same-host IPC and stays exempt, as before.
    {
        const peer_auth = @import("parallel/peer_auth.zig");
        const token = preferredSecret(g_environ.get("AGAVE_PEER_TOKEN"), res.option("peer-token"));
        const dist = res.flag("disagg") or res.option("peers") != null or
            (parseU32(res.option("tp"), "tp") orelse 1) > 1 or
            (parseU32(res.option("pp"), "pp") orelse 1) > 1;
        const shm_only = res.option("transport") != null and std.mem.eql(u8, res.option("transport").?, "shm");
        if (dist and !shm_only and !peer_auth.tokenUsable(token)) {
            eprint("Error: distributed TCP inference requires --peer-token / AGAVE_PEER_TOKEN (at least {d} chars)\n", .{peer_auth.min_token_len});
            eprint("  Set the same token on every rank. Pure local shared memory (--transport shm) is exempt.\n", .{});
            usageExit();
        }
        if (token != null and !peer_auth.tokenUsable(token) and dist) {
            eprint("Error: --peer-token / AGAVE_PEER_TOKEN must be at least {d} characters\n", .{peer_auth.min_token_len});
            usageExit();
        }
    }

    var parsed_cli: CliArgs = .{
        .model_path = res.positional(0).?,
        .prompt = res.positional(1),
        .serve = res.flag("serve"),
        .port = parsed_port,
        .max_tokens = parseU32(res.option("max-tokens"), "max-tokens") orelse default_max_tokens,
        .temperature = temperature,
        .top_p = top_p,
        .top_k = parseU32(res.option("top-k"), "top-k") orelse 0,
        .min_p = min_p,
        .repeat_penalty = repeat_penalty,
        .dry_multiplier = dry_multiplier,
        .dry_length = parseU32(res.option("dry-length"), "dry-length") orelse 2,
        .xtc_probability = xtc_probability,
        .xtc_threshold = xtc_threshold,
        .mirostat_mode = parseU32(res.option("mirostat-mode"), "mirostat-mode") orelse 0,
        .mirostat_tau = mirostat_tau,
        .mirostat_eta = mirostat_eta,
        .grammar_path = grammar_path,
        .grammar_string = grammar_string,
        .json_schema = json_schema,
        .json_output = res.flag("json-output"),
        .system_prompt = res.option("system"),
        .backend_choice = backend_choice,
        .device_id = device_id,
        .ctx_size = blk: {
            // --no-kv-cache: set ctx_size=0 → model init skips KV allocation entirely.
            // Suitable for prefill-only (embedding extraction, scoring) workloads.
            if (res.flag("no-kv-cache")) break :blk 0;
            const raw = res.option("ctx-size") orelse break :blk 0;
            if (std.mem.eql(u8, raw, "auto")) break :blk std.math.maxInt(u32);
            break :blk std.fmt.parseInt(u32, raw, 10) catch {
                eprint("Error: --ctx-size must be a non-negative integer or 'auto', got '{s}'\n", .{raw});
                usageExit();
            };
        },
        .no_kv_cache = res.flag("no-kv-cache"),
        .seed = parseU64(res.option("seed"), "seed") orelse autoSeed(),
        .seed_explicit = res.option("seed") != null,
        .kv_type_k = blk: {
            if (res.option("kv-type-k")) |s| break :blk kvTypeOrExit(s, "--kv-type-k");
            if (res.option("cache-type-k")) |s| break :blk kvTypeOrExit(s, "--cache-type-k");
            const kv_str = res.option("kv-type") orelse break :blk KvQuantType.f16;
            // "turbo" preset: asymmetric K=q8_0 V=turbo4 (K needs precision for QK score accuracy)
            if (std.mem.eql(u8, kv_str, "turbo")) break :blk KvQuantType.q8_0;
            break :blk kvTypeOrExit(kv_str, "--kv-type");
        },
        .kv_type_v = blk: {
            if (res.option("kv-type-v")) |s| break :blk kvTypeOrExit(s, "--kv-type-v");
            if (res.option("cache-type-v")) |s| break :blk kvTypeOrExit(s, "--cache-type-v");
            const kv_str = res.option("kv-type") orelse break :blk KvQuantType.f16;
            // "turbo" preset: asymmetric K=q8_0 V=turbo4 (V compression is nearly free)
            if (std.mem.eql(u8, kv_str, "turbo")) break :blk KvQuantType.turbo4;
            break :blk kvTypeOrExit(kv_str, "--kv-type");
        },
        // Turbo preset enables boundary V protection (first/last 2 layers at f16-V)
        .kv_boundary_v = if (res.option("kv-type")) |kv| (if (std.mem.eql(u8, kv, "turbo")) @as(u32, 2) else 0) else 0,
        .kv_tiers = kv_tiers_val,
        .kv_ram_budget = parseU32(res.option("kv-ram-budget"), "kv-ram-budget"),
        .kv_ssd_path = res.option("kv-ssd-path"),
        .kv_ssd_budget = parseU32(res.option("kv-ssd-budget"), "kv-ssd-budget"),
        .kv_eviction = if (res.option("kv-eviction")) |e| blk: {
            if (std.mem.eql(u8, e, "tri")) break :blk .tri;
            if (std.mem.eql(u8, e, "norm")) break :blk .norm;
            break :blk .none;
        } else .none,
        .kv_budget = parseU32(res.option("kv-budget"), "kv-budget") orelse 0,
        .host = bind_host,
        .api_key = api_key,
        .debug = res.flag("debug"),
        .df2_debug = config.envFlagIsOne(g_environ.get("AGAVE_DF2_DEBUG")),
        .json = json_mode,
        .model_info = res.flag("model-info"),
        .benchmark = res.flag("benchmark"),
        .profile = res.flag("profile"),
        .megakernel = res.flag("megakernel"),
        .tp_degree = parseU32(res.option("tp"), "tp") orelse 1,
        .tp_rank = parseU32(res.option("rank"), "rank") orelse 0,
        .tp_peers = res.option("peers"),
        .peer_token = preferredSecret(g_environ.get("AGAVE_PEER_TOKEN"), res.option("peer-token")) orelse "",
        .transport = if (res.option("transport")) |t| blk: {
            const choice = std.meta.stringToEnum(TransportChoice, t) orelse {
                eprint("Error: unknown transport '{s}'\n", .{t});
                eprint("  Valid options: auto, tcp, shm, nccl\n", .{});
                usageExit();
            };
            break :blk choice;
        } else .auto,
        .pp_degree = parseU32(res.option("pp"), "pp") orelse 1,
        .disagg = res.flag("disagg"),
        .use_mmap = res.flag("mmap"),
        .prefill_batch_size = parseU32(res.option("prefill-batch-size"), "prefill-batch-size") orelse default_chunk_size,
        .prefill_batch_size_explicit = res.option("prefill-batch-size") != null,
        .lora_path = res.option("lora"),
        .mmproj = res.option("mmproj"),
        .image = res.option("image"),
        .draft_model_path = res.option("draft-model"),
        .mtp_model_path = res.option("mtp-model"),
        .sleep_after_s = parseU32(res.option("sleep-after"), "sleep-after") orelse 0,
        .max_batch_size = parseU32(res.option("max-batch-size"), "max-batch-size") orelse 8,
        .rate_limit_rpm = parseU32(res.option("rate-limit-rpm"), "rate-limit-rpm") orelse 0,
        .rate_limit_tpm = parseU32(res.option("rate-limit-tpm"), "rate-limit-tpm") orelse 0,
        .conv_store_path = res.option("conv-store"),
        .no_conv_store = res.flag("no-conv-store"),
        .video = res.option("video"),
        .video_fps = blk: {
            // Range already validated above; re-parse for the struct field.
            if (parseF32(res.option("video-fps"), "video-fps")) |v| break :blk v;
            break :blk 1.0;
        },
        .spec_tokens = parseU32(res.option("spec-tokens"), "spec-tokens") orelse 5,
        .tree_budget = parseU32(res.option("tree-budget"), "tree-budget") orelse 64,
        .spec_mode = blk: {
            const dm = res.option("draft-model");
            const sm = res.option("spec-mode");
            if (sm) |s| {
                if (std.mem.eql(u8, s, "none")) break :blk SpecMode.none;
                if (std.mem.eql(u8, s, "standard")) break :blk SpecMode.standard;
                if (std.mem.eql(u8, s, "ddtree")) break :blk SpecMode.ddtree;
                if (std.mem.eql(u8, s, "self")) break :blk SpecMode.self_spec;
                if (std.mem.eql(u8, s, "ngram")) break :blk SpecMode.ngram;
                if (std.mem.eql(u8, s, "suffix")) break :blk SpecMode.suffix;
                if (std.mem.eql(u8, s, "mtp")) break :blk SpecMode.mtp;
                // Medusa heads share the MTP inference path; normalize at the CLI boundary.
                if (std.mem.eql(u8, s, "medusa")) break :blk SpecMode.mtp;
                if (std.mem.eql(u8, s, "eagle")) break :blk SpecMode.eagle;
                if (std.mem.eql(u8, s, "eagle3")) break :blk SpecMode.eagle3;
                if (std.mem.eql(u8, s, "mlp")) break :blk SpecMode.mlp;
                if (std.mem.eql(u8, s, "lookahead")) break :blk SpecMode.lookahead;
                if (std.mem.eql(u8, s, "pflash")) break :blk SpecMode.pflash;
                if (std.mem.eql(u8, s, "dspark")) break :blk SpecMode.dspark;
                if (std.mem.eql(u8, s, "dflash2")) break :blk SpecMode.dflash2;
                // DFlash CLI alias: the published checkpoints are DFlash2.
                if (std.mem.eql(u8, s, "dflash")) break :blk SpecMode.dflash2;
                if (std.mem.eql(u8, s, "auto")) break :blk if (dm != null) SpecMode.ddtree else SpecMode.ngram;
                eprint("Error: unknown --spec-mode '{s}' (expected: auto, none, standard, ddtree, self, ngram, suffix, lookahead, mtp, medusa, eagle, eagle3, mlp, pflash, dspark, dflash2, dflash)\n", .{s});
                usageExit();
            }
            break :blk if (dm != null) SpecMode.ddtree else SpecMode.none;
        },
        .draft_layers = parseU32(res.option("draft-layers"), "draft-layers"),
        .pflash_alpha = floatOrExit(res.option("pflash-alpha"), "pflash-alpha", 0.85, 0.0, 2.0),
        .pflash_block_size = blk: {
            const v = parseU32(res.option("pflash-block-size"), "pflash-block-size") orelse 64;
            if (v == 0) {
                eprint("Error: --pflash-block-size must be >= 1\n", .{});
                usageExit();
            }
            break :blk v;
        },
        .pflash_scorer_path = res.option("pflash-scorer"),
        .spec_token_map = res.option("spec-token-map"),
        .dir_steering_file = res.option("dir-steering-file"),
        .dir_steering_ffn = parseF32(res.option("dir-steering-ffn"), "dir-steering-ffn") orelse
            // Default: 1.0 when a steering file is provided, 0 otherwise
            (if (res.option("dir-steering-file") != null) @as(f32, 1.0) else @as(f32, 0)),
        .dir_steering_attn = parseF32(res.option("dir-steering-attn"), "dir-steering-attn") orelse 0,
        .diffusion_steps = countOrExit(res.option("diffusion-steps"), "diffusion-steps", 16),
        .diffusion_canvas = countOrExit(res.option("diffusion-canvas"), "diffusion-canvas", 256),
        .diffusion_confidence = floatOrExit(res.option("diffusion-confidence"), "diffusion-confidence", 0.5, 0.0, 1.0),
        .ssd_streaming = res.flag("ssd-streaming"),
        .vram_budget_auto = if (res.option("vram-budget")) |raw| std.mem.eql(u8, raw, "auto") else false,
        .vram_budget_policy = blk: {
            const raw = res.option("vram-budget-policy") orelse break :blk .mru;
            if (std.mem.eql(u8, raw, "mru")) break :blk .mru;
            if (std.mem.eql(u8, raw, "lru")) break :blk .lru;
            eprint("Error: --vram-budget-policy must be 'mru' or 'lru', got '{s}'\n", .{raw});
            usageExit();
        },
        .vram_budget_bytes = blk: {
            const raw = res.option("vram-budget") orelse break :blk 0;
            if (std.mem.eql(u8, raw, "auto")) break :blk 0;
            const gib = std.fmt.parseFloat(f64, raw) catch {
                eprint("Error: --vram-budget must be a number of GiB, got '{s}'\n", .{raw});
                usageExit();
            };
            if (!(gib >= 0) or gib > 1024) { // NaN fails the >= test
                eprint("Error: --vram-budget must be between 0 and 1024 GiB, got '{s}'\n", .{raw});
                usageExit();
            }
            // Split into whole GiB + fractional remainder so the byte count
            // is exact for every gib in [0, 1024]: gib * 2^30 in f64 is exact
            // only when the mantissa fits (any gib up to 1024 * 2^30 needs
            // 40 bits, but odd multiples like 1.5 + eps lose the low bits, and
            // @floor/@intFromFloat on a value > 2^53 is UB). The integer part
            // is shifted exactly; the fractional part is scaled and rounded
            // to the nearest byte (half-up, matching the display rounding).
            const whole_gib = @floor(gib);
            const frac_gib = gib - whole_gib;
            const whole_bytes: usize = @as(usize, @intFromFloat(whole_gib)) * gib_bytes;
            const frac_bytes: usize = @as(usize, @intFromFloat(@floor(frac_gib * @as(f64, @floatFromInt(gib_bytes)) + 0.5)));
            break :blk whole_bytes + frac_bytes;
        },
        .ssd_cache_slots = blk: {
            const v = parseU32(res.option("ssd-cache-slots"), "ssd-cache-slots") orelse break :blk null;
            if (v == 0) {
                eprint("Warning: --ssd-cache-slots is 0; no experts will be cached\n", .{});
            }
            break :blk v;
        },
        .expert_profile_out = res.option("expert-profile-out"),
        .expert_profile_in = res.option("expert-profile-in"),
        .power_pct = blk: {
            const v = parseU32(res.option("power"), "power") orelse 100;
            if (v == 0 or v > 100) {
                eprint("Error: --power must be 1-100 (got {d})\n", .{v});
                usageExit();
            }
            break :blk v;
        },
        .frontier_bench = res.flag("frontier-bench"),
        .frontier_ctx = blk: {
            const list = res.option("frontier-ctx") orelse break :blk default_frontier_ctx;
            var buf: [max_frontiers]u32 = undefined;
            _ = parseFrontierCtx(list, &buf) catch |err| {
                eprint("Error: --frontier-ctx needs 1-{d} comma-separated positive integers ({t})\n", .{ max_frontiers, err });
                usageExit();
            };
            break :blk list;
        },
        .user_set = .{
            .temperature = res.option("temperature") != null,
            .top_p = res.option("top-p") != null,
            .top_k = res.option("top-k") != null,
            .repeat_penalty = res.option("repeat-penalty") != null,
            .max_tokens = res.option("max-tokens") != null,
            .ctx_size = res.option("ctx-size") != null or res.flag("no-kv-cache"),
        },
    };

    if (spec_caps.unsatisfied(parsed_cli.spec_mode, .{ .draft = parsed_cli.draft_model_path != null, .scorer = parsed_cli.pflash_scorer_path != null })) |p| {
        if (p == .draft) {
            eprint("Error: --spec-mode {t} waiting for {s}\n", .{ parsed_cli.spec_mode, spec_caps.providerName(p) });
            eprint("  {s}\n", .{spec_caps.howToProvide(p)});
            usageExit();
        }
    }
    // --serve has no speculative decoding (every request runs on the
    // continuous-batching scheduler), so load no draft or scorer model.
    if (parsed_cli.serve and (parsed_cli.spec_mode != .none or
        parsed_cli.draft_model_path != null or parsed_cli.pflash_scorer_path != null))
    {
        eprint("Warning: --draft-model, --spec-mode and --pflash-scorer have no effect with --serve\n", .{});
        parsed_cli.spec_mode = .none;
        parsed_cli.draft_model_path = null;
        parsed_cli.pflash_scorer_path = null;
    }
    return parsed_cli;
}

const TransportMod = @import("parallel/transport.zig");
const peer_link = @import("parallel/peer_link.zig");

fn resolveTransportKind(choice: TransportChoice, peers_str: []const u8) TransportMod.TransportKind {
    return switch (choice) {
        .tcp => .tcp,
        .shm => .shm,
        .nccl => .nccl,
        .auto => {
            const is_local = std.mem.eql(u8, peers_str, "localhost") or std.mem.eql(u8, peers_str, "127.0.0.1");
            const resolved: TransportMod.TransportKind = if (is_local) .shm else .tcp;
            std.log.info("transport: auto → {t}", .{resolved});
            return resolved;
        },
    };
}

/// Bring up this rank's peer link, mapping the CLI transport choice first.
/// Returns null when the link cannot be established; the caller owns the
/// returned transport.
fn setupTransport(allocator: std.mem.Allocator, peers_str: []const u8, rank: u32, world_size: u32, choice: TransportChoice, port_base: u16, be_union: anytype, peer_token: []const u8) ?*TransportMod.Transport {
    const kind = resolveTransportKind(choice, peers_str);
    return peer_link.setup(allocator, peers_str, rank, world_size, kind, port_base, be_union, peer_token);
}

fn parseUint(comptime T: type, s: ?[]const u8, comptime flag: []const u8) ?T {
    return parseUintLabel(T, s, "--" ++ flag);
}

/// Parse an unsigned integer, naming `label` (`--port` or `AGAVE_PORT`) in errors.
fn parseUintLabel(comptime T: type, s: ?[]const u8, label: []const u8) ?T {
    const str = s orelse return null;
    return std.fmt.parseInt(T, str, 10) catch {
        eprint("Error: invalid value for {s}: '{s}' is not a valid integer\n", .{ label, str });
        eprint("Run 'agave --help' for more information.\n", .{});
        usageExit();
    };
}

/// Env wins when nonempty; empty/whitespace env is unset so a CLI value still applies.
fn preferredSecret(env_val: ?[]const u8, cli_val: ?[]const u8) ?[]const u8 {
    return config.nonemptyEnv(env_val) orelse cli_val;
}

/// True when `s` parses as a port in 1..65535. Used for the shadowed
/// AGAVE_PORT check: an invalid value that loses to `--port` must warn,
/// not silently pass or kill a run that never reads it.
fn portValueUsable(s: []const u8) bool {
    const p = std.fmt.parseInt(u16, s, 10) catch return false;
    return p != 0;
}

/// UTF-8 BOM (EF BB BF), stripped at text ingestion: a piped or CLI prompt
/// from a BOM-writing editor would otherwise tokenize U+FEFF as content.
const utf8_bom = "\xef\xbb\xbf";

/// Trimmed prompt, or null when absent/whitespace-only (empty piped stdin is not a prompt).
fn nonemptyPrompt(s: ?[]const u8) ?[]const u8 {
    var v = s orelse return null;
    if (std.mem.startsWith(u8, v, utf8_bom)) v = v[utf8_bom.len..];
    const t = std.mem.trim(u8, v, " \t\r\n");
    return if (t.len == 0) null else t;
}

/// True when `--json` without a positional prompt would start a REPL.
/// `--model-info`, `--serve`, `--benchmark`, and `--frontier-bench` don't need one.
fn jsonNeedsPrompt(model_info: bool, serve: bool, benchmark: bool, frontier_bench: bool, n_positionals: usize) bool {
    if (model_info or serve or benchmark or frontier_bench) return false;
    return n_positionals < 2;
}

fn eprintJsonRequiresPrompt() void {
    eprint("Error: --json requires a prompt, --model-info, --benchmark, or --frontier-bench\n", .{});
    eprint("  Usage: agave model.gguf --json \"prompt\"\n", .{});
    eprint("  Or: echo \"prompt\" | agave model.gguf --json\n", .{});
    eprint("Run 'agave --help' for more information.\n", .{});
}

fn parseU32(s: ?[]const u8, comptime flag: []const u8) ?u32 {
    return parseUint(u32, s, flag);
}
fn parseU64(s: ?[]const u8, comptime flag: []const u8) ?u64 {
    return parseUint(u64, s, flag);
}

/// Install the `sim_clock` override from `--sim-clock-ms`, or leave the real
/// clock in place when the flag is absent.
///
/// This is the only way a non-test caller reaches the override, so a whole run
/// (CLI or `--serve`) can be pinned to one virtual timeline: measured durations
/// read 0, `sleepNs` advances virtual time instead of blocking, and
/// `--seed` alone no longer has to carry replay on its own. The value is
/// logged, so a recorded run states the clock it ran under.
fn applySimClockOverride(raw: ?[]const u8) void {
    const str = raw orelse return;
    const ms = std.fmt.parseInt(i64, str, 10) catch {
        eprint("Error: invalid value for --sim-clock-ms: '{s}' is not an integer number of milliseconds since epoch\n", .{str});
        eprint("Run 'agave --help' for more information.\n", .{});
        usageExit();
    };
    if (ms < 0) {
        eprint("Error: --sim-clock-ms must not be negative (got {d})\n", .{ms});
        eprint("Run 'agave --help' for more information.\n", .{});
        usageExit();
    }
    sim_clock.setOverrideMs(ms);
    std.log.info("sim clock: virtual time pinned at {d} ms since epoch", .{ms});
}

/// Check if a long option name matches any known CLI spec.
fn isKnownSpec(name: []const u8) bool {
    for (cli_specs) |spec| {
        if (std.mem.eql(u8, spec.long, name)) return true;
    }
    return false;
}

/// Find the closest matching spec for a typo suggestion (edit distance ≤ 2).
fn suggestSpec(name: []const u8) ?[]const u8 {
    for (cli_specs) |spec| {
        if (closeMatch(name, spec.long)) return spec.long;
    }
    return null;
}

/// Check if two strings differ by at most 2 substitutions, or 1 insertion/deletion.
fn closeMatch(a: []const u8, b: []const u8) bool {
    if (a.len == b.len) {
        var diffs: usize = 0;
        for (a, b) |ca, cb| {
            if (ca != cb) diffs += 1;
            if (diffs > 2) return false;
        }
        return diffs > 0 and diffs <= 2;
    }
    if (a.len + 1 == b.len) return insertionMatch(a, b);
    if (b.len + 1 == a.len) return insertionMatch(b, a);
    return false;
}

/// Check if `shorter` matches `longer` with exactly one character inserted.
fn insertionMatch(shorter: []const u8, longer: []const u8) bool {
    var si: usize = 0;
    var li: usize = 0;
    var skips: usize = 0;
    while (si < shorter.len and li < longer.len) {
        if (shorter[si] == longer[li]) {
            si += 1;
            li += 1;
        } else {
            skips += 1;
            if (skips > 1) return false;
            li += 1;
        }
    }
    return true;
}

/// Reject `--flag=value` on boolean flags (parser stores them in options, not flags).
fn rejectEqualsOnFlag(res: *const cli_mod.ParseResult) void {
    for (cli_specs) |spec| {
        if (spec.kind != .flag) continue;
        if (res.option(spec.long)) |val| {
            eprint("Error: --{s} does not take a value (got '--{s}={s}')\n", .{ spec.long, spec.long, val });
            eprint("  Use --{s} alone, without '=...'\n", .{spec.long});
            eprint("Run 'agave --help' for more information.\n", .{});
            usageExit();
        }
    }
}

/// Reject flags or options not recognized by cli_specs (exit 2).
/// Catches typos like --temeprature that would otherwise silently use defaults.
fn rejectUnknownOptions(res: *const cli_mod.ParseResult) void {
    var found = false;
    var flag_it = res.flags.iterator();
    while (flag_it.next()) |entry| {
        if (!isKnownSpec(entry.key_ptr.*)) {
            eprint("Error: unknown option '--{s}'", .{entry.key_ptr.*});
            if (suggestSpec(entry.key_ptr.*)) |s|
                eprint(" (did you mean '--{s}'?)", .{s});
            eprint("\n", .{});
            found = true;
        }
    }
    var opt_it = res.options.iterator();
    while (opt_it.next()) |entry| {
        if (!isKnownSpec(entry.key_ptr.*)) {
            eprint("Error: unknown option '--{s}'", .{entry.key_ptr.*});
            if (suggestSpec(entry.key_ptr.*)) |s|
                eprint(" (did you mean '--{s}'?)", .{s});
            eprint("\n", .{});
            found = true;
        }
    }
    if (found) {
        eprint("Run 'agave --help' for more information.\n", .{});
        usageExit();
    }
}

/// Reject when an option's value looks like a known flag that was accidentally consumed.
/// Catches `--system --serve` (system prompt becomes "--serve", --serve flag lost)
/// and `--system -s` (short flag consumed as value).
fn rejectFlagAsValue(res: *const cli_mod.ParseResult) void {
    var opt_it = res.options.iterator();
    while (opt_it.next()) |entry| {
        const val = entry.value_ptr.*;
        if (val.len > 2 and val[0] == '-' and val[1] == '-' and isKnownSpec(val[2..])) {
            eprint("Error: --{s} has value '{s}' which looks like a flag (missing value for --{s}?)\n", .{ entry.key_ptr.*, val, entry.key_ptr.* });
            eprint("Run 'agave --help' for more information.\n", .{});
            usageExit();
        } else if (val.len == 2 and val[0] == '-' and val[1] != '-') {
            if (isKnownShort(val[1])) {
                eprint("Error: --{s} has value '{s}' which looks like a flag (missing value for --{s}?)\n", .{ entry.key_ptr.*, val, entry.key_ptr.* });
                eprint("Run 'agave --help' for more information.\n", .{});
                usageExit();
            }
        }
    }
}

/// True if a positional looks like an unknown short option (-z) or unknown cluster (-xy).
/// Letter-only so prompts like "-5" are not rejected. Paths like "-n" need `./-n` or `--`.
/// Known clusters (e.g. -qV) are parsed in cli.zig and never land here.
fn looksLikeUnknownShortOpt(pos: []const u8) bool {
    if (pos.len < 2 or pos[0] != '-' or pos[1] == '-') return false;
    for (pos[1..]) |c| {
        if (!std.ascii.isAlphabetic(c)) return false;
    }
    return true;
}

/// Reject unknown short options that landed in positionals (parser treats them as args).
/// Positionals after `--` are literal (a model file named `-v`, a prompt
/// starting with `-x`); never typo-check them.
fn rejectUnknownShortPositionals(res: *const cli_mod.ParseResult) void {
    const limit = res.after_double_dash orelse res.positionals.items.len;
    for (res.positionals.items[0..limit]) |pos| {
        if (looksLikeUnknownShortOpt(pos)) {
            eprint("Error: unknown option '{s}'\n", .{pos});
            var buf: [short_list_buf_size]u8 = undefined;
            eprint("  Valid short options: {s}\n", .{shortOptionList(&buf)});
            eprint("Run 'agave --help' for more information.\n", .{});
            usageExit();
        }
    }
}

/// Buffer for the rendered `-x --long` short-option list.
const short_list_buf_size: usize = 512;

/// Render every `-x` alias with its long name, so an unknown short reports the
/// same way a rejected `--flag=value` does: with the accepted values. Two short
/// letters are always one substitution apart, so there is no meaningful
/// "did you mean" for a single character.
fn shortOptionList(buf: []u8) []const u8 {
    var pos: usize = 0;
    for (cli_specs) |spec| {
        const s = spec.short orelse continue;
        const text = std.mem.print(buf[pos..], "-{c} (--{s}) ", .{ s, spec.long }) catch break;
        pos += text.len;
    }
    return std.mem.trimEnd(u8, buf[0..pos], " ");
}

/// Check if a short character matches any known CLI spec.
fn isKnownShort(ch: u8) bool {
    for (cli_specs) |spec| {
        if (spec.short) |s| {
            if (s == ch) return true;
        }
    }
    return false;
}

fn parseF32(s: ?[]const u8, comptime flag: []const u8) ?f32 {
    const str = s orelse return null;
    const val = std.fmt.parseFloat(f32, str) catch {
        eprint("Error: invalid value for --" ++ flag ++ ": '{s}' is not a valid number\n", .{str});
        eprint("Run 'agave --help' for more information.\n", .{});
        usageExit();
    };
    if (!std.math.isFinite(val)) {
        eprint("Error: --" ++ flag ++ " must be a finite number, got '{s}'\n", .{str});
        eprint("Run 'agave --help' for more information.\n", .{});
        usageExit();
    }
    return val;
}

/// Range check a float option. NaN compares false against every bound, so a
/// bare `<`/`>` test would accept `--pflash-alpha nan` and silently disable the
/// feature it gates; `inFloatRange` is the guard, `parseF32` rejects the
/// infinities that would otherwise saturate every comparison.
fn floatOrExit(s: ?[]const u8, comptime flag: []const u8, default: f32, lo: f32, hi: f32) f32 {
    const val = parseF32(s, flag) orelse return default;
    if (!inFloatRange(val, lo, hi)) {
        eprint("Error: --" ++ flag ++ " must be in [{d:.1}, {d:.1}] (got {d:.2})\n", .{ lo, hi, val });
        eprint("Run 'agave --help' for more information.\n", .{});
        usageExit();
    }
    return val;
}

fn inFloatRange(val: f32, lo: f32, hi: f32) bool {
    return !std.math.isNan(val) and val >= lo and val <= hi;
}

/// Count option that must be at least 1. Rejects 0 instead of clamping it, so
/// the value a run actually used is always the value the operator asked for.
fn countOrExit(s: ?[]const u8, comptime flag: []const u8, default: u32) u32 {
    const val = parseU32(s, flag) orelse return default;
    if (val == 0) {
        eprint("Error: --" ++ flag ++ " must be >= 1\n", .{});
        eprint("Run 'agave --help' for more information.\n", .{});
        usageExit();
    }
    return val;
}

/// Check that a file path exists before expensive model loading.
/// Exit with a usage error when a constrained-decoding grammar fails to build.
fn checkGrammar(comptime flag: []const u8, built: grammar_mod.Grammar.Error!grammar_mod.Grammar) void {
    var g = built catch |err| {
        eprint("Error: " ++ flag ++ " is not a valid grammar: {t}\n", .{err});
        usageExit();
    };
    defer g.deinit();
    // Expanding the root catches left recursion and overdeep nesting now.
    var state = g.initState() catch |err| {
        eprint("Error: " ++ flag ++ " cannot be matched: {t}\n", .{err});
        usageExit();
    };
    state.deinit();
}

fn validateFileExists(path: []const u8, comptime flag: []const u8) void {
    const file = Io.Dir.cwd().openFile(g_io, path, .{}) catch {
        eprint("Error: " ++ flag ++ " file not found: '{s}'\n", .{path});
        usageExit();
    };
    file.close(g_io);
}

/// Device/driver the benchmark ran on, for `--benchmark --json` key fields.
/// Set from `Backend.backendInfo()` at the call site; empty when unknown.
var bench_device_name: []const u8 = "";
var bench_driver_version: []const u8 = "";
/// Backend that actually answered (`BackendState.name`), not the requested
/// one: an unavailable GPU backend falls back to CPU in `BackendState.init`,
/// and the JSON must name the CPU run so a gate never records CPU speed as
/// a GPU baseline. Empty when unset.
var bench_backend_name: []const u8 = "";

/// Escapes `src` for embedding in a JSON string, writing into `buf`
/// (truncating at a whole escape); returns the filled slice. Controls and
/// invalid UTF-8 are neutralized exactly as in `format/json_string.zig`
/// (`jsonEscapeBounded`): a driver string with a raw newline must not
/// split the JSON line, and a cut buffer must not end mid-character.
/// Callers pass a distinct buffer per field: two calls sharing one buffer
/// would leave both format arguments pointing at the second field's text.
fn jsonEscaped(src: []const u8, buf: []u8) []const u8 {
    return format_mod.jsonEscapeBounded(src, buf);
}

/// Built-in benchmark: prefill a short prompt, decode N tokens, report stats.
fn runBenchmark(model: *Model, tok_state: anytype, allocator: std.mem.Allocator, cli: anytype, eog: anytype) bool {
    const bench_prompt = "The quick brown fox jumps over the lazy dog. Once upon a time";
    var tok_if = tok_state.*.tokenizer();
    const token_ids = tok_if.encode(bench_prompt) catch {
        eprint("Benchmark: tokenizer encode failed\n", .{});
        return false;
    };
    defer allocator.free(token_ids);
    const n_prompt = token_ids.len;
    const n_gen = cli.max_tokens;

    // Prefill (batched when model supports it, sequential fallback)
    const ts_start = sim_clock.monoNano();
    _ = model.prefill(token_ids) catch {
        eprint("Benchmark: prefill failed\n", .{});
        return false;
    };
    const ts_prefill = sim_clock.monoNano();

    // Decode
    var last: u32 = math_ops.argmax(model.getLogits());
    var gen_count: u32 = 0;
    var decode_failed = false;
    while (gen_count < n_gen) {
        if (isEogToken(last, eog)) break;
        last = model.forward(last) catch |err| {
            eprint("benchmark: decode forward failed: {}\n", .{err});
            decode_failed = true;
            break;
        };
        last = math_ops.argmax(model.getLogits());
        gen_count += 1;
    }
    const ts_end = sim_clock.monoNano();

    const prefill_us = elapsedUs(ts_start, ts_prefill);
    const decode_us = elapsedUs(ts_prefill, ts_end);
    const prefill_tps: f64 = if (prefill_us > 0) @as(f64, @floatFromInt(n_prompt)) / (@as(f64, @floatFromInt(prefill_us)) / 1e6) else 0;
    const decode_tps: f64 = if (decode_us > 0) @as(f64, @floatFromInt(gen_count)) / (@as(f64, @floatFromInt(decode_us)) / 1e6) else 0;
    const prefill_ms = @as(f64, @floatFromInt(prefill_us)) / 1000.0;
    const decode_ms = @as(f64, @floatFromInt(decode_us)) / 1000.0;

    // A failed or empty decode must not print success stats first: a
    // reader parsing the JSON line before checking the exit code would
    // record a partial run (fewer tokens, same name) as the benchmark.
    // perf-gate checks the exit code, but other consumers may not.
    if (decode_failed or gen_count == 0) {
        eprint("Benchmark: decode did not complete ({d} tokens); refusing to report stats for an incomplete run\n", .{gen_count});
        return false;
    }

    var buf: [1024]u8 = undefined;
    var dev_buf: [512]u8 = undefined;
    var drv_buf: [512]u8 = undefined;
    var be_buf: [64]u8 = undefined;
    const msg = if (cli.json)
        std.mem.print(&buf,
            \\{{"prefill_tokens":{d},"prefill_ms":{d:.1},"prefill_tps":{d:.1},"decode_tokens":{d},"decode_ms":{d:.1},"decode_tps":{d:.1},"ttft_ms":{d:.1},"backend_name":"{s}","device_name":"{s}","driver_version":"{s}","build_mode":"{s}","clock_level":"unpinned"}}
            \\
        , .{ n_prompt, prefill_ms, prefill_tps, gen_count, decode_ms, decode_tps, prefill_ms, jsonEscaped(bench_backend_name, &be_buf), jsonEscaped(bench_device_name, &dev_buf), jsonEscaped(bench_driver_version, &drv_buf), display_mod.build_mode })
    else
        std.mem.print(&buf,
            \\
            \\Benchmark Results:
            \\  Prefill: {d} tokens in {d:.1} ms ({d:.1} tok/s)
            \\  Decode:  {d} tokens in {d:.1} ms ({d:.1} tok/s)
            \\  TTFT:    {d:.1} ms
            \\
        , .{ n_prompt, prefill_ms, prefill_tps, gen_count, decode_ms, decode_tps, prefill_ms });
    if (msg) |m| {
        if (!writeAllStdout(m)) return false;
    } else |_| {
        eprint("Benchmark: result formatting failed\n", .{});
        return false;
    }
    return true;
}

/// Most context lengths `--frontier-ctx` takes.
const max_frontiers = 16;
/// `--frontier-ctx` when the flag is absent.
const default_frontier_ctx = "512,2048,8192";

/// Parse a `--frontier-ctx` list into `buf`, sorted ascending and deduped:
/// the benchmark prefills incrementally, so each frontier extends the
/// previous one, and a repeated length has nothing left to prefill.
/// Empty entries (a trailing or doubled comma) are dropped, not parsed
/// as zero. Errors: InvalidFrontier for an entry that is not a positive
/// integer, TooManyFrontiers past `max_frontiers` distinct lengths.
fn parseFrontierCtx(list: []const u8, buf: *[max_frontiers]u32) error{ InvalidFrontier, TooManyFrontiers }![]u32 {
    var n: usize = 0;
    var it = std.mem.splitScalar(u8, list, ',');
    while (it.next()) |s| {
        const trimmed = std.mem.trim(u8, s, " ");
        if (trimmed.len == 0) continue;
        const v = std.fmt.parseInt(u32, trimmed, 10) catch return error.InvalidFrontier;
        if (v == 0) return error.InvalidFrontier;
        var dup = false;
        for (buf[0..n]) |existing| {
            if (existing == v) dup = true;
        }
        if (dup) continue;
        if (n == buf.len) return error.TooManyFrontiers;
        buf[n] = v;
        n += 1;
    }
    if (n == 0) return error.InvalidFrontier;
    std.mem.sort(u32, buf[0..n], {}, std.sort.asc(u32));
    return buf[0..n];
}

/// Frontier benchmark (ds4-bench style): snapshot KV at each context frontier,
/// measure prefill and generation throughput separately per length.
/// Mirrors ds4's approach: greedy probe at each frontier, restore state, continue.
fn runFrontierBench(model: *Model, tok_state: anytype, allocator: std.mem.Allocator, cli: anytype, eog: anytype) bool {
    var frontiers_buf: [max_frontiers]u32 = undefined;
    // parseCli already rejected a list this fails on.
    const frontiers = parseFrontierCtx(cli.frontier_ctx, &frontiers_buf) catch unreachable;
    const n_frontiers = frontiers.len;

    // Build a prompt long enough to cover the largest frontier.
    const max_ctx = frontiers[n_frontiers - 1];
    var tok_if = tok_state.*.tokenizer();

    // Repeat a filler sentence to fill max_ctx tokens.
    const filler = "The quick brown fox jumps over the lazy dog. ";
    const filler_ids = tok_if.encode(filler) catch {
        eprint("frontier-bench: encode failed\n", .{});
        return false;
    };
    defer allocator.free(filler_ids);
    if (filler_ids.len == 0) {
        eprint("frontier-bench: empty filler token list\n", .{});
        return false;
    }
    var full_prompt: std.ArrayList(u32) = .empty;
    defer full_prompt.deinit(allocator);
    while (full_prompt.items.len < max_ctx) {
        full_prompt.appendSlice(allocator, filler_ids) catch |err| {
            eprint("frontier-bench: out of memory building prompt: {}\n", .{err});
            return false;
        };
    }
    const prompt = full_prompt.items[0..@min(full_prompt.items.len, max_ctx)];

    const probe_tokens: u32 = 16; // greedy probe length at each frontier
    var cursor: usize = 0; // tokens prefilled so far

    if (!cli.json) eprint("\nFrontier Benchmark ({d} frontiers, {d} probe tokens each):\n", .{ n_frontiers, probe_tokens });
    if (cli.json) _ = std.posix.system.write(stdout_file.handle, "[", 1);

    // Comma goes before each element and only when one was already written, so
    // a skipped frontier (duplicate or zero context) cannot leave a trailing one.
    var emitted: usize = 0;
    var snapshot_failed = false;
    frontier_failed: for (frontiers) |ctx_len| {
        // Prefill from cursor to ctx_len. `cursor` saturates at prompt.len, so
        // a frontier below it has nothing left to prefill.
        const end = @min(ctx_len, prompt.len);
        if (end <= cursor) continue;
        const slice = prompt[cursor..end];

        const ts0 = sim_clock.monoNano();
        _ = model.prefill(slice) catch {
            eprint("frontier-bench: prefill failed at ctx={d}\n", .{ctx_len});
            break;
        };
        const ts1 = sim_clock.monoNano();
        cursor = end;

        // Export KV snapshot before probe (64 MB should cover most models at frontier sizes).
        const kv_export_cap: usize = 64 * 1024 * 1024;
        const kv_snapshot_buf = allocator.alloc(u8, kv_export_cap) catch {
            // Without a snapshot the probe tokens stay in the KV cache and
            // corrupt every later frontier's prefill, so a number taken on
            // that state is not the frontier it names. Refuse the run
            // instead of reporting it: a warning beside a result line
            // reads as a result a later reader can copy.
            eprint("frontier-bench: KV snapshot allocation failed at ctx={d}; refusing to report frontiers measured on probe-polluted state\n", .{ctx_len});
            snapshot_failed = true;
            break :frontier_failed;
        };
        defer allocator.free(kv_snapshot_buf);
        const kv_snap_len: usize = model.exportKvPrefix(kv_snapshot_buf, cursor);
        if (kv_snap_len == 0) {
            // Only Gemma4 implements export/importKvPrefix today; the soft
            // stub returns 0 for every other arch. Without the snapshot the
            // probe stays in KV (and SSM state) and every later frontier
            // prefills at positions offset by the probe length, so its
            // t/s names a context the run never built. Fail the run here
            // rather than emit clean-looking numbers for polluted state.
            // A model that adds the pair (plus save/restoreSsmState where
            // it has recurrent layers) runs the full bench unchanged.
            eprint("frontier-bench: model cannot snapshot KV state at ctx={d} (exportKvPrefix returned 0); refusing to report frontiers measured on probe-polluted state\n", .{ctx_len});
            snapshot_failed = true;
            break :frontier_failed;
        }

        // Greedy probe starting from the last prefill logits.
        var last = math_ops.argmax(model.getLogits());
        var gen: u32 = 0;
        const ts_dec_start = sim_clock.monoNano();
        while (gen < probe_tokens) : (gen += 1) {
            if (isEogToken(last, eog)) break;
            last = model.forward(last) catch |err| {
                eprint("frontier-bench: decode forward failed: {}\n", .{err});
                break;
            };
            last = math_ops.argmax(model.getLogits());
        }
        const ts2 = sim_clock.monoNano();

        // Restore KV state to the snapshot so the next frontier continues cleanly.
        // A failed restore leaves the probe in KV, so this frontier's own
        // numbers stand but every later one is measured at a position the
        // probe offset. Emit this frontier, then refuse the rest of the run
        // (snapshot_failed below fails it) instead of warning beside them.
        if (!model.importKvPrefix(kv_snapshot_buf[0..kv_snap_len], cursor)) {
            eprint("frontier-bench: KV snapshot restore failed at ctx={d}; refusing to report later frontiers measured on probe-polluted state\n", .{ctx_len});
            snapshot_failed = true;
        }

        const pf_us: i64 = elapsedUs(ts0, ts1);
        const dec_us: i64 = elapsedUs(ts_dec_start, ts2);
        const pf_tps: f64 = if (pf_us > 0) @as(f64, @floatFromInt(slice.len)) / (@as(f64, @floatFromInt(pf_us)) / 1e6) else 0;
        const dec_tps: f64 = if (dec_us > 0 and gen > 0) @as(f64, @floatFromInt(gen)) / (@as(f64, @floatFromInt(dec_us)) / 1e6) else 0;
        // A frontier whose probe generated nothing (first token already
        // EOG, or the first forward failed) has no decode reading: storing
        // decode_tps 0.0 beside a completed element lets a reader record a
        // floor any later run passes. Refuse this frontier (the run already
        // fails below on the missing element) instead of emitting zeros.
        if (gen == 0 or dec_us <= 0) {
            eprint("frontier-bench: probe at ctx={d} generated no tokens; refusing to report an empty decode reading\n", .{ctx_len});
            break :frontier_failed;
        }

        var buf: [1024]u8 = undefined;
        var dev_buf: [512]u8 = undefined;
        var drv_buf: [512]u8 = undefined;
        var be_buf: [64]u8 = undefined;
        if (cli.json) {
            const msg = std.mem.print(&buf, "{{\"ctx\":{d},\"prefill_tokens\":{d},\"prefill_tps\":{d:.1},\"decode_tps\":{d:.1},\"backend_name\":\"{s}\",\"device_name\":\"{s}\",\"driver_version\":\"{s}\",\"build_mode\":\"{s}\",\"clock_level\":\"unpinned\"}}", .{ ctx_len, slice.len, pf_tps, dec_tps, jsonEscaped(bench_backend_name, &be_buf), jsonEscaped(bench_device_name, &dev_buf), jsonEscaped(bench_driver_version, &drv_buf), display_mod.build_mode }) catch {
                snapshot_failed = true;
                break;
            };
            if (emitted > 0 and !writeAllStdout(",")) snapshot_failed = true;
            if (writeAllStdout(msg)) {
                emitted += 1;
            } else {
                snapshot_failed = true;
            }
        } else {
            const msg = std.mem.print(&buf, "  ctx={d:6}: prefill {d:.1} t/s  decode {d:.1} t/s  (prefill {d} tok)\n", .{ ctx_len, pf_tps, dec_tps, slice.len }) catch {
                // Formatting failure on one frontier must not silently drop
                // it: count it as failed so the run refuses below.
                snapshot_failed = true;
                break;
            };
            if (writeAllStdout(msg)) {
                emitted += 1;
            } else {
                snapshot_failed = true;
            }
        }
        // A failed restore was reported above with this frontier's numbers
        // already emitted; stop here so no later frontier is measured (or
        // reported) on the probe-polluted state it left behind.
        if (snapshot_failed) break;
    }
    if (cli.json and !writeAllStdout("]\n")) snapshot_failed = true;
    // Fewer results than cases means a frontier never reached the timed
    // work (duplicate context, prompt truncated by OOM, prefill failure):
    // a reader counting JSON elements against `--frontier-ctx` would
    // silently miss a case, so fail the run instead of warning. Stdout
    // stays a valid JSON array of what did run.
    if (snapshot_failed) return false;
    if (emitted < n_frontiers) {
        eprint("frontier-bench: {d} of {d} requested frontiers produced a result; refusing the run as incomplete\n", .{ emitted, n_frontiers });
        return false;
    }
    return true;
}

/// Target architectures listed in `--help`. DFlash2 is a drafter (`--draft-model`), not a target.
const supported_arch_help = blk: {
    const order = [_]Arch{
        .gemma4, .diffusion_gemma, .qwen35, .qwen4exp, .qwen4_exp, .deepseek4, .llama4,
    };
    var acc: []const u8 = "";
    for (order) |a| {
        if (acc.len > 0) acc = acc ++ ", ";
        acc = acc ++ a.buildFlag();
    }
    for (@typeInfo(Arch).@"enum".field_names) |f| {
        const a: Arch = @field(Arch, f);
        if (a == .dflash2) continue;
        var found = false;
        for (order) |o| {
            if (o == a) found = true;
        }
        if (!found) @compileError("supported_arch_help missing " ++ f);
    }
    break :blk acc;
};

const usage_text =
    \\agave: Zig LLM inference engine
    \\
    \\USAGE:
    \\  agave [OPTIONS] <model.gguf|model-dir/> [prompt]
    \\  agave [OPTIONS] -- <model.gguf|model-dir/> [prompt]
    \\  echo "prompt" | agave model.gguf
    \\
    \\ARGUMENTS:
    \\  <model.gguf|model-dir/>  Path to GGUF model file or SafeTensors directory
    \\  [prompt]                 Text prompt (omit for interactive REPL)
    \\
    \\GENERAL:
    \\  -h, --help             Show this help message and exit
    \\  -v, --version          Print version and exit
    \\  -q, --quiet            Suppress banner and stats (raw output only)
    \\                         Short boolean flags may be clustered (e.g. -qV)
    \\      --color <MODE>     Color mode: auto, always, never [default: auto]
    \\      --no-color         Disable colored output (same as --color=never; do not combine with --color)
    \\
    \\GENERATION:
    \\  -n, --max-tokens <N>      Maximum tokens to generate [default: 512]
    \\  -t, --temperature <T>     Sampling temperature, 0 = greedy [default: 0]
    \\      --top-p <P>           Nucleus sampling threshold [default: 1.0]
    \\      --top-k <K>           Top-k sampling, 0 = disabled [default: 0]
    \\      --repeat-penalty <R>  Repetition penalty [default: 1.0]
    \\      --min-p <P>           Min-p sampling: keep tokens with prob >= P * max_prob [default: 0]
    \\      --dry-multiplier <M>  DRY n-gram repetition penalty multiplier [default: 0 = disabled]
    \\      --dry-length <N>      DRY minimum n-gram length [default: 2]
    \\      --xtc-probability <P> XTC exclude-top-choices probability [default: 0]
    \\      --xtc-threshold <T>   XTC probability threshold [default: 0.1]
    \\      --mirostat-mode <N>   Mirostat sampling: 0=off, 2=Mirostat 2.0 [default: 0]
    \\      --mirostat-tau <T>    Mirostat target entropy [default: 5.0]
    \\      --mirostat-eta <E>    Mirostat learning rate [default: 0.1]
    \\      --seed <N>            Random seed for sampling [default: random]
    \\      --sim-clock-ms <MS>   Pin every clock read to a virtual epoch-ms start, so a
    \\                            run replays from one value: durations read 0 and
    \\                            sleeps advance virtual time [default: real clock]
    \\      --system <TEXT>       System prompt for chat formatting
    \\      --grammar <FILE>      GBNF grammar file for constrained decoding
    \\      --grammar-string <G>  Inline GBNF grammar string
    \\      --json-output         Constrain generation to valid JSON via grammar (not output format; see --json)
    \\      --json-schema <JSON>  Inline JSON schema string (not a file) for constrained decoding
    \\
    \\BACKEND & MODEL:
    \\      --backend <BE>        Compute backend: auto, cpu, metal, vulkan, cuda, rocm, webgpu [default: auto]
    \\      --device <N>          GPU device index for CUDA/ROCm/Vulkan [default: 0]
    \\      --list-devices        List available compute devices and exit
    \\      --ctx-size <N|auto>   Context window size; 0 = full, auto = fit to memory [default: 4096 or model limit]
    \\      --allow-cpu-fallback  Not implemented; GPU backends fail closed (flag only warns)
    \\      --mmap                Skip the eager page-in warmup; weights stay mmap'd either way
    \\      --prefill-batch-size <N>  Prefill chunk size in tokens [default: 512]
    \\
    \\KV CACHE:
    \\      --kv-type <TYPE>      KV cache quantization [default: f16]
    \\                            Types: f32, f16, q8_0/q8, int8/i8, fp8/fp8_e4m3, nvfp4/fp4, nvfp4_ds_mla,
    \\                                   turbo2/tq2, turbo3/tq3, turbo4/tq4, planar2/pq2, planar3/pq3,
    \\                                   planar4/pq4, iso2/iq2, iso3/iq3, iso4/iq4, rotor2/rq2,
    \\                                   rotor3/rq3, rotor4/rq4
    \\                            Preset: turbo (K=q8_0, V=turbo4)
    \\      --kv-type-k <TYPE>    KV key quantization (overrides --kv-type, alias: --cache-type-k)
    \\      --kv-type-v <TYPE>    KV value quantization (overrides --kv-type, alias: --cache-type-v)
    \\      --kv-tiers <TIERS>    Tiered KV cache (unified-memory backends only): vram+ram, vram+ram+ssd [default: off]
    \\      --kv-ram-budget <GB>  RAM tier budget, integer GB (requires --kv-tiers) [default: 50% of free RAM]
    \\      --kv-ssd-path <PATH>  SSD tier file path (requires --kv-tiers with ssd)
    \\      --kv-ssd-budget <GB>  SSD tier budget, integer GB (requires --kv-tiers with ssd) [default: 10]
    \\      --kv-eviction <POL>   KV eviction policy: none, norm, tri [default: none] (Gemma 4 only)
    \\      --kv-budget <N>       Max KV positions to keep during eviction [default: 80% of ctx-size]
    \\      --no-kv-cache         Disable KV cache (prefill-only / embedding; no decode)
    \\
    \\SERVER:
    \\  -s, --serve            Start HTTP server (OpenAI + Anthropic API)
    \\  -p, --port <PORT>      Server port [default: 49453] (falls back to AGAVE_PORT)
    \\      --host <ADDR>      Bind address: IPv4, localhost, 0.0.0.0, or 0 [default: 127.0.0.1]
    \\                         Non-loopback binds require --api-key (or AGAVE_API_KEY)
    \\                         Falls back to AGAVE_HOST when --host is omitted
    \\      --api-key <KEY>    API key for server auth (prefer AGAVE_API_KEY; CLI arg is visible in ps)
    \\                         When both are set, AGAVE_API_KEY wins
    \\      --sleep-after <N>  Enter sleep mode after N seconds idle (0 = disabled)
    \\      --max-batch-size <N>  Max concurrent batched requests [default: 8]
    \\                           (admission is one-at-a-time until per-request
    \\                           paged KV is wired)
    \\      --rate-limit-rpm <N>  Max requests/min (0 = unlimited; enables rate limiting)
    \\      --rate-limit-tpm <N>  Max prompt tokens/min (0 = unlimited; enables rate limiting)
    \\      --conv-store <PATH> Persist web-UI conversations to JSON [default: <cache>/agave/conversations.json]
    \\      --no-conv-store    Do not persist or restore web-UI conversations
    \\
    \\PARALLELISM:
    \\      --tp <N>              Tensor parallelism degree [default: 1; 1 or 2 (2-rank pair)]
    \\      --pp <N>              Pipeline parallelism stages [default: 1; 1 or 2]
    \\      --peers <ADDR>        Peer address (e.g. 192.168.0.2 or localhost for same-node)
    \\      --peer-token <KEY>    Shared secret authenticating TP/PP/disagg peers over TCP (prefer AGAVE_PEER_TOKEN; at least 16 chars; set on every rank)
    \\      --rank <N>            This node's rank for TP/PP/disagg [default: 0]
    \\      --transport <TYPE>    IPC transport: auto, tcp, shm, nccl [default: auto]
    \\      --disagg              Disaggregated prefill/decode (rank 0 prefills, rank 1 decodes)
    \\
    \\SPECULATIVE DECODING:
    \\      --draft-model <PATH>  Draft model GGUF for speculative decoding
    \\      --mtp-model <PATH>    MTP weight file (safetensors) for multi-token prediction
    \\      --spec-mode <MODE>    Speculative mode: auto, none, standard, ddtree, self, ngram, suffix, lookahead, mtp, medusa, eagle, eagle3, mlp, pflash, dspark, dflash2, dflash
    \\  -K, --spec-tokens <N>     Draft tokens per speculation round [default: 5]
    \\      --tree-budget <N>     DDTree node budget [default: 64]
    \\      --draft-layers <N>    Layers for self-speculative draft [default: auto]
    \\      --spec-token-map <F>  FR-Spec token frequency map (one token ID per line);
    \\                           restricts drafting to those tokens
    \\      --pflash-alpha <F>    PFlash block selection threshold (0.0-2.0) [default: 0.85]
    \\      --pflash-block-size <N>  PFlash scoring block size in tokens [default: 64]
    \\      --pflash-scorer <PATH>  Separate model for PFlash block scoring (defaults to --draft-model)
    \\
    \\ADAPTERS & DIFFUSION:
    \\      --lora <PATH>         Merge LoRA adapter GGUF at load time into base weights
    \\      --diffusion-steps <N> DiffusionGemma denoising steps [default: 16]
    \\      --diffusion-canvas <N> DiffusionGemma canvas length [default: 256]
    \\      --diffusion-confidence <F>  Diffusion acceptance confidence (0.0-1.0) [default: 0.5]
    \\      --dir-steering-file <PATH>  Directional steering f32 vector (n_layers × n_embd floats)
    \\      --dir-steering-ffn <F>      Steering scale for FFN outputs [default: 1.0 with file]
    \\      --dir-steering-attn <F>     Steering scale for attention outputs [default: 0]
    \\
    \\OPTIMIZATION:
    \\      --megakernel          Enable fused FFN megakernels (3→1 dispatch per layer)
    \\      --power <N>                  Target GPU utilisation percent (1-100)
    \\
    \\EXPERT STREAMING:
    \\      --vram-budget <GIB>          Cap GPU memory for cached weights in GiB (e.g. 20, 0.5, or auto)
    \\      --vram-budget-policy <P>     Eviction order when full: mru (default) or lru
    \\      --ssd-streaming              Stream MoE experts from SSD
    \\      --ssd-cache-slots <N>        LRU expert cache size [default: from RAM]
    \\      --expert-profile-out <FILE>  Save expert activation profile
    \\      --expert-profile-in <FILE>   Load expert activation profile for cache warming
    \\
    \\MULTIMODAL:
    \\      --mmproj <PATH>    Path to vision projector GGUF (mmproj file)
    \\      --image <PATH>     Path to image file (PNG or PPM P6)
    \\      --video <PATH>     Path to video file (frames extracted via ffmpeg)
    \\      --video-fps <N>    Video frame sampling rate (default: 1 fps)
    \\
    \\DIAGNOSTICS:
    \\  -V, --verbose          Show technical details (params, load times, EOG)
    \\  -d, --debug            Enable debug logging (token IDs with top-2 logprobs, layer timing); implies --verbose
    \\      --json             Output results as JSON (implies --quiet). Same as --output json
    \\  -o, --output <FMT>     Output format: auto, text, or json [default: auto].
    \\                         auto stays text on a pipe. Place it before the command.
    \\                         agave calibrate --output is still the .cal path
    \\      --model-info       Print model metadata and exit (supports --json)
    \\      --profile          Profile per-op timing (halves throughput)
    \\      --benchmark        Run decode benchmark: prefill + decode, print stats (supports --json)
    \\      --frontier-bench             Frontier benchmark (snapshot KV at each context)
    \\      --frontier-ctx <LIST>        Comma-separated context lengths for frontier bench
    \\
    \\ENVIRONMENT:
    \\  NO_COLOR             Disable colored output when set (https://no-color.org)
    \\  TERM                 Set to dumb to disable color and TTY decorations
    \\  AGAVE_API_KEY        API key for server auth (preferred over --api-key; wins if both set)
    \\                         Empty/whitespace is unset (does not override --api-key)
    \\  AGAVE_PEER_TOKEN     Shared secret for TP/PP/disagg TCP peer auth (preferred over --peer-token; wins if both set; at least 16 chars)
    \\  AGAVE_PORT           Server port when --port is omitted [default: 49453]
    \\                         Empty/whitespace is unset; --port wins if both set
    \\  AGAVE_HOST           Server bind address when --host is omitted [default: 127.0.0.1]
    \\                         Empty/whitespace is unset; --host wins if both set
    \\  AGAVE_VISION_DEBUG   Dump vision encoder intermediate buffers when set to 1
    \\  AGAVE_DF2_DEBUG      Dump DFlash2 speculation-round traces when set to 1
    \\                       (1 enables, 0 disables; any other value warns and stays off)
    \\  TMPDIR               Base directory for extracted video frames (absolute only; fallback: XDG_CACHE_HOME, platform cache dir)
    \\  HF_TOKEN             HuggingFace API token for private repos (used by pull)
    \\  HF_ENDPOINT          HuggingFace API base URL, for a mirror or air-gapped
    \\                       gateway (used by pull) [default: https://huggingface.co]
    \\  HF_HOME              Custom HuggingFace cache directory (absolute only; used by pull)
    \\  XDG_CACHE_HOME       Cache base for pull, conversations, Vulkan pipeline cache (absolute only; fallback: ~/Library/Caches on macOS, ~/.cache elsewhere)
    \\  GITHUB_TOKEN         GitHub token for `agave update` rate limits (optional)
    \\                       Empty/whitespace is unset; update runs unauthenticated without it
    \\
    \\EXAMPLES:
    \\  agave model.gguf                          Interactive REPL
    \\  agave model.gguf "What is 2+2?"           Single prompt
    \\  agave model.gguf --quiet "Hello" > out.txt     Pipe output (no banner)
    \\  agave model.gguf --serve --port 3000      HTTP server on port 3000
    \\  agave model.gguf --serve --host 0          HTTP server on all interfaces
    \\  agave model.gguf -t 0.7 --top-p 0.9 "Tell me a joke"
    \\  agave model.gguf --backend cpu "Hello"    Force CPU backend
    \\  agave ./gemma-4-e4b/ "Hello"              Load SafeTensors directory
    \\  echo "Explain TCP" | agave model.gguf     Pipe prompt from stdin
    \\  agave model.gguf --json "Hello"           JSON output with stats
    \\  agave model.gguf --json --model-info      Model metadata as JSON
    \\  agave model.gguf --kv-type tq4 "Hello"   TurboQuant KV cache (saves VRAM)
    \\  agave model.gguf --ctx-size 0 "Hello"    Use full model context window
    \\  agave model.gguf --ctx-size auto "Hello"  Auto-fit context to available memory
    \\  agave model.gguf --image pic.png "What's this?"  Vision (auto-detects mmproj)
    \\  agave model.gguf --json-output "Generate a user profile"  Force JSON output
    \\  agave model.gguf --grammar-string 'root ::= "yes" | "no"' "Is sky blue?"
    \\  agave model.gguf --json-schema '{"type":"object","properties":{"name":{"type":"string"}}}' "User info"
    \\  agave target.gguf --draft-model draft.gguf "Hello"    Speculative decoding (DDTree)
    \\  agave model.gguf --spec-mode self --draft-layers 9 "Hello"  Self-speculative
    \\  agave model.gguf --megakernel "Hello"                 Fused FFN megakernel
    \\  agave model.gguf --benchmark --json                   Benchmark with JSON output
    \\
    \\SUBCOMMANDS:
    \\  agave pull <org/repo>                    Download model from HuggingFace
    \\  agave pull <org/repo> --quant Q4_K_M     Download specific quantization
    \\  agave pull <org/repo> --list             List available model files
    \\  agave calibrate <model.gguf|model-dir/>   Generate TriAttention calibration data
    \\  agave update [--check]                   Replace this binary with the latest release
    \\  agave schema [command]                   Print the CLI spec document (no model)
    \\  agave version                            Print the version (JSON with -o json)
    \\  agave -- schema                          Run a model file named schema
    \\  agave help <topic>                       Show help for a subcommand (e.g. pull, calibrate, update)
    \\
    \\SUPPORTED ARCHITECTURES:
    \\  
++ supported_arch_help ++
    \\
    \\
    \\REPL COMMANDS:
++ repl_help;

fn printUsage() void {
    _ = std.posix.system.write(stdout_file.handle, usage_text.ptr, usage_text.len);
}

// ── Formatting helpers ───────────────────────────────────────────

fn elapsedMs(start: i64) u64 {
    return @intCast(@max(milliTimestamp() - start, 0));
}

const EogTokens = struct { ids: [max_eog_ids]u32, len: usize };

/// Collect additional EOS/EOG token IDs from GGUF metadata.
fn getEogTokens(fmt_iface: Format, primary_eos: u32) EogTokens {
    var result: EogTokens = .{ .ids = undefined, .len = 0 };
    result.ids[0] = primary_eos;
    result.len = 1;
    // Check for EOG token arrays or single-value EOG IDs from GGUF metadata
    const array_keys = [_][]const u8{
        "tokenizer.ggml.eog_token_id",
        "tokenizer.ggml.eot_token_id",
    };
    for (array_keys) |key| {
        if (fmt_iface.getMetaU32Array(key)) |ids| {
            for (ids) |id| {
                if (id != primary_eos and result.len < result.ids.len) {
                    result.ids[result.len] = id;
                    result.len += 1;
                }
            }
        } else if (fmt_iface.getMetaU32(key)) |id| {
            if (id != primary_eos and result.len < result.ids.len) {
                result.ids[result.len] = id;
                result.len += 1;
            }
        }
    }
    return result;
}

fn isEogToken(token: u32, eog: anytype) bool {
    for (eog.ids[0..eog.len]) |id| {
        if (token == id) return true;
    }
    return false;
}

// ── Main ─────────────────────────────────────────────────────────

/// Process entry: dispatches subcommands, otherwise loads the model and runs generation, the REPL or the server.
pub fn main(init: std.process.Init) !void {
    g_io = init.io;
    init_args = init.minimal.args;
    g_environ = init.environ_map;
    const allocator = init.gpa;

    // Fail fast on malformed debug toggles before any subcommand dispatches:
    // `pull`/`update` never reach `parseCli`, and a `=true` typo there would
    // otherwise read as a silently-off switch. `vision.zig` reads
    // `AGAVE_VISION_DEBUG` lazily via `getenv`; warn once here so every path
    // names the bad value the same way.
    for ([_]struct { name: []const u8, value: ?[]const u8 }{
        .{ .name = "AGAVE_DF2_DEBUG", .value = g_environ.get("AGAVE_DF2_DEBUG") },
        .{ .name = "AGAVE_VISION_DEBUG", .value = g_environ.get("AGAVE_VISION_DEBUG") },
    }) |flag| {
        if (config.unsupportedEnvFlagValue(flag.value)) |bad| {
            eprint("Warning: {s}='{s}' is not 1 or 0; the flag stays off\n", .{ flag.name, bad });
        }
    }

    // Check for subcommands before CLI parsing
    if (checkSubcommand(allocator)) return;

    var cli = parseCli(allocator) orelse return;

    // ── Load model format ────────────────────────────────────────
    const load_start = milliTimestamp();

    // Detect format: directory → SafeTensors, else → GGUF
    const is_dir = blk: {
        const dir = Io.Dir.cwd().openDir(g_io, cli.model_path, .{}) catch break :blk false;
        dir.close(g_io);
        break :blk true;
    };

    var gguf_file: ?GGUFFile = null;
    var st_dir: ?SafeTensorsDir = null;
    var lora_handle: lora_mod.Handle = .{ .allocator = allocator };
    defer {
        lora_handle.dispose();
        if (gguf_file) |*g| g.deinit();
        if (st_dir) |*s| s.deinit();
    }

    var fmt: Format = undefined;
    if (is_dir) {
        st_dir = SafeTensorsDir.open(allocator, cli.model_path) catch |e| {
            var mpath_buf: [display_mod.max_path_log_len]u8 = undefined;
            eprint("Error: failed to open safetensors dir '{s}': {}\n", .{ display_mod.sanitizePathForLog(&mpath_buf, cli.model_path), e });
            if (e == error.FileNotFound or e == error.NotDir)
                eprint("  Directory does not exist or is not a valid SafeTensors directory.\n", .{})
            else if (e == error.OutOfMemory)
                eprint("  Not enough memory to load model metadata.\n", .{});
            failureExit();
        };
        fmt = st_dir.?.format();
        if (cli.lora_path != null) eprint("Warning: --lora is only supported for GGUF models; ignored for SafeTensors\n", .{});
    } else {
        gguf_file = GGUFFile.open(allocator, cli.model_path) catch |e| {
            if (e == error.FileNotFound) {
                var mpath_buf: [display_mod.max_path_log_len]u8 = undefined;
                eprint("Error: '{s}' does not exist. Check the path and try again.\n", .{display_mod.sanitizePathForLog(&mpath_buf, cli.model_path)});
            } else {
                var mpath_buf: [display_mod.max_path_log_len]u8 = undefined;
                eprint("Error: failed to open '{s}': {}\n", .{ display_mod.sanitizePathForLog(&mpath_buf, cli.model_path), e });
            }
            if (e == error.FileNotFound) {
                if (std.mem.findScalar(u8, cli.model_path, '/') == null and
                    std.mem.findScalar(u8, cli.model_path, '.') == null)
                {
                    const subs = [_][]const u8{ "pull", "calibrate", "update", "schema", "version", "help" };
                    for (subs) |sub| {
                        if (std.mem.eql(u8, cli.model_path, sub) or closeMatch(cli.model_path, sub)) {
                            eprint("  Did you mean 'agave {s}'?\n", .{sub});
                            break;
                        }
                    }
                }
            } else if (e == error.InvalidMagic)
                eprint("  Not a valid GGUF file. Expected GGUF magic bytes.\n", .{})
            else if (e == error.UnsupportedVersion)
                eprint("  GGUF version not supported. Agave supports v2 and v3.\n", .{})
            else if (e == error.FileTooSmall)
                eprint("  File is too small to be a valid GGUF model.\n", .{});
            failureExit();
        };
        // Apply LoRA adapter (load-time merge into base weights as F32).
        if (cli.lora_path) |lp| {
            lora_handle = lora_mod.applyLoraGguf(allocator, &gguf_file.?, lp) catch |e| {
                eprint("Error: failed to apply LoRA '{s}': {}\n", .{ lp, e });
                failureExit();
            };
            eprint("lora: merged adapter '{s}' ({d} tensors overridden)\n", .{ lp, gguf_file.?.lora_overrides.count() });
        }
        fmt = gguf_file.?.format();
    }
    const load_ms = elapsedMs(load_start);

    const arch_str = fmt.getMetaStr("general.architecture") orelse
        fmt.getMetaStr("model_type") orelse "unknown";
    const name = fmt.getMetaStr("general.name") orelse
        fmt.getMetaStr("model_type") orelse "agave";
    const quant = Format.getQuantName(fmt);

    const arch = Arch.detect(arch_str) orelse {
        eprint("Error: unsupported architecture '{s}'\n", .{arch_str});
        eprint("  Supported: {s}\n", .{supported_arch_help});
        failureExit();
    };

    if (!arch.isEnabled()) {
        eprint("Error: {s} model support disabled at compile time\n", .{arch.displayName()});
        eprint("  Rebuild with -Denable-{s}=true to enable.\n", .{arch.buildFlag()});
        failureExit();
    }

    // qwen4exp PLE table is tens of GB: never fault it in at load.
    if (arch == .qwen4exp and !cli.use_mmap) {
        cli.use_mmap = true;
        if (!g_quiet) eprint("qwen4exp: enabling --mmap so the PLE table stays demand-paged\n", .{});
    }

    // ── Backend selection ─────────────────────────────────────────
    var bs = BackendState{};
    bs.init(allocator, cli.backend_choice, g_io, cli.device_id);
    defer if (bs.pool) |*p| p.deinit();
    const be = bs.be;
    const be_name = bs.name;

    // Bound cached weight uploads before any weight is touched, so the very
    // first prefill already streams instead of allocating past VRAM.
    const vram_budget = resolveVramBudget(&cli, be);
    if (vram_budget > 0) {
        be.setWeightBudget(vram_budget, cli.vram_budget_policy);
        if (!g_quiet) eprint("vram-budget: {d} MB for cached weights, {s} eviction beyond that\n", .{
            vram_budget / (1024 * 1024),
            if (cli.vram_budget_policy == .mru) "MRU" else "LRU",
        });
    }
    // Function scope, not the block above: this must report after inference, not
    // after the setup. Evictions are the cost side of the budget, one re-upload
    // each on the next touch, so a large count means the budget sits below the
    // working set and decode is paying per layer.
    defer if (vram_budget > 0 and !g_quiet) {
        const r = be.weightResidency();
        eprint("vram-budget: {d} MB resident, {d} evictions\n", .{ r.resident / (1024 * 1024), r.evictions });
    };

    // Register mmap'd weight regions for UMA zero-copy GPU access
    if (gguf_file) |g| {
        if (g.mapped_data.len > 0) be.registerHostRegion(g.mapped_data.ptr, g.mapped_data.len);
        for (g.extra_shards.items) |shard| {
            if (shard.len > 0) be.registerHostRegion(shard.ptr, shard.len);
        }
    }
    if (st_dir) |s| {
        for (s.shard_data) |shard| {
            if (shard.data.len > 0) be.registerHostRegion(shard.data.ptr, shard.data.len);
        }
    }

    // ── Display setup ──────────────────────────────────────────────
    const output_mode: display_mod.OutputMode = if (cli.json)
        .json
    else if (g_tty and g_color)
        .tty
    else
        .plain;
    var display = Display.init(output_mode, g_verbose);

    // ── Compute file size (needed for banner and progress) ────────
    const file_size_bytes: usize = if (gguf_file) |g| g.file_size else if (st_dir) |s| s.totalBytes() else 0;
    warnIfBudgetForcesEviction(be, vram_budget, file_size_bytes);

    // ── Banner (printed before loading so user sees info immediately) ─
    const meta_n_embed = fmt.getArchU32(arch_str, "embedding_length") orelse fmt.getMetaU32("hidden_size") orelse 0;
    const meta_n_heads = fmt.getArchU32(arch_str, "attention.head_count") orelse fmt.getMetaU32("num_attention_heads") orelse 0;
    var disp_info = display_mod.ModelInfo{
        .name = name,
        .arch_name = arch.displayNameFor(fmt.getMetaStr("tokenizer.ggml.pre") orelse ""),
        .quant = quant,
        .be_name = be_name,
        .n_layers = fmt.getArchU32(arch_str, "block_count") orelse fmt.getMetaU32("num_hidden_layers") orelse 0,
        .n_embed = meta_n_embed,
        .n_heads = meta_n_heads,
        .n_kv_heads = fmt.getArchU32(arch_str, "attention.head_count_kv") orelse
            fmt.getArchArrayFirstU32(arch_str, "attention.head_count_kv") orelse
            fmt.getArchU32(arch_str, "attention.head_count_kv_global") orelse
            fmt.getMetaU32("num_key_value_heads") orelse 0,
        .head_dim = fmt.getArchU32(arch_str, "attention.key_length") orelse
            fmt.getMetaU32("head_dim") orelse
            if (meta_n_embed > 0 and meta_n_heads > 0) meta_n_embed / meta_n_heads else 0,
        .ff_dim = fmt.getArchU32(arch_str, "feed_forward_length") orelse
            fmt.getArchArrayFirstU32(arch_str, "feed_forward_length") orelse
            fmt.getMetaU32("intermediate_size") orelse 0,
        .vocab_size = if (fmt.getVocab()) |v| @intCast(v.len) else fmt.getArchU32(arch_str, "vocab_size") orelse 0,
        .ctx_size = fmt.getArchU32(arch_str, "context_length") orelse fmt.getMetaU32("max_position_embeddings") orelse 0,
        .rope_theta = fmt.getArchF32(arch_str, "rope.freq_base") orelse fmt.getMetaF32("rope_theta") orelse 0,
        .n_params = if (gguf_file != null) gguf_file.?.totalParams() else if (st_dir != null) st_dir.?.totalParams() else 0,
        .n_experts = fmt.getArchU32(arch_str, "expert_count") orelse fmt.getMetaU32("num_local_experts") orelse fmt.getMetaU32("n_routed_experts") orelse 0,
        .n_experts_used = fmt.getArchU32(arch_str, "expert_used_count") orelse fmt.getMetaU32("num_experts_per_tok") orelse 0,
        .file_size_bytes = file_size_bytes,
        .load_ms = load_ms,
        .warmup_ms = 0, // updated after preload
        .system_mem = backend_mod.detectSystemMem(),
        .tokenizer_pre = fmt.getMetaStr("tokenizer.ggml.pre") orelse "",
        .device_name = bs.be.backendInfo().device_name,
        .driver_version = bs.be.backendInfo().driver_version,
    };

    // ── Recipe defaults ─────────────────────────────────────────
    const recipe = Recipe.match(arch_str, be_name, quant) orelse Recipe.default;
    const applied = recipe.applyDefaults(
        cli.temperature,
        cli.top_p,
        cli.top_k,
        cli.repeat_penalty,
        cli.max_tokens,
        cli.ctx_size,
        cli.user_set,
    );
    cli.temperature = applied.temperature;
    cli.top_p = applied.top_p;
    cli.top_k = applied.top_k;
    cli.repeat_penalty = applied.repeat_penalty;
    cli.max_tokens = applied.max_tokens;
    cli.ctx_size = applied.ctx_size;

    // ── Context size defaults ────────────────────────────────────
    // When ctx_size is 0, check whether the user explicitly passed --ctx-size 0
    // (meaning "use full context") or no one set it (apply smart default cap).
    // This avoids massive KV cache allocations for models with very large
    // context lengths (e.g. 128K). --ctx-size 0 = use model's full context.
    const model_native_ctx = disp_info.ctx_size; // from model metadata
    const ctx_auto_sentinel = std.math.maxInt(u32);
    if (cli.ctx_size == ctx_auto_sentinel) {
        // --ctx-size auto: probe available memory and fit largest safe context
        const avail_mem = backend_mod.detectSystemMem();
        const n_kv = disp_info.n_kv_heads;
        const hd = disp_info.head_dim;
        const nl = disp_info.n_layers;
        if (n_kv > 0 and hd > 0 and nl > 0 and avail_mem > 0) {
            // Per-token KV bytes, in float throughout: bitsPerElement() returns
            // fractional values (e.g. Q8_0 = 8.5) and the three dimensions are
            // u32 read straight from the model file, so an integer product
            // would wrap on hostile metadata. @intFromFloat on a non-integer is
            // UB in ReleaseFast, hence the ceil.
            const kv_bpe = cli.kv_type_k.bitsPerElement() + cli.kv_type_v.bitsPerElement();
            const kv_bytes_f = @as(f64, @floatFromInt(nl)) * @as(f64, @floatFromInt(n_kv)) *
                @as(f64, @floatFromInt(hd)) * @as(f64, kv_bpe) / 8.0;
            const per_token_bytes: usize = if (kv_bytes_f >= @as(f64, @floatFromInt(max_kv_bytes_per_token)))
                max_kv_bytes_per_token
            else
                @intFromFloat(@ceil(kv_bytes_f));
            const model_bytes = disp_info.file_size_bytes;
            // `model_bytes * 2` wraps on a hostile >usize/2 file size and
            // makes the comparison pass with a huge usable budget; compare
            // in the halved domain instead (avail/2 > model <=> avail > 2*model).
            const usable = if (avail_mem / 2 > model_bytes) avail_mem - model_bytes * 2 else avail_mem / 4;
            const kv_budget = std.math.mul(usize, usable, auto_ctx_kv_percent) catch std.math.maxInt(usize);
            const kv_cost = std.math.mul(usize, per_token_bytes, 100) catch std.math.maxInt(usize);
            const fit_ctx = if (per_token_bytes > 0 and per_token_bytes < max_kv_bytes_per_token)
                kv_budget / kv_cost
            else
                default_ctx_size;
            const max_ctx = if (model_native_ctx > 0) @as(usize, model_native_ctx) else auto_ctx_max_without_native;
            cli.ctx_size = @intCast(@max(128, @min(fit_ctx, max_ctx)));
            std.log.info("ctx-size: auto → {d} ({d} MB available, {d} B/token KV)", .{
                cli.ctx_size,
                avail_mem / (1024 * 1024),
                per_token_bytes,
            });
        } else {
            cli.ctx_size = default_ctx_size;
            std.log.info("ctx-size: auto → {d} (insufficient metadata for auto-fit)", .{cli.ctx_size});
        }
    } else if (cli.ctx_size == 0 and !cli.no_kv_cache) {
        if (cli.user_set.ctx_size) {
            // User explicitly passed --ctx-size 0 → use model's full context
            cli.ctx_size = if (model_native_ctx > 0) model_native_ctx else default_ctx_size;
        } else {
            // No user or recipe override → apply smart default cap
            cli.ctx_size = if (model_native_ctx > 0)
                @min(model_native_ctx, default_ctx_size)
            else
                default_ctx_size;
        }
    }
    // Update banner info to show effective context size
    disp_info.ctx_size = cli.ctx_size;
    if (cli.kv_type_k == cli.kv_type_v) {
        disp_info.kv_type_name = cli.kv_type_k.name();
        disp_info.kv_bpe = cli.kv_type_k.bitsPerElement();
    } else {
        // Asymmetric: show "K-type / V-type" and average bpe
        const kv_label_buf = &disp_info.kv_asym_name_buf;
        disp_info.kv_asym_name_len = if (std.mem.print(kv_label_buf, "{s}-K / {s}-V", .{ cli.kv_type_k.name(), cli.kv_type_v.name() })) |s| s.len else |_| 0;
        disp_info.kv_type_name = kv_label_buf[0..disp_info.kv_asym_name_len];
        disp_info.kv_bpe = (cli.kv_type_k.bitsPerElement() + cli.kv_type_v.bitsPerElement()) / 2.0;
    }

    if (!g_quiet) {
        display.printBanner(disp_info);
        var be_info = bs.be.backendInfo();
        be_info.n_threads = bs.computeThreads();
        if (be_info.system_mem == 0) be_info.system_mem = backend_mod.detectSystemMem();
        if (be_info.system_avail == 0) be_info.system_avail = backend_mod.detectAvailMem();
        if (be_info.l2_cache == 0) {
            const caches = backend_mod.detectCacheSizes();
            be_info.l1_cache = caches.l1;
            be_info.l2_cache = caches.l2;
            be_info.l3_cache = caches.l3;
        }
        if (be_info.os_version.len == 0) be_info.os_version = backend_mod.detectOsVersion();
        display.printSystemInfo(be_info);
    }

    // ── Preload weights into RAM (after banner so user sees info first) ──
    // Skip preload when SSD streaming is enabled, the whole point is demand-paged
    // access. Preloading 90-155GB through a 48GB page cache just thrashes.
    const warmup_ms: u64 = if (!cli.use_mmap and !cli.model_info and !cli.ssd_streaming)
        preloadModel(
            if (gguf_file) |*g| g else null,
            if (st_dir) |*s| s else null,
            g_quiet,
            g_tty,
            file_size_bytes,
        )
    else
        0;
    disp_info.warmup_ms = warmup_ms;
    disp_info.mtp_depth = fmt.getArchU32(arch_str, "nextn_predict_layers") orelse
        if (fmt.layerTensor(disp_info.n_layers, "nextn.eh_proj") != null) @as(u32, 1) else @as(u32, 0);
    disp_info.has_vision = arch.imageTokens() != null;

    if (recipe.name.len > 0 and !std.mem.eql(u8, recipe.name, "default") and !cli.model_info and !g_quiet) {
        eprint("recipe: {s}\n", .{recipe.name});
    }

    // ── Model info early exit ─────────────────────────────────────
    if (cli.model_info) {
        if (cli.json) {
            display.printJsonModelInfo(disp_info);
        } else {
            display.printModelInfo(disp_info);
        }
        return;
    }

    // ── Tokenizer ────────────────────────────────────────────────
    var tok = BpeTokenizer.init(allocator);
    defer tok.deinit();

    const vocab = fmt.getVocab();
    const merges = fmt.getMerges();
    // Gemma uses SentencePiece tokenization even when merges are present in tokenizer.json
    const tok_kind: TokenizerKind = if (arch == .gemma4 or arch == .diffusion_gemma) .spm_no_dummy else if (merges != null) .bpe else .spm;
    dbg("tokenizer: vocab={s}, merges={s}, kind={s}", .{
        if (vocab != null) @as([]const u8, "yes") else @as([]const u8, "null"),
        if (merges != null) @as([]const u8, "yes") else @as([]const u8, "null"),
        @as([]const u8, @tagName(tok_kind)),
    });
    const eos_id = fmt.getMetaU32("tokenizer.ggml.eos_token_id") orelse
        fmt.getMetaU32("eos_token_id") orelse
        arch.defaultEos();
    const bos_id: u32 = blk: {
        // Chat template already emits BOS (DeepSeek V4
        // `<｜begin▁of▁sentence｜>`). Don't also prepend a numeric BOS.
        if (arch.templateIncludesBos()) break :blk 0;
        if (fmt.getMetaU32("tokenizer.ggml.bos_token_id")) |id| break :blk id;
        if (fmt.getMetaU32("bos_token_id")) |id| break :blk id;
        // GPT-2 based tokenizers (Qwen, etc.) don't use BOS by default.
        if (fmt.getMetaStr("tokenizer.ggml.model")) |m| {
            if (std.mem.eql(u8, m, "gpt2")) break :blk 0;
        }
        break :blk arch.defaultBos() orelse 0;
    };
    var eog = getEogTokens(fmt, eos_id);

    if (vocab) |v| {
        switch (tok_kind) {
            .spm, .spm_no_dummy => tok.loadFromGGUFSpm(v, eos_id) catch |e| {
                eprint("Error: failed to load {t} tokenizer: {}\n", .{ tok_kind, e });
                failureExit();
            },
            .bpe => tok.loadFromGGUF(v, merges.?, eos_id) catch |e| {
                eprint("Error: failed to load {t} tokenizer: {}\n", .{ tok_kind, e });
                failureExit();
            },
        }
        tok.bos_token_id = bos_id;
        tok.tok_kind = tok_kind;

        // Add EOG tokens defined by the chat template (use n_layers for gemma4 variant selection)
        const tmpl = arch.chatTemplateFor(disp_info.n_layers, disp_info.tokenizer_pre);
        for (tmpl.eog_tokens) |eog_name| {
            if (tok.special_tokens.get(eog_name)) |id| {
                if (!isEogToken(id, eog) and eog.len < eog.ids.len) {
                    eog.ids[eog.len] = id;
                    eog.len += 1;
                }
            }
        }
    } else {
        eprint("Error: no embedded tokenizer found (expected vocab in GGUF or tokenizer.json)\n", .{});
        failureExit();
    }

    if (!g_quiet and !cli.json and !cli.model_info) {
        if (model_native_ctx > 0 and cli.ctx_size < model_native_ctx) {
            eprint("context: {d} (model supports {d}, use --ctx-size to increase)\n", .{ cli.ctx_size, model_native_ctx });
        } else if (cli.user_set.ctx_size) {
            eprint("context: {d}\n", .{cli.ctx_size});
        }
    }

    // ── Piped stdin → single prompt ──────────────────────────────
    var piped_prompt: ?[]const u8 = null;
    defer if (piped_prompt) |p| allocator.free(p);
    if (cli.prompt == null and !cli.serve) {
        if (!(stdin_file.isTty(g_io) catch false)) {
            piped_prompt = readStdinAll(allocator, max_stdin_prompt_size);
        }
    }

    // ── Init model ───────────────────────────────────────────────
    const effective_prompt = nonemptyPrompt(cli.prompt) orelse nonemptyPrompt(piped_prompt);

    // Warn about piped stdin in server mode (positional prompt and --system
    // are already warned in parseCli before model loading).
    // Note: piped_prompt is only read when !cli.serve, so check isatty directly.
    if (cli.serve and cli.prompt == null and !(stdin_file.isTty(g_io) catch false)) {
        eprint("Warning: piped stdin ignored in server mode (--serve)\n", .{});
    }

    // Don't start a REPL (or emit non-JSON stdout) when the invocation is non-interactive.
    if (effective_prompt == null and !cli.serve and !cli.benchmark and !cli.frontier_bench) {
        const stdin_tty = stdin_file.isTty(g_io) catch false;
        if (cli.json) {
            eprintJsonRequiresPrompt();
            usageExit();
        }
        if (!stdin_tty) {
            eprint("Error: missing prompt (stdin is not a TTY)\n", .{});
            eprint("Usage: agave <model.gguf|model-dir/> [prompt]\n", .{});
            eprint("Run 'agave --help' for more information.\n", .{});
            usageExit();
        }
    }

    // ── Construct load info ────────────────────────────────────────
    const n_tensors: u64 = if (gguf_file) |g| g.tensor_count else if (st_dir) |s| s.tensorCount() else 0;
    const format_name: []const u8 = if (gguf_file) |g|
        (if (g.version == 3) "GGUF v3" else if (g.version == 2) "GGUF v2" else "GGUF")
    else if (st_dir != null)
        "SafeTensors"
    else
        "";
    disp_info.format_name = format_name;

    const load_info = display_mod.LoadInfo{
        .n_tensors = n_tensors,
        .tok_kind = @tagName(tok_kind),
        .vocab_size = disp_info.vocab_size,
        .eos_id = eos_id,
        .bos_id = bos_id,
        .n_eog = eog.len,
        .template_name = arch.templateNameFor(disp_info.n_layers, disp_info.tokenizer_pre),
        .format_name = format_name,
        .init_ms = 0, // filled by initAndRun
    };

    if (!initAndRun(arch, allocator, fmt, be, &tok, &cli, tok_kind, eog, effective_prompt, disp_info, display, if (bs.pool) |*p| p else null, load_info))
        failureExit();
}

/// Load a PNG or PPM P6 image and resize to target_size x target_size.
/// Returns [target_size * target_size * 3]u8 RGB pixels (row-major, channel-last).
///
/// Format is auto-detected from magic bytes:
///   - PNG (0x89 P N G): full decode via image.decodePng
///   - PPM P6 ("P6"): raw RGB parse
///   - JPEG (0xFF 0xD8): rejected with a convert-to-PNG hint (`error.InvalidImageFormat`)
///
/// Resize uses bilinear interpolation via image.resize.
fn loadImage(allocator: std.mem.Allocator, path: []const u8, target_size: u32) ![]u8 {
    const file = try Io.Dir.cwd().openFile(g_io, path, .{});
    defer file.close(g_io);

    const file_stat = try file.stat(g_io);
    if (file_stat.size > image.max_file_size) return error.FileTooBig;
    const file_data = try allocator.alloc(u8, @intCast(file_stat.size));
    defer allocator.free(file_data);
    _ = try file.readPositionalAll(g_io, file_data, 0);

    const format = image.detectFormat(file_data);
    switch (format) {
        .png => {
            var png = try image.decodePng(allocator, file_data);
            defer png.deinit();
            return image.resize(allocator, png.pixels, png.width, png.height, target_size, target_size);
        },
        .ppm => {
            const ppm = try image.decodePpm(file_data);
            return image.resize(allocator, ppm.pixels, ppm.width, ppm.height, target_size, target_size);
        },
        .jpeg => {
            eprint("Error: JPEG images are not supported. Please convert to PNG:\n", .{});
            eprint("  convert input.jpg input.png   (ImageMagick)\n", .{});
            eprint("  ffmpeg -i input.jpg input.png  (ffmpeg)\n", .{});
            return error.InvalidImageFormat;
        },
        .unknown => {
            eprint("Error: unrecognized image format. Supported: PNG, PPM (P6)\n", .{});
            return error.InvalidImageFormat;
        },
    }
}

/// Fraction of a checkpoint's bytes that end up as cached weight uploads. The
/// rest is metadata, the tokenizer, and tensors the GPU never sees.
///
/// Measured resident-over-file across the checkpoints on hand: 0.776 (644 MB),
/// 0.797 (468 MB), 0.877 (1065 MB). Set above all of them, because the two error
/// directions are not symmetric here: over-estimating the requirement warns when
/// the budget would in fact have held, which costs the reader a moment;
/// under-estimating stays silent through a ~4x slowdown, which is the failure
/// this check exists to prevent.
const weight_fraction_of_file: f64 = 0.90;

/// Warn when the weight budget cannot hold the model.
///
/// Decode throughput against `--vram-budget` on a 7900 XTX, Qwen2.5 1.5B Q4_K
/// (934 MB of cached weights), CPU at 38.4 tok/s and an unbudgeted GPU at 38.9:
///
///     budget      mru        lru
///     0.85 GiB    32.3       10.3
///     0.75 GiB    25.8       10.3
///     0.50 GiB    16.9       10.3
///     0.25 GiB    12.5       10.3
///
/// Under MRU it degrades in proportion to how much of the working set fits, so
/// the budget is usable rather than a cliff. It still never beats the CPU on this
/// model once anything is evicted, which is the placement question worth
/// surfacing: not "this will be slower" but "the CPU is the faster device now".
fn warnIfBudgetForcesEviction(be: Backend, budget_bytes: usize, file_bytes: usize) void {
    if (budget_bytes == 0 or file_bytes == 0) return;
    if (!be.hasWeightBudget()) return;
    const need: usize = @intFromFloat(@floor(@as(f64, @floatFromInt(file_bytes)) * weight_fraction_of_file));
    if (need <= budget_bytes) return;
    eprint(
        "Warning: --vram-budget {d} MB is below this model's ~{d} MB of weights, so decode " ++
            "will evict and re-upload. Throughput falls in proportion to how much does not " ++
            "fit, and on this class of hardware stays below --backend cpu once it does; " ++
            "raise the budget or decode on the CPU.\n",
        .{ budget_bytes / (1024 * 1024), need / (1024 * 1024) },
    );
}

/// Prefill chunk size for this backend.
///
/// Multi-token prefill is correct everywhere now; this is purely a speed choice.
/// Batched prefill is a large win on ROCm (1150ms -> 456ms on Qwen2.5 1.5B) and a
/// loss on Vulkan (2516ms -> 5366ms), where each per-token op inside the batched
/// fallback pays a linear scan of the activation cache to resolve its slice of
/// the reserved parent. Until that lookup is indexed rather than scanned, one
/// token at a time is Vulkan's faster path.
///
/// An explicit `--prefill-batch-size` always wins: both paths produce identical
/// output, so this is only a default.
fn chunkSizeFor(be: Backend, cli: *const CliArgs) u32 {
    if (cli.prefill_batch_size_explicit) return cli.prefill_batch_size;
    return switch (be) {
        .vulkan => 1,
        else => cli.prefill_batch_size,
    };
}

/// Fraction of reported device memory `--vram-budget auto` gives to weights.
/// The rest covers the KV cache, activations and the driver's own allocations,
/// which are not tracked by the weight budget and would otherwise be squeezed
/// out by it.
const vram_budget_auto_fraction: f64 = 0.75;

/// Resolve `--vram-budget` to bytes. 0 means unbounded.
///
/// `auto` sizes from the device's free memory when the backend reports it (only
/// CUDA does today) and from total memory otherwise, which is the honest
/// fallback: the alternative is guessing at what else is resident.
///
/// Returns 0 on a unified-memory device regardless of the request. There the
/// "device" memory IS system RAM, so evicting a weight buys nothing back and
/// costs a re-copy on the next touch.
fn resolveVramBudget(cli: *const CliArgs, be: Backend) usize {
    const requested = cli.vram_budget_auto or cli.vram_budget_bytes > 0;
    if (requested and !be.hasWeightBudget()) {
        eprint("Warning: --vram-budget has no effect on this backend (no device-side weight cache)\n", .{});
        return 0;
    }
    if (!cli.vram_budget_auto) return cli.vram_budget_bytes;

    const info = be.backendInfo();
    if (info.is_uma) {
        if (!g_quiet) eprint("vram-budget auto: unified memory, leaving weights resident\n", .{});
        return 0;
    }
    const pool = if (info.avail_mem > 0) info.avail_mem else info.total_mem;
    if (pool == 0) {
        eprint("Warning: --vram-budget auto: backend reports no device memory; leaving weights unbounded\n", .{});
        return 0;
    }
    if (!g_quiet and info.avail_mem == 0) {
        eprint("vram-budget auto: backend reports no free-memory figure, sizing from {d} MB total\n", .{pool / (1024 * 1024)});
    }
    return @intFromFloat(@floor(@as(f64, @floatFromInt(pool)) * vram_budget_auto_fraction));
}

fn initAndRun(
    arch: Arch,
    allocator: std.mem.Allocator,
    fmt: Format,
    be: Backend,
    tok: *BpeTokenizer,
    cli: *CliArgs,
    tok_kind: TokenizerKind,
    eog: anytype,
    effective_prompt: ?[]const u8,
    minfo: display_mod.ModelInfo,
    display: Display,
    pool: ?*ThreadPool,
    load_info_in: display_mod.LoadInfo,
) bool {
    // Initialize optional tiered KV cache from CLI flags.
    // This is model-independent, only reads format metadata.
    var tiered_cache_storage: ?TieredKvCache = null;
    defer if (tiered_cache_storage) |*tc| tc.deinit();

    if (cli.kv_tiers) |tiers_str| {
        // Llama 4, Qwen3.5 (and Qwen4-Exp, which runs on it) and DiffusionGemma
        // attend through the tiered block table. Gemma 4 keeps KV in its own
        // per-layer buffers; Qwen 3.8 Flash-Next and DeepSeek V4 take no
        // tiered cache.
        switch (arch) {
            .llama4, .qwen35, .qwen4_exp, .diffusion_gemma => {},
            else => eprint("Warning: --kv-tiers has no effect on {s}: only Llama 4, Qwen3.5 and DiffusionGemma store KV in it\n", .{arch.displayName()}),
        }
        // The RAM and VRAM tiers are a residency budget over one shared address
        // space, so a demoted block's slices still point at device memory on a
        // discrete GPU. Refuse rather than mislabel it.
        if (!be.backendInfo().is_uma) {
            eprint("Error: --kv-tiers requires a unified-memory backend\n", .{});
            return false;
        }
        const has_ram = std.mem.find(u8, tiers_str, "ram") != null;
        const has_ssd = std.mem.find(u8, tiers_str, "ssd") != null;

        const ram_gb: usize = if (cli.kv_ram_budget) |b|
            @as(usize, b)
        else
            detectFreeRam() / (ram_budget_divisor * gib_bytes);

        const ssd_gb: usize = if (cli.kv_ssd_budget) |b|
            @as(usize, b)
        else
            default_ssd_budget_gb;

        // Cache dimensions: GGUF `<arch>.` keys, else SafeTensors config names.
        const meta_arch = fmt.getMetaStr("general.architecture") orelse "";
        const n_layers = fmt.getArchU32(meta_arch, "block_count") orelse
            fmt.getMetaU32("num_hidden_layers") orelse return tieredMetaMissing("block_count");
        const n_embd = fmt.getArchU32(meta_arch, "embedding_length") orelse
            fmt.getMetaU32("hidden_size") orelse return tieredMetaMissing("embedding_length");
        const n_kv_heads = fmt.getArchU32(meta_arch, "attention.head_count_kv") orelse
            fmt.getArchArrayFirstU32(meta_arch, "attention.head_count_kv") orelse
            fmt.getMetaU32("num_key_value_heads") orelse return tieredMetaMissing("attention.head_count_kv");
        const n_heads = fmt.getArchU32(meta_arch, "attention.head_count") orelse
            fmt.getMetaU32("num_attention_heads") orelse return tieredMetaMissing("attention.head_count");
        const head_dim = fmt.getArchU32(meta_arch, "attention.key_length") orelse
            fmt.getMetaU32("head_dim") orelse if (n_heads > 0) (n_embd / n_heads) else {
            eprint("Error: n_heads=0 and no head_dim in model metadata\n", .{});
            return false;
        };
        const kv_dim: usize = std.math.mul(usize, @as(usize, n_kv_heads), head_dim) catch {
            eprint("Error: KV dimensions overflow (n_kv_heads={d}, head_dim={d})\n", .{ n_kv_heads, head_dim });
            return false;
        };

        const block_size = tiered_kv_block_size;
        const bytes_per_block = std.math.mul(usize, @as(usize, block_size) * (@sizeOf(f32) * kv_tensors_per_position), kv_dim) catch {
            eprint("Error: KV cache block size overflow (block_size={d}, kv_dim={d})\n", .{ block_size, kv_dim });
            return false;
        };
        const ctx = if (cli.ctx_size > 0) cli.ctx_size else default_ctx_size;
        const vram_blocks: usize = @divCeil(@as(usize, ctx), block_size);
        // Budgets are u32 GiB from the CLI; `ram_gb * gib_bytes` wraps past
        // ~16 TiB (u32 max * 2^30 overflows usize on 32-bit, and a wrapped
        // product silently shrinks the tier). Saturate via checked mul.
        const ram_blocks: usize = if (has_ram and bytes_per_block > 0) (std.math.mul(usize, ram_gb, gib_bytes) catch std.math.maxInt(usize)) / bytes_per_block else 0;
        const ssd_blocks: usize = if (has_ssd and bytes_per_block > 0) (std.math.mul(usize, ssd_gb, gib_bytes) catch std.math.maxInt(usize)) / bytes_per_block else 0;

        tiered_cache_storage = TieredKvCache.initIo(
            allocator,
            g_io,
            n_layers,
            kv_dim,
            vram_blocks,
            ram_blocks,
            ssd_blocks,
            block_size,
            if (has_ssd) cli.kv_ssd_path else null,
        ) catch |e| {
            eprint("Error: failed to initialize tiered KV cache: {}\n", .{e});
            return false;
        };

        if (!g_quiet) {
            eprint("  Tiered KV cache: {d} VRAM + {d} RAM + {d} SSD blocks\n", .{ vram_blocks, ram_blocks, ssd_blocks });
        }
    }

    const tiered_ptr: ?*TieredKvCache = if (tiered_cache_storage) |*tc| tc else null;

    // Use ModelStorage to initialize the model without exposing concrete types.
    const init_start = milliTimestamp();
    const eviction_budget: u32 = if (cli.kv_eviction != .none)
        (if (cli.kv_budget > 0) cli.kv_budget else kv_evict.defaultBudget(cli.ctx_size))
    else
        0;
    var mdl = ModelStorage.initFromArch(arch, allocator, fmt, be, cli.ctx_size, cli.kv_type_k, cli.kv_type_v, cli.kv_boundary_v, eviction_budget, tiered_ptr, cli.tp_rank, cli.tp_degree) catch |e| {
        eprint("Error: failed to initialize {s}: {}\n", .{ arch.displayName(), e });
        if (e == error.OutOfMemory)
            eprint("  Not enough memory. Try a smaller quantization or model.\n", .{})
        else if (e == error.TensorNotFound)
            eprint("  Required tensor missing. The model file may be corrupted or incomplete.\n", .{});
        return false;
    };
    defer mdl.deinit();
    mdl.setPool(pool);
    mdl.fixBlockAllocator();
    mdl.setChunkSize(chunkSizeFor(be, cli));

    // Directional steering: load direction vectors and attach to model
    var dir_steering: ?DirectionalSteering = null;
    if (cli.dir_steering_file) |steer_path| {
        const n_layers = mdl.model().nLayers();
        const n_embd = mdl.model().nEmbd();
        dir_steering = DirectionalSteering.init(
            allocator,
            g_io,
            steer_path,
            n_layers,
            n_embd,
            cli.dir_steering_ffn,
            cli.dir_steering_attn,
        ) catch |err| blk: {
            eprint("Error: failed to load steering file '{s}': {}\n", .{ steer_path, err });
            break :blk null;
        };
        if (dir_steering) |*steer| {
            mdl.setSteering(steer);
            eprint("steering: {s} (ffn={d:.1}, attn={d:.1})\n", .{ steer_path, cli.dir_steering_ffn, cli.dir_steering_attn });
        }
    }
    defer if (dir_steering) |*steer| steer.deinit(allocator);

    // Peer discovery buffers, must outlive both TP and PP blocks because
    // cli.tp_peers may borrow into them and be read by the PP setup path.
    var tp_ip_buf: [16]u8 = undefined;
    var pp_ip_buf: [16]u8 = undefined;

    // TP: allocate row-shard scratch buffer for weight column extraction.
    // Only models with a `tp_row_shard_buf` field take (and free) it.
    if (cli.tp_degree > 1) {
        const takes_shard_buf = switch (mdl) {
            inline else => |*m| comptime @TypeOf(m.*) != void and @hasField(@TypeOf(m.*), "tp_row_shard_buf"),
        };
        const n_embd = mdl.model().nEmbd();
        const a_str = fmt.getMetaStr("general.architecture") orelse "unknown";
        const n_ff = fmt.getArchU32(a_str, "feed_forward_length") orelse 0;
        if (takes_shard_buf and n_embd > 0 and n_ff > 0) {
            const local_ff = n_ff / cli.tp_degree;
            // Use f32 row bytes (largest possible) to cover any quant format
            const row_bytes = @max(
                backend_mod.gemvRowBytes(.f32, local_ff),
                @max(backend_mod.gemvRowBytes(.q8_0, local_ff), backend_mod.gemvRowBytes(.q4_k, local_ff)),
            );
            const shard_size = n_embd * row_bytes;
            if (shard_size > 0) {
                const shard_buf = allocator.alloc(u8, shard_size) catch |err| blk: {
                    std.log.err("TP shard buffer alloc failed ({d} bytes): {}", .{ shard_size, err });
                    break :blk null;
                };
                if (shard_buf) |buf| {
                    mdl.setTpRowShardBuf(buf);
                }
            }
        }
        std.log.info("TP={d} rank={d} active", .{ cli.tp_degree, cli.tp_rank });

        // Auto-discover peers via UDP broadcast if --peers not specified.
        if (cli.tp_peers == null and cli.tp_degree > 1) {
            const peer_discovery = @import("parallel/peer_discovery.zig");
            if (peer_discovery.discoverPeer(cli.tp_rank, cli.tp_degree, tp_discovery_port, cli.peer_token)) |ip| {
                const ip_str = std.mem.print(&tp_ip_buf, "{d}.{d}.{d}.{d}", .{ ip[0], ip[1], ip[2], ip[3] }) catch "";
                if (ip_str.len > 0) cli.tp_peers = ip_str;
            }
        }

        // Distributed TP: connect to peers. A failed transport (e.g. peer not
        // up yet) is fatal: running without it would allReduce over garbage.
        if (cli.pp_degree <= 1) if (cli.tp_peers) |peers_str| {
            const tr = setupTransport(allocator, peers_str, cli.tp_rank, cli.tp_degree, cli.transport, tp_discovery_port, be, cli.peer_token) orelse {
                std.log.err("TP transport setup failed (rank {d}): peer unreachable, exiting", .{cli.tp_rank});
                return false;
            };
            mdl.setTpTransport(tr);
            // Prefault this rank's expert pages so decode never stalls on
            // demand paging (the local EP working set fits in memory).
            mdl.prefaultLocalExperts();
        };
    }

    // PP: pipeline parallelism setup (uses --pp, --rank, --peers)
    if (cli.pp_degree > 1) {
        std.log.info("PP={d} rank={d}", .{ cli.pp_degree, cli.tp_rank });
        // Auto-discover peers for PP if --peers not specified.
        if (cli.tp_peers == null) {
            const peer_discovery = @import("parallel/peer_discovery.zig");
            if (peer_discovery.discoverPeer(cli.tp_rank, cli.pp_degree, pp_discovery_port, cli.peer_token)) |ip| {
                const ip_str = std.mem.print(&pp_ip_buf, "{d}.{d}.{d}.{d}", .{ ip[0], ip[1], ip[2], ip[3] }) catch "";
                if (ip_str.len > 0) cli.tp_peers = ip_str;
            }
        }
        const peers_str = cli.tp_peers orelse {
            // No --peers and discovery found nothing. Same reasoning as the
            // transport failure below: continuing here would leave pp_degree=1
            // and run the whole model on this rank instead of the requested
            // slice of it.
            std.log.err("PP={d} rank={d}: no peers given and none discovered on port {d}, exiting", .{
                cli.pp_degree, cli.tp_rank, pp_discovery_port,
            });
            return false;
        };
        // Fatal, not a skip: without the transport the rank keeps the default
        // pp_degree=1 and runs every layer itself, so each rank duplicates the
        // whole model and the pipeline the user asked for never forms. Same
        // rule as the TP setup above.
        const tr = setupTransport(allocator, peers_str, cli.tp_rank, cli.pp_degree, cli.transport, pp_discovery_port, be, cli.peer_token) orelse {
            std.log.err("PP transport setup failed (rank {d}): peer unreachable, exiting", .{cli.tp_rank});
            return false;
        };
        mdl.setPpConfig(cli.tp_rank, cli.pp_degree, tr);
    }

    // TriAttention: load calibration data when --kv-eviction tri
    if (cli.kv_eviction == .tri) {
        // cal_buf must outlive the block below because cal_path borrows into it.
        var cal_buf: [1024]u8 = undefined;
        const calibrate = @import("calibrate.zig");
        // Auto-detect the .cal file calibrate writes next to the model:
        // model.gguf -> model.cal, and a SafeTensors directory model-dir/ ->
        // model-dir.cal (trailing slash trimmed). calPathForModel keeps both
        // sides on one rule; deriving it here for GGUF files only left a
        // directory model's calibration unreadable, so tri eviction scored
        // against no statistics.
        const cal_path = calibrate.calPathForModel(&cal_buf, cli.model_path);
        if (cal_path) |cp| {
            if (calibrate.readCalFile(allocator, g_io, cp)) |cals| {
                mdl.setTriCalibration(cals);
                if (!g_quiet) eprint("tri-attention: loaded {d} calibrations from {s}\n", .{ cals.len, cp });
            } else |err| switch (err) {
                // Missing is recoverable (the file is optional), but a file that
                // exists and cannot be read is a misconfiguration: continuing
                // would score eviction against empty statistics.
                error.FileNotFound => {
                    eprint("Warning: --kv-eviction tri but no .cal file found ({s})\n", .{cp});
                    eprint("  Generate with: agave calibrate {s}\n", .{cli.model_path});
                },
                else => {
                    eprint("Error: cannot read {s}: {t}\n", .{ cp, err });
                    eprint("  Regenerate it with: agave calibrate {s}\n", .{cli.model_path});
                    usageExit();
                },
            }
        }
    }

    // Megakernel mode: validate support and enable
    if (cli.megakernel) {
        const supported = switch (be) {
            .metal => switch (arch) {
                .qwen35, .gemma4 => true,
                else => false,
            },
            .cuda => switch (arch) {
                .qwen35 => true,
                else => false,
            },
            else => false,
        };
        if (!supported) {
            eprint("Error: --megakernel not supported for {t} on this backend\n", .{arch});
            eprint("  Supported: qwen35/gemma4 on Metal, qwen35 on CUDA.\n", .{});
            eprint("  See docs/MEGAKERNEL.md for details.\n", .{});
            return false;
        }
        mdl.setMegakernel(true);
    }

    const init_ms = elapsedMs(init_start);
    if (!g_quiet) {
        var li = load_info_in;
        li.init_ms = init_ms;
        display.printLoadInfo(li);
    }
    if (cli.profile) mdl.enableProfiling();

    // ── SSD expert streaming (ds4-style demand-paged MoE expert cache) ──
    const ExpertProfile = @import("expert_profile.zig").ExpertProfile;
    var expert_cache_opt: ?ExpertCache = null;
    var expert_profile_opt: ?ExpertProfile = null;
    defer if (expert_cache_opt) |*ec| ec.deinit(allocator);
    defer if (expert_profile_opt) |*ep| ep.deinit(allocator);

    const n_exp = minfo.n_experts;
    const n_lay = minfo.n_layers;

    if (cli.ssd_streaming and n_exp > 0) {
        const expert_bytes = estimateExpertBytes(fmt, n_exp);
        const cache_slots = ssdCacheSlots(cli.ssd_cache_slots, backend_mod.detectSystemMem(), expert_bytes);
        if (cli.ssd_cache_slots == null) eprint("ssd-streaming: auto-sized cache to {d} slots ({d} KB/expert)\n", .{ cache_slots, expert_bytes / 1024 });
        expert_cache_opt = ExpertCache.init(allocator, n_lay, n_exp, cache_slots) catch |e| blk: {
            eprint("Warning: failed to init expert cache ({t}), SSD streaming disabled\n", .{e});
            break :blk null;
        };
        if (expert_cache_opt != null) {
            eprint("ssd-streaming: expert cache {d} slots, {d} experts × {d} layers\n", .{ cache_slots, n_exp, n_lay });
        }
        // Metal reads weights from evictable mmap pages here, and a no-copy
        // buffer over an evicted page does not fault the page back in.
        // Volatile mode copies weight-sized buffers into Metal-owned memory
        // (MetalBackend.getBufRef); other backends ignore the call.
        be.setVolatileWeights(true);
    }

    // Pre-pin hot experts from a prior profile run before first token.
    if (cli.expert_profile_in) |prof_path| {
        if (expert_cache_opt) |*ec| {
            var prof = ExpertProfile.loadJson(allocator, prof_path) catch |e| blk: {
                eprint("Warning: failed to load expert profile '{s}': {t}\n", .{ prof_path, e });
                break :blk null;
            };
            if (prof) |*p| {
                defer p.deinit(allocator);
                // A profile's expert ids index the model's expert tensors
                // directly (`t.data_ptr + eid * stride`), so a profile
                // recorded for a model with a different expert count names
                // ranges that do not exist: they get prefaulted, mlocked, and
                // DMA-registered past the end of the weight. Layers may
                // differ (the loops take the min); experts may not.
                if (p.n_experts != n_exp) {
                    eprint("Warning: expert profile '{s}' has {d} experts, model has {d}; ignored\n", .{ prof_path, p.n_experts, n_exp });
                } else {
                    // Pre-pin the top experts per layer into the LRU cache.
                    var top_ids: [prepin_experts_per_layer]u32 = undefined;
                    for (0..@min(n_lay, p.n_layers)) |li| {
                        _ = ec.admitPrepin(@intCast(li), &top_ids, p.topExperts(@intCast(li), prepin_experts_per_layer, &top_ids));
                    }
                    eprint("ssd-streaming: pre-pinned hot experts from '{s}'\n", .{prof_path});

                    // mlock the hot experts' weight ranges so the OS cannot evict them.
                    if (cli.ssd_streaming) {
                        var pin_count: u32 = 0;
                        var dma_count: u32 = 0;
                        var pin_buf: [128]u8 = undefined;
                        for (0..@min(n_lay, p.n_layers)) |li| {
                            const k_pinned = p.topExperts(@intCast(li), mlock_experts_per_layer, &top_ids);
                            for (0..k_pinned) |j| {
                                const eid = top_ids[j];
                                for ([_][]const u8{ "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight" }) |suffix| {
                                    const name = std.mem.print(&pin_buf, "blk.{d}.{s}", .{ li, suffix }) catch continue;
                                    if (fmt.getTensor(name)) |t| {
                                        const stride = t.dataByteLen() / @as(usize, n_exp);
                                        const range = t.data_ptr + eid * stride;
                                        if (!ec.pinExpert(range, stride)) {
                                            eprint("Warning: ssd-streaming: could not mlock expert {d} of layer {d} (wire limit, pin table, or mlock failure); it will fault in on demand\n", .{ eid, li });
                                            continue;
                                        }
                                        pin_count += 1;
                                        // Only AFTER pinExpert has prefaulted and wired the
                                        // range: registering a cold mapping makes the driver
                                        // fault it in page-at-a-time (~19 MB/s measured).
                                        if (be.hostRegister(range, stride)) dma_count += 1;
                                    }
                                }
                            }
                        }
                        if (pin_count > 0) {
                            eprint("ssd-streaming: mlocked {d} expert weight ranges ({d} MB){s}\n", .{
                                pin_count,
                                ec.total_pinned_bytes / (1024 * 1024),
                                if (dma_count > 0) ", DMA-registered" else "",
                            });
                        }
                    }
                }
            }
        } else {
            eprint("Warning: --expert-profile-in requires --ssd-streaming, ignored\n", .{});
        }
    }

    // Auto-pin: when --ssd-streaming is active but no --expert-profile-in,
    // mlock the non-routed weights that are accessed every token (shared
    // expert weights and router gate weights). Disabled by default on
    // memory-constrained systems (≤64GB), benchmarks show mlock reduces
    // available page cache space and hurts overall throughput when model >> RAM.
    const total_mem = @import("backend/backend.zig").detectSystemMem();
    if (cli.expert_profile_in == null and cli.ssd_streaming and expert_cache_opt != null and total_mem > auto_pin_min_system_mem) {
        var ec = &expert_cache_opt.?;
        var auto_pin: u32 = 0;
        for (0..n_lay) |li| {
            // Pin shared expert weights (always activated, every layer)
            for ([_][]const u8{ "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight" }) |suffix| {
                var buf: [128]u8 = undefined;
                const name = std.mem.print(&buf, "blk.{d}.{s}", .{ li, suffix }) catch continue;
                if (fmt.getTensor(name)) |t| {
                    if (ec.pinExpert(t.data_ptr, t.dataByteLen())) {
                        auto_pin += 1;
                    } else {
                        eprint("Warning: ssd-streaming: could not mlock shared weight '{s}' of layer {d}; it will fault in on demand\n", .{ name, li });
                    }
                }
            }
            // Pin router gate (small, always read for expert routing)
            {
                var buf: [128]u8 = undefined;
                const name = std.mem.print(&buf, "blk.{d}.ffn_gate_inp.weight", .{li}) catch continue;
                if (fmt.getTensor(name)) |t| {
                    if (ec.pinExpert(t.data_ptr, t.dataByteLen())) {
                        auto_pin += 1;
                    } else {
                        eprint("Warning: ssd-streaming: could not mlock router gate '{s}' of layer {d}; it will fault in on demand\n", .{ name, li });
                    }
                }
            }
        }
        if (auto_pin > 0) {
            eprint("ssd-streaming: auto-pinned {d} non-routed weight ranges ({d} MB)\n", .{
                auto_pin, ec.total_pinned_bytes / (1024 * 1024),
            });
        }
    }

    // Start profiling if requested (even without SSD streaming).
    if (cli.expert_profile_out != null and n_exp > 0) {
        expert_profile_opt = ExpertProfile.init(allocator, n_lay, n_exp) catch |e| blk: {
            eprint("Warning: failed to init expert profiler ({t})\n", .{e});
            break :blk null;
        };
    }

    // Wire expert cache + profiler into the model so ffnLayer() can use them.
    if (expert_cache_opt) |*ec| {
        const prof_ptr = if (expert_profile_opt) |*ep| ep else null;
        mdl.setExpertCache(ec, prof_ptr);
    }
    // PLE ngram SSD (Qwen4-Exp) is not wired up: its forward pass does not
    // read the PLE ngram embedding, so there is nothing to page.
    // --ssd-streaming covers MoE experts only.

    // ── MTP weight loading ──────────────────────────────────────
    const MtpWeights = model_mod.MtpWeights;
    var mtp_weights: ?MtpWeights = null;
    defer if (mtp_weights) |*mw| mw.deinit(allocator);

    if (cli.mtp_model_path) |mtp_path| {
        var mtp = MtpWeights.init(allocator);
        mtp.load(allocator, mtp_path) catch |e| {
            mtp.deinit(allocator);
            eprint("Error: failed to load MTP weights from '{s}': {t}\n", .{ mtp_path, e });
            return false;
        };
        if (mtp.n_depths == 0) {
            mtp.deinit(allocator);
            eprint("Error: '{s}' holds no MTP draft depths\n", .{mtp_path});
            return false;
        }
        mtp_weights = mtp;
        mdl.setMtpWeights(&mtp_weights.?);
        eprint("MTP: {d} draft depths available\n", .{mtp.n_depths});
    }

    var model_if = mdl.model();

    if (spec_caps.unsatisfied(cli.spec_mode, .{
        .draft = cli.draft_model_path != null,
        .scorer = cli.pflash_scorer_path != null,
        .mtp = model_if.getMtpDepth() > 0,
    })) |p| {
        eprint("Error: --spec-mode {t} waiting for {s}\n", .{ cli.spec_mode, spec_caps.providerName(p) });
        eprint("  {s}\n", .{spec_caps.howToProvide(p)});
        return false;
    }

    // ── Vision encoder (multimodal) ──────────────────────────────
    const VisionEncoder = model_mod.VisionEncoder;
    var mmproj_gguf: ?GGUFFile = null;
    defer if (mmproj_gguf) |*mf| mf.deinit();
    var vision_enc: ?VisionEncoder = null;
    defer if (vision_enc) |*ve| ve.deinit();
    // Video frame embeddings: the model borrows them for the whole run.
    var video_embd: []f32 = &.{};
    defer allocator.free(video_embd);

    // Auto-detect mmproj file if user didn't specify one.
    // For GGUF files, check the containing directory; for SafeTensors dirs, check
    // the directory itself. Uses dirname() which returns null for bare filenames.
    var auto_mmproj_buf: [Io.Dir.max_path_bytes]u8 = undefined;
    var mmproj_path: ?[]const u8 = cli.mmproj;
    if (mmproj_path == null and (cli.image != null or cli.serve or cli.video != null)) {
        const model_dir: []const u8 = blk: {
            // Check if model_path is a directory (SafeTensors)
            const probe_dir = Io.Dir.cwd().openDir(g_io, cli.model_path, .{}) catch break :blk Io.Dir.path.dirname(cli.model_path) orelse ".";
            probe_dir.close(g_io);
            break :blk cli.model_path;
        };
        if (Io.Dir.cwd().openDir(g_io, model_dir, .{ .iterate = true })) |scan_dir| {
            defer scan_dir.close(g_io);
            var dir_buf: [Io.Dir.Reader.min_buffer_len]u8 align(@alignOf(usize)) = undefined;
            var reader = Io.Dir.Reader.init(scan_dir, &dir_buf);
            var best: ?[]const u8 = null; // model_dir/name of the smallest name so far
            while (true) {
                var entries: [1]Io.Dir.Entry = undefined;
                const n = reader.read(g_io, &entries) catch break;
                if (n == 0) break;
                const name = entries[0].name;
                if (std.mem.startsWith(u8, name, "mmproj") and
                    std.mem.endsWith(u8, name, ".gguf"))
                {
                    if (best == null or std.mem.lessThan(u8, name, Io.Dir.path.basename(best.?))) {
                        const full = config.joinPath(&auto_mmproj_buf, model_dir, name) orelse continue;
                        best = full;
                    }
                }
            }
            if (best) |b| {
                mmproj_path = b;
                if (!g_quiet) eprint("vision: auto-detected {s}\n", .{Io.Dir.path.basename(b)});
            }
        } else |err| {
            eprint("Warning: cannot scan '{s}' for an mmproj file ({t}); pass --mmproj\n", .{ model_dir, err });
        }
    }

    if (mmproj_path) |mpath| {
        mmproj_gguf = GGUFFile.open(allocator, mpath) catch |err| {
            eprint("Error: failed to load mmproj '{s}': {}\n", .{ mpath, err });
            return false;
        };
        const mmproj_fmt = mmproj_gguf.?.format();
        vision_enc = VisionEncoder.init(allocator, mmproj_fmt, be, pool) catch |err| {
            eprint("Error: failed to init vision encoder: {}\n", .{err});
            return false;
        };
        if (!g_quiet) {
            const ve = &vision_enc.?;
            eprint("vision: {d} layers, {d}x{d} patches -> {d}D\n", .{
                ve.n_blocks,
                ve.image_size / ve.patch_size,
                ve.image_size / ve.patch_size,
                ve.projection_dim,
            });
        }
    } else if (cli.image != null or cli.serve or cli.video != null) {
        // Qwen3.8 ships the ViT in the same checkpoint (model.visual.* / v.blk.*).
        if (fmt.getTensor("v.blk.0.attn_qkv.weight") != null) {
            vision_enc = VisionEncoder.init(allocator, fmt, be, pool) catch |err| {
                eprint("Error: failed to init in-checkpoint vision encoder: {}\n", .{err});
                return false;
            };
            if (!g_quiet) {
                const ve = &vision_enc.?;
                eprint("vision: in-checkpoint {d} layers, {d}x{d} patches -> {d}D\n", .{
                    ve.n_blocks,
                    ve.image_size / ve.patch_size,
                    ve.image_size / ve.patch_size,
                    ve.projection_dim,
                });
            }
        }
    }

    // Resolve image pad token ID for multimodal prompt injection.
    const img_tokens = arch.imageTokens();
    var n_visual_tokens: u32 = 0;

    if (vision_enc) |*ve| {
        if (cli.image) |image_path| {
            // Qwen VL: use original image dims rounded up to patch_size * 2.
            // Matches llama.cpp which processes at native resolution.
            const target_size: u32 = if (ve.use_native_resolution) blk: {
                const grid: u32 = ve.patch_size * 2;
                const orig = image.getImageDimensions(g_io, image_path) catch |err| {
                    // Fall back to the default size, but say so: a wrong size
                    // otherwise looks like a model or vision bug.
                    var ipath_buf: [display_mod.max_path_log_len]u8 = undefined;
                    std.log.warn("could not read dimensions of image '{s}' ({}); using default vision size {d}", .{ display_mod.sanitizePathForLog(&ipath_buf, image_path), err, ve.image_size });
                    break :blk ve.image_size;
                };
                const side = @max(orig.width, orig.height);
                // getImageDimensions bounds PNG dims at the decoder cap, but
                // the rounding multiply still owns its overflow: a side near
                // u32 max would wrap past the cap check below.
                const rounded = std.math.mul(u32, @divCeil(side, grid), grid) catch overflow_blk: {
                    std.log.warn("Qwen VL: native resolution exceeds u32, capping to {d}", .{ve.image_size});
                    break :overflow_blk ve.image_size + 1;
                };
                if (rounded > ve.image_size) {
                    std.log.warn("Qwen VL: native resolution {d}×{d} exceeds allocated buffer size {d}, capping to {d}", .{ rounded, rounded, ve.image_size, ve.image_size });
                    break :blk ve.image_size;
                }
                break :blk rounded;
            } else ve.image_size;
            const img_pixels = loadImage(allocator, image_path, target_size) catch |err| {
                var ipath_buf: [display_mod.max_path_log_len]u8 = undefined;
                eprint("Error: failed to load image '{s}': {}\n", .{ display_mod.sanitizePathForLog(&ipath_buf, image_path), err });
                return false;
            };
            defer allocator.free(img_pixels);

            // Update n_patches for the actual processing resolution (Qwen VL native resolution)
            if (ve.use_native_resolution) {
                ve.n_patches = (target_size / ve.patch_size) * (target_size / ve.patch_size);
                ve.n_output_patches = ve.n_patches / VisionEncoder.qwen_merge_factor;
                ve.image_size = target_size;
            }

            const visual_tokens = ve.encode(img_pixels) catch |err| {
                eprint("Error: vision encode failed: {}\n", .{err});
                return false;
            };
            if (ve.projection_dim == 0) {
                eprint("Error: vision encoder projection_dim is 0\n", .{});
                return false;
            }
            n_visual_tokens = @intCast(visual_tokens.len / ve.projection_dim);
            const pad_id: u32 = if (img_tokens) |it| it.pad else 0;
            model_if.setImageEmbeddings(visual_tokens, n_visual_tokens, pad_id);
            if (!g_quiet) eprint("vision: encoded {d} visual tokens\n", .{n_visual_tokens});
        }
    } else if (cli.image != null) {
        eprint("Warning: --image ignored (no vision projector found, use --mmproj <path> to specify)\n", .{});
    }

    // ── Video input: extract frames via ffmpeg and encode with vision encoder ──
    if (cli.video) |video_path| {
        if (vision_enc == null) {
            eprint("Warning: --video ignored (no vision projector found, use --mmproj <path> to specify)\n", .{});
        } else {
            const ve = &vision_enc.?;
            var base_buf: [tmp_path_buf_size]u8 = undefined;
            const tmp_base = videoFrameBase(&base_buf);
            var tmp_buf: [tmp_path_buf_size]u8 = undefined;
            // Wall nanos plus this process id: the tag must stay unique
            // across concurrent agave processes (CWE-377). A fixed fallback
            // would name a shared world-writable directory another user can
            // pre-create, so a base that does not fit fails closed instead.
            const tmp_dir_slice = std.mem.print(&tmp_buf, "{s}{c}agave_video_{d}_{d}", .{ tmp_base, std.Io.Dir.path.sep, nanoTimestamp(), std.c.getpid() }) catch {
                eprint("Error: --video temp directory path too long\n", .{});
                return false;
            };
            // createDirPath follows a pre-planted symlink at its final
            // component; createDir does not (it fails EEXIST), so a collision
            // or planted link fails closed rather than writing frames through
            // it. Intermediate parents are still created.
            {
                const parent = Io.Dir.path.dirname(tmp_dir_slice) orelse {
                    eprint("Error: could not create video temp directory '{s}'\n", .{tmp_dir_slice});
                    return false;
                };
                if (parent.len > 0) {
                    Io.Dir.cwd().createDirPath(g_io, parent) catch |err| {
                        if (err != error.PathAlreadyExists) {
                            eprint("Error: could not create video temp directory '{s}': {t}\n", .{ tmp_dir_slice, err });
                            return false;
                        }
                    };
                }
            }
            // Frames are personal data (copies of the user's video), so the
            // directory is owner-only like the conversation store: the
            // default 0777&~umask leaves ~0755 under a typical umask, letting
            // any local user read the frames while the run is in flight.
            Io.Dir.cwd().createDir(g_io, tmp_dir_slice, .fromMode(video_frame_dir_mode)) catch |err| {
                eprint("Error: could not create video temp directory '{s}': {t}\n", .{ tmp_dir_slice, err });
                return false;
            };
            defer Io.Dir.cwd().deleteTree(g_io, tmp_dir_slice) catch |err| {
                eprint("Warning: could not remove video temp directory '{s}': {t}\n", .{ tmp_dir_slice, err });
            };

            // Extract frames using ffmpeg: one PNG per second (or custom fps)
            var fps_buf: [32]u8 = undefined;
            const fps_str = std.mem.print(&fps_buf, "fps={d:.2}", .{cli.video_fps}) catch "fps=1";
            var fp_buf: [400]u8 = undefined;
            const frame_pattern = std.mem.print(&fp_buf, "{s}{c}frame_%04d.png", .{ tmp_dir_slice, std.Io.Dir.path.sep }) catch "";
            var ffmpeg_failed = false;
            {
                // `-protocol_whitelist file` keeps a URL-shaped --video value
                // (`https://…`, `concat:…`) from making ffmpeg fetch or probe
                // network/share inputs: the path is a local file by contract.
                // `-nostdin` stops ffmpeg consuming the terminal's stdin.
                const ffmpeg_argv = [_][]const u8{ "ffmpeg", "-protocol_whitelist", "file", "-nostdin", "-i", video_path, "-vf", fps_str, frame_pattern, "-y", "-loglevel", "quiet" };
                if (std.process.spawn(g_io, .{ .argv = &ffmpeg_argv })) |ffmpeg_proc_val| {
                    var ffmpeg_proc = ffmpeg_proc_val;
                    // The exit status is the only signal that distinguishes an
                    // unreadable video from a video that produced no frames;
                    // discarding it reported both as "no frames extracted".
                    if (ffmpeg_proc.wait(g_io)) |term| {
                        switch (term) {
                            .exited => |code| if (code != 0) {
                                eprint("Warning: ffmpeg exited with status {d} while extracting frames from '{s}'; re-run with --video-fps or check the file\n", .{ code, video_path });
                                ffmpeg_failed = true;
                            },
                            else => {
                                eprint("Warning: ffmpeg terminated abnormally ({t}) on '{s}'\n", .{ term, video_path });
                                ffmpeg_failed = true;
                            },
                        }
                    } else |err| {
                        eprint("Warning: waiting for ffmpeg on '{s}' failed: {t}\n", .{ video_path, err });
                        ffmpeg_failed = true;
                    }
                } else |_| {
                    eprint("Warning: ffmpeg not found (is ffmpeg installed?)\n", .{});
                    ffmpeg_failed = true;
                }
            }

            // Collect extracted frames (sorted by name = temporal order)
            // Open temp dir and iterate frame PNGs via POSIX readdir
            var all_visual_tokens: std.ArrayList(f32) = .empty;
            defer all_visual_tokens.deinit(allocator);
            var frame_count: u32 = 0;

            {
                // Iterate extracted PNGs using Io.Dir
                var scan_dir = Io.Dir.cwd().openDir(g_io, tmp_dir_slice, .{ .iterate = true }) catch {
                    eprint("Error: could not open video temp directory: {s}\n", .{tmp_dir_slice});
                    return false;
                };
                // Deferred so every early return below still releases the handle.
                defer if (scan_dir.handle != Io.Dir.cwd().handle) scan_dir.close(g_io);
                var scan_buf: [Io.Dir.Reader.min_buffer_len]u8 align(@alignOf(usize)) = undefined;
                var reader = Io.Dir.Reader.init(scan_dir, &scan_buf);
                var frame_names: std.ArrayList([]u8) = .empty;
                defer {
                    for (frame_names.items) |n| allocator.free(n);
                    frame_names.deinit(allocator);
                }
                var entries: [8]Io.Dir.Entry = undefined;
                // A readdir failure ends the scan early; without this the run
                // would encode a silent prefix of the video and say nothing.
                while (reader.read(g_io, &entries)) |n| {
                    for (entries[0..n]) |entry| {
                        if (!std.mem.endsWith(u8, entry.name, ".png")) continue;
                        const nc = allocator.dupe(u8, entry.name) catch {
                            eprint("Error: out of memory recording extracted frame '{s}'\n", .{entry.name});
                            return false;
                        };
                        frame_names.append(allocator, nc) catch {
                            allocator.free(nc);
                            eprint("Error: out of memory recording extracted frame '{s}'\n", .{entry.name});
                            return false;
                        };
                    }
                    if (n == 0) break;
                } else |err| {
                    eprint("Error: scanning extracted frames in '{s}' failed: {t}\n", .{ tmp_dir_slice, err });
                    return false;
                }
                std.mem.sort([]u8, frame_names.items, {}, struct {
                    fn lt(_: void, a: []u8, b: []u8) bool {
                        return std.mem.lessThan(u8, a, b);
                    }
                }.lt);
                var skipped_frames: u32 = 0;
                var first_skip: []const u8 = "";
                for (frame_names.items) |name| {
                    var frame_path_buf2: [512]u8 = undefined;
                    // Skipping a frame silently would encode a video from an
                    // arbitrary subset of its timeline, so each skip is counted
                    // and the first offender is named.
                    const frame_path = std.mem.print(&frame_path_buf2, "{s}{c}{s}", .{ tmp_dir_slice, std.Io.Dir.path.sep, name }) catch {
                        skipped_frames += 1;
                        if (first_skip.len == 0) first_skip = name;
                        continue;
                    };
                    const img_pixels = loadImage(allocator, frame_path, ve.image_size) catch |err| {
                        skipped_frames += 1;
                        if (first_skip.len == 0) first_skip = frame_path;
                        var fpath_buf: [display_mod.max_path_log_len]u8 = undefined;
                        std.log.warn("video: skipping frame '{s}': {t}", .{ display_mod.sanitizePathForLog(&fpath_buf, frame_path), err });
                        continue;
                    };
                    defer allocator.free(img_pixels);
                    const tokens = ve.encode(img_pixels) catch |err| {
                        skipped_frames += 1;
                        if (first_skip.len == 0) first_skip = frame_path;
                        var fpath_buf: [display_mod.max_path_log_len]u8 = undefined;
                        std.log.warn("video: skipping frame '{s}': vision encode failed ({t})", .{ display_mod.sanitizePathForLog(&fpath_buf, frame_path), err });
                        continue;
                    };
                    all_visual_tokens.appendSlice(allocator, tokens) catch {
                        eprint("Error: out of memory collecting video frame embeddings\n", .{});
                        return false;
                    };
                    frame_count += 1;
                }
                if (skipped_frames > 0) {
                    var fskip_buf: [display_mod.max_path_log_len]u8 = undefined;
                    eprint("Warning: {d} of {d} extracted frames were skipped (first: '{s}'); the video is encoded from the remaining frames only\n", .{
                        skipped_frames, frame_names.items.len, display_mod.sanitizePathForLog(&fskip_buf, first_skip),
                    });
                }
            }
            if (frame_count > 0 and ve.projection_dim > 0) {
                n_visual_tokens = @intCast(all_visual_tokens.items.len / ve.projection_dim);
                // An empty slice with a nonzero token count would read out of bounds.
                const owned = all_visual_tokens.toOwnedSlice(allocator) catch {
                    eprint("Error: out of memory collecting video tokens\n", .{});
                    return false;
                };
                const pad_id: u32 = if (img_tokens) |it| it.pad else 0;
                video_embd = owned;
                model_if.setImageEmbeddings(owned, n_visual_tokens, pad_id);
                if (!g_quiet) eprint("video: encoded {d} frames → {d} visual tokens\n", .{ frame_count, n_visual_tokens });
            } else {
                if (ffmpeg_failed) {
                    eprint("Warning: no frames extracted from '{s}' after ffmpeg failed; see the ffmpeg error above\n", .{video_path});
                } else {
                    eprint("Warning: no frames extracted from '{s}' (is ffmpeg installed? is --mmproj set?)\n", .{video_path});
                }
            }
        }
    }

    // ── Draft model loading (speculative decoding) ──────────────
    var draft_gguf: ?GGUFFile = null;
    var draft_st: ?SafeTensorsDir = null;
    var draft_mdl_storage: ?ModelStorage = null;
    // ── PFlash scorer model (separate from draft; optional) ──────
    var scorer_gguf: ?GGUFFile = null;
    var scorer_st: ?SafeTensorsDir = null;
    var scorer_mdl_storage: ?ModelStorage = null;
    var scorer_model_if: Model = undefined;
    var scorer_ptr: ?*Model = null;
    defer {
        if (draft_mdl_storage) |*dm| dm.deinit();
        if (draft_gguf) |*g| g.deinit();
        if (draft_st) |*s| s.deinit();
        if (scorer_mdl_storage) |*sm| sm.deinit();
        if (scorer_gguf) |*g| g.deinit();
        if (scorer_st) |*s| s.deinit();
    }

    var draft_ptr: ?*Model = null;
    var draft_model_if: Model = undefined;

    if (cli.draft_model_path) |draft_path| {
        const draft_is_dir = blk: {
            const d = Io.Dir.cwd().openDir(g_io, draft_path, .{}) catch break :blk false;
            d.close(g_io);
            break :blk true;
        };
        var draft_fmt: Format = undefined;
        if (draft_is_dir) {
            draft_st = SafeTensorsDir.open(allocator, draft_path) catch |e| {
                eprint("Error: failed to open draft model '{s}': {}\n", .{ draft_path, e });
                return false;
            };
            draft_fmt = draft_st.?.format();
        } else {
            draft_gguf = GGUFFile.open(allocator, draft_path) catch |e| {
                eprint("Error: failed to open draft model '{s}': {}\n", .{ draft_path, e });
                return false;
            };
            draft_fmt = draft_gguf.?.format();
        }
        const draft_arch_str = draft_fmt.getMetaStr("general.architecture") orelse
            draft_fmt.getMetaStr("model_type") orelse "unknown";
        // HF DFlash2 checkpoints declare model_type "qwen3" (or a qwen3.5
        // name); fingerprint them by their selector codebooks so they route
        // to the dflash2 drafter.
        const draft_arch: Arch = if (draft_fmt.getTensor("candidate_selector.predecessor_codebook") != null)
            .dflash2
        else
            Arch.detect(draft_arch_str) orelse {
                eprint("Error: unsupported draft model architecture '{s}'\n", .{draft_arch_str});
                return false;
            };
        if (!draft_arch.isEnabled()) {
            eprint("Error: draft model arch {s} disabled at compile time\n", .{draft_arch.displayName()});
            return false;
        }
        draft_mdl_storage = ModelStorage.initFromArch(draft_arch, allocator, draft_fmt, be, cli.ctx_size, .f16, .f16, 0, 0, null, 0, 1) catch |e| {
            eprint("Error: failed to init draft model: {}\n", .{e});
            return false;
        };
        draft_mdl_storage.?.setPool(pool);
        draft_mdl_storage.?.fixBlockAllocator();
        draft_model_if = draft_mdl_storage.?.model();
        draft_ptr = &draft_model_if;
        eprint("draft: {s} · {s}\n", .{ draft_arch.displayName(), Format.getQuantName(draft_fmt) });

        // ── DFlash2 drafter wiring ───────────────────────────────
        // The checkpoint ships no embeddings or LM head; bind the target's.
        // Target-side feature capture feeds the drafter's context injection,
        // and --spec-mode defaults to dflash2 when this drafter is loaded.
        if (comptime build_options.enable_dflash2) {
            if (draft_mdl_storage.?.dflash2Drafter()) |df2| {
                if (cli.tp_degree > 1 or cli.pp_degree > 1) {
                    eprint("Error: DFlash2 speculative decoding requires tp=1 and pp=1\n", .{});
                    return false;
                }
                const emb_t = fmt.getTensor("token_embd.weight") orelse {
                    eprint("Error: target model lacks token_embd.weight for DFlash2 binding\n", .{});
                    return false;
                };
                const head_t = fmt.getTensor("output.weight") orelse fmt.getTensor("token_embd.weight") orelse {
                    eprint("Error: target model lacks output.weight for DFlash2 binding\n", .{});
                    return false;
                };
                df2.bindTarget(emb_t, head_t, fmt);
                mdl.setCaptureLayers(df2.target_layer_ids, df2.cap) catch |e| {
                    eprint("Error: failed to enable DFlash2 feature capture on target: {}\n", .{e});
                    return false;
                };
            }
        }
    } else if (cli.spec_mode != .none) {
        draft_ptr = &model_if;
    }

    // ── PFlash scorer model (separate model for block importance scoring) ──
    if (cli.pflash_scorer_path) |scorer_path| {
        const scorer_is_dir = blk: {
            const d = Io.Dir.cwd().openDir(g_io, scorer_path, .{}) catch break :blk false;
            d.close(g_io);
            break :blk true;
        };
        var scorer_fmt: Format = undefined;
        if (scorer_is_dir) {
            scorer_st = SafeTensorsDir.open(allocator, scorer_path) catch |e| {
                eprint("Error: failed to open pflash scorer '{s}': {}\n", .{ scorer_path, e });
                return false;
            };
            scorer_fmt = scorer_st.?.format();
        } else {
            scorer_gguf = GGUFFile.open(allocator, scorer_path) catch |e| {
                eprint("Error: failed to open pflash scorer '{s}': {}\n", .{ scorer_path, e });
                return false;
            };
            scorer_fmt = scorer_gguf.?.format();
        }
        const scorer_arch_str = scorer_fmt.getMetaStr("general.architecture") orelse
            scorer_fmt.getMetaStr("model_type") orelse "unknown";
        const scorer_arch = Arch.detect(scorer_arch_str) orelse {
            eprint("Error: unsupported pflash scorer architecture '{s}'\n", .{scorer_arch_str});
            return false;
        };
        if (!scorer_arch.isEnabled()) {
            eprint("Error: pflash scorer arch {s} disabled at compile time\n", .{scorer_arch.displayName()});
            return false;
        }
        scorer_mdl_storage = ModelStorage.initFromArch(scorer_arch, allocator, scorer_fmt, be, cli.ctx_size, .f16, .f16, 0, 0, null, 0, 1) catch |e| {
            eprint("Error: failed to init pflash scorer: {}\n", .{e});
            return false;
        };
        scorer_mdl_storage.?.setPool(pool);
        scorer_mdl_storage.?.fixBlockAllocator();
        scorer_model_if = scorer_mdl_storage.?.model();
        scorer_ptr = &scorer_model_if;
        eprint("pflash scorer: {s} · {s}\n", .{ scorer_arch.displayName(), Format.getQuantName(scorer_fmt) });
    }

    if (cli.frontier_bench) {
        const bench_info = be.backendInfo();
        bench_device_name = bench_info.device_name;
        bench_driver_version = bench_info.driver_version;
        bench_backend_name = minfo.be_name;
        return runFrontierBench(&model_if, &tok, allocator, cli, eog);
    }

    if (cli.benchmark) {
        const bench_info = be.backendInfo();
        bench_device_name = bench_info.device_name;
        bench_driver_version = bench_info.driver_version;
        bench_backend_name = minfo.be_name;
        return runBenchmark(&model_if, &tok, allocator, cli, eog);
    }

    if (cli.serve) {
        if (arch == .diffusion_gemma) {
            eprint("Warning: DiffusionGemma in server mode uses autoregressive generation only\n", .{});
            eprint("         (block diffusion via --serve not yet implemented)\n", .{});
        }
        var tok_if = tok.tokenizer();
        const ve_ptr: ?*VisionEncoder = if (vision_enc) |*ve| ve else null;
        const srv_pad_id: u32 = if (img_tokens) |it| it.pad else 0;
        const srv_start_id: u32 = if (img_tokens) |it| it.start else 0;
        const srv_end_id: u32 = if (img_tokens) |it| it.end else 0;
        server.run(.{
            .allocator = allocator,
            .model = &model_if,
            .tokenizer = &tok_if,
            .chat_template = arch.chatTemplateFor(minfo.n_layers, minfo.tokenizer_pre),
            .model_name = minfo.name,
            .backend_name = minfo.be_name,
            .port = cli.port,
            .bos_token_id = tok.bos_token_id,
            .eog_ids = eog.ids,
            .eog_len = eog.len,
            .tiered_cache = tiered_ptr,
            .api_key = cli.api_key,
            .host = cli.host,
            .ctx_size = cli.ctx_size,
            .vision_encoder = ve_ptr,
            .image_pad_token_id = srv_pad_id,
            .image_start_token_id = srv_start_id,
            .image_end_token_id = srv_end_id,
            .io = g_io,
            .sleep_after_s = cli.sleep_after_s,
            .max_batch_size = cli.max_batch_size,
            .rate_limit_rpm = cli.rate_limit_rpm,
            .rate_limit_tpm = cli.rate_limit_tpm,
            .conv_store_path = cli.conv_store_path,
            .no_conv_store = cli.no_conv_store,
        }) catch |e| {
            // Listen failures already print a specific message inside
            // server.run(); re-printing the raw error name would just add noise.
            if (e != error.ListenError) eprint("Error: server failed: {}\n", .{e});
            return false;
        };
    } else if (cli.disagg and cli.tp_peers != null) {
        // Disaggregated inference: rank 0 prefills + sends KV, rank 1 receives KV + decodes
        if (allocator.create(TransportMod.Transport) catch |err| blk: {
            eprint("Error: disaggregated inference transport allocation failed: {}\n", .{err});
            break :blk null;
        }) |dtr| disagg_blk: {
            defer allocator.destroy(dtr);
            const peers_str = cli.tp_peers orelse break :disagg_blk;
            dtr.* = TransportMod.Transport.init(allocator, .tcp, cli.tp_rank, 2) catch |err| {
                eprint("Error: disaggregated transport init failed: {}\n", .{err});
                break :disagg_blk;
            };
            dtr.setPeerToken(cli.peer_token);
            defer dtr.deinit();
            const disagg_peer = peer_link.parsePeerAddr(peers_str, disagg_default_port) orelse {
                eprint("Error: invalid peer address '{s}'\n", .{peers_str});
                break :disagg_blk;
            };
            const host = disagg_peer.host;
            const port = disagg_peer.port;
            if (cli.tp_rank == 0) {
                // Prefill node: tokenize, prefill, send KV
                var la: std.posix.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, port), .addr = 0 };
                const ls = std.c.socket(std.posix.AF.INET, std.posix.SOCK.STREAM, 0);
                if (ls < 0) {
                    eprint("Error: disaggregated prefill could not create a TCP socket (errno={d})\n", .{std.c._errno().*});
                    break :disagg_blk;
                }
                defer _ = std.c.close(ls);
                var one: c_int = 1;
                _ = std.c.setsockopt(ls, std.posix.SOL.SOCKET, std.posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));
                if (std.c.bind(ls, @ptrCast(&la), @sizeOf(@TypeOf(la))) != 0) {
                    eprint("Error: disaggregated prefill could not bind port {d} (errno={d})\n", .{ port, std.c._errno().* });
                    break :disagg_blk;
                }
                if (std.c.listen(ls, 1) != 0) {
                    eprint("Error: disaggregated prefill could not listen on port {d} (errno={d})\n", .{ port, std.c._errno().* });
                    break :disagg_blk;
                }
                std.log.info("Disagg prefill: waiting for decode node on port {d}...", .{port});
                dtr.acceptPeer(ls) catch |err| {
                    eprint("Error: decode node did not connect to the prefill listener on port {d}: {t}\n", .{ port, err });
                    break :disagg_blk;
                };
                std.log.info("Decode node connected. Prefilling...", .{});

                if (effective_prompt) |prompt| {
                    const tmpl = arch.chatTemplateFor(minfo.n_layers, minfo.tokenizer_pre);
                    // Fail closed: generating from the raw prompt would skip
                    // role framing and control-token stripping silently.
                    const formatted = tmpl.format(allocator, null, prompt) catch |err| {
                        eprint("Error: chat template formatting failed for disaggregated prefill: {}\n", .{err});
                        break :disagg_blk;
                    };
                    defer if (formatted.ptr != prompt.ptr) allocator.free(@constCast(formatted));
                    const tok_iface = tok.tokenizer();
                    const token_ids = tok_iface.encode(formatted) catch |err| {
                        eprint("Error: tokenizing the prompt for disaggregated prefill failed: {t}\n", .{err});
                        break :disagg_blk;
                    };
                    defer allocator.free(token_ids);
                    if (token_ids.len == 0) {
                        eprint("Error: the prompt tokenized to zero tokens; nothing to prefill for the decode node\n", .{});
                        break :disagg_blk;
                    }

                    var first_tok: u32 = 0;
                    first_tok = mdl.model().forward(token_ids[0]) catch |err| {
                        eprint("Error: prefill forward pass failed on token 0/{d}: {t}\n", .{ token_ids.len, err });
                        break :disagg_blk;
                    };
                    for (token_ids[1..], 1..) |tid, i| first_tok = mdl.model().forward(tid) catch |err| {
                        eprint("Error: prefill forward pass failed on token {d}/{d}: {t}\n", .{ i, token_ids.len, err });
                        break :disagg_blk;
                    };
                    std.log.info("Prefill done ({d} tokens, first_gen={d}). Sending KV cache...", .{ token_ids.len, first_tok });
                    mdl.sendKvCache(dtr) catch |err| {
                        eprint("Error: failed to send KV cache to decode node: {t}\n", .{err});
                        break :disagg_blk;
                    };
                    // Send first generated token
                    var first_f32 = [1]f32{@floatFromInt(first_tok)};
                    dtr.sendBuf(&first_f32, 1) catch |err| {
                        std.log.err("disagg: failed to send first token to decode node: {}", .{err});
                        break :disagg_blk;
                    };
                    std.log.info("KV cache sent. Prefill node done.", .{});
                }
            } else {
                // Decode node: receive KV, generate tokens
                std.log.info("Disagg decode: connecting to prefill node...", .{});
                dtr.connectPeer(host, port) catch |err| {
                    eprint("Error: decode node could not reach the prefill node at {d}.{d}.{d}.{d}:{d}: {t}\n", .{ host[0], host[1], host[2], host[3], port, err });
                    break :disagg_blk;
                };
                std.log.info("Connected. Waiting for KV cache...", .{});
                mdl.recvKvCache(dtr) catch |err| {
                    eprint("Error: receiving the KV cache from the prefill node failed: {t}\n", .{err});
                    break :disagg_blk;
                };
                const kv_len = mdl.model().kvSeqLen();
                // Receive first generated token from prefill node
                var first_tok_f32: [1]f32 = undefined;
                dtr.recvBuf(&first_tok_f32, 1) catch |err| {
                    eprint("Error: failed to receive first token from prefill node: {t}\n", .{err});
                    break :disagg_blk;
                };
                const raw_tok = first_tok_f32[0];
                var next: u32 = if (raw_tok >= 0 and raw_tok < @as(f32, @floatFromInt(std.math.maxInt(u32))))
                    @intFromFloat(raw_tok)
                else
                    0;
                std.log.info("KV cache received ({d} positions, first_gen={d}). Generating...", .{ kv_len, next });
                var gen_count: u32 = 0;
                const max_gen = cli.max_tokens;
                while (gen_count < max_gen and !isEogToken(next, eog)) {
                    var tok_slice = [1]u32{next};
                    const text = tok.tokenizer().decode(&tok_slice) catch |err| {
                        eprint("Error: decoding token {d} failed: {t}\n", .{ next, err });
                        break;
                    };
                    defer allocator.free(text);
                    _ = std.posix.system.write(stdout_file.handle, text.ptr, text.len);
                    gen_count += 1;
                    next = mdl.model().forward(next) catch |err| {
                        eprint("Error: generation failed at token {d}: {}\n", .{ gen_count + 1, err });
                        break;
                    };
                }
                _ = std.posix.system.write(stdout_file.handle, "\n", 1);
            }
        }
    } else if (effective_prompt) |prompt| {
        if (arch == .diffusion_gemma) {
            generateDiffusion(allocator, &model_if, tok, cli, tok_kind, arch.chatTemplateFor(minfo.n_layers, minfo.tokenizer_pre), prompt, !g_quiet);
        } else {
            // DFlash2 drafter + feature reader, resolved once where storage lives.
            const df2_ptr = if (comptime build_options.enable_dflash2)
                if (draft_mdl_storage) |*ds| ds.dflash2Drafter() else null
            else
                null;
            const feat_reader: ?ModelStorage.FeatureReader = if (df2_ptr != null) mdl.featureReader() else null;
            generateAndPrint(allocator, &model_if, df2_ptr, feat_reader, tok, cli, tok_kind, eog, arch, prompt, !g_quiet, minfo, display, img_tokens, n_visual_tokens, draft_ptr, scorer_ptr);
        }
    } else {
        runRepl(allocator, &model_if, tok, cli, tok_kind, eog, arch, minfo, display, img_tokens, n_visual_tokens);
    }
    mdl.reportPerf();

    // Save expert activation profile if requested.
    if (cli.expert_profile_out) |out_path| {
        if (expert_profile_opt) |*prof| {
            var written = true;
            prof.writeJson(allocator, out_path) catch |e| {
                eprint("Warning: failed to write expert profile to '{s}': {t}\n", .{ out_path, e });
                written = false;
            };
            if (written) eprint("expert profile written to '{s}' ({d} tokens profiled)\n", .{ out_path, prof.total_tokens });
        }
    }

    // Report expert cache stats.
    if (expert_cache_opt) |*ec| ec.reportStats();

    return true;
}

// ── Interactive REPL ─────────────────────────────────────────────

/// Free every message in a REPL history, wiping each one first. Message
/// content is the user's prompt and the model's reply, so it must not survive
/// in the allocator freelist. Mirrors `server.Conversation.freeOwnedMessage`.
fn freeReplHistory(allocator: std.mem.Allocator, history: *std.ArrayList(Message)) void {
    for (history.items) |msg| {
        const content = @constCast(msg.content);
        @memset(content, 0);
        allocator.free(content);
    }
}

/// Runs the interactive read-eval-print loop, reading user prompts from the terminal and generating responses.
fn runRepl(
    allocator: std.mem.Allocator,
    mdl: *Model,
    tok: *BpeTokenizer,
    cli: *CliArgs,
    tok_kind: TokenizerKind,
    eog: anytype,
    arch: Arch,
    minfo: display_mod.ModelInfo,
    display_in: Display,
    img_tokens: ?arch_mod.ImageTokens,
    n_visual_tokens_init: u32,
) void {
    var n_visual_tokens: u32 = n_visual_tokens_init;
    var display = display_in;
    print("Type a message, /help for commands, Ctrl+D to quit.\n", .{});

    var editor = LineEditor.init(allocator);
    defer editor.deinit();

    const repl_prompt = if (g_color) "\x1b[1;32m> \x1b[0m" else "> ";
    var show_stats: bool = !g_quiet;

    // Track REPL-owned system prompt (from /system command)
    var system_prompt_owned: ?[]const u8 = null;
    defer if (system_prompt_owned) |sp| {
        const owned = @constCast(sp);
        @memset(owned, 0);
        allocator.free(owned);
    };

    // Conversation history for multi-turn support. Cap so a long REPL session
    // cannot grow without bound; drop the oldest message when full.
    const max_repl_history_messages: usize = 100;
    var history: std.ArrayList(Message) = .empty;
    defer {
        freeReplHistory(allocator, &history);
        history.deinit(allocator);
    }

    const template = arch.chatTemplateFor(minfo.n_layers, minfo.tokenizer_pre);

    while (true) {
        print("\n", .{});
        const line_owned = editor.readline(repl_prompt) orelse {
            print("\n", .{});
            return;
        };
        // The line the user typed is the prompt itself, so wipe it on free
        // rather than leaving it in the allocator freelist.
        defer {
            const line_buf = @constCast(line_owned);
            @memset(line_buf, 0);
            allocator.free(line_buf);
        }

        const trimmed = std.mem.trim(u8, line_owned, " \t\r\n");
        if (trimmed.len == 0) continue;

        editor.addHistory(trimmed);

        // REPL commands
        if (trimmed[0] == '/') {
            if (std.mem.eql(u8, trimmed, "/quit") or std.mem.eql(u8, trimmed, "/exit") or std.mem.eql(u8, trimmed, "/q")) {
                return;
            } else if (std.mem.eql(u8, trimmed, "/clear") or std.mem.eql(u8, trimmed, "/reset")) {
                mdl.resetCache();
                freeReplHistory(allocator, &history);
                history.clearRetainingCapacity();
                // The recall buffer holds the same prompts, so a clear that
                // left them behind would not have erased anything.
                editor.clearHistory();
                print("Conversation and KV cache cleared.\n", .{});
                continue;
            } else if (std.mem.eql(u8, trimmed, "/context") or std.mem.eql(u8, trimmed, "/ctx")) {
                const used = mdl.kvSeqLen();
                const max_ctx = cli.ctx_size;
                const pct: f32 = if (max_ctx > 0) @as(f32, @floatFromInt(used)) / @as(f32, @floatFromInt(max_ctx)) * 100.0 else 0.0;
                print("Context: {d} / {d} tokens ({d:.1}% used)\n", .{ used, max_ctx, pct });
                continue;
            } else if (std.mem.startsWith(u8, trimmed, "/system ")) {
                const new_system = std.mem.trim(u8, trimmed[8..], " \t");
                if (new_system.len == 0) {
                    print("Usage: /system <prompt text>\n", .{});
                    continue;
                }
                // Free old system prompt if we own it
                if (system_prompt_owned) |old| {
                    const owned = @constCast(old);
                    @memset(owned, 0);
                    allocator.free(owned);
                }
                const duped = allocator.dupe(u8, new_system) catch {
                    eprint("Error: out of memory\n", .{});
                    continue;
                };
                system_prompt_owned = duped;
                cli.system_prompt = duped;
                // Clear conversation since system prompt is baked into first turn
                mdl.resetCache();
                freeReplHistory(allocator, &history);
                history.clearRetainingCapacity();
                print("System prompt set. Conversation cleared.\n", .{});
                continue;
            } else if (std.mem.startsWith(u8, trimmed, "/system") and std.mem.trim(u8, trimmed[7..], " \t").len == 0) {
                if (cli.system_prompt) |sp| {
                    print("System prompt: {s}\n", .{sp});
                } else {
                    print("No system prompt set. Usage: /system <prompt text>\n", .{});
                }
                continue;
            } else if (std.mem.eql(u8, trimmed, "/stats")) {
                show_stats = !show_stats;
                print("Stats {s}.\n", .{if (show_stats) "on" else "off"});
                continue;
            } else if (std.mem.eql(u8, trimmed, "/verbose")) {
                g_verbose = !g_verbose;
                display.verbose = g_verbose;
                print("Verbose {s}.\n", .{if (g_verbose) "on" else "off"});
                continue;
            } else if (std.mem.eql(u8, trimmed, "/debug")) {
                g_debug = !g_debug;
                // debug implies verbose, turning debug on enables verbose,
                // but turning debug off leaves verbose unchanged (user may
                // have enabled it independently via /verbose).
                if (g_debug) {
                    g_verbose = true;
                    display.verbose = true;
                    print("Debug on (verbose enabled).\n", .{});
                } else {
                    print("Debug off.\n", .{});
                }
                continue;
            } else if (std.mem.eql(u8, trimmed, "/model")) {
                display.printModelInfo(minfo);
                continue;
            } else if (std.mem.eql(u8, trimmed, "/help")) {
                _ = std.posix.system.write(stdout_file.handle, repl_help.ptr, repl_help.len);
                continue;
            } else {
                print("Unknown command: {s} (try /help)\n", .{trimmed});
                if (suggestReplCommand(trimmed)) |s|
                    print("  Did you mean '/{s}'?\n", .{s[1..]});
                continue;
            }
        }

        // Add user message to history
        const user_content = allocator.dupe(u8, trimmed) catch {
            eprint("Error: out of memory\n", .{});
            continue;
        };
        if (history.items.len >= max_repl_history_messages) {
            const old = history.orderedRemove(0);
            const old_content = @constCast(old.content);
            @memset(old_content, 0);
            allocator.free(old_content);
        }
        history.append(allocator, .{ .role = .user, .content = user_content }) catch {
            allocator.free(user_content);
            eprint("Error: out of memory storing user message\n", .{});
            continue;
        };

        const is_first_turn = history.items.len == 1;

        // First turn: format full conversation (system prompt + user message).
        // Subsequent turns: format only the continuation (assistant_suffix +
        // user_prefix + new message + assistant_prefix) and reuse the KV cache.
        const formatted = if (is_first_turn)
            template.formatConversation(allocator, cli.system_prompt, history.items) catch {
                eprint("Error: failed to format conversation\n", .{});
                continue;
            }
        else
            template.formatContinuation(allocator, trimmed) catch {
                eprint("Error: failed to format continuation\n", .{});
                continue;
            };
        defer allocator.free(formatted);

        if (is_first_turn) mdl.resetCache();
        // Image tokens only on first turn (from --image CLI flag). After first
        // turn, reset to 0 so continuation turns don't re-inject image tokens.
        const turn_n_vis = if (is_first_turn) n_visual_tokens else @as(u32, 0);
        const response = generateAndPrintInner(allocator, mdl, tok, cli, tok_kind, eog, template, formatted, false, !is_first_turn, show_stats, minfo, display, true, img_tokens, turn_n_vis);
        if (is_first_turn and n_visual_tokens > 0) n_visual_tokens = 0;

        // Add assistant response to history
        if (response) |text| {
            // Trim trailing whitespace from response for clean history
            const trimmed_resp = std.mem.trimEnd(u8, text, " \t\r\n");
            if (trimmed_resp.len > 0) {
                const resp_content = allocator.dupe(u8, trimmed_resp) catch {
                    eprint("Error: out of memory storing assistant response\n", .{});
                    allocator.free(text);
                    continue;
                };
                if (history.items.len >= max_repl_history_messages) {
                    const old = history.orderedRemove(0);
                    const old_content = @constCast(old.content);
                    @memset(old_content, 0);
                    allocator.free(old_content);
                }
                history.append(allocator, .{ .role = .assistant, .content = resp_content }) catch {
                    eprint("Error: out of memory storing assistant response\n", .{});
                    allocator.free(resp_content);
                };
            }
            allocator.free(text);
        }
    }
}

// ── Diffusion generation (DiffusionGemma) ────────────────────────

/// Block diffusion generation loop for DiffusionGemma.
/// Encodes the prompt autoregressively, then iteratively denoises a 256-token
/// canvas using bidirectional attention, accepting high-confidence tokens.
fn generateDiffusion(
    allocator: std.mem.Allocator,
    model: *Model,
    tok: *BpeTokenizer,
    cli: *const CliArgs,
    tok_kind: TokenizerKind,
    template: ChatTemplate,
    prompt: []const u8,
    show_stats: bool,
) void {
    // Fail closed: generating from the raw prompt would skip role framing
    // and control-token stripping silently.
    const formatted = template.format(allocator, cli.system_prompt, prompt) catch |err| {
        eprint("Error: chat template formatting failed: {}\n", .{err});
        return;
    };
    defer allocator.free(formatted);

    const token_ids = switch (tok_kind) {
        .spm => tok.encodeSpm(formatted),
        .spm_no_dummy => tok.encodeSpmNoDummy(formatted),
        .bpe => tok.encode(formatted),
    } catch {
        eprint("Error: tokenization failed\n", .{});
        return;
    };
    defer allocator.free(token_ids);

    if (!g_quiet) eprint("diffusion: prompt = {d} tokens\n", .{token_ids.len});

    const start_ms = milliTimestamp();
    _ = model.prefill(token_ids) catch |e| {
        eprint("Error: prefill failed: {}\n", .{e});
        return;
    };
    const prefill_ms = milliTimestamp() - start_ms;

    const max_steps = cli.diffusion_steps;
    const canvas_len = cli.diffusion_canvas;
    const confidence_threshold = cli.diffusion_confidence;

    var total_generated: u32 = 0;
    var block_count: u32 = 0;
    const max_blocks = @divCeil(cli.max_tokens, canvas_len);

    const vocab_sz = model.vocabSize();
    const noise_hi = @min(vocab_sz - 1, diffusion_noise_max_token);
    if (noise_hi <= diffusion_noise_min_token) {
        eprint("Error: vocabulary of {d} tokens is too small for diffusion noise\n", .{vocab_sz});
        return;
    }
    const logits_len = std.math.mul(usize, canvas_len, vocab_sz) catch {
        eprint("Error: canvas of {d} x {d} logits overflows\n", .{ canvas_len, vocab_sz });
        return;
    };
    // One canvas, its logits and its lock mask serve every block.
    const canvas = allocator.alloc(u32, canvas_len) catch {
        eprint("Error: canvas allocation failed\n", .{});
        return;
    };
    defer allocator.free(canvas);
    const canvas_logits = allocator.alloc(f32, logits_len) catch {
        eprint("Error: canvas logits allocation failed\n", .{});
        return;
    };
    defer allocator.free(canvas_logits);
    const locked = allocator.alloc(bool, canvas_len) catch {
        eprint("Error: allocation failed\n", .{});
        return;
    };
    defer allocator.free(locked);

    // Track timing.
    const gen_start_ms = milliTimestamp();

    while (block_count < max_blocks) : (block_count += 1) {
        // Start with random tokens (uniform state diffusion uses random noise).
        // Mix CLI seed with block index so --seed fully determines the canvas.
        var rng = std.Random.DefaultPrng.init(cli.seed +% block_count +% 1);
        noteSeed(cli);
        for (canvas) |*t| t.* = rng.random().intRangeLessThan(u32, diffusion_noise_min_token, noise_hi);
        @memset(locked, false);

        var n_locked: u32 = 0;

        // Denoising loop.
        for (0..max_steps) |step| {
            // Forward pass over canvas with bidirectional attention.
            model.forwardCanvas(canvas, canvas_logits) catch |e| {
                eprint("Error: forwardCanvas failed: {}\n", .{e});
                return;
            };

            // Accept tokens above confidence threshold; re-noise the rest.
            var newly_locked: u32 = 0;
            for (0..canvas_len) |i| {
                if (locked[i]) continue;
                const logits = canvas_logits[i * vocab_sz ..][0..vocab_sz];
                const best_tok = math_ops.argmax(logits);
                const best_score = blk: {
                    // Softmax probability of the best token, whose logit is the max.
                    const mx = logits[best_tok];
                    var s: f32 = 0;
                    for (logits) |v| s += @exp(v - mx);
                    break :blk 1.0 / s;
                };
                if (best_score >= confidence_threshold) {
                    canvas[i] = best_tok;
                    locked[i] = true;
                    newly_locked += 1;
                } else {
                    // Re-noise with a fresh random token.
                    canvas[i] = rng.random().intRangeLessThan(u32, diffusion_noise_min_token, noise_hi);
                }
            }
            n_locked += newly_locked;
            if (!g_quiet) eprint("diffusion: step {d}/{d}, {d}/{d} tokens locked\n", .{ step + 1, max_steps, n_locked, canvas_len });

            // Stop when all canvas tokens are locked.
            if (n_locked >= canvas_len) break;
        }

        // Truncate canvas at first EOS token before output.
        const eos_pos = std.mem.findScalar(u32, canvas, model.eosId()) orelse canvas_len;
        const output_canvas = canvas[0..eos_pos];

        // Output the (possibly truncated) canvas tokens.
        const canvas_text = tok.decodeSpm(output_canvas) catch |spm_err| blk: {
            eprint("Warning: decodeSpm failed ({}), falling back to decode\n", .{spm_err});
            break :blk tok.decode(output_canvas) catch |err| {
                eprint("Error: failed to decode the generated canvas: {}\n", .{err});
                break :blk null;
            };
        };
        if (canvas_text) |text| {
            _ = std.posix.system.write(stdout_file.handle, text.ptr, text.len);
            allocator.free(text);
        }
        total_generated += @intCast(output_canvas.len);

        // Stop if EOS was found in this block.
        if (eos_pos < canvas_len) break;

        // Prefill the canvas into the KV cache for the next block.
        _ = model.prefill(canvas) catch |err| {
            eprint("Error: canvas prefill failed: {}\n", .{err});
            break;
        };

        // Stop if max_tokens reached.
        if (total_generated >= cli.max_tokens) break;
    }
    _ = std.posix.system.write(stdout_file.handle, "\n", 1);

    if (show_stats) {
        const gen_ms = milliTimestamp() - gen_start_ms;
        const tok_per_s = if (gen_ms > 0) @as(f64, @floatFromInt(total_generated)) * 1000.0 / @as(f64, @floatFromInt(gen_ms)) else 0;
        eprint("\nprefill: {d}ms, generated: {d} tokens in {d}ms ({d:.1} tok/s)\n", .{ prefill_ms, total_generated, gen_ms, tok_per_s });
    }
}

// ── Shared generation logic ──────────────────────────────────────

/// Ingest newly captured target features into a DFlash2 drafter's context
/// cache. Positions are processed strictly in order; when the target's capture
/// ring has advanced past `ingested` (long contexts evict old entries), the
/// cursor resyncs to the ring start, matching the drafter's sliding window.
fn dflash2Ingest(
    reader: ModelStorage.FeatureReader,
    drafter: anytype,
    ingested: *usize,
    stage: []f32,
) void {
    const begin = reader.begin();
    const end = reader.end();
    if (end <= ingested.*) return;
    var start = ingested.*;
    if (start < begin) start = begin;
    if (start >= end) {
        ingested.* = end;
        return;
    }
    const concat_dim: usize = drafter.target_layer_ids.len * drafter.n_embd;
    if (concat_dim == 0 or stage.len < concat_dim) return;
    const chunk_positions = stage.len / concat_dim;
    var pos = start;
    while (pos < end) {
        const n = @min(end - pos, chunk_positions);
        for (0..n) |i| reader.readAt(pos + i, stage[i * concat_dim ..][0..concat_dim]);
        drafter.ingestContext(stage[0 .. n * concat_dim], pos, n) catch |err| {
            std.log.warn("dflash2: context ingest failed at {d}: {t}", .{ pos, err });
            return;
        };
        pos += n;
    }
    ingested.* = pos;
}

/// Top-level generation entry point: delegates to speculative decoding if a draft model is available, otherwise standard autoregressive generation.
fn generateAndPrint(
    allocator: std.mem.Allocator,
    mdl: *Model,
    df2: anytype,
    feat_reader: ?ModelStorage.FeatureReader,
    tok: *BpeTokenizer,
    cli: *const CliArgs,
    tok_kind: TokenizerKind,
    eog: anytype,
    arch: Arch,
    prompt: []const u8,
    show_stats: bool,
    minfo: display_mod.ModelInfo,
    display: Display,
    img_tokens: ?arch_mod.ImageTokens,
    n_visual_tokens: u32,
    draft_model: ?*Model,
    pflash_scorer: ?*Model,
) void {
    if (draft_model) |dm| {
        generateSpeculative(allocator, mdl, dm, pflash_scorer, df2, feat_reader, tok, cli, tok_kind, eog, arch.chatTemplateFor(minfo.n_layers, minfo.tokenizer_pre), prompt, show_stats);
    } else if (pflash_scorer) |sm| {
        // Scorer-only pflash: the scorer fills the draft slot for prefill
        // scoring; decode stays on the target (target == draft guards).
        generateSpeculative(allocator, mdl, sm, pflash_scorer, df2, feat_reader, tok, cli, tok_kind, eog, arch.chatTemplateFor(minfo.n_layers, minfo.tokenizer_pre), prompt, show_stats);
    } else {
        const response = generateAndPrintInner(allocator, mdl, tok, cli, tok_kind, eog, arch.chatTemplateFor(minfo.n_layers, minfo.tokenizer_pre), prompt, true, false, show_stats, minfo, display, false, img_tokens, n_visual_tokens);
        if (response) |r| allocator.free(r);
    }
}

/// Runs speculative decoding: tokenizes the prompt, prefills the target and draft models, then decodes with draft-verify speculation.
/// `df2` carries a DFlash2 drafter (with its target feature reader) when the
/// loaded --draft-model is one; both are null for every other mode.
fn generateSpeculative(
    allocator: std.mem.Allocator,
    target: *Model,
    draft_model: *Model,
    pflash_scorer: ?*Model,
    df2: anytype,
    feat_reader: ?ModelStorage.FeatureReader,
    tok: *BpeTokenizer,
    cli: *const CliArgs,
    tok_kind: TokenizerKind,
    eog: anytype,
    template: ChatTemplate,
    prompt: []const u8,
    show_stats: bool,
) void {
    const emit = emitGeneratedTokens(cli);
    // Fail closed: generating from the raw prompt would skip role framing
    // and control-token stripping silently.
    const formatted = template.format(allocator, cli.system_prompt, prompt) catch |err| {
        eprint("Error: chat template formatting failed: {}\n", .{err});
        return;
    };
    defer if (formatted.ptr != prompt.ptr) allocator.free(formatted);

    const token_ids = switch (tok_kind) {
        .spm => tok.encodeSpm(formatted),
        .spm_no_dummy => tok.encodeSpmNoDummy(formatted),
        .bpe => tok.encode(formatted),
    } catch {
        eprint("Error: tokenization failed\n", .{});
        return;
    };
    defer allocator.free(token_ids);
    if (token_ids.len == 0) {
        eprint("Error: empty token sequence\n", .{});
        return;
    }

    // Prepend BOS if needed (same as generateAndPrintInner)
    var prefill_buf: ?[]u32 = null;
    defer if (prefill_buf) |ids| allocator.free(ids);
    const prefill_toks: []const u32 = blk: {
        if (tok.bos_token_id > 0 and token_ids.len > 0) {
            // Fail closed: prefilling without BOS silently changes the prompt.
            var all = allocator.alloc(u32, token_ids.len + 1) catch {
                eprint("Error: out of memory for prefill buffer\n", .{});
                return;
            };
            all[0] = tok.bos_token_id;
            @memcpy(all[1..], token_ids);
            prefill_buf = all;
            break :blk all;
        }
        break :blk token_ids;
    };

    // Prefill both models with the prompt
    const prefill_start = milliTimestamp();
    var first_target: u32 = 0;

    if (cli.spec_mode == .pflash and target.ptr != draft_model.ptr) {
        // PFlash speculative prefill: draft scores blocks, target prefills compressed prompt
        const pflash = @import("spec/pflash.zig");
        const pflash_cfg = pflash.PFlashConfig{
            .alpha = cli.pflash_alpha,
            .block_size = cli.pflash_block_size,
        };
        var pflash_state = pflash.PFlashState.init(allocator, pflash_cfg, prefill_toks.len) catch |e| {
            eprint("Error: PFlash state init failed: {}\n", .{e});
            return;
        };
        defer pflash_state.deinit(allocator);
        // Use dedicated scorer if provided, else fall back to draft model
        const scoring_model = pflash_scorer orelse draft_model;
        first_target = pflash.pflashPrefill(&pflash_state, scoring_model, target, prefill_toks) catch |e| {
            eprint("Error: PFlash prefill failed: {}\n", .{e});
            return;
        };
        const ratio = pflash.compressionRatio(&pflash_state);
        eprint("pflash: {d} → {d} tokens ({d:.1}% kept)\n", .{
            prefill_toks.len, pflash_state.selected_len, ratio * 100,
        });
    } else {
        first_target = target.prefill(prefill_toks) catch |e| {
            eprint("Error: target prefill failed: {}\n", .{e});
            return;
        };
        // Only prefill draft model separately when it's a different model.
        // DFlash2 drafters take context via feature injection instead.
        if (target.ptr != draft_model.ptr and df2 == null) {
            _ = draft_model.prefill(prefill_toks) catch |e| {
                eprint("Error: draft prefill failed: {}\n", .{e});
                return;
            };
        }
    }
    const prefill_ms = milliTimestamp() - prefill_start;

    // DFlash2: ingest the prompt-tail features captured during target prefill
    // into the drafter's context cache, and keep ingestion state for the loop.
    var ctx_ingested: usize = 0;
    var df2_stage: []f32 = &.{};
    defer if (df2_stage.len > 0) allocator.free(df2_stage);
    if (comptime build_options.enable_dflash2) {
        if (df2 != null and feat_reader != null) {
            const concat_dim: usize = df2.?.target_layer_ids.len * df2.?.n_embd;
            const ingest_chunk: usize = 32;
            df2_stage = allocator.alloc(f32, ingest_chunk * concat_dim) catch |e| {
                eprint("Error: DFlash2 ingest staging failed: {}\n", .{e});
                return;
            };
            dflash2Ingest(feat_reader.?, df2.?, &ctx_ingested, df2_stage);
        }
    }

    // Sampling setup. Distributed pairs stay greedy so draft tokens match.
    const use_sampling = cli.temperature > 0 and !distributedLockstep(cli);
    var prng = std.Random.Xoshiro256.init(cli.seed);
    noteSeed(cli);
    if (use_sampling) {
        first_target = math_ops.sampleToken(target.getLogits(), cli.temperature, cli.top_k, cli.top_p, prng.random());
    }

    // Speculative generation loop
    var spec_state = spec_decode.SpecState.init(allocator, cli.spec_tokens, target.vocabSize()) catch {
        eprint("Error: failed to allocate speculative state\n", .{});
        return;
    };
    spec_state.adaptive_k_enabled = true;
    defer spec_state.deinit(allocator);
    spec_state.reserveSsmRewind(allocator, target) catch {
        eprint("Error: failed to allocate speculative SSM rewind buffer\n", .{});
        return;
    };

    // FR-Spec: load token frequency map if provided
    var fr_spec_mask: ?[]bool = null;
    defer if (fr_spec_mask) |m| allocator.free(m);
    if (cli.spec_token_map) |map_path| {
        fr_spec_mask = spec_decode.loadTokenMask(g_io, allocator, map_path, target.vocabSize()) catch |err| blk: {
            std.log.warn("spec-token-map: failed to load ({t}), FR-Spec disabled", .{err});
            break :blk null;
        };
        spec_state.token_mask = fr_spec_mask;
    }

    const gen_start = milliTimestamp();
    var last = first_target;
    var token_count: u32 = 0;
    var gen_ids_buf: [gen_ids_buf_size]u32 = undefined;
    var batch_start: u32 = 0;
    var started_output = false;
    var output_failed = false;
    const batch_size: u32 = if (g_tty) tty_batch_size else pipe_batch_size;

    if (!isEogToken(first_target, eog)) {
        gen_ids_buf[0] = first_target;
        token_count = 1;
    }

    // pflash only changes prefill; for decode, treat like ddtree when a separate draft model exists
    const effective_spec_mode: SpecMode = if (cli.spec_mode == .pflash and target.ptr != draft_model.ptr)
        .ddtree
    else if (df2 != null and (cli.spec_mode == .ddtree or cli.spec_mode == .standard))
        .dflash2 // auto-select: a DFlash2 drafter overrides the default tree path
    else
        cli.spec_mode;
    const use_ddtree = (effective_spec_mode == .ddtree);
    const self_spec = (effective_spec_mode == .self_spec);
    const use_ngram = (effective_spec_mode == .ngram);
    const use_suffix = (effective_spec_mode == .suffix);
    // Medusa CLI alias is normalized to .mtp at parse time.
    const use_mtp = (effective_spec_mode == .mtp);
    const use_eagle = (effective_spec_mode == .eagle);
    const use_eagle3 = (effective_spec_mode == .eagle3);
    const use_mlp = (effective_spec_mode == .mlp);
    const use_lookahead = (effective_spec_mode == .lookahead);
    const use_dspark = (effective_spec_mode == .dspark);
    const use_dflash2 = (effective_spec_mode == .dflash2);
    var la_state = ngram_mod.LookaheadState{};
    if (use_lookahead) la_state.seed(token_ids);
    var ngram_state = ngram_mod.NgramState{};
    if (use_ngram or use_lookahead or use_dflash2) {
        // Seed n-gram history with prefill tokens. dflash2 uses it for hybrid
        // block extension and cooldown-time drafting; lookahead matches branch
        // continuations against this tail.
        for (token_ids) |tid| ngram_state.push(tid);
        if (!isEogToken(first_target, eog)) ngram_state.push(first_target);
    }
    var suffix_state_opt: ?ngram_mod.SuffixState = null;
    if (use_suffix) {
        suffix_state_opt = ngram_mod.SuffixState.init(allocator) catch blk: {
            std.log.warn("suffix: alloc failed, falling back to ngram", .{});
            break :blk null;
        };
        if (suffix_state_opt) |*ss| {
            // Push non-special prompt tokens for suffix matching context.
            // Skip special tokens (template markers like <｜Assistant｜>, </think>)
            // which cause the suffix to echo chat formatting. Membership comes
            // from the tokenizer's loaded special-token table so this stays
            // correct for vocabs whose specials are not at the top of the ID
            // range (e.g. Gemma's <start_of_turn> sits at 105).
            for (token_ids) |tid| {
                if (!tok.isSpecialId(tid)) ss.push(tid);
            }
            if (!isEogToken(first_target, eog) and !tok.isSpecialId(first_target)) ss.push(first_target);
        }
    }
    defer if (suffix_state_opt) |*ss| ss.deinit();

    // Self-speculative: auto-detect layer skip range (skip middle 50%)
    const self_spec_skip_divisor = 4;
    const self_spec_default_skip_fraction = 2;
    const skip_start: u32 = if (self_spec) target.nLayers() / self_spec_skip_divisor else 0;
    const skip_end: u32 = if (self_spec) blk: {
        const skip_count = cli.draft_layers orelse (target.nLayers() / self_spec_default_skip_fraction);
        break :blk skip_start + skip_count;
    } else 0;

    // Adaptive spec decode: skip drafting when acceptance rate drops below threshold
    // (e.g., during reasoning/thinking sections where predictions are unreliable)
    const adaptive_window: u32 = 8;
    const adaptive_threshold: f32 = 0.25;
    var recent_accepted: u32 = 0;
    var recent_drafted: u32 = 0;
    var draft_cooldown: u32 = 0;

    spec_loop: while (token_count < cli.max_tokens and !isEogToken(last, eog)) {
        // DFlash2: ingest any newly captured features before drafting so the
        // drafter's context counter always matches the target's KV position
        // (covers cooldown/fallback single-token decodes too).
        if (comptime build_options.enable_dflash2) {
            if (use_dflash2 and feat_reader != null and df2 != null) {
                dflash2Ingest(feat_reader.?, df2.?, &ctx_ingested, df2_stage);
            }
        }
        const pre_draft_pos = target.kvSeqLen();
        // Before drafting: self, ddtree and MTP modes draft through the target.
        spec_state.beginRound(target);
        const spec_pen: spec_decode.Penalties = .{
            .history = gen_ids_buf[0..token_count],
            .repeat_penalty = cli.repeat_penalty,
            .dry_multiplier = cli.dry_multiplier,
            .dry_length = cli.dry_length,
        };
        const spec_samp: spec_decode.Sampling = .{
            .temperature = cli.temperature,
            .top_k = cli.top_k,
            .top_p = cli.top_p,
            .min_p = cli.min_p,
            .xtc_probability = cli.xtc_probability,
            .xtc_threshold = cli.xtc_threshold,
        };
        // Set when the cooldown branch produced pure n-gram drafts; skips the
        // drafter so verification consumes those drafts directly.
        var skip_draft_phase = false;

        // Adaptive: skip drafting during cooldown (low acceptance period)
        if (draft_cooldown > 0) {
            draft_cooldown -= 1;
            // DFlash2 hybrid cooldown: keep speculating with pure n-gram drafts
            // instead of falling back to autoregressive decoding. Greedy only,
            // sampled rounds would need q distributions n-grams cannot supply.
            var cooldown_ng_drafted = false;
            if (use_dflash2 and !use_sampling) {
                const budget = @min(cli.spec_tokens, @as(u32, spec_decode.max_draft_tokens));
                var prop: [spec_decode.max_draft_tokens]u32 = undefined;
                var np: usize = ngram_state.propose(budget, &prop);
                if (np == 0) {
                    if (ngram_mod.global_pool) |*pl| {
                        const tail_start = ngram_state.len -| ngram_pool_tail_len;
                        np = pl.propose(ngram_state.history[tail_start..ngram_state.len], budget, &prop);
                    }
                }
                if (np > 0) {
                    @memcpy(spec_state.draft_tokens[0..np], prop[0..np]);
                    spec_state.n_draft = @intCast(np);
                    cooldown_ng_drafted = true;
                    skip_draft_phase = true;
                }
            }
            if (!cooldown_ng_drafted) {
                if (use_suffix) target.setExpertBudget(suffix_fallback_expert_budget);
                last = target.forward(last) catch |err| {
                    eprint("Error: generation failed at token {d}: {}\n", .{ token_count + 1, err });
                    break;
                };
                if (use_suffix) target.setExpertBudget(0);
                if (use_sampling) {
                    const cl = target.getLogits();
                    if (spec_pen.active()) {
                        if (cli.repeat_penalty != 1.0) math_ops.applyRepeatPenalty(cl, spec_pen.history, cli.repeat_penalty);
                        if (cli.dry_multiplier > 0) math_ops.applyDry(cl, spec_pen.history, cli.dry_multiplier, cli.dry_length);
                    }
                    if (cli.min_p > 0) math_ops.applyMinP(cl, cli.min_p);
                    if (cli.xtc_probability > 0) math_ops.applyXtc(cl, cli.xtc_probability, cli.xtc_threshold, prng.random());
                    last = math_ops.sampleToken(cl, cli.temperature, cli.top_k, cli.top_p, prng.random());
                }
                if (isEogToken(last, eog)) break;
                if (use_ngram or use_lookahead or use_dflash2) ngram_state.push(last);
                if (token_count < gen_ids_buf.len) {
                    gen_ids_buf[token_count] = last;
                    token_count += 1;
                }
                continue;
            }
        }

        // Draft phase
        if (self_spec) target.setLayerSkip(skip_start, skip_end);
        // Self-draft is only sound for the linear drafter, whose proposals come
        // from the target itself. Every other mode guesses (n-gram copy, Jacobi
        // branch, MTP/EAGLE head) and must be verified, even with no draft model.
        const is_self_draft = (target.ptr == draft_model.ptr and !self_spec and !use_ngram and !use_lookahead and !use_mtp and !use_eagle and !use_eagle3 and !use_mlp and !use_dspark and !use_dflash2);
        // Drafting through draft()/draftWithLogits() on a model other than the target.
        const uses_linear_drafter = target.ptr != draft_model.ptr and !self_spec and !use_ddtree and
            !use_suffix and !use_ngram and !use_lookahead and !use_mtp and !use_eagle and !use_eagle3 and
            !use_mlp and !use_dflash2;
        const effective_k = spec_state.optimalK();
        const n_drafted: u32 = if (skip_draft_phase) blk: {
            break :blk spec_state.n_draft;
        } else if (use_mtp) blk: {
            break :blk spec_decode.draftMtp(&spec_state, target, last);
        } else if (use_suffix) blk: {
            var n: usize = if (suffix_state_opt) |*ss|
                ss.propose(&spec_state.draft_tokens)
            else
                0;
            // Fallback to shared ngram pool if suffix cache has no match (server mode)
            if (n == 0) {
                if (ngram_mod.global_pool) |*pool| {
                    const tail_start = ngram_state.len -| ngram_pool_tail_len;
                    n = pool.propose(ngram_state.history[tail_start..ngram_state.len], effective_k, &spec_state.draft_tokens);
                }
            }
            spec_state.n_draft = @intCast(n);
            break :blk @as(u32, @intCast(n));
        } else if (use_ngram) blk: {
            var n = ngram_state.propose(effective_k, &spec_state.draft_tokens);
            // Try shared pool if local history found nothing (server mode)
            if (n == 0) {
                if (ngram_mod.global_pool) |*pool| {
                    const tail_start = ngram_state.len -| ngram_pool_tail_len;
                    n = pool.propose(ngram_state.history[tail_start..ngram_state.len], effective_k, &spec_state.draft_tokens);
                }
            }
            spec_state.n_draft = @intCast(n);
            break :blk @as(u32, @intCast(n));
        } else if (use_lookahead) blk: {
            // Lookahead: advance branches then find n-gram match with current context
            const tail_start = ngram_state.len -| lookahead_context_len;
            const n = spec_decode.draftLookahead(&spec_state, target, last, &la_state, ngram_state.history[tail_start..ngram_state.len]);
            break :blk n;
        } else if (use_eagle) blk: {
            // EAGLE-1: condition draft on target's post-norm hidden state.
            const n = if (!use_sampling)
                spec_decode.draftEagle(&spec_state, target.*, draft_model.*, last, false)
            else
                spec_decode.draftEagleWithLogits(&spec_state, target.*, draft_model.*, last, false);
            break :blk n;
        } else if (use_eagle3) blk: {
            // EAGLE-3: condition draft on pre-output-norm hidden state for richer signal.
            const n = if (!use_sampling)
                spec_decode.draftEagle(&spec_state, target.*, draft_model.*, last, true)
            else
                spec_decode.draftEagleWithLogits(&spec_state, target.*, draft_model.*, last, true);
            break :blk n;
        } else if (use_mlp) blk: {
            // MLP Speculator: single-context draft (no chain). All K steps use target's hidden.
            const n = if (!use_sampling)
                spec_decode.draftMlpSpeculator(&spec_state, target.*, draft_model.*, last)
            else
                spec_decode.draftMlpSpeculatorWithLogits(&spec_state, target.*, draft_model.*, last);
            break :blk n;
        } else if (use_dspark) blk: {
            // DSpark: draft with confidence-scheduled verification trim.
            // Draft tokens using the existing draft model (any drafter), then apply
            // the hardware-aware prefix scheduler to drop low-survival-prob suffix tokens.
            const n = if (!use_sampling)
                spec_decode.draft(&spec_state, draft_model, last)
            else
                spec_decode.draftWithLogits(&spec_state, draft_model, last);
            // Apply confidence-based trim: use acceptance history as proxy for per-position
            // survival probability and trim draft to tokens with positive expected return.
            if (n > 0) spec_decode.dsparkTrimDraft(&spec_state);
            break :blk spec_state.n_draft;
        } else if (use_dflash2) blk: {
            // DFlash2 block-diffusion drafting: one parallel pass proposes the
            // whole block; the candidate selector picks a coherent chain.
            if (comptime build_options.enable_dflash2) {
                if (df2 == null) break :blk 0;
                const drafter = df2.?;
                const k_df2 = @min(spec_state.optimalK(), drafter.block_size -| 1);
                // Selector samples at the generation temperature; greedy walks at T=0.
                const sel_temp: f32 = if (use_sampling) cli.temperature else 0;
                var n = spec_decode.draftDFlash2(&spec_state, drafter, last, drafter.contextLen(), sel_temp, prng.random());
                // Hybrid n-gram composition (greedy only): confirm/extend the block
                // with exact-match history continuations.
                if (n > 0 and !use_sampling) {
                    spec_decode.dflash2HybridNgram(&spec_state, &ngram_state, if (ngram_mod.global_pool) |*pl| pl else null, k_df2);
                    n = spec_state.n_draft;
                }
                break :blk @as(u32, @intCast(n));
            }
            break :blk 0;
        } else if (is_self_draft and !use_sampling)
            spec_decode.draft(&spec_state, draft_model, last)
        else
            spec_decode.draftWithLogits(&spec_state, draft_model, last);
        if (n_drafted == 0) {
            // N-gram / Suffix / Lookahead / DFlash2: no draft, single-token decode
            if (use_ngram or use_suffix or use_lookahead or use_dflash2) {
                // Use reduced expert budget for fallback forward (50% less I/O)
                if (use_suffix) target.setExpertBudget(suffix_fallback_expert_budget);
                last = target.forward(last) catch |err| {
                    eprint("Error: generation failed at token {d}: {}\n", .{ token_count + 1, err });
                    break;
                };
                if (use_suffix) target.setExpertBudget(0);
                if (use_sampling) {
                    const cl2 = target.getLogits();
                    if (spec_pen.active()) {
                        if (cli.repeat_penalty != 1.0) math_ops.applyRepeatPenalty(cl2, spec_pen.history, cli.repeat_penalty);
                        if (cli.dry_multiplier > 0) math_ops.applyDry(cl2, spec_pen.history, cli.dry_multiplier, cli.dry_length);
                    }
                    if (cli.min_p > 0) math_ops.applyMinP(cl2, cli.min_p);
                    if (cli.xtc_probability > 0) math_ops.applyXtc(cl2, cli.xtc_probability, cli.xtc_threshold, prng.random());
                    last = math_ops.sampleToken(cl2, cli.temperature, cli.top_k, cli.top_p, prng.random());
                }
                if (isEogToken(last, eog)) break;
                if (use_ngram or use_lookahead or use_dflash2) ngram_state.push(last);
                if (use_suffix) if (suffix_state_opt) |*ss| ss.push(last);
                if (token_count < gen_ids_buf.len) {
                    gen_ids_buf[token_count] = last;
                    token_count += 1;
                }
                continue;
            }
            break;
        }

        // Verify phase
        // SP-MoE-inspired: blast prefetch ALL layers' experts before verification.
        // Warms page cache so sequential verification forwards hit cached pages.
        if (n_drafted > 0 and use_suffix) {
            target.prefetchAllLayers();
            // MoE-Spec (arXiv 2602.16052): reduce expert count during verification.
            target.setExpertBudget(suffix_verify_expert_budget);
        }

        // Suffix without --draft-model is is_self_draft: accept all drafts and
        // run one forward() for the bonus token. forwardTree has no HC/experts
        // and would give 0% acceptance on DS4, so it is not used here.
        const result = if (is_self_draft) blk: {
            // Self-draft: draft == target, 100% acceptance. Get bonus token.
            spec_state.recordRound(spec_state.n_draft);
            const last_draft = spec_state.draft_tokens[spec_state.n_draft - 1];
            const bonus = target.forward(last_draft) catch |err| {
                eprint("Error: generation failed at token {d}: {}\n", .{ token_count + spec_state.n_draft + 1, err });
                break :spec_loop;
            };
            break :blk spec_decode.SpecResult{ .accepted = spec_state.n_draft, .next_token = bonus };
        } else if (use_ddtree or self_spec)
            spec_decode.verifyDDTree(&spec_state, target, draft_model, last, cli.tree_budget, pre_draft_pos)
        else if (use_sampling)
            spec_decode.verifySampling(&spec_state, target, draft_model, last, pre_draft_pos, spec_samp, spec_pen, prng.random())
        else
            spec_decode.verifySequential(&spec_state, target, draft_model, last, pre_draft_pos, spec_pen);

        // Reset expert budget after verification.
        if (use_suffix) {
            target.setExpertBudget(0);
        }

        // The first verify forward failed: nothing was committed and
        // next_token is the old `last`, so emitting it would repeat a token.
        if (result.failed) {
            eprint("Error: generation failed at token {d}\n", .{token_count + 1});
            break :spec_loop;
        }

        // A separate linear drafter (draft()/draftWithLogits()) never forwards
        // its last draft, so after full acceptance it is one token behind the
        // target. Catch it up. A failure only costs acceptance next round.
        if (uses_linear_drafter and result.accepted == spec_state.n_draft) {
            _ = draft_model.forward(spec_state.draft_tokens[spec_state.n_draft - 1]) catch |err| {
                std.log.warn("spec: drafter catch-up forward failed: {t}", .{err});
            };
        }

        // Emit accepted draft tokens
        var hit_eog = false;
        for (0..result.accepted) |i| {
            const accepted_tok = spec_state.draft_tokens[i];
            if (token_count >= cli.max_tokens -| 1) break;
            if (token_count >= gen_ids_buf.len) break;
            if (isEogToken(accepted_tok, eog)) {
                hit_eog = true;
                break;
            }
            gen_ids_buf[token_count] = accepted_tok;
            token_count += 1;
        }

        // Emit correction/bonus token
        if (!hit_eog and token_count < cli.max_tokens -| 1 and token_count < gen_ids_buf.len) {
            if (isEogToken(result.next_token, eog)) {
                hit_eog = true;
            } else {
                gen_ids_buf[token_count] = result.next_token;
                token_count += 1;
            }
        }
        last = if (hit_eog) target.eosId() else result.next_token;

        // Adaptive spec decode: track acceptance rate, enter cooldown if low
        recent_accepted += result.accepted;
        recent_drafted += spec_state.n_draft;
        if (recent_drafted >= adaptive_window) {
            const rate = @as(f32, @floatFromInt(recent_accepted)) / @as(f32, @floatFromInt(recent_drafted));
            if (rate < adaptive_threshold) {
                draft_cooldown = adaptive_window;
            }
            // Log rolling acceptance rate every adaptive_window rounds when verbose
            if (g_verbose and spec_state.total_rounds % spec_log_interval_rounds == 0 and spec_state.total_drafted > 0) {
                std.log.debug("spec: {d}/{d} ({d:.1}%) accepted this window, {d:.1}% overall", .{
                    recent_accepted, recent_drafted,
                    rate * 100.0,    spec_state.acceptanceRate() * 100.0,
                });
            }
            recent_accepted = 0;
            recent_drafted = 0;
        }

        // MTP: sync KV cache position (reset to match target on partial rejection)
        if (use_mtp) {
            target.resetMtpCache();
        }

        // Update suffix cache with accepted tokens (also push to ngram_state for pool fallback context)
        if (use_suffix) {
            if (suffix_state_opt) |*ss| {
                for (0..result.accepted) |i| {
                    if (isEogToken(spec_state.draft_tokens[i], eog)) break;
                    ss.push(spec_state.draft_tokens[i]);
                    ngram_state.push(spec_state.draft_tokens[i]);
                    if (ngram_mod.global_pool) |*pool| pool.push(spec_state.draft_tokens[i]);
                }
                if (!hit_eog) {
                    ss.push(result.next_token);
                    ngram_state.push(result.next_token);
                    if (ngram_mod.global_pool) |*pool| pool.push(result.next_token);
                }
            }
        }

        // Update n-gram history with accepted tokens
        if (use_ngram or use_lookahead) {
            for (0..result.accepted) |i| {
                if (isEogToken(spec_state.draft_tokens[i], eog)) break;
                ngram_state.push(spec_state.draft_tokens[i]);
                if (ngram_mod.global_pool) |*pool| pool.push(spec_state.draft_tokens[i]);
            }
            if (!hit_eog) {
                ngram_state.push(result.next_token);
                if (ngram_mod.global_pool) |*pool| pool.push(result.next_token);
            }
        }

        // DFlash2: maintain hybrid history (features are ingested at the top
        // of the next iteration).
        if (use_dflash2) {
            if (cli.df2_debug) {
                std.debug.print("df2 round {d}: pos={d} drafted={d} accepted={d} next={d} drafts={any}\n", .{
                    spec_state.total_rounds,                                 pre_draft_pos, spec_state.n_draft, result.accepted, result.next_token,
                    spec_state.draft_tokens[0..@min(spec_state.n_draft, 8)],
                });
            }
            for (0..result.accepted) |i| {
                if (isEogToken(spec_state.draft_tokens[i], eog)) break;
                ngram_state.push(spec_state.draft_tokens[i]);
            }
            if (!hit_eog) ngram_state.push(result.next_token);
        }

        // Stream
        if (emit and token_count - batch_start >= batch_size) {
            if (!flushTokenBatch(tok, allocator, gen_ids_buf[batch_start..@min(token_count, gen_ids_buf.len)], &started_output)) {
                output_failed = true;
                break :spec_loop;
            }
            batch_start = token_count;
        }
    }

    // Flush remaining
    if (!output_failed and emit and token_count > batch_start and token_count <= gen_ids_buf.len) {
        if (!flushTokenBatch(tok, allocator, gen_ids_buf[batch_start..token_count], &started_output)) output_failed = true;
    }
    if (emit and !g_tty and started_output) {
        _ = std.posix.system.write(stdout_file.handle, "\n", 1);
    }

    const gen_ms = milliTimestamp() - gen_start;
    if (!output_failed and emit and show_stats and token_count > 0) {
        const tok_per_sec = if (gen_ms > 0) @as(f32, @floatFromInt(token_count)) / @as(f32, @floatFromInt(gen_ms)) * ms_per_second else 0;
        eprint("\n{d} tok · {d:.1} tok/s · {d}ms prefill · spec: {d:.0}% accept ({d:.1} mean)\n", .{
            token_count,
            tok_per_sec,
            prefill_ms,
            spec_state.acceptanceRate() * 100,
            spec_state.meanAccepted(),
        });
    }
}

/// Core generation: formats (or uses pre-formatted) prompt, prefills, generates, streams output.
/// When `skip_bos` is true, the BOS token is not sent (for continuation turns with KV cache reuse).
/// When `need_response` is false, skips the full-sequence decode (avoids allocating
/// response text the caller will discard) unless JSON output mode is active.
/// Returns the generated response text (caller-owned) or null on error.
fn generateAndPrintInner(
    allocator: std.mem.Allocator,
    mdl: *Model,
    tok: *BpeTokenizer,
    cli: *const CliArgs,
    tok_kind: TokenizerKind,
    eog: anytype,
    template: ChatTemplate,
    prompt: []const u8,
    format_prompt: bool,
    skip_bos: bool,
    show_stats: bool,
    minfo: display_mod.ModelInfo,
    display: Display,
    need_response: bool,
    img_tokens: ?arch_mod.ImageTokens,
    n_visual_tokens: u32,
) ?[]u8 {
    const formatted = if (format_prompt) fmt: {
        // Fail closed: generating from the raw prompt would skip role
        // framing and control-token stripping silently.
        break :fmt template.format(allocator, cli.system_prompt, prompt) catch |err| {
            eprint("Error: chat template formatting failed: {}\n", .{err});
            return null;
        };
    } else prompt;
    defer if (format_prompt) allocator.free(formatted);
    if (g_debug) dbg("formatted prompt ({d} bytes)", .{formatted.len});

    const text_token_ids = switch (tok_kind) {
        .spm => tok.encodeSpm(formatted),
        .spm_no_dummy => tok.encodeSpmNoDummy(formatted),
        .bpe => tok.encode(formatted),
    } catch {
        eprint("Error: failed to encode prompt (tokenizer may not support this input)\n", .{});
        return null;
    };
    defer allocator.free(text_token_ids);
    dbg("encoded {d} tokens, tok_kind={t}", .{ text_token_ids.len, tok_kind });

    // Inject image placeholder token IDs into the token array when an image
    // is attached. The image tokens (start + pad*N + end) are spliced in
    // after the user_prefix tokens in the formatted prompt. The model's
    // forward() detects these pad tokens and replaces their embeddings with
    // visual embeddings from the vision encoder.
    var injected_token_ids: ?[]u32 = null;
    defer if (injected_token_ids) |ids| allocator.free(ids);

    const token_ids: []const u32 = if (n_visual_tokens > 0 and img_tokens != null) blk: {
        // Find insertion point: right after the user_prefix tokens.
        const prefix_tokens = switch (tok_kind) {
            .spm => tok.encodeSpm(template.user_prefix),
            .spm_no_dummy => tok.encodeSpmNoDummy(template.user_prefix),
            .bpe => tok.encode(template.user_prefix),
        } catch {
            eprint("Error: failed to encode user prefix for image token insertion\n", .{});
            return null;
        };
        defer allocator.free(prefix_tokens);

        const insert_pos: usize = chat_tmpl_mod.findImageInsertPos(text_token_ids, prefix_tokens);

        // Use injectImageTokens which handles architecture-specific wrapping:
        // Gemma 4 (start=end=pad): just pad×N
        // Qwen 3.5 (distinct start/end): [start, pad×N, end]
        // Fail closed: continuing without placeholders silently drops the image.
        const result = chat_tmpl_mod.injectImageTokens(
            allocator,
            text_token_ids,
            insert_pos,
            img_tokens.?,
            n_visual_tokens,
        ) catch {
            eprint("Error: failed to inject image tokens into prompt\n", .{});
            return null;
        };

        injected_token_ids = result;
        dbg("injected {d} image tokens at pos {d}, total {d}", .{ n_visual_tokens, insert_pos, result.len });
        if (insert_pos >= 3) dbg("  before: [{d},{d},{d}]", .{ result[insert_pos - 3], result[insert_pos - 2], result[insert_pos - 1] });
        break :blk injected_token_ids.?;
    } else text_token_ids;

    // Build prefill array: BOS (if needed) + prompt tokens
    const prefill_start = milliTimestamp();
    if (!g_quiet and token_ids.len > prefill_progress_threshold) {
        display.showPrefillStart(token_ids.len);
    }

    var prefill_buf: ?[]u32 = null;
    defer if (prefill_buf) |ids| allocator.free(ids);

    const prefill_toks: []const u32 = blk: {
        if (tok.bos_token_id > 0 and !skip_bos and token_ids.len > 0) {
            // Fail closed: prefilling without BOS silently changes the prompt.
            var all = allocator.alloc(u32, token_ids.len + 1) catch {
                eprint("Error: out of memory for prefill buffer\n", .{});
                return null;
            };
            all[0] = tok.bos_token_id;
            @memcpy(all[1..], token_ids);
            prefill_buf = all;
            break :blk all;
        } else if (tok.bos_token_id > 0 and !skip_bos) {
            _ = mdl.forward(tok.bos_token_id) catch |e| {
                eprint("Error: BOS token forward failed: {}\n", .{e});
                return null;
            };
            break :blk token_ids;
        } else {
            break :blk token_ids;
        }
    };

    var first_gen_token: u32 = 0;
    if (prefill_toks.len > 0) {
        dbg("entering batched prefill, {d} tokens", .{prefill_toks.len});
        first_gen_token = mdl.prefill(prefill_toks) catch |e| {
            eprint("Error: prefill failed: {}\n", .{e});
            return null;
        };
        dbg("prefill done in {d}ms", .{elapsedMs(prefill_start)});
    }
    const prefill_ms = elapsedMs(prefill_start);
    if (!g_quiet and prefill_toks.len > prefill_progress_threshold) {
        display.clearPrefillProgress();
    }

    // Apply sampling to the first generated token (from prefill's last forward call)
    const use_sampling = cli.temperature > 0 and !distributedLockstep(cli);
    const use_repeat_penalty = cli.repeat_penalty != 1.0;
    var prng = std.Random.Xoshiro256.init(cli.seed);
    noteSeed(cli);
    var cli_mirostat_mu: f32 = cli.mirostat_tau * 2.0;

    // Grammar-constrained decoding. parseCli already built each requested
    // grammar once, so a failure here (OOM, a changed file) ends the run
    // rather than generating unconstrained text.
    var grammar_source_buf: ?[]u8 = null; // --grammar file; the rules borrow into it
    defer if (grammar_source_buf) |b| allocator.free(b);
    var grammar: ?grammar_mod.Grammar = null;
    defer if (grammar) |*g| g.deinit();
    var grammar_state: ?grammar_mod.GrammarState = null;
    defer if (grammar_state) |*gs| gs.deinit();
    var json_depth: i32 = 0;
    const json_mode_active = cli.json_output;
    // --json tracks brace depth instead of using a grammar: the first token
    // must contain '{', and generation stops when the depth returns to 0.
    if (!json_mode_active) {
        if (cli.json_schema) |schema| {
            grammar = grammar_mod.Grammar.fromJsonSchema(allocator, schema) catch |err| {
                eprint("Error: failed to parse JSON schema: {t}\n", .{err});
                return null;
            };
        } else if (cli.grammar_string) |gs| {
            grammar = grammar_mod.Grammar.parse(allocator, gs) catch |err| {
                eprint("Error: failed to parse grammar string: {t}\n", .{err});
                return null;
            };
        } else if (cli.grammar_path) |path| {
            const b = Io.Dir.cwd().readFileAlloc(g_io, path, allocator, .limited(grammar_mod.max_grammar_input_size)) catch |err| {
                eprint("Error: could not read grammar file '{s}': {t}\n", .{ path, err });
                return null;
            };
            grammar_source_buf = b;
            grammar = grammar_mod.Grammar.parse(allocator, b) catch |err| {
                eprint("Error: failed to parse grammar file '{s}': {t}\n", .{ path, err });
                return null;
            };
        }
        if (grammar) |*g| grammar_state = g.initState() catch |err| {
            eprint("Error: grammar state init failed: {t}\n", .{err});
            return null;
        };
    }
    if (token_ids.len > 0) {
        const first_logits = mdl.getLogits();
        // Grammar masking for first token
        if (grammar_state) |*gs| {
            if (!gs.isComplete()) {
                gs.grammar.maskLogits(gs, first_logits, tok.id_to_token.items) catch |e| eprint("Warning: grammar masking failed on first token: {} (output unconstrained for this step)\n", .{e});
            }
        }
        // JSON mode: force first token to start with {
        if (json_mode_active) {
            const vocab_texts = tok.id_to_token.items;
            for (first_logits, 0..) |*logit, tid| {
                if (tid >= vocab_texts.len) break;
                const t = grammar_mod.Grammar.getEffectiveText(vocab_texts[tid]);
                if (t.len == 0 or t[0] != '{') logit.* = -std.math.inf(f32);
            }
        }
        if (use_sampling) {
            if (cli.mirostat_mode >= 2) {
                first_gen_token = math_ops.sampleMirostat(first_logits, cli.mirostat_tau, cli.mirostat_eta, &cli_mirostat_mu, cli.temperature, prng.random());
            } else {
                if (cli.min_p > 0) math_ops.applyMinP(first_logits, cli.min_p);
                if (cli.xtc_probability > 0) math_ops.applyXtc(first_logits, cli.xtc_probability, cli.xtc_threshold, prng.random());
                first_gen_token = math_ops.sampleToken(first_logits, cli.temperature, cli.top_k, cli.top_p, prng.random());
            }
        } else if (grammar_state != null or json_mode_active) {
            first_gen_token = math_ops.argmax(first_logits);
        }
        // Update grammar state with first accepted token.
        // Raw vocab text (not decode()) so getEffectiveText matches maskLogits.
        if (grammar_state) |*gs| {
            const raw_text = if (first_gen_token < tok.id_to_token.items.len) tok.id_to_token.items[first_gen_token] else "";
            gs.acceptToken(raw_text);
        }
        // Track JSON brace depth (scan raw token text, avoids allocation)
        if (json_mode_active and first_gen_token < tok.id_to_token.items.len) {
            for (tok.id_to_token.items[first_gen_token]) |c| {
                if (c == '{' or c == '[') json_depth += 1;
                if (c == '}' or c == ']') json_depth -= 1;
            }
        }
    }

    // Generate, stream tokens to stdout immediately.
    // Decode in small batches to balance responsiveness vs alloc count.
    // Stop early if the model enters a repetitive loop (same token 6+ times).
    const gen_start = milliTimestamp();
    var last = first_gen_token;
    var token_count: u32 = 0;
    var gen_ids_buf: [gen_ids_buf_size]u32 = undefined;
    var batch_start: u32 = 0;
    var repeat_count: u32 = 0;
    var prev_token: u32 = 0;
    var started_output = false;
    var output_failed = false;
    const batch_size: u32 = if (g_tty) tty_batch_size else pipe_batch_size;

    // Handle first generated token (from prefill's last forward call)
    var first_is_eog = token_ids.len > 0 and isEogToken(first_gen_token, eog);
    // Grammar completion after first token
    if (grammar_state) |*gs| {
        if (gs.isComplete()) first_is_eog = true;
    }
    // For grammar completion, still output the token that completed the grammar
    const grammar_completed_first = if (grammar_state) |*gs| gs.isComplete() else false;
    var hit_eog = first_is_eog and !grammar_completed_first;
    if (token_ids.len > 0 and (!first_is_eog or grammar_completed_first)) {
        gen_ids_buf[0] = first_gen_token;
        token_count = 1;
        prev_token = first_gen_token;
        repeat_count = 1;
        if (grammar_completed_first) hit_eog = true;
    }

    // Power throttling state: last measured forward-pass duration (ns).
    var power_last_forward_ns: u64 = 0;

    for (0..cli.max_tokens -| 1) |gi| {
        if (first_is_eog or token_ids.len == 0) break;

        // Jump decoding: if grammar allows exactly one token, skip forward pass
        if (grammar_state != null and !use_sampling) {
            if (grammar) |*g| {
                if (grammar_state) |*gs| {
                    if (g.singleValidToken(gs, tok.id_to_token.items)) |jump_tok| {
                        // Use raw vocab text for grammar state, consistent with maskLogits.
                        const jt_raw = if (jump_tok < tok.id_to_token.items.len) tok.id_to_token.items[jump_tok] else "";
                        gs.acceptToken(jt_raw);
                        if (token_count >= gen_ids_buf.len) break;
                        gen_ids_buf[token_count] = jump_tok;
                        token_count += 1;
                        last = jump_tok;
                        if (gs.isComplete()) {
                            hit_eog = true;
                            break;
                        }
                        continue;
                    }
                }
            }
        }

        // Power throttling: sleep before forward to cap GPU utilisation.
        // At P%, we want GPU active P% and idle (100-P)% of the token period.
        // Approximate: measure forward time and sleep (100-P)/P × forward_ns.
        // On first token the sleep is skipped (no timing yet).
        if (cli.power_pct < 100 and gi > 0) {
            const idle_num: u64 = 100 - cli.power_pct;
            const idle_ns = power_last_forward_ns * idle_num / cli.power_pct;
            // Via sim_clock so a clock override advances virtual time instead
            // of blocking wall-clock time in simulation runs.
            if (idle_ns > 0) sim_clock.sleepNs(idle_ns);
        }
        // Measure forward duration on the injectable monotonic clock so a
        // seed replay does not inherit host execution speed into idle_ns.
        const power_ts0 = sim_clock.monoNano();
        var next = mdl.forward(last) catch |e| {
            eprint("Error: generation failed at token {d}: {}\n", .{ gi + 1, e });
            break;
        };
        const power_ts1 = sim_clock.monoNano();
        power_last_forward_ns = @intCast(@max(@as(i96, 0), power_ts1 - power_ts0));
        // Apply repeat penalty to logits for recently generated tokens
        const logits = mdl.getLogits();
        if (use_repeat_penalty and token_count > 0) {
            math_ops.applyRepeatPenalty(logits, gen_ids_buf[0..token_count], cli.repeat_penalty);
        }
        if (cli.dry_multiplier > 0 and token_count > 0) {
            math_ops.applyDry(logits, gen_ids_buf[0..token_count], cli.dry_multiplier, cli.dry_length);
        }
        // Grammar-constrained decoding: mask disallowed tokens
        const has_grammar = if (grammar_state) |*gs| !gs.isComplete() else false;
        if (has_grammar) {
            const vocab_texts = tok.id_to_token.items;
            grammar_state.?.grammar.maskLogits(&grammar_state.?, logits, vocab_texts) catch |e| eprint("Warning: grammar masking failed at token {d}: {} (output unconstrained for this step)\n", .{ gi, e });
        }
        if (cli.mirostat_mode >= 2 and use_sampling) {
            next = math_ops.sampleMirostat(logits, cli.mirostat_tau, cli.mirostat_eta, &cli_mirostat_mu, cli.temperature, prng.random());
        } else if (use_sampling) {
            if (cli.min_p > 0) math_ops.applyMinP(logits, cli.min_p);
            if (cli.xtc_probability > 0) math_ops.applyXtc(logits, cli.xtc_probability, cli.xtc_threshold, prng.random());
            next = math_ops.sampleToken(logits, cli.temperature, cli.top_k, cli.top_p, prng.random());
        } else if (has_grammar or (use_repeat_penalty and token_count > 0) or cli.dry_multiplier > 0) {
            // Re-argmax after masking or penalty
            next = math_ops.argmax(logits);
        }
        if (g_debug) {
            // Top-2 margin shows whether a cross-backend greedy split is a near-tie.
            var top_ids: [2]u32 = undefined;
            var top_lp: [2]f32 = undefined;
            const n_top = math_ops.topLogProbs(logits, 2, &top_ids, &top_lp);
            if (n_top == 2) {
                dbg("gen step {d}: token={d} top2={d}:{d:.4},{d}:{d:.4}", .{ gi, next, top_ids[0], top_lp[0], top_ids[1], top_lp[1] });
            } else dbg("gen step {d}: token={d}", .{ gi, next });
        }
        if (isEogToken(next, eog)) {
            hit_eog = true;
            break;
        }
        if (token_count >= gen_ids_buf.len) break;
        gen_ids_buf[token_count] = next;
        // Update grammar state with accepted token.
        // Use raw vocab text (id_to_token), NOT decoded text, so that
        // getEffectiveText strips BPE prefixes consistently with maskLogits.
        if (grammar_state) |*gs| {
            const raw_text = if (next < tok.id_to_token.items.len) tok.id_to_token.items[next] else "";
            gs.acceptToken(raw_text);
            if (gs.isComplete()) {
                hit_eog = true;
                token_count += 1;
                break;
            }
        }
        // Track JSON brace depth and stop at balanced close
        // (scan raw token text directly, avoids per-token allocation)
        if (json_mode_active and next < tok.id_to_token.items.len) {
            for (tok.id_to_token.items[next]) |c| {
                if (c == '{' or c == '[') json_depth += 1;
                if (c == '}' or c == ']') json_depth -= 1;
            }
            if (json_depth <= 0) {
                hit_eog = true;
                token_count += 1;
                break;
            }
        }
        last = next;
        token_count += 1;

        // Repetition detection, stop if same token repeats 6+ times
        if (next == prev_token) {
            repeat_count += 1;
            if (repeat_count >= repeat_halt_threshold) break;
        } else {
            repeat_count = 1;
            prev_token = next;
        }

        // Stream batches, small batches for TTY (responsive), larger for pipes (efficient)
        if (emitGeneratedTokens(cli) and token_count - batch_start >= batch_size) {
            if (display.mode != .json) {
                if (!flushTokenBatch(tok, allocator, gen_ids_buf[batch_start..@min(token_count, gen_ids_buf.len)], &started_output)) {
                    output_failed = true;
                    break;
                }
                batch_start = token_count;
            }
        }
    }
    // Flush remaining tokens
    if (!output_failed and emitGeneratedTokens(cli) and display.mode != .json and token_count > batch_start and token_count <= gen_ids_buf.len) {
        if (!flushTokenBatch(tok, allocator, gen_ids_buf[batch_start..token_count], &started_output)) output_failed = true;
    }
    // Output the user never received is not a completed reply: return null
    // so callers do not store it in REPL history or report it as generated.
    if (output_failed) return null;
    // Ensure a trailing newline for piped output (not TTY, not JSON)
    if (emitGeneratedTokens(cli) and !g_tty and display.mode != .json and started_output) {
        _ = std.posix.system.write(stdout_file.handle, "\n", 1);
    }
    if (hit_eog and g_verbose) eprint("[EOG]\n", .{});
    const gen_ms = elapsedMs(gen_start);

    // Decode full response text for return value (skip if caller doesn't need it)
    const response_text: ?[]u8 = if (token_count > 0 and (need_response or display.mode == .json))
        switch (tok_kind) {
            .spm, .spm_no_dummy => tok.decodeSpm(gen_ids_buf[0..token_count]) catch |err| blk: {
                eprint("Error: failed to decode {d} generated tokens: {}\n", .{ token_count, err });
                break :blk null;
            },
            .bpe => tok.decode(gen_ids_buf[0..token_count]) catch |err| blk: {
                eprint("Error: failed to decode {d} generated tokens: {}\n", .{ token_count, err });
                break :blk null;
            },
        }
    else
        null;

    // JSON output, decode all tokens at once and print structured result
    if (display.mode == .json) {
        const stats = display_mod.GenStats{
            .token_count = token_count,
            .gen_ms = gen_ms,
            .prefill_token_count = @intCast(token_ids.len),
            .prefill_ms = prefill_ms,
        };
        display.printJsonPrompt(minfo, response_text orelse "", stats);
        return response_text; // Don't print stats separately
    }

    // Stats
    if (show_stats and token_count > 0) {
        const stats = display_mod.GenStats{
            .token_count = token_count,
            .gen_ms = gen_ms,
            .prefill_token_count = @intCast(token_ids.len),
            .prefill_ms = prefill_ms,
        };
        print("\n", .{});
        display.printStats(stats);
    }
    return response_text;
}

/// Stack buffer for one decoded token; longer token text takes the allocating decode.
const token_piece_buf_size: usize = 512;
/// Stack buffer a token batch's text is gathered in before one stdout write.
const token_batch_out_size: usize = 4096;

/// Decode a batch of token IDs to text and write to stdout.
/// Skips a single leading newline on the first batch (common model artifact).
/// Decodes token by token into stack buffers, so the decode loop allocates
/// only for token text longer than `token_piece_buf_size`.
/// Returns false when a stdout write fails or short-writes past repair:
/// generated text the caller never saw must not read as a completed reply.
fn flushTokenBatch(tok: *BpeTokenizer, allocator: std.mem.Allocator, batch: []const u32, started: *bool) bool {
    var piece_buf: [token_piece_buf_size]u8 = undefined;
    var out_buf: [token_batch_out_size]u8 = undefined;
    var out_len: usize = 0;
    // Only the first byte of the batch's text is a candidate for the skip.
    var skip_newline = !started.*;
    for (batch) |id| {
        var owned: ?[]u8 = null;
        defer if (owned) |o| allocator.free(o);
        var text: []const u8 = tok.decodeOne(id, &piece_buf) orelse blk: {
            owned = tok.tokenizer().decode(&.{id}) catch |err| {
                eprint("\nError: decoding token {d} failed: {t}\n", .{ id, err });
                continue;
            };
            break :blk owned.?;
        };
        if (text.len == 0) continue;
        if (skip_newline and text[0] == '\n') text = text[1..];
        skip_newline = false;
        if (text.len == 0) continue;
        started.* = true;
        if (out_len + text.len > out_buf.len) {
            if (!writeAllStdout(out_buf[0..out_len])) return false;
            out_len = 0;
        }
        if (text.len > out_buf.len) {
            if (!writeAllStdout(text)) return false;
            continue;
        }
        @memcpy(out_buf[out_len..][0..text.len], text);
        out_len += text.len;
    }
    if (out_len > 0 and !writeAllStdout(out_buf[0..out_len])) return false;
    return true;
}

/// Write all of `data` to stdout, retrying EINTR and short writes. A single
/// `write` may accept only part of a batch (pipe buffer, interrupted call);
/// dropping the rest silently truncates generated text. Returns false on
/// failure (`ENOSPC`, `EIO`, ...); `EPIPE` normally kills the process via
/// `SIGPIPE` before `write` returns.
fn writeAllStdout(data: []const u8) bool {
    var written: usize = 0;
    while (written < data.len) {
        const n = std.posix.system.write(stdout_file.handle, data[written..].ptr, data[written..].len);
        if (n < 0) {
            if (std.c.errno(n) == .INTR) continue;
            if (written == 0) {
                eprint("\nError: failed to write generated output to stdout: {}\n", .{std.c.errno(n)});
            } else {
                eprint("\nError: failed to write generated output to stdout after {d}/{d} bytes: {}\n", .{ written, data.len, std.c.errno(n) });
            }
            return false;
        }
        if (n == 0) {
            eprint("\nError: failed to write generated output to stdout: wrote 0 of {d} bytes\n", .{data.len});
            return false;
        }
        written += @intCast(n);
    }
    return true;
}

test {
    // Force test discovery for all modules with test blocks.
    // Zig 0.16 uses lazy test discovery, files imported at the top level
    // but not referenced by any test block are silently excluded.
    _ = @import("cli.zig");
    _ = @import("clispec.zig");
    _ = @import("display.zig");
    _ = @import("ops/split_attention.zig");
    _ = @import("ops/paged_prefill.zig");
    _ = @import("ops/sparse_attn.zig");
    _ = @import("spec/pflash.zig");
    _ = @import("spec/caps.zig");
    _ = @import("lora.zig");
    _ = @import("arch.zig");
    _ = @import("perf.zig");
    _ = @import("recipe.zig");
    _ = @import("chat_template.zig");
    _ = @import("pull.zig");
    _ = @import("calibrate.zig");
    _ = @import("update.zig");
    _ = @import("image.zig");
    _ = @import("image_tokens.zig");
    _ = @import("steering.zig");
    _ = @import("eval.zig");
    _ = @import("expert_profile.zig");
    _ = @import("expert_cache.zig");
    _ = @import("durable_file.zig");
    _ = @import("dynlib.zig");
    _ = @import("server/conv_store.zig");
    _ = @import("term.zig");
    _ = @import("thread_pool.zig");
    _ = @import("ops/kv_quant.zig");
    _ = @import("ops/quant.zig");
    _ = @import("ops/math.zig");
    _ = @import("ops/sampler_stack.zig");
    _ = @import("ops/attention.zig");
    _ = @import("ops/kv_evict.zig");
    _ = @import("ops/ssm.zig");
    _ = @import("ops/mlx.zig");
    _ = @import("format/format.zig");
    _ = @import("format/gguf.zig");
    _ = @import("format/safetensors.zig");
    _ = @import("tokenizer/bpe.zig");
    _ = @import("tokenizer/tokenizer.zig");
    _ = @import("server/server.zig");
    _ = @import("server/json.zig");
    _ = @import("server/systemone.zig");
    _ = @import("server/tools.zig");
    _ = @import("server/rate_limiter.zig");
    _ = @import("server/metrics.zig");
    _ = @import("server/scheduler.zig");
    _ = @import("sim_clock.zig");
    _ = @import("kvcache/prefix_header.zig");
    _ = @import("kvcache/window.zig");
    _ = @import("kvcache/block_allocator.zig");
    _ = @import("kvcache/view.zig");
    _ = @import("kvcache/manager.zig");
    _ = @import("kvcache/tiered.zig");
    _ = @import("models/model.zig");
    _ = @import("models/gemma4.zig");
    _ = @import("models/diffusion_gemma.zig");
    _ = @import("models/qwen35.zig");
    _ = @import("models/qwen4exp.zig");
    _ = @import("models/deepseek4.zig");
    _ = @import("models/llama4.zig");
    _ = @import("models/vision.zig");
    _ = @import("backend/cpu.zig");
    // Metal links Apple frameworks; importing it off-macOS breaks the test link.
    // Same gate as the backend dispatcher (see backend.zig MetalBackend).
    if (comptime build_options.enable_metal and @import("builtin").target.os.tag == .macos) {
        _ = @import("backend/metal.zig");
    }
    // Vulkan dlopens its loader, so a build with the backend disabled has no
    // Vulkan to test against. Importing it anyway ran VulkanBackend.init's
    // inline tests in a build that deliberately disabled the backend: they
    // segfaulted on a static musl test binary (where the dlopen path fails
    // hard rather than reporting the loader as absent) and only passed on
    // glibc hosts that happened to have libvulkan.so.1 installed. Same gate
    // as the dispatcher (see backend.zig VulkanBackend).
    if (comptime build_options.enable_vulkan) {
        _ = @import("backend/vulkan.zig");
    }
    _ = @import("backend/kernels/cpu/activation.zig");
    _ = @import("backend/kernels/cpu/elementwise.zig");
    _ = @import("backend/kernels/cpu/embedding.zig");
    _ = @import("backend/kernels/cpu/norm.zig");
    _ = @import("backend/kernels/cpu/rope.zig");
    _ = @import("backend/kernels/cpu/sdpa.zig");
    _ = @import("backend/kernels/cpu/softmax.zig");
    _ = @import("backend/kernels/cpu/gemv_bf16.zig");
    _ = @import("backend/kernels/cpu/gemv_f16.zig");
    _ = @import("backend/kernels/cpu/gemv_f32.zig");
    _ = @import("backend/kernels/cpu/gemv_fp4.zig");
    _ = @import("backend/kernels/cpu/gemv_iq4.zig");
    _ = @import("backend/kernels/cpu/gemv_iq_small.zig");
    _ = @import("backend/kernels/cpu/gemv_q_small.zig");
    _ = @import("backend/kernels/cpu/gemv_q4_0.zig");
    _ = @import("backend/kernels/cpu/gemv_q4_k.zig");
    _ = @import("backend/kernels/cpu/gemv_q5_k.zig");
    _ = @import("backend/kernels/cpu/gemv_q6_k.zig");
    _ = @import("backend/kernels/cpu/gemv_q8_0.zig");
    _ = @import("spec/spec_decode.zig");
    _ = @import("spec/ngram.zig");
    _ = @import("fuzz_tests.zig");
    _ = @import("spec/ddtree.zig");
    _ = @import("backend/kernels/cpu/sdpa_tree.zig");
    _ = @import("backend/mega_compose.zig");
    _ = @import("ops/gptq.zig");
    _ = @import("ops/awq.zig");
    _ = @import("ops/hqq.zig");
}

test "cpu backend rms_norm via tagged union dispatch" {
    var threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    var bs = BackendState{};
    bs.init(std.testing.allocator, .cpu, threaded.io(), 0);
    defer if (bs.pool) |*p| p.deinit();
    const be = bs.be;
    var input = [_]f32{ 1, 2, 3, 4 };
    var weight = [_]f32{ 1, 1, 1, 1 };
    var output_buf: [4]f32 = undefined;
    be.rmsNorm(&input, &weight, &output_buf, 4, 1e-6);
    // RMS = sqrt((1+4+9+16)/4) = sqrt(7.5) ≈ 2.7386
    const rms = @sqrt(@as(f32, 7.5));
    for (0..4) |i| {
        const expected = @as(f32, @floatFromInt(i + 1)) / rms;
        try std.testing.expectApproxEqAbs(expected, output_buf[i], 1e-4);
    }
}

test "cpu backend softmax via tagged union dispatch" {
    var threaded2 = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded2.deinit();
    var bs = BackendState{};
    bs.init(std.testing.allocator, .cpu, threaded2.io(), 0);
    defer if (bs.pool) |*p| p.deinit();
    const be = bs.be;
    var data = [_]f32{ 1.0, 2.0, 3.0 };
    be.softmax(&data, 3);
    // softmax should sum to 1.0
    const sum = data[0] + data[1] + data[2];
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 0.001);
    // Largest input should have largest probability
    try std.testing.expect(data[2] > data[1]);
    try std.testing.expect(data[1] > data[0]);
    // Verify approximate expected values: softmax([1,2,3])
    // exp(1-3)=exp(-2), exp(2-3)=exp(-1), exp(3-3)=exp(0)=1
    // Z = exp(-2) + exp(-1) + 1 ≈ 0.1353 + 0.3679 + 1.0 = 1.5032
    try std.testing.expectApproxEqAbs(@as(f32, 0.0900), data[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.2447), data[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.6652), data[2], 1e-4);
}

test "cpu backend silu via tagged union dispatch" {
    var threaded3 = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded3.deinit();
    var bs = BackendState{};
    bs.init(std.testing.allocator, .cpu, threaded3.io(), 0);
    defer if (bs.pool) |*p| p.deinit();
    const be = bs.be;
    var input = [_]f32{ 0.0, 1.0, -1.0 };
    var output: [3]f32 = undefined;
    be.silu(&input, &output, 3);
    // SiLU(0) = 0
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), output[0], 0.001);
    // SiLU(1) = 1 * sigmoid(1) ≈ 0.731
    try std.testing.expectApproxEqAbs(@as(f32, 0.731), output[1], 0.01);
    // SiLU(-1) = -1 * sigmoid(-1) ≈ -0.269
    try std.testing.expectApproxEqAbs(@as(f32, -0.269), output[2], 0.01);
}

test "closeMatch detects substitutions" {
    try std.testing.expect(closeMatch("temeprature", "temperature")); // transposition
    try std.testing.expect(closeMatch("temperture", "temperature")); // missing 'a' (insertion match)
    try std.testing.expect(closeMatch("bakend", "backend")); // missing 'c' (insertion match)
    try std.testing.expect(closeMatch("bakcend", "backend")); // same len, 2 subs
    try std.testing.expect(!closeMatch("xyz", "temperature")); // completely different
    try std.testing.expect(!closeMatch("temperature", "temperature")); // exact match not a typo
}

test "video frame directory permits owner only" {
    // Extracted frames are personal data; the directory must not be
    // traversable by other local users while a run is in flight.
    try std.testing.expectEqual(@as(std.posix.mode_t, 0o700), video_frame_dir_mode);
    try std.testing.expectEqual(@as(std.posix.mode_t, 0), video_frame_dir_mode & 0o077);
}

test "videoFrameBase uses absolute TMPDIR only" {
    var buf: [256]u8 = undefined;
    try std.testing.expectEqualStrings("/abs/tmp", videoFrameBaseFor(&buf, "/abs/tmp"));
    try std.testing.expectEqualStrings("/abs/tmp", videoFrameBaseFor(&buf, "/abs/tmp/"));
    const rel = videoFrameBaseFor(&buf, "relative/tmp");
    try std.testing.expect(!std.mem.eql(u8, rel, "relative/tmp"));
    try std.testing.expect(std.Io.Dir.path.isAbsolute(rel));
    const unset = videoFrameBaseFor(&buf, null);
    try std.testing.expect(std.Io.Dir.path.isAbsolute(unset));
}

test "insertionMatch detects missing char" {
    try std.testing.expect(insertionMatch("temperatur", "temperature")); // missing trailing 'e'
    try std.testing.expect(insertionMatch("verbos", "verbose")); // missing trailing 'e'
    try std.testing.expect(insertionMatch("bacend", "backend")); // missing 'k'
    try std.testing.expect(!insertionMatch("abc", "xyzwv")); // completely different
}

test "suggestSpec finds known flags" {
    // Known typos should find suggestions
    const s1 = suggestSpec("temeprature");
    try std.testing.expect(s1 != null);
    try std.testing.expectEqualStrings("temperature", s1.?);

    const s2 = suggestSpec("temperatur");
    try std.testing.expect(s2 != null);
    try std.testing.expectEqualStrings("temperature", s2.?);

    // Completely unrelated string should not match
    try std.testing.expect(suggestSpec("foobar") == null);
    try std.testing.expect(suggestSpec("x") == null);
}

test "suggestReplCommand finds near-miss slash commands" {
    try std.testing.expectEqualStrings("/context", suggestReplCommand("/contxt").?);
    try std.testing.expectEqualStrings("/verbose", suggestReplCommand("/verbos").?);
    try std.testing.expect(suggestReplCommand("/zzzzzzzz") == null);
    // An exact command never reaches the suggestion path, so it must not match.
    try std.testing.expect(suggestReplCommand("/help") == null);
}

test "suggestReplCommand suggests a truncated command, not a distant one" {
    // The common typo is a prefix: "cont" for "/context". closeMatch needs
    // equal lengths or one insertion, so a truncation used to suggest nothing
    // and the reader had no path from the error to the command.
    try std.testing.expectEqualStrings("/context", suggestReplCommand("/cont").?);
    try std.testing.expectEqualStrings("/quit", suggestReplCommand("/qui").?);
    // A bare "/" prefixes every command, and "/x" is one edit from "/q":
    // suggesting either sends the reader to a command they did not ask for.
    try std.testing.expect(suggestReplCommand("/") == null);
    try std.testing.expect(suggestReplCommand("/x") == null);
    // Unrelated short input is not a truncation of anything.
    try std.testing.expect(suggestReplCommand("/xyz") == null);
}

test "looksLikeUnknownShortOpt detects short typos" {
    try std.testing.expect(looksLikeUnknownShortOpt("-z"));
    try std.testing.expect(looksLikeUnknownShortOpt("-qv"));
    try std.testing.expect(!looksLikeUnknownShortOpt("-5"));
    try std.testing.expect(!looksLikeUnknownShortOpt("--quiet"));
    try std.testing.expect(!looksLikeUnknownShortOpt("model.gguf"));
    try std.testing.expect(!looksLikeUnknownShortOpt("-"));
}

test "shortOptionList names every alias with its long form" {
    var buf: [short_list_buf_size]u8 = undefined;
    var want_buf: [64]u8 = undefined;
    const list = shortOptionList(&buf);
    for (cli_specs) |spec| {
        const s = spec.short orelse continue;
        const want = try std.mem.print(&want_buf, "-{c} (--{s})", .{ s, spec.long });
        try std.testing.expect(std.mem.find(u8, list, want) != null);
    }
    try std.testing.expect(std.mem.endsWith(u8, list, ")"));
}

// Force test discovery for modules only imported at runtime (inside function bodies).
// Without these comptime references, zig test won't find their test blocks.
comptime {
    _ = @import("devices/discovery.zig");
    _ = @import("parallel/peer_discovery.zig");
    _ = @import("parallel/peer_link.zig");
    _ = @import("models/tp.zig");
    _ = @import("kvcache/prefetch.zig");
    // The replay ledger is only imported from the server dispatcher, which is
    // itself runtime-imported, so its dedup and retention tests are
    // undiscoverable without this reference.
    _ = @import("server/idempotency.zig");
}

test "emitGeneratedTokens only rank 0 prints in a pair" {
    var cli: CliArgs = undefined;
    cli.tp_rank = 0;
    cli.tp_degree = 2;
    cli.pp_degree = 1;
    try std.testing.expect(emitGeneratedTokens(&cli));
    cli.tp_rank = 1;
    try std.testing.expect(!emitGeneratedTokens(&cli));
    cli.tp_degree = 1;
    cli.pp_degree = 2;
    try std.testing.expect(!emitGeneratedTokens(&cli));
    cli.tp_rank = 0;
    try std.testing.expect(emitGeneratedTokens(&cli));
    cli.tp_rank = 1;
    cli.pp_degree = 1;
    try std.testing.expect(emitGeneratedTokens(&cli));
}

test "distributedLockstep when tp or pp is a pair" {
    var cli: CliArgs = undefined;
    cli.tp_degree = 1;
    cli.pp_degree = 1;
    try std.testing.expect(!distributedLockstep(&cli));
    cli.tp_degree = 2;
    try std.testing.expect(distributedLockstep(&cli));
    cli.tp_degree = 1;
    cli.pp_degree = 2;
    try std.testing.expect(distributedLockstep(&cli));
}

test "resolveTransportKind explicit" {
    try std.testing.expectEqual(TransportMod.TransportKind.tcp, resolveTransportKind(.tcp, "10.0.0.1"));
    try std.testing.expectEqual(TransportMod.TransportKind.shm, resolveTransportKind(.shm, "10.0.0.1"));
    try std.testing.expectEqual(TransportMod.TransportKind.nccl, resolveTransportKind(.nccl, "10.0.0.1"));
    // Unimplemented names (rccl/rdma/udp/grpc) have no TransportChoice variant,
    // so the CLI rejects them as unknown instead of resolving to a dead kind.
}

test "resolveTransportKind auto localhost" {
    try std.testing.expectEqual(TransportMod.TransportKind.shm, resolveTransportKind(.auto, "localhost"));
    try std.testing.expectEqual(TransportMod.TransportKind.shm, resolveTransportKind(.auto, "127.0.0.1"));
    try std.testing.expectEqual(TransportMod.TransportKind.tcp, resolveTransportKind(.auto, "10.0.0.2"));
}

test "isKnownShort recognizes valid short flags" {
    // 'h' for help, 't' for temperature should be registered
    try std.testing.expect(isKnownShort('h'));
    // An invalid short should return false
    try std.testing.expect(!isKnownShort(0));
    try std.testing.expect(!isKnownShort('Z'));
}

test "ssdCacheSlots keeps an explicit count, even the auto-size floor" {
    const ram = 64 * gib_bytes;
    try std.testing.expectEqual(@as(u32, 256), ssdCacheSlots(256, ram, 1 << 20));
    try std.testing.expectEqual(@as(u32, 7), ssdCacheSlots(7, ram, 1 << 20));
    // Unset: page-cache estimate over expert size, clamped to the cache bounds.
    try std.testing.expectEqual(@as(u32, 4096), ssdCacheSlots(null, ram, 1 << 20));
    try std.testing.expectEqual(ssd_cache_min_auto_slots, ssdCacheSlots(null, ram, ram));
    try std.testing.expectEqual(ssd_cache_fallback_slots, ssdCacheSlots(null, ram, 0));
}

test "parseFrontierCtx sorts valid lists and rejects bad or excess entries" {
    var buf: [max_frontiers]u32 = undefined;
    try std.testing.expectEqualSlices(u32, &.{ 512, 2048, 8192 }, try parseFrontierCtx("8192, 512,2048", &buf));
    try std.testing.expectError(error.InvalidFrontier, parseFrontierCtx("512,abc", &buf));
    try std.testing.expectError(error.InvalidFrontier, parseFrontierCtx("512,0", &buf));
    try std.testing.expectError(error.InvalidFrontier, parseFrontierCtx("", &buf));
    try std.testing.expectError(error.TooManyFrontiers, parseFrontierCtx("1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17", &buf));
    // Duplicates collapse and empty entries drop: a repeated length has
    // nothing left to prefill, so keeping it would emit a skipped case.
    try std.testing.expectEqualSlices(u32, &.{ 512, 2048 }, try parseFrontierCtx("512,512,2048,", &buf));
    try std.testing.expectError(error.InvalidFrontier, parseFrontierCtx(" , ", &buf));
}

test "isEogToken" {
    const eog = EogTokens{ .ids = .{ 2, 7, 0, 0, 0, 0, 0, 0 }, .len = 2 };
    try std.testing.expect(isEogToken(2, eog));
    try std.testing.expect(isEogToken(7, eog));
    try std.testing.expect(!isEogToken(99, eog));
    try std.testing.expect(!isEogToken(0, eog)); // id 0 not in [2,7]
}

test "parseUint null input" {
    try std.testing.expect(parseUint(u32, null, "n") == null);
    try std.testing.expect(parseUint(u64, null, "k") == null);
}

test "parseUint valid input" {
    try std.testing.expectEqual(@as(?u32, 42), parseUint(u32, "42", "n"));
    try std.testing.expectEqual(@as(?u64, 1024), parseUint(u64, "1024", "k"));
    try std.testing.expectEqual(@as(?u16, 0), parseUint(u16, "0", "port"));
}

test "sim clock override is opt-in and drives every reader" {
    defer sim_clock.setOverrideMs(null);
    applySimClockOverride(null);
    try std.testing.expect(!sim_clock.isOverridden());

    applySimClockOverride("1700000000000");
    try std.testing.expect(sim_clock.isOverridden());
    try std.testing.expectEqual(@as(i64, 1_700_000_000_000), sim_clock.milliNow());
    try std.testing.expectEqual(sim_clock.milliNow(), sim_clock.monoMilli());

    // A frozen virtual clock yields a zero delta between reads, so a replay
    // never inherits host execution speed, and sleepNs fast-forwards instead
    // of blocking wall-clock time.
    try std.testing.expectEqual(sim_clock.monoMilli(), sim_clock.monoMilli());
    sim_clock.sleepNs(250 * std.time.ns_per_ms);
    try std.testing.expectEqual(@as(i64, 1_700_000_000_250), sim_clock.milliNow());

    sim_clock.setOverrideMs(null);
    try std.testing.expect(!sim_clock.isOverridden());
}

test "autoSeed draws entropy live and the virtual clock when pinned" {
    defer sim_clock.setOverrideMs(null);
    g_io = std.testing.io;

    sim_clock.setOverrideMs(1_700_000_000_000);
    const pinned_expected: u64 = @truncate(@as(u96, @bitCast(@as(i96, 1_700_000_000_000) * 1_000_000)));
    try std.testing.expectEqual(pinned_expected, autoSeed());

    // Live draws come from OS entropy: two differ, and neither is the
    // pinned virtual value a wall-clock seed could revisit after a step.
    sim_clock.setOverrideMs(null);
    const live_a = autoSeed();
    const live_b = autoSeed();
    try std.testing.expect(live_a != live_b);
    try std.testing.expect(live_a != pinned_expected);
}

test "preferredSecret empty env does not override CLI" {
    try std.testing.expectEqualStrings("cli", preferredSecret("", "cli").?);
    try std.testing.expectEqualStrings("cli", preferredSecret("  ", "cli").?);
    try std.testing.expectEqualStrings("env", preferredSecret("env", "cli").?);
    try std.testing.expect(preferredSecret("", null) == null);
    try std.testing.expect(preferredSecret(null, null) == null);
    try std.testing.expectEqualStrings("", preferredSecret(null, "").?);
    try std.testing.expectEqualStrings("key", preferredSecret("  key  ", "cli").?);
}

test "serve port reservation rejects distributed block" {
    // config.isReservedDistributedPort is the parse-time gate; these pin
    // that the HTTP default (49453) stays usable while 49454-49456 do not.
    try std.testing.expect(!config.isReservedDistributedPort(default_port));
    try std.testing.expect(config.isReservedDistributedPort(tp_discovery_port));
    try std.testing.expect(config.isReservedDistributedPort(pp_discovery_port));
    try std.testing.expect(config.isReservedDistributedPort(disagg_default_port));
}

test "portValueUsable accepts 1..65535 only" {
    try std.testing.expect(portValueUsable("49453"));
    try std.testing.expect(portValueUsable("1"));
    try std.testing.expect(portValueUsable("65535"));
    try std.testing.expect(!portValueUsable("0"));
    try std.testing.expect(!portValueUsable("99999"));
    try std.testing.expect(!portValueUsable("abc"));
    try std.testing.expect(!portValueUsable(""));
    try std.testing.expect(!portValueUsable("-1"));
}

test "inFloatRange rejects NaN and out-of-range values" {
    // NaN fails every `<`/`>` comparison, so it needs its own test.
    try std.testing.expect(!inFloatRange(std.math.nan(f32), 0.0, 2.0));
    try std.testing.expect(!inFloatRange(-0.01, 0.0, 2.0));
    try std.testing.expect(!inFloatRange(2.01, 0.0, 2.0));
    try std.testing.expect(inFloatRange(0.0, 0.0, 2.0));
    try std.testing.expect(inFloatRange(2.0, 0.0, 2.0));
    try std.testing.expect(inFloatRange(0.5, 0.0, 1.0));
    try std.testing.expect(!inFloatRange(std.math.inf(f32), 0.0, 2.0));
}

test "nonemptyPrompt treats whitespace as absent" {
    try std.testing.expect(nonemptyPrompt(null) == null);
    try std.testing.expect(nonemptyPrompt("") == null);
    try std.testing.expect(nonemptyPrompt("  \n\t") == null);
    try std.testing.expectEqualStrings("hi", nonemptyPrompt("  hi  ").?);
    try std.testing.expectEqualStrings("hi", nonemptyPrompt("\xef\xbb\xbfhi").?);
    try std.testing.expect(nonemptyPrompt("\xef\xbb\xbf") == null);
}

test "jsonNeedsPrompt skips exit-early flags" {
    try std.testing.expect(jsonNeedsPrompt(false, false, false, false, 1));
    try std.testing.expect(!jsonNeedsPrompt(false, false, false, false, 2));
    try std.testing.expect(!jsonNeedsPrompt(true, false, false, false, 1));
    try std.testing.expect(!jsonNeedsPrompt(false, true, false, false, 1));
    try std.testing.expect(!jsonNeedsPrompt(false, false, true, false, 1));
    try std.testing.expect(!jsonNeedsPrompt(false, false, false, true, 1));
}

test "usage_text documents every cli_spec" {
    for (cli_specs) |spec| {
        var needle_buf: [80]u8 = undefined;
        const needle = std.mem.print(&needle_buf, "--{s}", .{spec.long}) catch unreachable;
        try std.testing.expect(std.mem.find(u8, usage_text, needle) != null);
    }
}

test "usage_text lists qwen4-exp" {
    try std.testing.expect(std.mem.find(u8, usage_text, "qwen4-exp") != null);
    try std.testing.expectEqualStrings(supported_arch_help, "gemma4, diffusion-gemma, qwen35, qwen4exp, qwen4-exp, deepseek4, llama4");
}

// man/agave.1 is generated from usage_text by scripts/gen-manpage.sh, so a
// committed page that has fallen behind the flag list is a generator that was
// not rerun. Reading the file here is what turns that into a failing test
// rather than a man page that quietly documents last month's flags.
// Upper bound on the man page the drift test reads. It is a guard against
// reading an unrelated file, not a size the page is expected to reach.
const man_page_max_bytes = 256 * 1024;

test "man page documents every cli_spec" {
    const io = std.testing.io;
    const page = Io.Dir.cwd().readFileAlloc(io, "man/agave.1", std.testing.allocator, .limited(man_page_max_bytes)) catch |err| {
        std.debug.print("cannot read man/agave.1: {t}\n", .{err});
        return err;
    };
    defer std.testing.allocator.free(page);
    for (cli_specs) |spec| {
        var needle_buf: [80]u8 = undefined;
        const needle = std.mem.print(&needle_buf, "--{s}", .{spec.long}) catch unreachable;
        std.testing.expect(std.mem.find(u8, page, needle) != null) catch |err| {
            std.debug.print("man/agave.1 does not document --{s}: run `bash scripts/gen-manpage.sh`\n", .{spec.long});
            return err;
        };
        if (spec.short) |sh| {
            var short_buf: [8]u8 = undefined;
            const short = std.mem.print(&short_buf, "-{c}", .{sh}) catch unreachable;
            std.testing.expect(std.mem.find(u8, page, short) != null) catch |err| {
                std.debug.print("man/agave.1 does not document {s}: run `bash scripts/gen-manpage.sh`\n", .{short});
                return err;
            };
        }
    }
    // The architecture list is the one part of usage_text the generator spells
    // out instead of reading back, so it is pinned on both sides.
    try std.testing.expect(std.mem.find(u8, page, supported_arch_help) != null);

    // The `.TH` header carries the product SemVer, which the generator reads
    // from build.zig.zon. A release commit that bumps the version without
    // rerunning the generator otherwise ships a page stamped with the previous
    // release, and `man agave` reports the wrong version to whoever reads it.
    var header_buf: [64]u8 = undefined;
    const header = std.mem.print(&header_buf, ".TH AGAVE 1 \"\" \"agave {s}\"", .{version}) catch unreachable;
    std.testing.expect(std.mem.find(u8, page, header) != null) catch |err| {
        std.debug.print("man/agave.1 does not carry the .TH header for {s}: run `bash scripts/gen-manpage.sh`\n", .{version});
        return err;
    };
}

test "shouldNoteSeed always surfaces auto-derived seeds" {
    try std.testing.expect(shouldNoteSeed(false, false));
    try std.testing.expect(shouldNoteSeed(false, true));
    try std.testing.expect(!shouldNoteSeed(true, false));
    try std.testing.expect(shouldNoteSeed(true, true));
}

test "elapsedUs follows sim_clock override" {
    defer sim_clock.setOverrideMs(null);
    sim_clock.setOverrideMs(1_000);
    const t0 = sim_clock.monoNano();
    try std.testing.expectEqual(@as(i64, 0), elapsedUs(t0, sim_clock.monoNano()));
    sim_clock.advanceMs(2);
    try std.testing.expectEqual(@as(i64, 2_000), elapsedUs(t0, sim_clock.monoNano()));
}

test "fuzz: main.zig pure functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            // Comptime symbol refs for all functions not easily called at runtime
            comptime {
                _ = &milliTimestamp;
                _ = &nanoTimestamp;
                _ = &elapsedUs;
                _ = &shouldNoteSeed;
                _ = &noteSeed;
                _ = &readStdinAll;
                _ = &kvTypeOrExit;
                _ = &detectFreeRam;
                _ = &preloadRegion;
                _ = &preloadModel;
                _ = &preloadRegionProgress;
                _ = &checkSubcommand;
                _ = &parseCli;
                _ = &setupTransport;
                _ = &parseU32;
                _ = &parseU64;
                _ = &parseUintLabel;
                _ = &preferredSecret;
                _ = &nonemptyPrompt;
                _ = &jsonNeedsPrompt;
                _ = &eprintJsonRequiresPrompt;
                _ = &parseF32;
                _ = &floatOrExit;
                _ = &inFloatRange;
                _ = &countOrExit;
                _ = &rejectEqualsOnFlag;
                _ = &rejectUnknownOptions;
                _ = &rejectFlagAsValue;
                _ = &rejectUnknownShortPositionals;
                _ = &looksLikeUnknownShortOpt;
                _ = &validateFileExists;
                _ = &runBenchmark;
                _ = &printUsage;
                _ = &elapsedMs;
                _ = &getEogTokens;
                _ = &loadImage;
                _ = &initAndRun;
                _ = &runRepl;
                _ = &generateAndPrint;
                _ = &generateSpeculative;
                _ = &generateAndPrintInner;
                _ = &flushTokenBatch;
                _ = &isKnownSpec;
                _ = &suggestSpec;
                _ = &closeMatch;
                _ = &insertionMatch;
                _ = &isKnownShort;
                _ = &isEogToken;
            }

            var ip_out: [4]u8 = undefined;
            const s_len = smith.valueWithHash(u8, 0) % 32;
            var ip_buf: [32]u8 = undefined;
            smith.bytesWithHash(&ip_buf, 1);
            _ = peer_link.parseIpv4(ip_buf[0..s_len], &ip_out);

            // peer_link.parsePeerAddr with random strings
            _ = peer_link.parsePeerAddr(ip_buf[0..s_len], smith.valueWithHash(u16, 2));

            // resolveTransportKind all choices
            const choices = [_]TransportChoice{ .auto, .tcp, .shm, .nccl };
            for (choices) |c| {
                _ = resolveTransportKind(c, "localhost");
                _ = resolveTransportKind(c, "10.0.0.1");
            }

            // parseUint null/valid paths
            _ = parseUint(u32, null, "n");
            const num_str = "42";
            _ = parseUint(u32, num_str, "n");

            // isKnownShort/isEogToken
            const ch = smith.valueWithHash(u8, 3);
            _ = isKnownShort(ch);
            _ = isEogToken(smith.valueWithHash(u32, 4), EogTokens{ .ids = .{ 1, 2, 0, 0, 0, 0, 0, 0 }, .len = 2 });

            // isKnownSpec/suggestSpec/closeMatch/insertionMatch
            _ = isKnownSpec(ip_buf[0..@min(s_len, 31)]);
            _ = suggestSpec(ip_buf[0..@min(s_len, 31)]);
            _ = closeMatch(ip_buf[0..@min(s_len, 15)], ip_buf[16..@min(16 + s_len, 31)]);
        }
    }.f, .{});
}

// Upper bound on one kernel source file the import-direction guard reads.
// A guard against scanning an unrelated file, not a size these files reach.
const kernel_src_max_bytes = 128 * 1024;

// The CPU kernels are the bottom of the compute stack. Importing
// `backend/backend.zig` from one of them (even for a block-layout constant)
// pulls every GPU backend into that file and closes a 19-module import cycle
// (dispatcher -> cpu.zig -> kernels -> dispatcher), which is how the graph
// regressed once already. The constants they need now live in the
// `ops/quant.zig` and `format/dtype.zig` leaves; this fails the build if a
// kernel reaches back into the backend layer again.
test "cpu kernels import no backend module" {
    const io = std.testing.io;
    const dir = Io.Dir.cwd().openDir(io, "src/backend/kernels/cpu", .{ .iterate = true }) catch |err| {
        std.debug.print("cannot open src/backend/kernels/cpu: {t}\n", .{err});
        return err;
    };
    defer dir.close(io);

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, ".zig")) continue;
        const path = try std.testing.allocator.print("src/backend/kernels/cpu/{s}", .{entry.name});
        defer std.testing.allocator.free(path);
        const src = Io.Dir.cwd().readFileAlloc(io, path, std.testing.allocator, .limited(kernel_src_max_bytes)) catch |err| {
            std.debug.print("cannot read {s}: {t}\n", .{ path, err });
            return err;
        };
        defer std.testing.allocator.free(src);

        // `backend.zig` is the dispatcher; a kernel reaches it as
        // "../../backend.zig" or "../../../backend.zig".
        var offset: usize = 0;
        while (std.mem.findPos(u8, src, offset, "@import(")) |at| {
            offset = at + 1;
            const rest = src[offset..];
            const line_end = std.mem.findScalar(u8, rest, '\n') orelse rest.len;
            const line = rest[0..line_end];
            if (std.mem.find(u8, line, "backend.zig") != null) {
                std.debug.print("{s} imports the backend dispatcher: {s}\n" ++
                    "  import ops/quant.zig or format/dtype.zig for block layouts and types\n", .{ path, line });
                return error.TestUnexpectedResult;
            }
        }
    }
}
