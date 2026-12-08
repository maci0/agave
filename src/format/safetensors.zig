//! SafeTensors format loader with multi-shard and MLX quantization support.
//! Loads model weights from a directory containing .safetensors shards,
//! config.json for model metadata, and tokenizer.json for vocabulary.
//!
//! Binary layout of each .safetensors shard:
//!   [8 bytes: u64 LE header_json_len]
//!   [header_json_len bytes: UTF-8 JSON]
//!   [tensor data bytes starting at offset 8+header_json_len;
//!    JSON offsets are relative to this region, not file start]

const std = @import("std");
const Allocator = std.mem.Allocator;
const format_mod = @import("format.zig");
const Format = format_mod.Format;
const TensorInfo = format_mod.TensorInfo;
const DType = format_mod.DType;

/// Maximum allowed SafeTensors JSON header size (100 MB).
/// Legitimate models have headers well under 10 MB even with thousands of tensors.
const max_header_json_size: u64 = 100_000_000;
/// Repacked buffers above this size are released after their device uploads
/// (CUDA path) — the fp8→bf16 attention repacks are multi-MB; the expert
/// pointer tables and global scales are KB-sized and must stay (the model
/// dereferences them every token).
const release_repacked_min_bytes: usize = 1 << 20;
/// Maximum allowed auxiliary JSON file size (200 MB, covers large tokenizer.json).
const max_json_file_size: u64 = 200_000_000;
/// Maximum vocabulary size to prevent OOM from crafted tokenizer.json with huge IDs.
const max_vocab_size: usize = 10_000_000;
/// Maximum allowed shard count (prevents OOM from crafted index.json).
const max_shard_count: usize = 10_000;
/// Buffer size for tensor name translation (GGUF↔HuggingFace).
const name_buf_size: usize = 256;
/// Maximum JSON nesting depth to prevent stack exhaustion from crafted inputs.
const max_json_depth: usize = 128;
/// Minimum alignment every tensor's data offset must satisfy. The JSON header
/// is not padded, so `tensor_base` is arbitrary modulo 8 and `data_offsets`
/// come straight from the file; the format guarantees no alignment at all.
/// Consumers `@alignCast` the pointer `entryToInfo` hands out to at most
/// 4-byte types (f32, u32, i32, f16), so an unaligned offset traps under safety
/// checks and is undefined behaviour once they are compiled out. Every real
/// writer pads tensor data to 64 bytes.
const min_tensor_data_alignment: usize = 4;

// ── Shard & tensor storage ────────────────────────────────────────────────────

/// One mmap'd shard file.
const ShardInfo = struct {
    /// Full mmap'd region (includes the 8-byte length prefix + JSON header).
    data: []align(std.heap.page_size_min) const u8,
    /// Byte offset within `data` where raw tensor bytes begin
    /// (= 8 + json_header_len).
    tensor_base: usize,
};

/// Per-tensor index entry resolved from the shard headers.
const TensorEntry = struct {
    shard_idx: usize,
    /// Byte range within the shard's tensor region.
    data_start: usize,
    data_end: usize,
    dtype: DType,
    n_dims: u32,
    dims: [4]u64,
};

/// Metadata value variants for config.json entries.
const MetaValue = union(enum) {
    string: []const u8,
    uint: u64,
    float: f64,
    bool_val: bool,
};

/// Narrow a config.json `f64` to `f32`, or null when it is not finite or
/// overflows `f32`. config.json is untrusted, so a crafted `1e300` rope
/// theta must not surface downstream as Inf through `@floatCast`.
fn metaFloatAsF32(f: f64) ?f32 {
    if (!std.math.isFinite(f)) return null;
    const narrowed: f32 = @floatCast(f);
    return if (std.math.isFinite(narrowed)) narrowed else null;
}

/// Convert a `config.json` float to a u32 dimension, or null when it is not a
/// whole number in range. config.json is untrusted input and `parseConfigJson`
/// stores `"num_hidden_layers": 8.5` as `.float`; `@intFromFloat` on a
/// fractional value is UB in ReleaseFast and truncates to 8 in safe builds, so
/// a non-integral dimension silently becomes a wrong layer count. Reject it
/// instead, the way the `.uint` arm already range-checks.
fn metaFloatAsU32(f: f64) ?u32 {
    if (!std.math.isFinite(f) or f < 0 or f > std.math.maxInt(u32)) return null;
    if (@floor(f) != f) return null;
    return @intFromFloat(f);
}

// ── Public struct ─────────────────────────────────────────────────────────────

/// Loader for a directory of .safetensors shard files plus config.json and
/// tokenizer.json.  Implements the `Format` interface.
pub const SafeTensorsDir = struct {
    allocator: Allocator,

    /// Lazily-built per-layer weight prefetch ranges, owned by this loader and
    /// freed in deinit(). Built on the first Format.prefetchLayer call.
    prefetch_plan: ?*Format.PrefetchPlan = null,
    /// Set when the plan cannot be built (no layer count, or OOM), so the
    /// per-token prefetchLayer call returns the empty plan without retrying.
    prefetch_plan_unavailable: bool = false,

    /// All tensors across all shards, keyed by their original HuggingFace name.
    tensors: std.StringHashMap(TensorEntry),

    /// One entry per mmap'd shard file.
    shard_data: []ShardInfo,

    /// AWQ quantization detected (quant_method == "awq" in config.json).
    /// Controls I32 dtype mapping: .awq (column-major) vs .gptq (row-major).
    is_awq: bool = false,

    /// HQQ quantization detected (quant_method == "hqq" in config.json).
    /// Activates .W_q suffix tensor lookup and U8 → .hqq dtype mapping.
    is_hqq: bool = false,

    /// Key-value metadata parsed from config.json.
    config_meta: std.StringHashMap(MetaValue),

    /// Tokenizer vocabulary: index → token string (owned).
    vocab: ?[][]u8,

    /// Tokenizer merge rules: array of "A B" strings (owned).
    merges: ?[][]u8,

    /// All heap-allocated strings we own (keys, values, vocab entries, merges).
    owned_strings: std.ArrayList([]u8),

    /// Fused NVFP4 expert tensor entries (GGUF-named, separate from shard-parsed tensors).
    fused_tensors: std.StringHashMap(TensorEntry),
    /// Repacked f32 arrays (global_scale, input_scale) allocated during fusion.
    repacked_f32: std.ArrayList([]f32),
    /// Repacked u8 buffers (non-contiguous expert weights/scales) allocated via page_allocator during fusion.
    repacked_u8: std.ArrayList([]align(std.heap.page_size_min) u8),

    // ── Lifecycle ─────────────────────────────────────────────────────────────

    /// Open a directory containing safetensors model shards.
    /// Reads `model.safetensors.index.json`, mmaps each shard, parses headers,
    /// parses `config.json` for metadata, and optionally parses `tokenizer.json`.
    pub fn open(allocator: Allocator, dir_path: []const u8) !SafeTensorsDir {
        var tensors = std.StringHashMap(TensorEntry).init(allocator);
        errdefer tensors.deinit();
        var fused_tensors = std.StringHashMap(TensorEntry).init(allocator);
        errdefer fused_tensors.deinit();
        var repacked_f32: std.ArrayList([]f32) = .empty;
        errdefer {
            for (repacked_f32.items) |s| allocator.free(s);
            repacked_f32.deinit(allocator);
        }
        var repacked_u8: std.ArrayList([]align(std.heap.page_size_min) u8) = .empty;
        errdefer {
            const pa = std.heap.page_allocator;
            for (repacked_u8.items) |buf| pa.free(buf);
            repacked_u8.deinit(allocator);
        }

        var config_meta = std.StringHashMap(MetaValue).init(allocator);
        errdefer config_meta.deinit();

        var owned_strings: std.ArrayList([]u8) = .empty;
        errdefer {
            for (owned_strings.items) |s| allocator.free(s);
            owned_strings.deinit(allocator);
        }

        // --- 1. Read model.safetensors.index.json ---------------------------
        // The index maps tensor_name → shard_filename.
        // We collect unique shard filenames in insertion order.
        var shard_name_list: std.ArrayList([]const u8) = .empty;
        defer shard_name_list.deinit(allocator);
        var shard_name_to_idx = std.StringHashMap(usize).init(allocator);
        defer shard_name_to_idx.deinit();

        {
            const index_path = try std.Io.Dir.path.join(allocator, &.{ dir_path, "model.safetensors.index.json" });
            defer allocator.free(index_path);

            var index_valid = false;
            if (readFile(allocator, index_path)) |index_json| {
                defer allocator.free(index_json);
                // Index parsing is best-effort; fall through to shard discovery on failure.
                parseIndexJson(
                    allocator,
                    index_json,
                    &shard_name_list,
                    &shard_name_to_idx,
                    &owned_strings,
                ) catch |err| {
                    std.log.warn("index.json parse failed (will discover shards): {}", .{err});
                    // Drop the shards parsed before the failure: a partial
                    // list would load with tensors silently missing.
                    shard_name_list.clearRetainingCapacity();
                };
                // Verify the first shard actually exists on disk.
                if (shard_name_list.items.len > 0) {
                    const check_path = try std.Io.Dir.path.join(allocator, &.{ dir_path, shard_name_list.items[0] });
                    defer allocator.free(check_path);
                    if (std.posix.openat(std.posix.AT.FDCWD, check_path, .{}, 0)) |check_fd| {
                        closeFd(check_fd);
                        index_valid = true;
                    } else |_| {}
                }
            } else |_| {}

            // Fallback: scan the directory for *.safetensors files.
            if (!index_valid) {
                std.log.debug("[st] index invalid, discovering shards in '{s}'", .{dir_path});
                shard_name_list.clearRetainingCapacity();
                shard_name_to_idx.clearRetainingCapacity();
                try discoverShards(allocator, dir_path, &shard_name_list, &shard_name_to_idx, &owned_strings);
                std.log.debug("[st] discovered {d} shards", .{shard_name_list.items.len});
            } else {
                std.log.debug("[st] index valid with {d} shards", .{shard_name_list.items.len});
            }

            if (shard_name_list.items.len == 0) return error.FileNotFound;
        }

        // --- 2. mmap each shard file ----------------------------------------
        std.log.debug("[st] about to mmap {d} shards", .{shard_name_list.items.len});
        const shard_count = shard_name_list.items.len;
        const shard_data = try allocator.alloc(ShardInfo, shard_count);
        errdefer allocator.free(shard_data);

        // Pre-initialize all entries so errdefer can safely iterate the full array.
        // Skipped shards (missing visual/MTP) have .data = &.{} (len == 0).
        @memset(shard_data, .{ .data = &.{}, .tensor_base = 0 });
        errdefer {
            for (shard_data) |s| if (s.data.len > 0) std.posix.munmap(s.data);
        }

        for (shard_name_list.items, 0..) |shard_name, si| {
            const shard_path = try std.Io.Dir.path.join(allocator, &.{ dir_path, shard_name });
            defer allocator.free(shard_path);

            std.log.debug("[st] opening shard {d}: '{s}'", .{ si, shard_path });
            const fd = std.posix.openat(std.posix.AT.FDCWD, shard_path, .{}, 0) catch |err| switch (err) {
                // Skip missing optional shards (visual, MTP), only text weights needed.
                // `shard_data[si]` keeps its pre-initialized empty entry.
                error.FileNotFound => continue,
                else => return err,
            };
            defer closeFd(fd);

            const file_size: usize = fileSizeFd(fd) orelse return error.FileNotFound;
            if (file_size < 8) return error.InvalidSafeTensors;

            const mapped = try std.posix.mmap(
                null,
                file_size,
                .{ .READ = true },
                .{ .TYPE = .SHARED },
                fd,
                0,
            );
            // RANDOM access hint: weights are read in scattered expert-sized
            // chunks across the shards. SEQUENTIAL would make the OS readahead
            // pull in entire 3.5GB shards (measured: 156GB read vs 66GB local
            // working set on the DS4 2-node TP, stalling decode for ~1h).
            std.posix.madvise(mapped.ptr, mapped.len, std.posix.MADV.RANDOM) catch {};
            // Owned by shard_data from here, so the errdefer above unmaps it.
            shard_data[si] = .{ .data = mapped, .tensor_base = 0 };
            const json_len = std.mem.readInt(u64, mapped[0..8], .little);
            const total_header_size = std.math.add(u64, 8, json_len) catch return error.InvalidSafeTensors;
            if (total_header_size > max_header_json_size or total_header_size > file_size) {
                return error.InvalidSafeTensors;
            }
            shard_data[si].tensor_base = @intCast(total_header_size);

            const json_bytes = mapped[8 .. 8 + json_len];
            try parseShardHeader(allocator, json_bytes, si, &tensors, &owned_strings);
        }

        // --- 3. Parse config.json -------------------------------------------
        {
            const cfg_path = try std.Io.Dir.path.join(allocator, &.{ dir_path, "config.json" });
            defer allocator.free(cfg_path);

            if (readFile(allocator, cfg_path)) |cfg_json| {
                defer allocator.free(cfg_json);
                // Config parsing is best-effort; model will use defaults.
                parseConfigJson(allocator, cfg_json, &config_meta, &owned_strings) catch |err| {
                    std.log.warn("config.json parse failed (using defaults): {}", .{err});
                };
            } else |_| {} // config.json is optional
        }

        // --- 4. Parse tokenizer.json ----------------------------------------
        var vocab: ?[][]u8 = null;
        var merges: ?[][]u8 = null;
        {
            const tok_path = try std.Io.Dir.path.join(allocator, &.{ dir_path, "tokenizer.json" });
            defer allocator.free(tok_path);

            if (readFile(allocator, tok_path)) |tok_json| {
                defer allocator.free(tok_json);
                parseTokenizerJson(allocator, tok_json, &vocab, &merges, &owned_strings) catch |err| {
                    std.log.warn("tokenizer.json parse failed: {}", .{err});
                };
            } else |_| {} // tokenizer.json is optional
        }

        // --- 5. Fuse compressed-tensors NVFP4 per-expert tensors -------
        // Detects per-expert weight_packed/weight_scale/weight_global_scale
        // patterns and creates synthetic GGUF-named fused entries.
        fuseNvfp4Experts(allocator, &tensors, &fused_tensors, &repacked_f32, &repacked_u8, shard_data, &config_meta, &owned_strings) catch |err| {
            std.log.warn("NVFP4 expert fusion failed (will use individual lookup): {}", .{err});
        };
        if (fused_tensors.count() > 0)
            std.log.info("[st] fused {d} NVFP4 entries", .{fused_tensors.count()});

        // --- 5b. Fuse official DeepSeek-V4-Flash-0731 format --------------
        // Routed experts are FP4 (E2M1 packed 2 nibbles/byte, dtype "I8") with
        // E8M0 scales; attention + shared experts are F8_E4M3 with E8M0
        // per-128×128-block scales. Repack experts into the u32-packed MXFP4
        // layout and dequantize the small fp8 tensors to bf16.
        fuseDs4Flash0731(allocator, &tensors, &fused_tensors, &repacked_u8, shard_data, &config_meta, &owned_strings) catch |err| {
            std.log.warn("DS4 Flash 0731 fusion failed: {}", .{err});
        };
        if (fused_tensors.count() > 0)
            std.log.info("[st] fused {d} entries total", .{fused_tensors.count()});

        return SafeTensorsDir{
            .allocator = allocator,
            .tensors = tensors,
            .fused_tensors = fused_tensors,
            .repacked_f32 = repacked_f32,
            .repacked_u8 = repacked_u8,
            .shard_data = shard_data,
            .config_meta = config_meta,
            .is_awq = if (config_meta.get("quant_method")) |v| switch (v) {
                .string => |s| std.mem.eql(u8, s, "awq"),
                else => false,
            } else false,
            .is_hqq = if (config_meta.get("quant_method")) |v| switch (v) {
                .string => |s| std.mem.eql(u8, s, "hqq"),
                else => false,
            } else false,
            .vocab = vocab,
            .merges = merges,
            .owned_strings = owned_strings,
        };
    }

    /// Returns the number of tensors across all shards.
    pub fn tensorCount(self: *const SafeTensorsDir) u64 {
        return self.tensors.count();
    }

    /// Returns the total number of parameters (sum of all tensor element counts).
    /// Uses checked arithmetic to prevent overflow on crafted metadata.
    pub fn totalParams(self: *const SafeTensorsDir) u64 {
        var total: u64 = 0;
        var it = self.tensors.valueIterator();
        while (it.next()) |entry| {
            var n: u64 = 1;
            for (0..entry.n_dims) |i| n = std.math.mul(u64, n, entry.dims[i]) catch std.math.maxInt(u64);
            total = std.math.add(u64, total, n) catch std.math.maxInt(u64);
        }
        return total;
    }

    /// Returns the total mmap'd file size in bytes (sum of all shard lengths).
    pub fn totalBytes(self: *const SafeTensorsDir) usize {
        var total: usize = 0;
        for (self.shard_data) |shard| total = std.math.add(usize, total, shard.data.len) catch std.math.maxInt(usize);
        return total;
    }

    /// Release all resources: unmap shards, free owned strings, deinit maps.
    pub fn deinit(self: *SafeTensorsDir) void {
        if (self.prefetch_plan) |p| {
            p.deinit(self.allocator);
            self.prefetch_plan = null;
        }
        for (self.shard_data) |s| if (s.data.len > 0) std.posix.munmap(s.data);
        self.allocator.free(self.shard_data);

        if (self.vocab) |v| self.allocator.free(v);
        if (self.merges) |m| self.allocator.free(m);

        for (self.owned_strings.items) |s| self.allocator.free(s);
        self.owned_strings.deinit(self.allocator);

        self.tensors.deinit();
        self.fused_tensors.deinit();
        for (self.repacked_f32.items) |s| self.allocator.free(s);
        self.repacked_f32.deinit(self.allocator);
        const pa = std.heap.page_allocator;
        for (self.repacked_u8.items) |s| pa.free(s);
        self.repacked_u8.deinit(self.allocator);
        self.config_meta.deinit();
    }

    /// Return a `Format` interface backed by this loader.
    pub fn format(self: *SafeTensorsDir) Format {
        return .{ .ptr = self, .vtable = &vtable, .is_safetensors = true };
    }

    // ── VTable implementations ────────────────────────────────────────────────

    /// Build the per-layer prefetch plan on first use. The layer count comes
    /// from config.json (`num_hidden_layers`, or the arch-prefixed alias a
    /// converted GGUF header carries); without one there is nothing to walk.
    fn getPrefetchPlanImpl(ptr: *anyopaque) *Format.PrefetchPlan {
        const self: *SafeTensorsDir = @ptrCast(@alignCast(ptr));
        if (self.prefetch_plan) |p| return p;
        if (self.prefetch_plan_unavailable) return &format_mod.empty_prefetch_plan;
        var n_layers: u32 = 0;
        for (layer_count_keys) |key| {
            if (getMetaU32Impl(ptr, key)) |v| {
                n_layers = v;
                break;
            }
        }
        const plan = if (n_layers == 0) null else format_mod.buildPrefetchPlan(self.allocator, getTensorImpl, self, n_layers) catch |err| blk: {
            std.log.warn("SafeTensors prefetch plan build failed ({s}): layer prefetch disabled", .{@errorName(err)});
            break :blk null;
        };
        self.prefetch_plan = plan orelse {
            self.prefetch_plan_unavailable = true;
            return &format_mod.empty_prefetch_plan;
        };
        return self.prefetch_plan.?;
    }

    /// Look up a tensor by name. Tries exact GGUF-style name first, then
    /// translates to HuggingFace-style using known prefixes ("language_model.model.", "model.").
    fn getTensorImpl(ptr: *anyopaque, name: []const u8) ?TensorInfo {
        const self: *SafeTensorsDir = @ptrCast(@alignCast(ptr));
        // Check fused NVFP4 entries first (repacked expert weights)
        if (self.fused_tensors.getEntry(name)) |e| {
            return self.entryToInfo(e.key_ptr.*, e.value_ptr.*);
        }
        if (self.lookupStable(name)) |r| return self.entryToInfo(r.key, r.entry);
        var buf: [name_buf_size]u8 = undefined;
        for (hf_prefixes) |pfx| {
            var iter = ggufToHfNameIter(name, pfx);
            while (iter.next(&buf)) |hf_name| {
                if (self.lookupStable(hf_name)) |r| return self.entryToInfo(r.key, r.entry);
                // DS V4: some HF tensors omit ".weight"/".bias" suffix (hc_* params, attn_sink, e_score_correction_bias)
                if (std.mem.endsWith(u8, hf_name, ".weight")) {
                    if (self.lookupStable(hf_name[0 .. hf_name.len - ".weight".len])) |r|
                        return self.entryToInfo(r.key, r.entry);
                }
                if (std.mem.endsWith(u8, hf_name, ".bias")) {
                    if (self.lookupStable(hf_name[0 .. hf_name.len - ".bias".len])) |r|
                        return self.entryToInfo(r.key, r.entry);
                }
                // AWQ/GPTQ: try .qweight instead of .weight
                if (std.mem.endsWith(u8, hf_name, ".weight")) {
                    var awq_buf: [name_buf_size]u8 = undefined;
                    const base = hf_name[0 .. hf_name.len - ".weight".len];
                    // ".qweight" is one byte longer than ".weight", so a name
                    // that filled `buf` does not fit and has no AWQ form.
                    if (std.mem.print(&awq_buf, "{s}.qweight", .{base})) |awq_name| {
                        if (self.lookupStable(awq_name)) |r| return self.entryToInfo(r.key, r.entry);
                    } else |_| {}
                    // HQQ: try .W_q instead of .weight
                    if (self.is_hqq) {
                        const hqq_name = std.mem.print(&awq_buf, "{s}.W_q", .{base}) catch unreachable; // shorter than hf_name
                        if (self.lookupStable(hqq_name)) |r| return self.entryToInfo(r.key, r.entry);
                    }
                }
            }
        }
        var alias_buf: [name_buf_size]u8 = undefined;
        const n_layers: u32 = blk: {
            if (self.config_meta.get("num_hidden_layers")) |v| switch (v) {
                // Bounded like every other config-meta read: a value past u32
                // would trap in the @intCast, and 0 just disables the aliases.
                .uint => |u| break :blk if (u <= std.math.maxInt(u32)) @intCast(u) else 0,
                else => {},
            };
            break :blk 0;
        };
        var alias_idx: usize = 0;
        while (qwen38HfAliasAt(name, n_layers, alias_idx, &alias_buf)) |alias| : (alias_idx += 1) {
            if (self.lookupStable(alias)) |r| return self.entryToInfo(r.key, r.entry);
        }
        return null;
    }

    const StableLookup = struct { key: []const u8, entry: TensorEntry };

    /// Look up a tensor by name, returning the HashMap's stable key (heap-allocated,
    /// lifetime matches SafeTensorsDir) so TensorInfo.name never dangles.
    fn lookupStable(self: *SafeTensorsDir, name: []const u8) ?StableLookup {
        const e = self.tensors.getEntry(name) orelse return null;
        return .{ .key = e.key_ptr.*, .entry = e.value_ptr.* };
    }

    fn entryToInfo(self: *SafeTensorsDir, name: []const u8, entry: TensorEntry) ?TensorInfo {
        // Sentinel shard_idx = max_shard_count: data_start is an absolute pointer
        // to repacked contiguous buffer (used for non-contiguous NVFP4 experts).
        if (entry.shard_idx == max_shard_count) {
            const data_ptr: [*]const u8 = @ptrFromInt(entry.data_start);
            return TensorInfo{
                .name = name,
                .n_dims = entry.n_dims,
                .dims = entry.dims,
                .dtype = entry.dtype,
                .data_ptr = data_ptr,
            };
        }
        if (entry.shard_idx >= self.shard_data.len) {
            std.log.err("Invalid shard index {d} for tensor {s} (have {d} shards)", .{ entry.shard_idx, name, self.shard_data.len });
            return null;
        }
        const shard = self.shard_data[entry.shard_idx];
        const abs_start = std.math.add(usize, shard.tensor_base, entry.data_start) catch {
            std.log.err("Tensor offset overflow for {s}", .{name});
            return null;
        };
        const data_len = std.math.sub(usize, entry.data_end, entry.data_start) catch {
            std.log.err("Tensor data_end < data_start for {s}", .{name});
            return null;
        };
        const abs_end = std.math.add(usize, abs_start, data_len) catch {
            std.log.err("Tensor end overflow for {s}", .{name});
            return null;
        };
        if (abs_end > shard.data.len) {
            std.log.err("Tensor data exceeds shard bounds for {s} (end={d}, shard_size={d})", .{ name, abs_end, shard.data.len });
            return null;
        }
        if (abs_start % min_tensor_data_alignment != 0) {
            std.log.err("Tensor {s} at offset {d} is not {d}-byte aligned", .{ name, abs_start, min_tensor_data_alignment });
            return null;
        }
        const effective_dtype = blk: {
            if (entry.dtype == .gptq and self.is_awq) break :blk DType.awq;
            // HQQ .W_q tensors are U8 (parsed as nvfp4); remap to .hqq when is_hqq.
            if (entry.dtype == .nvfp4 and self.is_hqq) break :blk DType.hqq;
            break :blk entry.dtype;
        };
        return TensorInfo{
            .name = name,
            .n_dims = entry.n_dims,
            .dims = entry.dims,
            .dtype = effective_dtype,
            .data_ptr = shard.data[abs_start..].ptr,
        };
    }

    fn getMetaStrImpl(ptr: *anyopaque, key: []const u8) ?[]const u8 {
        const self: *SafeTensorsDir = @ptrCast(@alignCast(ptr));
        const lookup = self.config_meta.get(key) orelse
            lookupMetaAllTranslations(&self.config_meta, key) orelse return null;
        return switch (lookup) {
            .string => |s| s,
            else => null,
        };
    }

    fn getMetaU32Impl(ptr: *anyopaque, key: []const u8) ?u32 {
        const self: *SafeTensorsDir = @ptrCast(@alignCast(ptr));
        const v = self.config_meta.get(key) orelse
            lookupMetaAllTranslations(&self.config_meta, key) orelse return null;
        return switch (v) {
            .uint => |u| if (u <= std.math.maxInt(u32)) @intCast(u) else null,
            .float => |f| metaFloatAsU32(f),
            .bool_val => |b| @intFromBool(b),
            else => null,
        };
    }

    fn getMetaF32Impl(ptr: *anyopaque, key: []const u8) ?f32 {
        const self: *SafeTensorsDir = @ptrCast(@alignCast(ptr));
        const v = self.config_meta.get(key) orelse
            lookupMetaAllTranslations(&self.config_meta, key) orelse return null;
        return switch (v) {
            .float => |f| metaFloatAsF32(f),
            .uint => |u| @floatFromInt(u),
            else => null,
        };
    }

    fn getMetaU32ArrayImpl(_: *anyopaque, _: []const u8) ?[]const u32 {
        return null;
    }

    fn getVocabImpl(ptr: *anyopaque) ?[]const []const u8 {
        const self: *SafeTensorsDir = @ptrCast(@alignCast(ptr));
        return self.vocab;
    }

    fn getMergesImpl(ptr: *anyopaque) ?[]const []const u8 {
        const self: *SafeTensorsDir = @ptrCast(@alignCast(ptr));
        return self.merges;
    }

    /// Free large repacked buffers (the fp8→bf16 attention repacks) after
    /// their device uploads on the CUDA path — the host copies are dead
    /// weight (26GB on DS4 Flash) and keep the 121GB GB10 at the OOM edge.
    /// Small buffers (expert pointer tables, global scales) are kept — the
    /// model dereferences them every token.
    pub fn releaseRepacked(self: *SafeTensorsDir) void {
        const pa = std.heap.page_allocator;
        var i: usize = 0;
        while (i < self.repacked_u8.items.len) {
            const buf = self.repacked_u8.items[i];
            if (buf.len > release_repacked_min_bytes) {
                pa.free(buf);
                _ = self.repacked_u8.orderedRemove(i);
            } else i += 1;
        }
        i = 0;
        while (i < self.repacked_f32.items.len) {
            const buf = self.repacked_f32.items[i];
            if (buf.len > release_repacked_min_bytes) {
                self.allocator.free(buf);
                _ = self.repacked_f32.orderedRemove(i);
            } else i += 1;
        }
    }

    /// Free a single repacked buffer if it is a large (> 1MB) host copy —
    /// its device copy is permanent once uploaded, so the host copy is dead
    /// weight (frees the 26GB of attention repacks incrementally during the
    /// first forward instead of OOMing the 121GB node).
    pub fn freeRepackedIfLarge(self: *SafeTensorsDir, ptr: [*]const u8) void {
        const pa = std.heap.page_allocator;
        const addr = @intFromPtr(ptr);
        var i: usize = 0;
        while (i < self.repacked_u8.items.len) {
            const buf = self.repacked_u8.items[i];
            if (@intFromPtr(buf.ptr) == addr and buf.len > release_repacked_min_bytes) {
                pa.free(buf);
                _ = self.repacked_u8.orderedRemove(i);
                return;
            }
            i += 1;
        }
        i = 0;
        while (i < self.repacked_f32.items.len) {
            const buf = self.repacked_f32.items[i];
            if (@intFromPtr(buf.ptr) == addr and buf.len > release_repacked_min_bytes) {
                self.allocator.free(buf);
                _ = self.repacked_f32.orderedRemove(i);
                return;
            }
            i += 1;
        }
    }

    const vtable = Format.VTable{
        .release_repacked = struct {
            fn f(self: *anyopaque) void {
                const st: *SafeTensorsDir = @ptrCast(@alignCast(self));
                st.releaseRepacked();
            }
        }.f,
        .free_repacked_tensor = struct {
            fn f(self: *anyopaque, ptr: [*]const u8) void {
                const st: *SafeTensorsDir = @ptrCast(@alignCast(self));
                st.freeRepackedIfLarge(ptr);
            }
        }.f,
        .get_tensor = getTensorImpl,
        .get_prefetch_plan = getPrefetchPlanImpl,
        .get_meta_str = getMetaStrImpl,
        .get_meta_u32 = getMetaU32Impl,
        .get_meta_f32 = getMetaF32Impl,
        .get_meta_u32_array = getMetaU32ArrayImpl,
        .get_vocab = getVocabImpl,
        .get_merges = getMergesImpl,
    };
};

// ── GGUF → HuggingFace name translation ──────────────────────────────────────

/// GGUF layer component → HuggingFace layer component mapping.
const gguf_hf_layer_map = [_]struct { []const u8, []const u8 }{
    .{ "attn_norm", "input_layernorm" },
    .{ "attn_q_norm", "self_attn.q_norm" },
    .{ "attn_k_norm", "self_attn.k_norm" },
    .{ "attn_q", "self_attn.q_proj" },
    .{ "attn_k", "self_attn.k_proj" },
    .{ "attn_v", "self_attn.v_proj" },
    .{ "attn_output", "self_attn.o_proj" },
    .{ "post_attention_norm", "post_attention_layernorm" },
    .{ "ffn_norm", "pre_feedforward_layernorm" },
    .{ "ffn_gate", "mlp.gate_proj" },
    .{ "ffn_up", "mlp.up_proj" },
    .{ "ffn_down", "mlp.down_proj" },
    .{ "post_ffw_norm", "post_feedforward_layernorm" },
    // MoE expert tensors (packed [n_experts, rows, cols])
    .{ "ffn_gate_exps", "mlp.experts.gate_proj" },
    .{ "ffn_up_exps", "mlp.experts.up_proj" },
    .{ "ffn_down_exps", "mlp.experts.down_proj" },
    .{ "ffn_gate_inp", "mlp.router" },
    .{ "ffn_gate_inp", "mlp.gate" },
    // MLA attention (DeepSeek2/GLM-4)
    .{ "attn_q_a", "self_attn.q_a_proj" },
    .{ "attn_q_b", "self_attn.q_b_proj" },
    .{ "attn_q_a_norm", "self_attn.q_a_layernorm" },
    .{ "attn_kv_a_mqa", "self_attn.kv_a_proj_with_mqa" },
    .{ "attn_kv_a_norm", "self_attn.kv_a_layernorm" },
    .{ "attn_k_b", "self_attn.embed_q" },
    .{ "attn_v_b", "self_attn.unembed_out" },
    // MoE shared expert + routing bias
    .{ "ffn_gate_shexp", "mlp.shared_experts.gate_proj" },
    .{ "ffn_up_shexp", "mlp.shared_experts.up_proj" },
    .{ "ffn_down_shexp", "mlp.shared_experts.down_proj" },
    // Alternate shared expert naming (compressed-tensors: singular "shared_expert")
    .{ "ffn_gate_shexp", "mlp.shared_expert.gate_proj" },
    .{ "ffn_up_shexp", "mlp.shared_expert.up_proj" },
    .{ "ffn_down_shexp", "mlp.shared_expert.down_proj" },
    .{ "exp_probs_b", "mlp.gate.e_score_correction_bias" },
    // DeltaNet SSM (Qwen3.5 linear attention layers)
    .{ "attn_qkv", "linear_attn.in_proj_qkv" },
    .{ "attn_gate", "linear_attn.in_proj_z" },
    .{ "ssm_alpha", "linear_attn.in_proj_a" },
    .{ "ssm_beta", "linear_attn.in_proj_b" },
    .{ "ssm_out", "linear_attn.out_proj" },
    .{ "ssm_a", "linear_attn.A_log" },
    .{ "ssm_conv1d", "linear_attn.conv1d" },
    .{ "ssm_norm", "linear_attn.norm" },
    // Nex-N2-Pro: full-attention output gate (attn_output_gate: true)
    .{ "attn_output_gate", "self_attn.output_gate" },
    // DeepSeek V4 MLA attention (different naming from V3/GLM-4)
    .{ "attn_q_a", "attn.wq_a" },
    .{ "attn_q_b", "attn.wq_b" },
    .{ "attn_q_a_norm", "attn.q_norm" },
    .{ "attn_kv", "attn.wkv" },
    .{ "attn_kv_a_norm", "attn.kv_norm" },
    .{ "attn_output_a", "attn.wo_a" },
    .{ "attn_output_b", "attn.wo_b" },
    .{ "attn_sinks", "attn.attn_sink" },
    // DeepSeek V4 compressor (CSA/HCA)
    .{ "attn_compressor_kv", "attn.compressor.wkv" },
    .{ "attn_compressor_gate", "attn.compressor.wgate" },
    .{ "attn_compressor_norm", "attn.compressor.norm" },
    .{ "attn_compressor_ape", "attn.compressor.ape" },
    // DeepSeek V4 LID indexer
    .{ "attn_indexer_q_b", "attn.indexer.wq_b" },
    .{ "attn_indexer_proj", "attn.indexer.weights_proj" },
    // DeepSeek V4 hyper connections (layer-level, no .weight suffix in HF).
    // Official DeepSeek-V4-Flash-0731 stores them as layers.N.hc_attn_fn
    // (identity name); older conventions used attn_hc.fn / ffn_hc.fn.
    .{ "hc_attn_fn", "attn_hc.fn" },
    .{ "hc_attn_base", "attn_hc.base" },
    .{ "hc_attn_scale", "attn_hc.scale" },
    .{ "hc_ffn_fn", "ffn_hc.fn" },
    .{ "hc_ffn_base", "ffn_hc.base" },
    .{ "hc_ffn_scale", "ffn_hc.scale" },
    .{ "hc_attn_fn", "hc_attn_fn" },
    .{ "hc_attn_base", "hc_attn_base" },
    .{ "hc_attn_scale", "hc_attn_scale" },
    .{ "hc_ffn_fn", "hc_ffn_fn" },
    .{ "hc_ffn_base", "hc_ffn_base" },
    .{ "hc_ffn_scale", "hc_ffn_scale" },
    // DeepSeek V4 MoE (packed switch_mlp tensors)
    .{ "ffn_gate_exps", "ffn.switch_mlp.gate_proj" },
    .{ "ffn_up_exps", "ffn.switch_mlp.up_proj" },
    .{ "ffn_down_exps", "ffn.switch_mlp.down_proj" },
    .{ "ffn_gate_shexp", "ffn.shared_experts.gate_proj" },
    .{ "ffn_up_shexp", "ffn.shared_experts.up_proj" },
    .{ "ffn_down_shexp", "ffn.shared_experts.down_proj" },
    // DeepSeek V4 identity-mapped norms (HF uses same names)
    .{ "ffn_norm", "ffn_norm" },
    .{ "attn_norm", "attn_norm" },
    // DeepSeek V4 router
    .{ "ffn_gate_inp", "ffn.gate" },
    .{ "exp_probs_b", "ffn.gate.e_score_correction_bias" },
    // DeepSeek V4 hash router
    .{ "ffn_gate_tid2eid", "ffn.gate.tid2eid" },
    // Qwen4-Exp (Flash-Next) — new families (QSA sparse indexer, Gated DeltaNet,
    // hyper-connections, PLE n-gram). Most map via the generic table above
    // (linear_attn.* via delta, ple.* via identity); the specific new
    // per-layer norms and mixer weights need explicit entries.
    .{ "attn_indexer_qk", "self_attn.indexer.index_qk_proj" },
    .{ "attn_indexer_q_norm", "self_attn.indexer.q_layernorm" },
    .{ "attn_indexer_k_norm", "self_attn.indexer.k_layernorm" },
    .{ "ple_norm_conv", "ple.norm_conv" },
    .{ "ple_norm_key", "ple.norm_key" },
    .{ "ple_norm_query", "ple.norm_query" },
    .{ "ple_key_proj", "ple.key_proj" },
    .{ "ple_value_proj", "ple.value_proj" },
    .{ "ple_conv1d", "ple.conv1d" },
    .{ "auto_skip_attn", "attn_hyper_connection.auto_skip" },
    .{ "auto_skip_mlp", "mlp_hyper_connection.auto_skip" },
    .{ "auto_skip_attn", "self_attn.auto_skip" },
    .{ "auto_skip_mlp", "mlp.auto_skip" },
};

/// HuggingFace model prefixes to try (multimodal first, then plain).
/// Empty prefix "" handles models where top-level tensors (e.g. lm_head.weight)
/// are stored without any model prefix (gpt-oss MXFP4 style).
const hf_prefixes = [_][]const u8{
    "model.language_model.",
    "language_model.model.",
    "language_model.",
    "model.",
    "",
};

/// GGUF top-level tensor prefix → HuggingFace prefix mapping.
/// Multiple entries per GGUF prefix allow alternate HF names (e.g., DS V4 uses
/// "embed." instead of "embed_tokens.", "head." instead of "lm_head.").
const gguf_hf_toplevel_map = [_]struct { []const u8, []const u8 }{
    .{ "token_embd.", "embed_tokens." },
    .{ "token_embd.", "embed." }, // DeepSeek V4
    .{ "output_norm.", "norm." },
    .{ "output.", "lm_head." },
    .{ "output.", "head." }, // DeepSeek V4
    // DeepSeek V4 hyper connection output tensors.
    // Official DeepSeek-V4-Flash-0731 stores them as hc_head_fn (no dot,
    // no .weight suffix), the trailing dot + suffix-strip handles that.
    .{ "output_hc_fn.", "hc_head.fn." },
    .{ "output_hc_base.", "hc_head.base." },
    .{ "output_hc_scale.", "hc_head.scale." },
    .{ "output_hc_fn.", "hc_head_fn." },
    .{ "output_hc_base.", "hc_head_base." },
    .{ "output_hc_scale.", "hc_head_scale." },
};

/// Translate a GGUF-style tensor name to HuggingFace-style using a given prefix.
/// Returns the translated name written into `buf`, or null if no mapping exists.
/// For top-level tensors, returns only the FIRST matching translation;
/// use `GgufHfNameIter` to iterate all alternatives.
fn ggufToHfName(name: []const u8, buf: *[name_buf_size]u8, prefix: []const u8) ?[]const u8 {
    // Top-level tensors (table-driven)
    for (gguf_hf_toplevel_map) |entry| {
        if (std.mem.startsWith(u8, name, entry[0])) {
            const attr = name[entry[0].len..];
            return std.mem.print(buf, "{s}{s}{s}", .{ prefix, entry[1], attr }) catch null;
        }
    }

    // Layer tensors: "blk.{i}.{component}.{attr}"
    if (std.mem.startsWith(u8, name, "blk.")) {
        const rest = name["blk.".len..];
        const dot1 = std.mem.findScalar(u8, rest, '.') orelse return null;
        const layer_str = rest[0..dot1];
        const suffix = rest[dot1 + 1 ..]; // e.g. "attn_q.weight"
        const dot2 = std.mem.findScalar(u8, suffix, '.') orelse {
            // No attribute suffix (e.g., "ssm_a" → "linear_attn.A_log")
            for (gguf_hf_layer_map) |mapping| {
                if (std.mem.eql(u8, suffix, mapping[0])) {
                    return std.mem.print(buf, "{s}layers.{s}.{s}", .{ prefix, layer_str, mapping[1] }) catch null;
                }
            }
            return null;
        };
        const component = suffix[0..dot2]; // e.g. "attn_q"
        const attr = suffix[dot2 + 1 ..]; // e.g. "weight"

        // Special case: ssm_dt.bias → linear_attn.dt_bias (HF uses underscore, not dot)
        if (std.mem.eql(u8, component, "ssm_dt") and std.mem.eql(u8, attr, "bias")) {
            return std.mem.print(buf, "{s}layers.{s}.linear_attn.dt_bias", .{ prefix, layer_str }) catch null;
        }

        for (gguf_hf_layer_map) |mapping| {
            if (std.mem.eql(u8, component, mapping[0])) {
                return std.mem.print(buf, "{s}layers.{s}.{s}.{s}", .{ prefix, layer_str, mapping[1], attr }) catch null;
            }
        }
    }
    return null;
}

/// Iterator over all possible GGUF→HF name translations for a layer tensor.
/// Handles components with multiple HF mappings (e.g., ffn_gate_inp → mlp.router, mlp.gate).
const GgufHfNameIter = struct {
    name: []const u8,
    prefix: []const u8,
    map_idx: usize = 0,
    /// True if this is a top-level tensor (token_embd, output_norm, output, etc.).
    /// Top-level tensors iterate `gguf_hf_toplevel_map` for multiple alternatives.
    is_toplevel: bool = false,

    fn next(self: *GgufHfNameIter, buf: *[name_buf_size]u8) ?[]const u8 {
        // Top-level tensors: iterate all matching entries in gguf_hf_toplevel_map.
        if (self.is_toplevel) {
            while (self.map_idx < gguf_hf_toplevel_map.len) {
                const entry = gguf_hf_toplevel_map[self.map_idx];
                self.map_idx += 1;
                if (std.mem.startsWith(u8, self.name, entry[0])) {
                    const attr = self.name[entry[0].len..];
                    return std.mem.print(buf, "{s}{s}{s}", .{ self.prefix, entry[1], attr }) catch null;
                }
            }
            return null;
        }

        // Layer tensors: iterate all matching entries in gguf_hf_layer_map.
        if (!std.mem.startsWith(u8, self.name, "blk.")) return null;
        const rest = self.name["blk.".len..];
        const dot1 = std.mem.findScalar(u8, rest, '.') orelse return null;
        const layer_str = rest[0..dot1];
        const suffix = rest[dot1 + 1 ..];
        const dot2 = std.mem.findScalar(u8, suffix, '.') orelse {
            // No attribute suffix (e.g., "ssm_a")
            while (self.map_idx < gguf_hf_layer_map.len) {
                const mapping = gguf_hf_layer_map[self.map_idx];
                self.map_idx += 1;
                if (std.mem.eql(u8, suffix, mapping[0])) {
                    return std.mem.print(buf, "{s}layers.{s}.{s}", .{ self.prefix, layer_str, mapping[1] }) catch null;
                }
            }
            return null;
        };
        const component = suffix[0..dot2];
        const attr = suffix[dot2 + 1 ..];

        // Special case: ssm_dt.bias
        if (self.map_idx == 0 and std.mem.eql(u8, component, "ssm_dt") and std.mem.eql(u8, attr, "bias")) {
            self.map_idx = gguf_hf_layer_map.len; // Exhaust after this
            return std.mem.print(buf, "{s}layers.{s}.linear_attn.dt_bias", .{ self.prefix, layer_str }) catch null;
        }

        while (self.map_idx < gguf_hf_layer_map.len) {
            const mapping = gguf_hf_layer_map[self.map_idx];
            self.map_idx += 1;
            if (std.mem.eql(u8, component, mapping[0])) {
                return std.mem.print(buf, "{s}layers.{s}.{s}.{s}", .{ self.prefix, layer_str, mapping[1], attr }) catch null;
            }
        }
        return null;
    }
};

/// Create an iterator over all possible GGUF→HF translations for a tensor name.
fn ggufToHfNameIter(name: []const u8, prefix: []const u8) GgufHfNameIter {
    // Check if this is a top-level tensor by matching against the toplevel map.
    var is_toplevel = false;
    for (gguf_hf_toplevel_map) |entry| {
        if (std.mem.startsWith(u8, name, entry[0])) {
            is_toplevel = true;
            break;
        }
    }
    return .{ .name = name, .prefix = prefix, .is_toplevel = is_toplevel };
}

/// HuggingFace prefixes for in-checkpoint Qwen3.8 vision tensors.
const qwen38_vision_prefixes = [_][]const u8{ "model.visual.", "visual.", "vision_tower." };

/// GGUF `v.blk.N.*` component → HuggingFace vision block component.
const qwen38_vision_block_map = [_]struct { []const u8, []const u8 }{
    .{ "attn_qkv", "attn.qkv" },
    .{ "attn_out", "attn.proj" },
    .{ "ln1", "norm1" },
    .{ "ln2", "norm2" },
    .{ "ffn_up", "mlp.linear_fc1" },
    .{ "ffn_up", "mlp.fc1" },
    .{ "ffn_down", "mlp.linear_fc2" },
    .{ "ffn_down", "mlp.fc2" },
};

/// GGUF top-level vision / merger names → HuggingFace suffix (after vision prefix).
const qwen38_vision_top_map = [_]struct { []const u8, []const u8 }{
    .{ "v.patch_embd.", "patch_embed.proj." },
    .{ "v.position_embd.weight", "pos_embed.weight" },
    .{ "v.post_ln.", "post_layernorm." },
    .{ "mm.0.", "merger.linear_fc1." },
    .{ "mm.0.", "merger.mlp.0." },
    .{ "mm.2.", "merger.linear_fc2." },
    .{ "mm.2.", "merger.mlp.2." },
    .{ "mm.norm.", "merger.norm." },
    .{ "mm.norm.", "merger.ln_q." },
};

const qwen38_mtp_nextn_map = [_]struct { []const u8, []const u8 }{
    .{ "eh_proj", "mtp.fc.weight" },
    .{ "eh_proj.weight", "mtp.fc.weight" },
    .{ "enorm", "mtp.pre_fc_norm_embedding.weight" },
    .{ "enorm.weight", "mtp.pre_fc_norm_embedding.weight" },
    .{ "hnorm", "mtp.pre_fc_norm_hidden.weight" },
    .{ "hnorm.weight", "mtp.pre_fc_norm_hidden.weight" },
    .{ "shared_head_norm", "mtp.norm.weight" },
    .{ "shared_head_norm.weight", "mtp.norm.weight" },
};

fn parseDecimalPrefix(s: []const u8) ?struct { val: u32, rest: []const u8 } {
    const end = std.mem.findNone(u8, s, "0123456789") orelse s.len;
    if (end == 0) return null;
    const v = std.fmt.parseUnsigned(u32, s[0..end], 10) catch return null;
    return .{ .val = v, .rest = s[end..] };
}

/// Map Agave GGUF-style names onto HuggingFace Qwen3.8 tensor names.
/// `idx` walks alternate prefixes / component spellings; returns null when exhausted.
fn qwen38HfAliasAt(name: []const u8, n_layers: u32, idx: usize, buf: *[name_buf_size]u8) ?[]const u8 {
    if (qwen38VisionAliasAt(name, idx, buf)) |a| return a;
    if (n_layers > 0) {
        if (qwen38MtpAliasAt(name, n_layers, idx, buf)) |a| return a;
    }
    return null;
}

fn qwen38VisionAliasAt(name: []const u8, idx: usize, buf: *[name_buf_size]u8) ?[]const u8 {
    if (std.mem.startsWith(u8, name, "v.blk.")) {
        const rest = name["v.blk.".len..];
        const parsed = parseDecimalPrefix(rest) orelse return null;
        if (parsed.rest.len == 0 or parsed.rest[0] != '.') return null;
        const suffix = parsed.rest[1..];
        const dot = std.mem.findScalar(u8, suffix, '.') orelse return null;
        const component = suffix[0..dot];
        const attr = suffix[dot + 1 ..];
        var match_i: usize = 0;
        for (qwen38_vision_block_map) |m| {
            if (!std.mem.eql(u8, component, m[0])) continue;
            for (qwen38_vision_prefixes) |pfx| {
                if (match_i == idx) {
                    return std.mem.print(buf, "{s}blocks.{d}.{s}.{s}", .{ pfx, parsed.val, m[1], attr }) catch null;
                }
                match_i += 1;
            }
        }
        return null;
    }

    var match_i: usize = 0;
    for (qwen38_vision_top_map) |m| {
        if (!std.mem.startsWith(u8, name, m[0])) continue;
        const attr = name[m[0].len..];
        for (qwen38_vision_prefixes) |pfx| {
            if (match_i == idx) {
                return std.mem.print(buf, "{s}{s}{s}", .{ pfx, m[1], attr }) catch null;
            }
            match_i += 1;
        }
    }
    return null;
}

fn qwen38MtpAliasAt(name: []const u8, n_layers: u32, idx: usize, buf: *[name_buf_size]u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, name, "blk.")) return null;
    const rest = name["blk.".len..];
    const parsed = parseDecimalPrefix(rest) orelse return null;
    if (parsed.val < n_layers) return null;
    if (parsed.rest.len == 0 or parsed.rest[0] != '.') return null;
    const suffix = parsed.rest[1..];
    const depth = parsed.val - n_layers;

    if (std.mem.startsWith(u8, suffix, "nextn.")) {
        if (idx != 0) return null;
        const nextn_rest = suffix["nextn.".len..];
        for (qwen38_mtp_nextn_map) |m| {
            if (std.mem.eql(u8, nextn_rest, m[0])) return m[1];
        }
        return null;
    }

    const dot = std.mem.findScalar(u8, suffix, '.');
    const component = if (dot) |d| suffix[0..d] else suffix;
    const attr = if (dot) |d| suffix[d + 1 ..] else "";
    var match_i: usize = 0;
    for (gguf_hf_layer_map) |m| {
        if (!std.mem.eql(u8, component, m[0])) continue;
        if (match_i == idx) {
            if (attr.len == 0) {
                return std.mem.print(buf, "mtp.layers.{d}.{s}", .{ depth, m[1] }) catch null;
            }
            return std.mem.print(buf, "mtp.layers.{d}.{s}.{s}", .{ depth, m[1], attr }) catch null;
        }
        match_i += 1;
    }
    return null;
}

// ── GGUF metadata key → HuggingFace config.json key translation ───────────────

/// Map from GGUF-style suffix (after stripping arch prefix) to HF config.json key.
const gguf_hf_meta_map = [_]struct { []const u8, []const u8 }{
    .{ "block_count", "num_hidden_layers" },
    .{ "embedding_length", "hidden_size" },
    .{ "attention.head_count", "num_attention_heads" },
    .{ "attention.head_count_kv", "num_key_value_heads" },
    .{ "attention.key_length", "head_dim" },
    .{ "feed_forward_length", "intermediate_size" },
    .{ "context_length", "max_position_embeddings" },
    .{ "rope.freq_base", "rope_theta" },
    .{ "attention.layer_norm_rms_epsilon", "rms_norm_eps" },
    // MoE configuration
    .{ "expert_count", "num_experts" },
    .{ "expert_count", "n_routed_experts" },
    .{ "expert_used_count", "num_experts_per_tok" },
    .{ "expert_feed_forward_length", "moe_intermediate_size" },
    .{ "expert_shared_feed_forward_length", "shared_expert_intermediate_size" },
    // Qwen3.5 DeltaNet SSM (hybrid linear+full attention)
    .{ "full_attention_interval", "full_attention_interval" },
    .{ "ssm.conv_kernel", "linear_conv_kernel_dim" },
    .{ "ssm.state_size", "linear_key_head_dim" },
    .{ "ssm.group_count", "linear_num_key_heads" },
    .{ "ssm.time_step_rank", "linear_num_value_heads" },
    // Nex-N2-Pro / hybrid full-attention output gating
    .{ "attn_output_gate", "attn_output_gate" },
    .{ "output_gate_type", "output_gate_type" },
    .{ "partial_rotary_factor", "partial_rotary_factor" },
    .{ "vocab_size", "vocab_size" },
    .{ "nextn_predict_layers", "mtp_num_hidden_layers" },
    // DeepSeek V4 specific
    .{ "expert_shared_count", "n_shared_experts" },
    .{ "rope.dimension_count", "qk_rope_head_dim" },
    .{ "hash_layer_count", "num_hash_layers" },
    .{ "attention.layernorm_rms_epsilon", "rms_norm_eps" },
};

/// Metadata keys that can carry the transformer layer count, most direct
/// first. A converted GGUF header stores the arch-prefixed alias.
const layer_count_keys = [_][]const u8{ "num_hidden_layers", "block_count" };

/// Translate a GGUF-style metadata key to HuggingFace config.json key.
/// Handles both arch-prefixed keys ("gemma4.block_count") and bare keys
/// ("general.architecture", "tokenizer.ggml.eos_token_id").
fn ggufKeyToHf(key: []const u8) ?[]const u8 {
    // "general.architecture" → "model_type"
    if (std.mem.eql(u8, key, "general.architecture")) return "model_type";
    // "tokenizer.ggml.eos_token_id" → "eos_token_id"
    if (std.mem.eql(u8, key, "tokenizer.ggml.eos_token_id")) return "eos_token_id";

    // "{arch}.{suffix}" → strip arch prefix and look up suffix.
    // Try all possible dot positions to handle arch names with dots (e.g. "qwen3_5_moe_text").
    {
        var pos: usize = 0;
        while (std.mem.findScalarPos(u8, key, pos, '.')) |dot| {
            const suffix = key[dot + 1 ..];
            for (gguf_hf_meta_map) |mapping| {
                if (std.mem.eql(u8, suffix, mapping[0])) return mapping[1];
            }
            pos = dot + 1;
        }
    }
    return null;
}

/// GGUF metadata key aliases: alternative HF config.json keys for the same concept.
/// When the primary translation from gguf_hf_meta_map fails, try these alternatives.
const gguf_hf_meta_aliases = [_]struct { []const u8, []const u8 }{
    .{ "expert_count", "num_local_experts" },
    .{ "expert_count", "num_experts" },
    // DeepSeek V3/GLM-4 MLA attention dimensions (HF config.json keys)
    .{ "attention.q_lora_rank", "q_lora_rank" },
    .{ "attention.kv_lora_rank", "kv_lora_rank" },
    .{ "attention.key_length_mla", "qk_nope_head_dim" },
    .{ "attention.rope_key_length", "qk_rope_head_dim" },
    .{ "attention.value_length_mla", "v_head_dim" },
    // DeepSeek V4 specific config.json keys
    .{ "attention.output_group_count", "o_groups" },
    .{ "attention.output_lora_rank", "o_lora_rank" },
    .{ "attention.index_head_dim", "index_head_dim" },
    .{ "attention.index_n_heads", "index_n_heads" },
    .{ "attention.index_topk", "index_topk" },
    .{ "attention.compress_rope_freq_base", "compress_rope_theta" },
    .{ "expert_weights_scale", "routed_scaling_factor" },
};

/// Try all possible GGUF→HF translations for a metadata key, including aliases.
/// Returns the first matching MetaValue from the config map, or null.
fn lookupMetaAllTranslations(config_meta: *const std.StringHashMap(MetaValue), key: []const u8) ?MetaValue {
    // Primary translation
    if (ggufKeyToHf(key)) |hf_key| {
        if (config_meta.get(hf_key)) |v| return v;
    }
    // Try aliases: extract GGUF suffix at each dot position
    {
        var pos2: usize = 0;
        while (std.mem.findScalarPos(u8, key, pos2, '.')) |dot| {
            const suffix = key[dot + 1 ..];
            for (gguf_hf_meta_aliases) |alias| {
                if (std.mem.eql(u8, suffix, alias[0])) {
                    if (config_meta.get(alias[1])) |v| return v;
                }
            }
            pos2 = dot + 1;
        }
    }
    return null;
}

// ── Compressed-tensors NVFP4 expert fusion ──────────────────────────────────

/// Maximum supported expert count for NVFP4 fusion scan.
const max_nvfp4_experts: usize = 1024;
/// Buffer size for composing per-expert tensor names during fusion scan.
const fusion_name_buf_size: usize = 256;

/// DS4 Flash 0731 fusion sanity bounds on config values and tensor dims.
const max_ds4_experts: u32 = 8192;
const max_ds4_layers: u32 = 512;
/// Largest routed-expert weight dimension accepted for repacking.
const max_ds4_expert_dim: u64 = 1 << 20;
/// Largest fp8 attention/shared-expert dimension accepted for dequant.
const max_ds4_fp8_dim: u64 = 1 << 22;
/// DS4 fp8 scale block edge: one E8M0 scale per 128x128 weight block.
const ds4_fp8_block_size: usize = 128;

/// Compressed-tensors projection types to scan for per-expert NVFP4 tensors.
const ct_projections = [_]struct { hf: []const u8, gguf_weight: []const u8, gguf_scales: []const u8 }{
    .{ .hf = "gate_proj", .gguf_weight = "ffn_gate_exps.weight", .gguf_scales = "ffn_gate_exps.scales" },
    .{ .hf = "up_proj", .gguf_weight = "ffn_up_exps.weight", .gguf_scales = "ffn_up_exps.scales" },
    .{ .hf = "down_proj", .gguf_weight = "ffn_down_exps.weight", .gguf_scales = "ffn_down_exps.scales" },
};

/// Shared expert projection types, same pattern but no expert index.
const ct_shared_projections = [_]struct { hf: []const u8, gguf_weight: []const u8, gguf_scales: []const u8 }{
    .{ .hf = "gate_proj", .gguf_weight = "ffn_gate_shexp.weight", .gguf_scales = "ffn_gate_shexp.scales" },
    .{ .hf = "up_proj", .gguf_weight = "ffn_up_shexp.weight", .gguf_scales = "ffn_up_shexp.scales" },
    .{ .hf = "down_proj", .gguf_weight = "ffn_down_shexp.weight", .gguf_scales = "ffn_down_shexp.scales" },
};

/// Detect compressed-tensors NVFP4 per-expert tensor patterns and create
/// synthetic GGUF-named fused entries that the model code can look up.
///
/// The compressed-tensors format stores each expert as separate tensors:
///   layers.{l}.mlp.experts.{i}.{proj}.weight_packed  , U8 [out, in/2]
///   layers.{l}.mlp.experts.{i}.{proj}.weight_scale    , F8_E4M3 [out, in/16]
///   layers.{l}.mlp.experts.{i}.{proj}.weight_global_scale, F32 [1]
///
/// This function creates synthetic fused entries:
///   blk.{l}.ffn_{proj}_exps.weight, nvfp4 dtype, pointing to expert 0's weight_packed
///   blk.{l}.ffn_{proj}_exps.scales, fp8_e4m3, pointing to expert 0's weight_scale
///
/// Expert stride is embedded in dims as [out, in/2, n_experts] so
/// expertWeightStride() computes per-expert = dims[0]*dims[1] bytes.
///
/// Additionally handles shared expert tensors and stores global_scale values
/// as f32 tensors accessible via blk.{l}.ffn_{proj}_exps.global_scale.
fn fuseNvfp4Experts(
    allocator: Allocator,
    tensors: *std.StringHashMap(TensorEntry),
    fused: *std.StringHashMap(TensorEntry),
    repacked_f32: *std.ArrayList([]f32),
    repacked_u8: *std.ArrayList([]align(std.heap.page_size_min) u8),
    shard_data: []ShardInfo,
    config_meta: *std.StringHashMap(MetaValue),
    owned: *std.ArrayList([]u8),
) !void {
    // Determine number of layers from config metadata.
    const n_layers: u32 = blk: {
        if (config_meta.get("num_hidden_layers")) |v| {
            switch (v) {
                .uint => |u| break :blk if (u <= std.math.maxInt(u32)) @intCast(u) else return,
                .float => |f| break :blk metaFloatAsU32(f) orelse return,
                else => return,
            }
        }
        return; // Can't determine layer count
    };

    // Detect compressed-tensors NVFP4 by probing for weight_packed tensors.
    // Try expert (MoE) and dense (non-MoE) tensor patterns with all prefixes.
    const prefix = for (hf_prefixes) |pfx| {
        var probe_buf: [fusion_name_buf_size]u8 = undefined;
        // MoE: experts.0.gate_proj.weight_packed
        if (std.mem.print(&probe_buf, "{s}layers.0.mlp.experts.0.gate_proj.weight_packed", .{pfx}) catch null) |name| {
            if (tensors.contains(name)) break pfx;
        }
        // Dense: gate_proj.weight_packed (no expert index)
        if (std.mem.print(&probe_buf, "{s}layers.0.mlp.gate_proj.weight_packed", .{pfx}) catch null) |name| {
            if (tensors.contains(name)) break pfx;
        }
        // Dense attention: self_attn.q_proj.weight_packed
        if (std.mem.print(&probe_buf, "{s}layers.0.self_attn.q_proj.weight_packed", .{pfx}) catch null) |name| {
            if (tensors.contains(name)) break pfx;
        }
    } else return;

    std.log.info("[st] detected compressed-tensors NVFP4 format, fusing tensors", .{});

    // Determine expert count from config (0 = dense model, no MoE).
    const n_experts: u32 = blk: {
        inline for (.{ "n_routed_experts", "num_local_experts", "num_experts" }) |key| {
            if (config_meta.get(key)) |v| {
                switch (v) {
                    .uint => |u| break :blk if (u <= std.math.maxInt(u32)) @intCast(u) else 0,
                    .float => |fv| break :blk metaFloatAsU32(fv) orelse 0,
                    else => {},
                }
            }
        }
        break :blk 0; // Dense model (no experts)
    };

    // Process each layer.
    for (0..n_layers) |li| {
        // MoE expert projections (gate/up/down per expert)
        if (n_experts > 0 and n_experts <= max_nvfp4_experts) {
            for (ct_projections) |proj| {
                try fuseOneProjection(allocator, tensors, fused, repacked_f32, repacked_u8, shard_data, owned, prefix, @intCast(li), n_experts, proj.hf, proj.gguf_weight, proj.gguf_scales, true);
            }
            for (ct_shared_projections) |proj| {
                try fuseSharedExpertProjection(allocator, tensors, fused, owned, prefix, @intCast(li), proj.hf, proj.gguf_weight, proj.gguf_scales);
            }
        }

        // Dense MLP projections (non-MoE gate/up/down)
        const ct_dense_mlp = [_]struct { hf: []const u8, gguf: []const u8 }{
            .{ .hf = "mlp.gate_proj", .gguf = "ffn_gate" },
            .{ .hf = "mlp.up_proj", .gguf = "ffn_up" },
            .{ .hf = "mlp.down_proj", .gguf = "ffn_down" },
        };
        for (ct_dense_mlp) |proj| {
            try fuseSingleNvfp4Tensor(allocator, tensors, fused, owned, prefix, @intCast(li), proj.hf, proj.gguf);
        }

        // Attention projections
        const ct_attn_projs = [_]struct { hf: []const u8, gguf: []const u8 }{
            .{ .hf = "self_attn.q_proj", .gguf = "attn_q" },
            .{ .hf = "self_attn.k_proj", .gguf = "attn_k" },
            .{ .hf = "self_attn.v_proj", .gguf = "attn_v" },
            .{ .hf = "self_attn.o_proj", .gguf = "attn_output" },
        };
        for (ct_attn_projs) |proj| {
            try fuseSingleNvfp4Tensor(allocator, tensors, fused, owned, prefix, @intCast(li), proj.hf, proj.gguf);
        }

        // DeltaNet projections
        const ct_deltanet_projs = [_]struct { hf: []const u8, gguf: []const u8 }{
            .{ .hf = "linear_attn.in_proj_qkv", .gguf = "attn_qkv" },
            .{ .hf = "linear_attn.in_proj_z", .gguf = "attn_gate" },
            .{ .hf = "linear_attn.in_proj_a", .gguf = "ssm_alpha" },
            .{ .hf = "linear_attn.in_proj_b", .gguf = "ssm_beta" },
            .{ .hf = "linear_attn.out_proj", .gguf = "ssm_out" },
        };
        for (ct_deltanet_projs) |proj| {
            try fuseSingleNvfp4Tensor(allocator, tensors, fused, owned, prefix, @intCast(li), proj.hf, proj.gguf);
        }
    }
}

/// Fuse a single NVFP4 compressed-tensors weight+scale into a GGUF-named entry.
/// Used for non-expert tensors (attention projections, DeltaNet projections).
fn fuseSingleNvfp4Tensor(
    allocator: Allocator,
    tensors: *std.StringHashMap(TensorEntry),
    fused: *std.StringHashMap(TensorEntry),
    owned: *std.ArrayList([]u8),
    prefix: []const u8,
    layer: u32,
    hf_name: []const u8,
    gguf_component: []const u8,
) !void {
    var name_buf: [fusion_name_buf_size]u8 = undefined;
    var s_buf: [fusion_name_buf_size]u8 = undefined;

    const w_name = std.mem.print(&name_buf, "{s}layers.{d}.{s}.weight_packed", .{ prefix, layer, hf_name }) catch return;
    const w_entry = tensors.get(w_name) orelse return;

    const s_name = std.mem.print(&s_buf, "{s}layers.{d}.{s}.weight_scale", .{ prefix, layer, hf_name }) catch return;
    const s_entry = tensors.get(s_name) orelse return;

    const w_rows = if (w_entry.n_dims >= 1) w_entry.dims[0] else return;
    const w_cols = if (w_entry.n_dims >= 2) w_entry.dims[1] else return;
    const s_rows = if (s_entry.n_dims >= 1) s_entry.dims[0] else return;
    const s_cols = if (s_entry.n_dims >= 2) s_entry.dims[1] else return;

    // Create GGUF weight entry: blk.{l}.{component}.weight
    var gguf_w_buf: [fusion_name_buf_size]u8 = undefined;
    const gguf_w = std.mem.print(&gguf_w_buf, "blk.{d}.{s}.weight", .{ layer, gguf_component }) catch return;
    const owned_w = try dupeString(allocator, owned, gguf_w);
    try fused.put(owned_w, TensorEntry{
        .shard_idx = w_entry.shard_idx,
        .data_start = w_entry.data_start,
        .data_end = w_entry.data_end,
        .dtype = .nvfp4,
        .n_dims = 2,
        .dims = .{ w_rows, w_cols, 0, 0 },
    });

    // Create GGUF scale entry: blk.{l}.{component}.scales
    var gguf_s_buf: [fusion_name_buf_size]u8 = undefined;
    const gguf_s = std.mem.print(&gguf_s_buf, "blk.{d}.{s}.scales", .{ layer, gguf_component }) catch return;
    const owned_s = try dupeString(allocator, owned, gguf_s);
    try fused.put(owned_s, TensorEntry{
        .shard_idx = s_entry.shard_idx,
        .data_start = s_entry.data_start,
        .data_end = s_entry.data_end,
        .dtype = .fp8_e4m3,
        .n_dims = 2,
        .dims = .{ s_rows, s_cols, 0, 0 },
    });

    // Create GGUF global_scale entry: blk.{l}.{component}.global_scale
    var gs_buf2: [fusion_name_buf_size]u8 = undefined;
    const gs_name = std.mem.print(&gs_buf2, "{s}layers.{d}.{s}.weight_global_scale", .{ prefix, layer, hf_name }) catch return;
    if (tensors.get(gs_name)) |gs_entry| {
        var gguf_gs_buf2: [fusion_name_buf_size]u8 = undefined;
        const gguf_gs = std.mem.print(&gguf_gs_buf2, "blk.{d}.{s}.global_scale", .{ layer, gguf_component }) catch return;
        const owned_gs = try dupeString(allocator, owned, gguf_gs);
        try fused.put(owned_gs, gs_entry);
    }
    // Create GGUF input_scale entry: blk.{l}.{component}.input_scale
    var is_buf: [fusion_name_buf_size]u8 = undefined;
    const is_name = std.mem.print(&is_buf, "{s}layers.{d}.{s}.input_global_scale", .{ prefix, layer, hf_name }) catch return;
    if (tensors.get(is_name)) |is_entry| {
        var gguf_is_buf: [fusion_name_buf_size]u8 = undefined;
        const gguf_is = std.mem.print(&gguf_is_buf, "blk.{d}.{s}.input_scale", .{ layer, gguf_component }) catch return;
        const owned_is = try dupeString(allocator, owned, gguf_is);
        try fused.put(owned_is, is_entry);
    }
}

/// Fuse one projection (e.g., gate_proj) across all experts for a single layer.
/// Creates synthetic GGUF-named weight and scale entries.
fn fuseOneProjection(
    allocator: Allocator,
    tensors: *std.StringHashMap(TensorEntry),
    fused: *std.StringHashMap(TensorEntry),
    repacked_f32: *std.ArrayList([]f32),
    repacked_u8_list: *std.ArrayList([]align(std.heap.page_size_min) u8),
    shard_data: []ShardInfo,
    owned: *std.ArrayList([]u8),
    prefix: []const u8,
    layer: u32,
    n_experts: u32,
    hf_proj: []const u8,
    gguf_weight_name: []const u8,
    gguf_scales_name: []const u8,
    create_global_scale: bool,
) !void {
    var name_buf: [fusion_name_buf_size]u8 = undefined;

    // Look up expert 0 weight_packed tensor.
    const e0_weight_name = std.mem.print(&name_buf, "{s}layers.{d}.mlp.experts.0.{s}.weight_packed", .{ prefix, layer, hf_proj }) catch return;
    const e0_w = tensors.get(e0_weight_name) orelse return;

    // Look up expert 0 weight_scale tensor.
    var s_buf: [fusion_name_buf_size]u8 = undefined;
    const e0_scale_name = std.mem.print(&s_buf, "{s}layers.{d}.mlp.experts.0.{s}.weight_scale", .{ prefix, layer, hf_proj }) catch return;
    const e0_s = tensors.get(e0_scale_name) orelse return;

    // Compute per-expert byte sizes (checked to prevent overflow from crafted shapes).
    // weight_packed: [out, in/2] U8 bytes → total = out * in/2
    const w_rows = if (e0_w.n_dims >= 1) e0_w.dims[0] else return;
    const w_cols = if (e0_w.n_dims >= 2) e0_w.dims[1] else return;
    const w_bytes: usize = std.math.mul(usize, @intCast(w_rows), @intCast(w_cols)) catch return;

    // weight_scale: [out, in/16] FP8 bytes → total = out * in/16
    const s_rows = if (e0_s.n_dims >= 1) e0_s.dims[0] else return;
    const s_cols = if (e0_s.n_dims >= 2) e0_s.dims[1] else return;
    const s_bytes: usize = std.math.mul(usize, @intCast(s_rows), @intCast(s_cols)) catch return;

    // Verify all experts are contiguous in memory (same shard, sequential offsets).
    var contiguous = true;
    var en_buf: [fusion_name_buf_size]u8 = undefined;
    var sn_buf: [fusion_name_buf_size]u8 = undefined;
    for (1..n_experts) |ei| {
        const ei_w_name = std.mem.print(&en_buf, "{s}layers.{d}.mlp.experts.{d}.{s}.weight_packed", .{ prefix, layer, ei, hf_proj }) catch {
            contiguous = false;
            break;
        };
        const ei_w = tensors.get(ei_w_name) orelse {
            contiguous = false;
            break;
        };
        // Check same shard and expected offset (checked arithmetic to prevent wrap).
        const ei_w_expected = std.math.mul(usize, ei, w_bytes) catch {
            contiguous = false;
            break;
        };
        if (ei_w.shard_idx != e0_w.shard_idx or
            ei_w.data_start != e0_w.data_start + ei_w_expected)
        {
            contiguous = false;
            break;
        }
        // Also verify scales are contiguous.
        const ei_s_name = std.mem.print(&sn_buf, "{s}layers.{d}.mlp.experts.{d}.{s}.weight_scale", .{ prefix, layer, ei, hf_proj }) catch {
            contiguous = false;
            break;
        };
        const ei_s = tensors.get(ei_s_name) orelse {
            contiguous = false;
            break;
        };
        const ei_s_expected = std.math.mul(usize, ei, s_bytes) catch {
            contiguous = false;
            break;
        };
        if (ei_s.shard_idx != e0_s.shard_idx or
            ei_s.data_start != e0_s.data_start + ei_s_expected)
        {
            contiguous = false;
            break;
        }
    }

    // Experts are typically NOT contiguous in SafeTensors (interleaved with scale tensors).
    // We still create synthetic fused entries regardless, the model accesses individual
    // experts via stride, and each expert's data is at the correct shard offset.
    // For non-contiguous layouts, we store expert 0's start and the actual per-expert
    // stride as dims[0]*dims[1]. The model's expertWeightStride() returns the stride,
    // and expert_data = base + expert_idx * stride. For this to work, all experts must
    // be in the same shard with matching sizes (but not necessarily contiguous offsets).
    //
    // If non-contiguous, we allocate a repacked buffer and copy all experts contiguously.

    if (!contiguous) {
        // Experts are non-contiguous in the SafeTensors file. Allocate contiguous
        // buffers and copy each expert's data sequentially.
        const total_w = std.math.mul(usize, @as(usize, n_experts), w_bytes) catch return error.Overflow;
        const total_s = std.math.mul(usize, @as(usize, n_experts), s_bytes) catch return error.Overflow;
        // Use page_allocator for GPU compatibility (Metal newBufferWithBytesNoCopy
        // requires page-aligned pointers).
        const pa = std.heap.page_allocator;
        const repacked_w = try pa.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), total_w);
        {
            errdefer pa.free(repacked_w);
            try repacked_u8_list.append(allocator, repacked_w);
        }
        const repacked_s = try pa.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), total_s);
        {
            errdefer pa.free(repacked_s);
            try repacked_u8_list.append(allocator, repacked_s);
        }

        // Every expert must be present, sized like expert 0, and inside its
        // shard: a gap would run as zero weights, a smaller expert would pull
        // in the next tensor's bytes. Fail the fusion instead.
        for (0..n_experts) |ei| {
            const ei_w_name2 = std.mem.print(&en_buf, "{s}layers.{d}.mlp.experts.{d}.{s}.weight_packed", .{ prefix, layer, ei, hf_proj }) catch return error.InvalidSafeTensors;
            const ei_w2 = tensors.get(ei_w_name2) orelse return error.InvalidSafeTensors;
            if (ei_w2.data_end - ei_w2.data_start != w_bytes) return error.InvalidSafeTensors;
            const w_src = shardSpan(shard_data, ei_w2, w_bytes) orelse return error.InvalidSafeTensors;
            @memcpy(repacked_w[ei * w_bytes ..][0..w_bytes], w_src[0..w_bytes]);

            const ei_s_name2 = std.mem.print(&sn_buf, "{s}layers.{d}.mlp.experts.{d}.{s}.weight_scale", .{ prefix, layer, ei, hf_proj }) catch return error.InvalidSafeTensors;
            const ei_s2 = tensors.get(ei_s_name2) orelse return error.InvalidSafeTensors;
            if (ei_s2.data_end - ei_s2.data_start != s_bytes) return error.InvalidSafeTensors;
            const s_src = shardSpan(shard_data, ei_s2, s_bytes) orelse return error.InvalidSafeTensors;
            @memcpy(repacked_s[ei * s_bytes ..][0..s_bytes], s_src[0..s_bytes]);
        }

        // Create synthetic GGUF entries pointing to repacked buffers
        var gguf_w_buf2: [fusion_name_buf_size]u8 = undefined;
        const gguf_w_name2 = std.mem.print(&gguf_w_buf2, "blk.{d}.{s}", .{ layer, gguf_weight_name }) catch return;
        const owned_w_name2 = try dupeString(allocator, owned, gguf_w_name2);
        // Store as a special shard_idx that signals "use repacked data"
        // We add a new shard entry with the repacked buffer
        // Actually: we can't add shards dynamically. Instead, create a TensorEntry
        // with data_start pointing into the repacked buffer via pointer arithmetic.
        // The entryToInfo function resolves: shard.data.ptr + shard.tensor_base + entry.data_start
        // For repacked: we need shard.data = repacked_w, tensor_base = 0, data_start = 0.
        // But we can't add new ShardInfo entries (shard_data is fixed-size).
        //
        // Workaround: store the repacked pointer directly as data_start (abs ptr encoded).
        // This requires a special dtype flag or shard_idx sentinel.
        // Simplest: use shard_idx = max_shard_count as sentinel for "repacked" entries,
        // and store the repacked pointer in data_start/data_end as usize.
        try fused.put(owned_w_name2, TensorEntry{
            .shard_idx = max_shard_count, // sentinel: repacked data
            .data_start = @intFromPtr(repacked_w.ptr),
            .data_end = std.math.add(usize, @intFromPtr(repacked_w.ptr), total_w) catch return,
            .dtype = .nvfp4,
            .n_dims = 3,
            .dims = .{ w_rows, w_cols, n_experts, 0 },
        });

        var gguf_s_buf2: [fusion_name_buf_size]u8 = undefined;
        const gguf_s_name2 = std.mem.print(&gguf_s_buf2, "blk.{d}.{s}", .{ layer, gguf_scales_name }) catch return;
        const owned_s_name2 = try dupeString(allocator, owned, gguf_s_name2);
        try fused.put(owned_s_name2, TensorEntry{
            .shard_idx = max_shard_count,
            .data_start = @intFromPtr(repacked_s.ptr),
            .data_end = std.math.add(usize, @intFromPtr(repacked_s.ptr), total_s) catch return,
            .dtype = .fp8_e4m3,
            .n_dims = 3,
            .dims = .{ s_rows, s_cols, n_experts, 0 },
        });

        // Also repack global_scale for non-contiguous experts
        if (create_global_scale) {
            const gs_array2 = try allocator.alloc(f32, n_experts);
            repacked_f32.append(allocator, gs_array2) catch |err| {
                allocator.free(gs_array2);
                return err;
            };
            var gs_buf3: [fusion_name_buf_size]u8 = undefined;
            for (0..n_experts) |gi| {
                const gi_gs = std.mem.print(&gs_buf3, "{s}layers.{d}.mlp.experts.{d}.{s}.weight_global_scale", .{ prefix, layer, gi, hf_proj }) catch {
                    gs_array2[gi] = 1.0;
                    continue;
                };
                if (tensors.get(gi_gs)) |gs_e| {
                    if (gs_e.shard_idx < shard_data.len and shard_data[gs_e.shard_idx].data.len > 0) {
                        const sh = shard_data[gs_e.shard_idx];
                        const a = std.math.add(usize, sh.tensor_base, gs_e.data_start) catch continue;
                        if (std.math.add(usize, a, 4) catch sh.data.len + 1 <= sh.data.len) {
                            gs_array2[gi] = @bitCast(std.mem.readInt(u32, sh.data[a..][0..4], .little));
                            continue;
                        }
                    }
                }
                gs_array2[gi] = 1.0;
            }
            var gguf_gs3: [fusion_name_buf_size]u8 = undefined;
            const bn = gguf_weight_name[0 .. gguf_weight_name.len - ".weight".len];
            const gsn = std.mem.print(&gguf_gs3, "blk.{d}.{s}.global_scale", .{ layer, bn }) catch return;
            const owned_gsn = try dupeString(allocator, owned, gsn);
            const gs_end = std.math.add(usize, @intFromPtr(gs_array2.ptr), std.math.mul(usize, n_experts, @sizeOf(f32)) catch return) catch return;
            try fused.put(owned_gsn, TensorEntry{ .shard_idx = max_shard_count, .data_start = @intFromPtr(gs_array2.ptr), .data_end = gs_end, .dtype = .f32, .n_dims = 1, .dims = .{ n_experts, 0, 0, 0 } });

            // Also repack input_global_scale
            const is_array = try allocator.alloc(f32, n_experts);
            repacked_f32.append(allocator, is_array) catch |err| {
                allocator.free(is_array);
                return err;
            };
            var is_buf3: [fusion_name_buf_size]u8 = undefined;
            for (0..n_experts) |gi| {
                const gi_is = std.mem.print(&is_buf3, "{s}layers.{d}.mlp.experts.{d}.{s}.input_global_scale", .{ prefix, layer, gi, hf_proj }) catch {
                    is_array[gi] = 1.0;
                    continue;
                };
                if (tensors.get(gi_is)) |is_e| {
                    if (is_e.shard_idx < shard_data.len and shard_data[is_e.shard_idx].data.len > 0) {
                        const sh2 = shard_data[is_e.shard_idx];
                        const a2 = std.math.add(usize, sh2.tensor_base, is_e.data_start) catch continue;
                        if (std.math.add(usize, a2, 4) catch sh2.data.len + 1 <= sh2.data.len) {
                            is_array[gi] = @bitCast(std.mem.readInt(u32, sh2.data[a2..][0..4], .little));
                            continue;
                        }
                    }
                }
                is_array[gi] = 1.0;
            }
            var gguf_is3: [fusion_name_buf_size]u8 = undefined;
            const isn = std.mem.print(&gguf_is3, "blk.{d}.{s}.input_scale", .{ layer, bn }) catch return;
            const owned_isn = try dupeString(allocator, owned, isn);
            const is_end = std.math.add(usize, @intFromPtr(is_array.ptr), std.math.mul(usize, n_experts, @sizeOf(f32)) catch return) catch return;
            try fused.put(owned_isn, TensorEntry{ .shard_idx = max_shard_count, .data_start = @intFromPtr(is_array.ptr), .data_end = is_end, .dtype = .f32, .n_dims = 1, .dims = .{ n_experts, 0, 0, 0 } });
        }
        return;
    }

    // Create synthetic GGUF-named weight entry: blk.{l}.ffn_{proj}_exps.weight
    // dtype = .nvfp4, dims = [out, in/2, n_experts] (expertWeightStride uses dims[0]*dims[1])
    var gguf_w_buf: [fusion_name_buf_size]u8 = undefined;
    const gguf_w_name = std.mem.print(&gguf_w_buf, "blk.{d}.{s}", .{ layer, gguf_weight_name }) catch return;
    const owned_w_name = try dupeString(allocator, owned, gguf_w_name);
    try fused.put(owned_w_name, TensorEntry{
        .shard_idx = e0_w.shard_idx,
        .data_start = e0_w.data_start,
        .data_end = std.math.add(usize, e0_w.data_start, std.math.mul(usize, @as(usize, n_experts), w_bytes) catch return) catch return,
        .dtype = .nvfp4,
        .n_dims = 3,
        .dims = .{ w_rows, w_cols, n_experts, 0 },
    });

    // Create synthetic GGUF-named scale entry: blk.{l}.ffn_{proj}_exps.scales
    // dtype = .fp8_e4m3, dims = [out, in/16, n_experts]
    var gguf_s_buf: [fusion_name_buf_size]u8 = undefined;
    const gguf_s_name = std.mem.print(&gguf_s_buf, "blk.{d}.{s}", .{ layer, gguf_scales_name }) catch return;
    const owned_s_name = try dupeString(allocator, owned, gguf_s_name);
    try fused.put(owned_s_name, TensorEntry{
        .shard_idx = e0_s.shard_idx,
        .data_start = e0_s.data_start,
        .data_end = std.math.add(usize, e0_s.data_start, std.math.mul(usize, @as(usize, n_experts), s_bytes) catch return) catch return,
        .dtype = .fp8_e4m3,
        .n_dims = 3,
        .dims = .{ s_rows, s_cols, n_experts, 0 },
    });

    // Create synthetic global_scale entry: blk.{l}.ffn_{proj}_exps.global_scale
    if (create_global_scale) {
        const gs_array = try allocator.alloc(f32, n_experts);
        repacked_f32.append(allocator, gs_array) catch |err| {
            allocator.free(gs_array);
            return err;
        };
        var gs_name_buf2: [fusion_name_buf_size]u8 = undefined;
        for (0..n_experts) |gi| {
            const gi_gs_name = std.mem.print(&gs_name_buf2, "{s}layers.{d}.mlp.experts.{d}.{s}.weight_global_scale", .{ prefix, layer, gi, hf_proj }) catch {
                gs_array[gi] = 1.0;
                continue;
            };
            if (tensors.get(gi_gs_name)) |gs_entry| {
                if (gs_entry.shard_idx < shard_data.len and shard_data[gs_entry.shard_idx].data.len > 0) {
                    const shard = shard_data[gs_entry.shard_idx];
                    const abs = std.math.add(usize, shard.tensor_base, gs_entry.data_start) catch {
                        gs_array[gi] = 1.0;
                        continue;
                    };
                    if (std.math.add(usize, abs, 4) catch shard.data.len + 1 <= shard.data.len) {
                        gs_array[gi] = @bitCast(std.mem.readInt(u32, shard.data[abs..][0..4], .little));
                        continue;
                    }
                }
            }
            gs_array[gi] = 1.0;
        }

        // Also repack input_global_scale (contiguous path)
        const is_array = try allocator.alloc(f32, n_experts);
        repacked_f32.append(allocator, is_array) catch |err| {
            allocator.free(is_array);
            return err;
        };
        var is_buf_c: [fusion_name_buf_size]u8 = undefined;
        for (0..n_experts) |gi| {
            const gi_is = std.mem.print(&is_buf_c, "{s}layers.{d}.mlp.experts.{d}.{s}.input_global_scale", .{ prefix, layer, gi, hf_proj }) catch {
                is_array[gi] = 1.0;
                continue;
            };
            if (tensors.get(gi_is)) |is_e| {
                if (is_e.shard_idx < shard_data.len and shard_data[is_e.shard_idx].data.len > 0) {
                    const sh2 = shard_data[is_e.shard_idx];
                    const a2 = std.math.add(usize, sh2.tensor_base, is_e.data_start) catch {
                        is_array[gi] = 1.0;
                        continue;
                    };
                    if (std.math.add(usize, a2, 4) catch sh2.data.len + 1 <= sh2.data.len) {
                        is_array[gi] = @bitCast(std.mem.readInt(u32, sh2.data[a2..][0..4], .little));
                        continue;
                    }
                }
            }
            is_array[gi] = 1.0;
        }

        var gguf_gs_buf: [fusion_name_buf_size]u8 = undefined;
        const base_name = gguf_weight_name[0 .. gguf_weight_name.len - ".weight".len];
        const gguf_gs_name = std.mem.print(&gguf_gs_buf, "blk.{d}.{s}.global_scale", .{ layer, base_name }) catch return;
        const owned_gs_name = try dupeString(allocator, owned, gguf_gs_name);
        const gs_c_end = std.math.add(usize, @intFromPtr(gs_array.ptr), std.math.mul(usize, n_experts, @sizeOf(f32)) catch return) catch return;
        try fused.put(owned_gs_name, TensorEntry{
            .shard_idx = max_shard_count, // sentinel: repacked data
            .data_start = @intFromPtr(gs_array.ptr),
            .data_end = gs_c_end,
            .dtype = .f32,
            .n_dims = 1,
            .dims = .{ n_experts, 0, 0, 0 },
        });

        var gguf_is_buf: [fusion_name_buf_size]u8 = undefined;
        const isn = std.mem.print(&gguf_is_buf, "blk.{d}.{s}.input_scale", .{ layer, base_name }) catch return;
        const owned_isn = try dupeString(allocator, owned, isn);
        const is_c_end = std.math.add(usize, @intFromPtr(is_array.ptr), std.math.mul(usize, n_experts, @sizeOf(f32)) catch return) catch return;
        try fused.put(owned_isn, TensorEntry{
            .shard_idx = max_shard_count,
            .data_start = @intFromPtr(is_array.ptr),
            .data_end = is_c_end,
            .dtype = .f32,
            .n_dims = 1,
            .dims = .{ n_experts, 0, 0, 0 },
        });
    }
}

/// Fuse shared expert projection (no expert index).
/// Creates GGUF-named weight and scale entries for the shared expert.
fn fuseSharedExpertProjection(
    allocator: Allocator,
    tensors: *std.StringHashMap(TensorEntry),
    fused: *std.StringHashMap(TensorEntry),
    owned: *std.ArrayList([]u8),
    prefix: []const u8,
    layer: u32,
    hf_proj: []const u8,
    gguf_weight_name: []const u8,
    gguf_scales_name: []const u8,
) !void {
    var name_buf: [fusion_name_buf_size]u8 = undefined;

    // Try both "shared_expert" (singular, compressed-tensors) and "shared_experts" (plural, HF default)
    const shared_prefixes = [_][]const u8{ "shared_expert", "shared_experts" };
    for (shared_prefixes) |sp| {
        const w_name = std.mem.print(&name_buf, "{s}layers.{d}.mlp.{s}.{s}.weight_packed", .{ prefix, layer, sp, hf_proj }) catch continue;
        const w_entry = tensors.get(w_name) orelse continue;

        var s_buf: [fusion_name_buf_size]u8 = undefined;
        const s_name = std.mem.print(&s_buf, "{s}layers.{d}.mlp.{s}.{s}.weight_scale", .{ prefix, layer, sp, hf_proj }) catch continue;
        const s_entry = tensors.get(s_name) orelse continue;

        // Create GGUF-named weight entry: blk.{l}.ffn_{proj}_shexp.weight
        // For shared expert (single tensor), use 2D dims [out, in/2] with nvfp4 dtype.
        var gguf_w_buf: [fusion_name_buf_size]u8 = undefined;
        const gguf_w = std.mem.print(&gguf_w_buf, "blk.{d}.{s}", .{ layer, gguf_weight_name }) catch continue;
        const owned_w = try dupeString(allocator, owned, gguf_w);
        try fused.put(owned_w, TensorEntry{
            .shard_idx = w_entry.shard_idx,
            .data_start = w_entry.data_start,
            .data_end = w_entry.data_end,
            .dtype = .nvfp4,
            .n_dims = w_entry.n_dims,
            .dims = w_entry.dims,
        });

        // Create GGUF-named scale entry: blk.{l}.ffn_{proj}_shexp.scales
        var gguf_s_buf: [fusion_name_buf_size]u8 = undefined;
        const gguf_s = std.mem.print(&gguf_s_buf, "blk.{d}.{s}", .{ layer, gguf_scales_name }) catch continue;
        const owned_s = try dupeString(allocator, owned, gguf_s);
        try fused.put(owned_s, TensorEntry{
            .shard_idx = s_entry.shard_idx,
            .data_start = s_entry.data_start,
            .data_end = s_entry.data_end,
            .dtype = .fp8_e4m3,
            .n_dims = s_entry.n_dims,
            .dims = s_entry.dims,
        });

        // Global scale for shared expert
        var gs_buf: [fusion_name_buf_size]u8 = undefined;
        const gs_name = std.mem.print(&gs_buf, "{s}layers.{d}.mlp.{s}.{s}.weight_global_scale", .{ prefix, layer, sp, hf_proj }) catch continue;
        if (tensors.get(gs_name)) |gs_entry| {
            var gguf_gs_buf: [fusion_name_buf_size]u8 = undefined;
            const base = gguf_weight_name[0 .. gguf_weight_name.len - ".weight".len];
            const gguf_gs = std.mem.print(&gguf_gs_buf, "blk.{d}.{s}.global_scale", .{ layer, base }) catch continue;
            const owned_gs = try dupeString(allocator, owned, gguf_gs);
            try fused.put(owned_gs, gs_entry);
        }

        break; // Found matching shared expert
    }
}

// ── DeepSeek-V4-Flash-0731 official-format fusion ───────────────────────────

/// Fuse the official DeepSeek-V4-Flash-0731 checkpoint layout into agave's
/// DS4 tensor convention.
///
/// The official checkpoint stores:
///   - Routed experts: layers.{l}.ffn.experts.{e}.{w1,w2,w3}.weight, FP4
///     E2M1 packed 2 nibbles/byte (safetensors dtype string "I8"), shape
///     [out, in/2], plus .scale (F8_E8M0, [out, in/32], group 32).
///   - Attention + shared experts: layers.{l}.attn.* / ffn.shared_experts.*
///    , F8_E4M3 weights with F8_E8M0 per-128×128-block scales
///     ([out/128, in/128]).
///   - Hyper connections / norms / router / embed / head: F32 / BF16.
///
/// Routed experts are repacked into the u32-packed MXFP4 layout agave's DS4
/// path expects (mlx_q weights + unknown-dtype scales → gemvMxfp4St with
/// gs=32, E8M0). The small fp8 attention/shared-expert tensors are
/// dequantized to bf16 so existing kernels run.
fn fuseDs4Flash0731(
    allocator: Allocator,
    tensors: *std.StringHashMap(TensorEntry),
    fused: *std.StringHashMap(TensorEntry),
    repacked_u8_list: *std.ArrayList([]align(std.heap.page_size_min) u8),
    shard_data: []ShardInfo,
    config_meta: *std.StringHashMap(MetaValue),
    owned: *std.ArrayList([]u8),
) !void {
    // Probe: official DS4 Flash layout has ffn.experts.0.w1.weight.
    if (!tensors.contains("layers.0.ffn.experts.0.w1.weight")) return;
    if (config_meta.get("model_type")) |mt| {
        switch (mt) {
            .string => |s| if (!std.mem.eql(u8, s, "deepseek_v4")) return,
            else => return,
        }
    } else return;

    const n_layers: u32 = blk: {
        if (config_meta.get("num_hidden_layers")) |v| {
            switch (v) {
                .uint => |u| break :blk if (u <= std.math.maxInt(u32)) @intCast(u) else return,
                .float => |f| break :blk metaFloatAsU32(f) orelse return,
                else => return,
            }
        }
        return;
    };
    const n_experts: u32 = blk: {
        if (config_meta.get("n_routed_experts")) |v| {
            switch (v) {
                .uint => |u| break :blk if (u <= std.math.maxInt(u32)) @intCast(u) else return,
                .float => |f| break :blk metaFloatAsU32(f) orelse return,
                else => return,
            }
        }
        return;
    };
    if (n_experts == 0 or n_experts > max_ds4_experts) return;
    if (n_layers == 0 or n_layers > max_ds4_layers) return;

    std.log.info("[st] detected official DeepSeek-V4-Flash-0731 format (fp4 experts, fp8 attention), fusing", .{});

    // SEQUENTIAL readahead for the repack reads: the fp8 attention tensors
    // are scattered across all 48 shards, and cold scattered 4KB faults run
    // at ~22MB/s. With readahead the fuse pulls each shard once (~1GB/s).
    // RANDOM is restored before returning so decode stays demand-paged.
    for (shard_data) |sh| {
        if (sh.data.len > 0) std.posix.madvise(@constCast(sh.data.ptr), sh.data.len, std.posix.system.MADV.SEQUENTIAL) catch {};
    }
    defer {
        for (shard_data) |sh| {
            if (sh.data.len > 0) {
                // RANDOM for decode-time demand paging, and DONTNEED: the
                // SEQUENTIAL readahead above pulled whole shards into RSS
                // (measured ~155GB), which OOMs the 121GB node when the
                // resident copy allocates its 67GB of device chunks.
                std.posix.madvise(@constCast(sh.data.ptr), sh.data.len, std.posix.system.MADV.RANDOM) catch {};
                std.posix.madvise(@constCast(sh.data.ptr), sh.data.len, std.posix.system.MADV.DONTNEED) catch {};
            }
        }
    }

    for (0..n_layers) |li| {
        // Routed experts: w1 → ffn_gate_exps, w3 → ffn_up_exps, w2 → ffn_down_exps
        const routed = [_]struct { hf: []const u8, gguf: []const u8 }{
            .{ .hf = "w1", .gguf = "ffn_gate_exps" },
            .{ .hf = "w3", .gguf = "ffn_up_exps" },
            .{ .hf = "w2", .gguf = "ffn_down_exps" },
        };
        for (routed) |pj| {
            fuseDs4RoutedExperts(allocator, tensors, fused, repacked_u8_list, shard_data, @intCast(li), n_experts, pj.hf, pj.gguf, owned) catch |err| {
                std.log.warn("DS4 Flash fusion: layer {d} {s} experts failed: {}", .{ li, pj.hf, err });
            };
        }

        // Shared experts: w1 → ffn_gate_shexp, w3 → ffn_up_shexp, w2 → ffn_down_shexp
        const shared = [_]struct { hf: []const u8, gguf: []const u8 }{
            .{ .hf = "w1", .gguf = "ffn_gate_shexp" },
            .{ .hf = "w3", .gguf = "ffn_up_shexp" },
            .{ .hf = "w2", .gguf = "ffn_down_shexp" },
        };
        for (shared) |pj| {
            var hf_buf: [fusion_name_buf_size]u8 = undefined;
            const hf_name = std.mem.print(&hf_buf, "layers.{d}.ffn.shared_experts.{s}.weight", .{ li, pj.hf }) catch continue;
            fuseDs4Fp8ToBf16(allocator, tensors, fused, repacked_u8_list, shard_data, @intCast(li), hf_name, "blk.{d}.{s}.weight", pj.gguf, owned) catch |err| {
                std.log.warn("DS4 Flash fusion: layer {d} shared {s} failed: {}", .{ li, pj.hf, err });
            };
        }

        // Attention projections (only present on some layers for compressors).
        const attn = [_]struct { hf: []const u8, gguf: []const u8 }{
            .{ .hf = "attn.wq_a.weight", .gguf = "attn_q_a.weight" },
            .{ .hf = "attn.wq_b.weight", .gguf = "attn_q_b.weight" },
            .{ .hf = "attn.wkv.weight", .gguf = "attn_kv.weight" },
            .{ .hf = "attn.wo_a.weight", .gguf = "attn_output_a.weight" },
            .{ .hf = "attn.wo_b.weight", .gguf = "attn_output_b.weight" },
            .{ .hf = "attn.compressor.wkv.weight", .gguf = "attn_compressor_kv.weight" },
            .{ .hf = "attn.compressor.wgate.weight", .gguf = "attn_compressor_gate.weight" },
            .{ .hf = "attn.indexer.wq_b.weight", .gguf = "attn_indexer_q_b.weight" },
            .{ .hf = "attn.indexer.weights_proj.weight", .gguf = "attn_indexer_proj.weight" },
        };
        for (attn) |a| {
            var hf_buf: [fusion_name_buf_size]u8 = undefined;
            const hf_name = std.mem.print(&hf_buf, "layers.{d}.{s}", .{ li, a.hf }) catch continue;
            fuseDs4Fp8ToBf16(allocator, tensors, fused, repacked_u8_list, shard_data, @intCast(li), hf_name, "blk.{d}.{s}", a.gguf, owned) catch |err| {
                std.log.warn("DS4 Flash fusion: layer {d} attn {s} failed: {}", .{ li, a.hf, err });
            };
        }
    }
}

/// Fuse one routed-expert projection of a layer into a per-expert POINTER
/// TABLE. The official checkpoint stores each expert's FP4-packed weight and
/// E8M0 scale at non-uniform offsets, so direct mmap pointers with a fixed
/// stride are impossible and copying the full 129 GB of experts would exhaust
/// memory. Instead we emit two small tables:
///   blk.{l}.{gguf}.weight , mlx_q, [n_experts, 1] u64 pointers → each
///                            expert's packed weight (byte layout identical to
///                            the u32-packed MXFP4 layout agave expects).
///   blk.{l}.{gguf}.scales , unknown, [n_experts, 1] u64 pointers → each
///                            expert's E8M0 [out, in/32] scale tensor.
/// doGemvExpert dereferences the table for the selected expert. The fp4 group
/// size is 32 for the official DeepSeek-V4-Flash-0731 format.
fn fuseDs4RoutedExperts(
    allocator: Allocator,
    tensors: *std.StringHashMap(TensorEntry),
    fused: *std.StringHashMap(TensorEntry),
    repacked_u8_list: *std.ArrayList([]align(std.heap.page_size_min) u8),
    shard_data: []ShardInfo,
    layer: u32,
    n_experts: u32,
    hf_proj: []const u8,
    gguf_name: []const u8,
    owned: *std.ArrayList([]u8),
) !void {
    var name_buf: [fusion_name_buf_size]u8 = undefined;
    const e0_name = std.mem.print(&name_buf, "layers.{d}.ffn.experts.0.{s}.weight", .{ layer, hf_proj }) catch return;
    const e0 = tensors.get(e0_name) orelse return;

    // Sanity-check the packed weight shape (validate against expert 0).
    if (e0.n_dims < 2) return;
    const w_rows: u64 = e0.dims[0];
    const w_cols: u64 = e0.dims[1];
    if (w_rows == 0 or w_cols == 0 or w_rows > max_ds4_expert_dim or w_cols > max_ds4_expert_dim) return;

    const pa = std.heap.page_allocator;

    // Weight pointer table: [n_experts] u64 mmap addresses.
    const w_tbl = try paAllocZeroed(pa, @as(usize, n_experts) * @sizeOf(u64));
    {
        errdefer pa.free(w_tbl);
        try repacked_u8_list.append(allocator, w_tbl);
    }
    // Scale pointer table.
    const s_tbl = try paAllocZeroed(pa, @as(usize, n_experts) * @sizeOf(u64));
    {
        errdefer pa.free(s_tbl);
        try repacked_u8_list.append(allocator, s_tbl);
    }
    const w_ptrs: [*]u64 = @ptrCast(@alignCast(w_tbl.ptr));
    const s_ptrs: [*]u64 = @ptrCast(@alignCast(s_tbl.ptr));

    // An expert whose weight or scale is absent (its shard is not on this
    // node) or malformed keeps a null slot; doGemvExpert checks for it.
    const w_bytes = std.math.mul(usize, @intCast(w_rows), @intCast(w_cols)) catch return;
    var s_buf: [fusion_name_buf_size]u8 = undefined;
    for (0..n_experts) |ei| {
        const e_name = std.mem.print(&name_buf, "layers.{d}.ffn.experts.{d}.{s}.weight", .{ layer, ei, hf_proj }) catch continue;
        const e = tensors.get(e_name) orelse continue;
        // Every expert is read with expert 0's shape.
        if (e.dims[0] != w_rows or e.dims[1] != w_cols or e.data_end - e.data_start != w_bytes) continue;
        const w_ptr = shardSpan(shard_data, e, w_bytes) orelse continue;

        const es_name = std.mem.print(&s_buf, "layers.{d}.ffn.experts.{d}.{s}.scale", .{ layer, ei, hf_proj }) catch continue;
        const es = tensors.get(es_name) orelse continue;
        if (es.n_dims < 2 or es.dims[0] != w_rows) continue;
        const es_bytes = std.math.mul(usize, std.math.cast(usize, es.dims[0]) orelse continue, std.math.cast(usize, es.dims[1]) orelse continue) catch continue;
        if (es.data_end - es.data_start != es_bytes) continue;
        const s_ptr = shardSpan(shard_data, es, es_bytes) orelse continue;

        w_ptrs[ei] = @intFromPtr(w_ptr);
        s_ptrs[ei] = @intFromPtr(s_ptr);
    }

    // Create the fused entries (pointer tables).
    var gguf_w_buf: [fusion_name_buf_size]u8 = undefined;
    const gguf_w = std.mem.print(&gguf_w_buf, "blk.{d}.{s}.weight", .{ layer, gguf_name }) catch return;
    const owned_w = try dupeString(allocator, owned, gguf_w);
    try fused.put(owned_w, TensorEntry{
        .shard_idx = max_shard_count,
        .data_start = @intFromPtr(w_tbl.ptr),
        .data_end = @intFromPtr(w_tbl.ptr) + @as(usize, n_experts) * @sizeOf(u64),
        .dtype = .mlx_q,
        .n_dims = 2,
        .dims = .{ n_experts, 1, 0, 0 },
    });

    var gguf_s_buf: [fusion_name_buf_size]u8 = undefined;
    const gguf_s = std.mem.print(&gguf_s_buf, "blk.{d}.{s}.scales", .{ layer, gguf_name }) catch return;
    const owned_s = try dupeString(allocator, owned, gguf_s);
    try fused.put(owned_s, TensorEntry{
        .shard_idx = max_shard_count,
        .data_start = @intFromPtr(s_tbl.ptr),
        .data_end = @intFromPtr(s_tbl.ptr) + @as(usize, n_experts) * @sizeOf(u64),
        .dtype = .unknown,
        .n_dims = 2,
        .dims = .{ n_experts, 1, 0, 0 },
    });
}

/// Pointer to `len` bytes of `entry` in its mapped shard, or null when the
/// shard is absent or the span runs past the mapping.
fn shardSpan(shard_data: []const ShardInfo, entry: TensorEntry, len: usize) ?[*]const u8 {
    if (entry.shard_idx >= shard_data.len) return null;
    const sh = shard_data[entry.shard_idx];
    if (sh.data.len == 0) return null;
    const start = std.math.add(usize, sh.tensor_base, entry.data_start) catch return null;
    const end = std.math.add(usize, start, len) catch return null;
    if (end > sh.data.len) return null;
    return sh.data.ptr + start;
}

/// Dequantize one F8_E4M3 weight tensor with F8_E8M0 per-128×128-block scales
/// into a bf16 buffer, creating a synthetic `{gguf_pattern}` entry.
/// `hf_pattern` is the per-layer HF name with one `{s}` placeholder for the
/// projection, `gguf_pattern` the GGUF name with `{d}` layer and `{s}` proj.
fn fuseDs4Fp8ToBf16(
    allocator: Allocator,
    tensors: *std.StringHashMap(TensorEntry),
    fused: *std.StringHashMap(TensorEntry),
    repacked_u8_list: *std.ArrayList([]align(std.heap.page_size_min) u8),
    shard_data: []ShardInfo,
    layer: u32,
    hf_name: []const u8,
    comptime gguf_pattern: []const u8,
    gguf_proj: []const u8,
    owned: *std.ArrayList([]u8),
) !void {
    const w = tensors.get(hf_name) orelse return;
    if (w.shard_idx >= shard_data.len) return;
    const sh = shard_data[w.shard_idx];
    if (sh.data.len == 0) return;
    const w_rows: u64 = if (w.n_dims >= 1) w.dims[0] else return;
    const w_cols: u64 = if (w.n_dims >= 2) w.dims[1] else return;
    if (w_rows == 0 or w_cols == 0 or w_rows > max_ds4_fp8_dim or w_cols > max_ds4_fp8_dim) return;
    const out_dim: usize = @intCast(w_rows);
    const in_dim: usize = @intCast(w_cols);
    const w_bytes = std.math.mul(usize, out_dim, in_dim) catch return;
    const w_src_start = std.math.add(usize, sh.tensor_base, w.data_start) catch return;
    const w_src_end = std.math.add(usize, w_src_start, w_bytes) catch return;
    if (w_src_end > sh.data.len) return;
    const w_src = sh.data[w_src_start..w_src_end];

    // Scale: [out/128, in/128] F8_E8M0. The checkpoint stores the companion
    // as "<name>.scale" (the .weight suffix is dropped, not appended).
    var s_buf: [fusion_name_buf_size]u8 = undefined;
    const s_name = if (std.mem.endsWith(u8, hf_name, ".weight"))
        (std.mem.print(&s_buf, "{s}.scale", .{hf_name[0 .. hf_name.len - ".weight".len]}) catch return)
    else
        (std.mem.print(&s_buf, "{s}.scale", .{hf_name}) catch return);
    const s = tensors.get(s_name) orelse return;
    if (s.shard_idx >= shard_data.len) return;
    const ssh = shard_data[s.shard_idx];
    if (ssh.data.len == 0) return;
    const s_rows: u64 = if (s.n_dims >= 1) s.dims[0] else return;
    const s_cols: u64 = if (s.n_dims >= 2) s.dims[1] else return;
    if (s_rows == 0 or s_cols == 0) return;
    const s_bytes = std.math.mul(usize, @intCast(s_rows), @intCast(s_cols)) catch return;
    const s_src_start = std.math.add(usize, ssh.tensor_base, s.data_start) catch return;
    const s_src_end = std.math.add(usize, s_src_start, s_bytes) catch return;
    if (s_src_end > ssh.data.len) return;
    const s_src = ssh.data[s_src_start..s_src_end];

    // Dequantize to bf16: out×in×2 bytes.
    const pa = std.heap.page_allocator;
    const bf16_bytes = std.math.mul(usize, w_bytes, 2) catch return;
    const out_buf = try paAllocZeroed(pa, bf16_bytes);
    {
        errdefer pa.free(out_buf);
        try repacked_u8_list.append(allocator, out_buf);
    }
    const out16: [*]u16 = @ptrCast(@alignCast(out_buf.ptr));
    const block = ds4_fp8_block_size;
    const ob = s_rows;
    const ib = s_cols;
    var i: usize = 0;
    while (i < out_dim) : (i += 1) {
        const ob_i = @min(i / block, @as(usize, @intCast(ob)) - 1);
        const row = w_src[i * in_dim ..][0..in_dim];
        const dst_row = out16 + i * in_dim;
        var j: usize = 0;
        while (j < in_dim) : (j += 1) {
            const ib_j = @min(j / block, @as(usize, @intCast(ib)) - 1);
            const scale = ds4E8m0ToF32(s_src[ob_i * @as(usize, @intCast(ib)) + ib_j]);
            const f = ds4Fp8E4m3ToF32(row[j]) * scale;
            dst_row[j] = f32ToBf16(f);
        }
    }

    var gguf_buf: [fusion_name_buf_size]u8 = undefined;
    const gguf_name = std.mem.print(&gguf_buf, gguf_pattern, .{ layer, gguf_proj }) catch return;
    const owned_name = try dupeString(allocator, owned, gguf_name);
    try fused.put(owned_name, TensorEntry{
        .shard_idx = max_shard_count,
        .data_start = @intFromPtr(out_buf.ptr),
        .data_end = @intFromPtr(out_buf.ptr) + bf16_bytes,
        .dtype = .bf16,
        .n_dims = 2,
        .dims = .{ @intCast(out_dim), @intCast(in_dim), 0, 0 },
    });
}

/// FP8 E4M3 → f32 (local copy; importing ops/quant.zig would create an
/// import cycle through format.zig).
fn ds4Fp8E4m3ToF32(val: u8) f32 {
    const sign: u32 = @as(u32, val >> 7) << 31;
    const exp: u32 = (val >> 3) & 0x0F;
    const mant: u32 = val & 0x07;
    if (exp == 0x0F and mant == 0x07) return @bitCast(sign | 0x7FC00000); // NaN
    if (exp == 0) {
        if (mant == 0) return @bitCast(sign); // ±0
        // Denormal: mant × 2^(1-7-3) = mant × 2^-9
        return @bitCast(sign | @as(u32, @bitCast(@as(f32, @floatFromInt(mant)) * 0.001953125)));
    }
    // Normal: (-1)^s × 2^(e-7) × (1 + m/8); f32 exponent = e - 7 + 127 = e + 120
    const exp_f32: u32 = (exp + 120) << 23;
    const mant_f32: u32 = mant << 20;
    return @bitCast(sign | exp_f32 | mant_f32);
}

/// E8M0 scale → f32: 2^(e-127) (OCP Microscaling); e=0 → 0.0.
fn ds4E8m0ToF32(e: u8) f32 {
    if (e == 0) return 0.0;
    return @bitCast(@as(u32, e) << 23);
}

/// Page-aligned zeroed allocation (GPU-safe like the other repack buffers).
fn paAllocZeroed(pa: std.mem.Allocator, n: usize) ![]align(std.heap.page_size_min) u8 {
    const buf = try pa.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), n);
    @memset(buf, 0);
    return buf;
}

/// Round f32 to bf16 (round-to-nearest-even, matching torch's conversion).
fn f32ToBf16(f: f32) u16 {
    const bits: u32 = @bitCast(f);
    const rounding_bias: u32 = 0x7FFF + ((bits >> 16) & 1);
    const rounded = bits +% rounding_bias;
    return @truncate(rounded >> 16);
}

// ── Internal helpers ──────────────────────────────────────────────────────────

/// Reject shard filenames that could escape the model directory.
/// A safe name is non-empty, contains no path separators or `..` sequences,
/// and has no null bytes.
fn isSafeShardName(name: []const u8) bool {
    if (name.len == 0) return false;
    if (std.mem.eql(u8, name, ".")) return false;
    if (std.mem.find(u8, name, "..") != null) return false;
    if (std.mem.findScalar(u8, name, '/') != null) return false;
    if (std.mem.findScalar(u8, name, '\\') != null) return false;
    if (std.mem.findScalar(u8, name, 0) != null) return false;
    return true;
}

/// Scan a directory for every `*.safetensors` file (matching what `agave pull`
/// downloads), so a stray adapter or `consolidated.safetensors` beside the
/// shards is merged too and can shadow same-named tensors.
/// Populates shard list in sorted order. Used as fallback when the index JSON
/// is missing or references non-existent shards (e.g. after MLX re-quantization).
fn discoverShards(
    allocator: Allocator,
    dir_path: []const u8,
    shard_list: *std.ArrayList([]const u8),
    shard_to_idx: *std.StringHashMap(usize),
    owned: *std.ArrayList([]u8),
) !void {
    // Use C opendir/readdir to iterate without Zig Io context (0.16 compat).
    const dir_z = try allocator.dupeSentinel(u8, dir_path, 0);
    defer allocator.free(dir_z);
    const dirp = std.c.opendir(dir_z.ptr) orelse return;
    defer _ = std.c.closedir(dirp);

    // Collect matching filenames.
    var names: std.ArrayList([]u8) = .empty;
    defer names.deinit(allocator);

    while (std.c.readdir(dirp)) |entry| {
        const name = std.mem.sliceTo(&entry.name, 0);
        if (!std.mem.endsWith(u8, name, ".safetensors")) continue;
        // Skip index files.
        if (std.mem.endsWith(u8, name, ".index.json.safetensors")) continue;
        if (names.items.len >= max_shard_count) return error.InvalidSafeTensors;
        const name_copy = try dupeString(allocator, owned, name);
        try names.append(allocator, name_copy);
    }

    // Sort lexicographically so shards are in order (model-00001, model-00002, ...).
    std.mem.sort([]u8, names.items, {}, struct {
        fn lessThan(_: void, a: []u8, b: []u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lessThan);

    for (names.items) |name| {
        const idx = shard_list.items.len;
        try shard_list.append(allocator, name);
        try shard_to_idx.put(name, idx);
    }
}

/// Close a descriptor. `posix.system` is std.c under libc and the raw
/// syscall without it; a close failure leaves nothing to recover.
fn closeFd(fd: std.posix.fd_t) void {
    _ = std.posix.system.close(fd);
}

/// Cross-platform fstat: uses std.c.fstat on macOS, statx on Linux aarch64.
fn fileSizeFd(fd: std.posix.fd_t) ?usize {
    if (comptime @import("builtin").os.tag == .linux) {
        var buf: std.os.linux.Statx = undefined;
        const rc = std.os.linux.statx(fd, @ptrCast(""), std.os.linux.AT.EMPTY_PATH, std.os.linux.STATX{ .SIZE = true }, &buf);
        if (rc != 0) return null;
        return @intCast(buf.size);
    } else {
        var s: std.posix.Stat = undefined;
        if (std.c.fstat(fd, &s) != 0) return null;
        return @intCast(s.size);
    }
}

/// Read an entire file into a heap-allocated slice (caller must free).
fn readFile(allocator: Allocator, path: []const u8) ![]u8 {
    const fd = try std.posix.openat(std.posix.AT.FDCWD, path, .{}, 0);
    defer closeFd(fd);
    const size: usize = fileSizeFd(fd) orelse return error.FileNotFound;
    if (size > max_json_file_size) return error.FileTooLarge;
    const buf = try allocator.alloc(u8, size);
    errdefer allocator.free(buf);
    var total: usize = 0;
    while (total < size) {
        const n = std.posix.read(fd, buf[total..]) catch |e| switch (e) {
            error.WouldBlock => continue,
            else => return e,
        };
        if (n == 0) return error.UnexpectedEof;
        total += n;
    }
    return buf;
}

/// Duplicate a byte slice into `owned_strings`, return the owned copy.
fn dupeString(allocator: Allocator, owned: *std.ArrayList([]u8), s: []const u8) ![]u8 {
    const copy = try allocator.dupe(u8, s);
    errdefer allocator.free(copy);
    try owned.append(allocator, copy);
    return copy;
}

/// Duplicate a JSON string value, unescaping \\, \", \n, \t, \r, \b, \f, \/, and \uXXXX.
fn dupeUnescaped(allocator: Allocator, owned: *std.ArrayList([]u8), s: []const u8) ![]u8 {
    // Fast path: no backslashes means no escapes
    if (std.mem.findScalar(u8, s, '\\') == null) {
        return dupeString(allocator, owned, s);
    }
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);
    var i: usize = 0;
    while (i < s.len) {
        if (s[i] == '\\' and i + 1 < s.len) {
            i += 1;
            switch (s[i]) {
                '"' => try buf.append(allocator, '"'),
                '\\' => try buf.append(allocator, '\\'),
                '/' => try buf.append(allocator, '/'),
                'n' => try buf.append(allocator, '\n'),
                't' => try buf.append(allocator, '\t'),
                'r' => try buf.append(allocator, '\r'),
                'b' => try buf.append(allocator, 0x08),
                'f' => try buf.append(allocator, 0x0C),
                'u' => {
                    // \uXXXX, parse 4 hex digits as a UTF-16 code unit
                    if (i + 4 < s.len) {
                        const hex = s[i + 1 .. i + 5];
                        const cp = std.fmt.parseInt(u16, hex, 16) catch {
                            try buf.append(allocator, '\\');
                            try buf.append(allocator, 'u');
                            i += 1;
                            continue;
                        };
                        i += 4; // skip hex digits (the +1 below advances past last)

                        // Handle UTF-16 surrogate pairs (\uD800-\uDBFF followed by \uDC00-\uDFFF)
                        var codepoint: u21 = cp;
                        if (cp >= 0xD800 and cp <= 0xDBFF) {
                            if (i + 6 < s.len and s[i + 1] == '\\' and s[i + 2] == 'u') {
                                const low = std.fmt.parseInt(u16, s[i + 3 .. i + 7], 16) catch 0;
                                if (low >= 0xDC00 and low <= 0xDFFF) {
                                    codepoint = 0x10000 + (@as(u21, cp - 0xD800) << 10) + (low - 0xDC00);
                                    i += 6; // skip \uXXXX low surrogate
                                } else {
                                    try buf.append(allocator, '?');
                                    i += 1;
                                    continue;
                                }
                            } else {
                                try buf.append(allocator, '?');
                                i += 1;
                                continue;
                            }
                        }

                        // Encode as UTF-8
                        var utf8_buf: [4]u8 = undefined;
                        const len = std.unicode.utf8Encode(codepoint, &utf8_buf) catch {
                            try buf.append(allocator, '?');
                            i += 1;
                            continue;
                        };
                        try buf.appendSlice(allocator, utf8_buf[0..len]);
                    } else {
                        try buf.append(allocator, '\\');
                        try buf.append(allocator, 'u');
                    }
                },
                else => {
                    try buf.append(allocator, '\\');
                    try buf.append(allocator, s[i]);
                },
            }
        } else {
            try buf.append(allocator, s[i]);
        }
        i += 1;
    }
    const result = try allocator.dupe(u8, buf.items);
    errdefer allocator.free(result);
    try owned.append(allocator, result);
    return result;
}

// ── Minimal JSON scanner ──────────────────────────────────────────────────────

/// Skip ASCII whitespace; return index of first non-WS byte.
fn skipWs(json: []const u8, pos: usize) usize {
    var i = pos;
    while (i < json.len and (json[i] == ' ' or json[i] == '\t' or
        json[i] == '\n' or json[i] == '\r')) : (i += 1)
    {}
    return i;
}

/// Expect byte `ch` at the next non-WS position; return index after it.
fn expect(json: []const u8, pos: usize, ch: u8) !usize {
    const i = skipWs(json, pos);
    if (i >= json.len or json[i] != ch) return error.JsonUnexpected;
    return i + 1;
}

/// Parse a JSON string literal (including surrounding `"`).
/// Returns the content slice (no quotes) and the position after the closing `"`.
/// Simple escape sequences are passed through as raw bytes, callers that need
/// unescaped values should unescape themselves.
fn parseString(json: []const u8, pos: usize) !struct { val: []const u8, next: usize } {
    var i = skipWs(json, pos);
    if (i >= json.len or json[i] != '"') return error.JsonExpectedString;
    i += 1;
    const start = i;
    while (i < json.len and json[i] != '"') {
        if (json[i] == '\\') {
            i += 1;
            if (i >= json.len) return error.JsonUnterminated;
        }
        i += 1;
    }
    if (i >= json.len) return error.JsonUnterminated;
    return .{ .val = json[start..i], .next = i + 1 };
}

/// Skip over any JSON value (string, number, object, array, literal).
/// Returns the position of the first byte after the value.
fn skipValue(json: []const u8, start_pos: usize) !usize {
    var i = skipWs(json, start_pos);
    if (i >= json.len) return error.JsonUnexpected;
    switch (json[i]) {
        '"' => {
            i += 1;
            while (i < json.len and json[i] != '"') {
                if (json[i] == '\\') {
                    i += 1;
                    if (i >= json.len) return error.JsonUnterminated;
                }
                i += 1;
            }
            return if (i < json.len) i + 1 else error.JsonUnterminated;
        },
        '{', '[' => {
            const open = json[i];
            const close: u8 = if (open == '{') '}' else ']';
            var depth: usize = 1;
            i += 1;
            while (i < json.len and depth > 0) : (i += 1) {
                if (json[i] == open) {
                    depth += 1;
                    if (depth > max_json_depth) return error.JsonUnexpected;
                } else if (json[i] == close) {
                    depth -= 1;
                } else if (json[i] == '"') {
                    i += 1;
                    while (i < json.len and json[i] != '"') {
                        if (json[i] == '\\') {
                            i += 1;
                            if (i >= json.len) return error.JsonUnterminated;
                        }
                        i += 1;
                    }
                    if (i >= json.len) return error.JsonUnterminated;
                }
            }
            return i;
        },
        else => {
            // number / true / false / null
            while (i < json.len and
                json[i] != ',' and json[i] != '}' and json[i] != ']' and
                json[i] != ' ' and json[i] != '\n' and json[i] != '\r' and
                json[i] != '\t') : (i += 1)
            {}
            return i;
        },
    }
}

/// Parse an unsigned integer from a raw JSON token slice.
/// Rejects digit sequences longer than 20 chars to prevent CPU exhaustion
/// from crafted JSON with millions of leading zeros.
fn parseU64Slice(s: []const u8) !u64 {
    const trimmed = std.mem.trim(u8, s, " \t\r\n,]})");
    if (trimmed.len > 20) return error.Overflow;
    return std.fmt.parseUnsigned(u64, trimmed, 10);
}

/// Map a safetensors dtype string to our DType enum.
fn parseDType(s: []const u8) DType {
    if (std.mem.eql(u8, s, "F32")) return .f32;
    if (std.mem.eql(u8, s, "F16")) return .f16;
    if (std.mem.eql(u8, s, "BF16")) return .bf16;
    // SafeTensors U32 dtype indicates MLX-quantized packed weights.
    if (std.mem.eql(u8, s, "U32")) return .mlx_q;
    // FP8 E4M3, used by compressed-tensors NVFP4 scale tensors.
    if (std.mem.eql(u8, s, "F8_E4M3")) return .fp8_e4m3;
    if (std.mem.eql(u8, s, "F8_E5M2")) return .fp8_e5m2;
    // U8, packed FP4 bytes, used by compressed-tensors NVFP4 weight_packed tensors.
    if (std.mem.eql(u8, s, "U8")) return .nvfp4;
    // I32, GPTQ packed INT4 weights (8 nibbles per i32 word).
    if (std.mem.eql(u8, s, "I32")) return .gptq;
    return .unknown; // unsupported dtypes
}

/// On-disk bytes per element for a dtype `parseDType` produced, or null for
/// `.unknown` (a safetensors dtype this loader does not map).
fn storageElemBytes(dtype: DType) ?u64 {
    return switch (dtype) {
        .f32, .mlx_q, .gptq => 4,
        .f16, .bf16 => 2,
        .fp8_e4m3, .fp8_e5m2, .nvfp4 => 1,
        else => null,
    };
}

// ── Shard header parser ───────────────────────────────────────────────────────

/// Parse the JSON header of one shard and insert tensor entries into `tensors`.
///
/// Header format:
/// ```json
/// {
///   "__metadata__": {"format": "mlx"},
///   "tensor.name": {
///     "dtype": "BF16",
///     "shape": [dim0, dim1, ...],
///     "data_offsets": [start, end]
///   }, ...
/// }
/// ```
fn parseShardHeader(
    allocator: Allocator,
    json: []const u8,
    shard_idx: usize,
    tensors: *std.StringHashMap(TensorEntry),
    owned: *std.ArrayList([]u8),
) !void {
    var i: usize = try expect(json, 0, '{');

    while (true) {
        i = skipWs(json, i);
        if (i >= json.len or json[i] == '}') break;

        const name_res = try parseString(json, i);
        i = name_res.next;
        i = try expect(json, i, ':');
        i = skipWs(json, i);

        if (std.mem.eql(u8, name_res.val, "__metadata__")) {
            i = try skipValue(json, i);
        } else {
            // Parse tensor descriptor object.
            i = try expect(json, i, '{');

            var dtype: DType = .unknown;
            var n_dims: u32 = 0;
            var dims: [4]u64 = .{ 0, 0, 0, 0 };
            var data_start: u64 = 0;
            var data_end: u64 = 0;

            while (true) {
                i = skipWs(json, i);
                if (i >= json.len or json[i] == '}') break;

                const key_res = try parseString(json, i);
                i = key_res.next;
                i = try expect(json, i, ':');
                i = skipWs(json, i);

                if (std.mem.eql(u8, key_res.val, "dtype")) {
                    const dt_res = try parseString(json, i);
                    i = dt_res.next;
                    dtype = parseDType(dt_res.val);
                } else if (std.mem.eql(u8, key_res.val, "shape")) {
                    i = try expect(json, i, '[');
                    n_dims = 0;
                    dims = .{ 0, 0, 0, 0 };
                    while (true) {
                        i = skipWs(json, i);
                        if (i >= json.len or json[i] == ']') break;
                        const num_start = i;
                        while (i < json.len and json[i] != ',' and json[i] != ']') : (i += 1) {}
                        const dim = try parseU64Slice(json[num_start..i]);
                        if (n_dims < 4) {
                            dims[n_dims] = dim;
                            n_dims += 1;
                        } else {
                            // Fold extra dims (Conv3d [out,C,T,H,W]) into the last stored dim
                            // so numElements() matches the on-disk element count.
                            dims[3] = std.math.mul(u64, dims[3], dim) catch return error.InvalidSafeTensors;
                        }
                        i = skipWs(json, i);
                        if (i < json.len and json[i] == ',') i += 1;
                    }
                    if (i < json.len and json[i] == ']') i += 1;
                } else if (std.mem.eql(u8, key_res.val, "data_offsets")) {
                    i = try expect(json, i, '[');
                    i = skipWs(json, i);
                    const s0 = i;
                    while (i < json.len and json[i] != ',') : (i += 1) {}
                    data_start = try parseU64Slice(json[s0..i]);
                    if (i < json.len and json[i] == ',') i += 1;
                    i = skipWs(json, i);
                    const s1 = i;
                    while (i < json.len and json[i] != ']') : (i += 1) {}
                    data_end = try parseU64Slice(json[s1..i]);
                    if (i < json.len and json[i] == ']') i += 1;
                } else {
                    i = try skipValue(json, i);
                }

                i = skipWs(json, i);
                if (i < json.len and json[i] == ',') i += 1;
            }
            if (i < json.len and json[i] == '}') i += 1;

            if (data_end < data_start) return error.InvalidSafeTensors;
            // TensorInfo carries only dims, so consumers size reads from the
            // shape: the byte span must match it exactly (the safetensors spec
            // requires this too) or a short span lets them read past the shard.
            var n_elements: u64 = 1;
            for (dims[0..n_dims]) |d| n_elements = std.math.mul(u64, n_elements, d) catch return error.InvalidSafeTensors;
            if (storageElemBytes(dtype)) |eb| {
                const want = std.math.mul(u64, n_elements, eb) catch return error.InvalidSafeTensors;
                if (data_end - data_start != want) return error.InvalidSafeTensors;
            }
            const owned_name = try dupeString(allocator, owned, name_res.val);
            try tensors.put(owned_name, TensorEntry{
                .shard_idx = shard_idx,
                .data_start = std.math.cast(usize, data_start) orelse return error.InvalidSafeTensors,
                .data_end = std.math.cast(usize, data_end) orelse return error.InvalidSafeTensors,
                .dtype = dtype,
                .n_dims = n_dims,
                .dims = dims,
            });
        }

        i = skipWs(json, i);
        if (i < json.len and json[i] == ',') i += 1;
    }
}

// ── Index JSON parser ─────────────────────────────────────────────────────────

/// Parse `model.safetensors.index.json`.
/// We only need the `weight_map` object (tensor_name → shard_filename) to
/// collect the ordered list of unique shard files.
fn parseIndexJson(
    allocator: Allocator,
    json: []const u8,
    shard_list: *std.ArrayList([]const u8),
    shard_to_idx: *std.StringHashMap(usize),
    owned: *std.ArrayList([]u8),
) !void {
    var i: usize = try expect(json, 0, '{');

    while (true) {
        i = skipWs(json, i);
        if (i >= json.len or json[i] == '}') break;

        const key_res = try parseString(json, i);
        i = key_res.next;
        i = try expect(json, i, ':');
        i = skipWs(json, i);

        if (std.mem.eql(u8, key_res.val, "weight_map")) {
            i = try expect(json, i, '{');
            while (true) {
                i = skipWs(json, i);
                if (i >= json.len or json[i] == '}') break;

                // Tensor name, consumed but not stored.
                const _tname = try parseString(json, i);
                i = _tname.next;
                i = try expect(json, i, ':');

                const shard_res = try parseString(json, i);
                i = shard_res.next;

                if (!shard_to_idx.contains(shard_res.val)) {
                    // Reject shard names with path traversal sequences or separators.
                    if (!isSafeShardName(shard_res.val)) return error.InvalidSafeTensors;
                    if (shard_list.items.len >= max_shard_count) return error.InvalidSafeTensors;
                    const owned_shard = try dupeString(allocator, owned, shard_res.val);
                    const idx = shard_list.items.len;
                    try shard_list.append(allocator, owned_shard);
                    try shard_to_idx.put(owned_shard, idx);
                }

                i = skipWs(json, i);
                if (i < json.len and json[i] == ',') i += 1;
            }
            if (i < json.len and json[i] == '}') i += 1;
        } else {
            i = try skipValue(json, i);
        }

        i = skipWs(json, i);
        if (i < json.len and json[i] == ',') i += 1;
    }
}

// ── config.json parser ────────────────────────────────────────────────────────

/// Parse `config.json` into a string → MetaValue map.
/// Top-level scalar values are stored. For multimodal models, scalar values
/// from `text_config` override top-level ones (text model params take priority).
fn parseConfigJson(
    allocator: Allocator,
    json: []const u8,
    meta: *std.StringHashMap(MetaValue),
    owned: *std.ArrayList([]u8),
) !void {
    _ = try parseConfigObject(allocator, json, 0, meta, owned, false, 0);
}

/// Parse a JSON object's scalar values into the meta map.
/// If `is_override` is true, existing keys are overwritten (for nested text_config).
/// `depth` counts nested `parseConfigObject` calls; exceeding `max_json_depth`
/// is rejected so crafted `rope_parameters` nesting cannot blow the stack.
fn parseConfigObject(
    allocator: Allocator,
    json: []const u8,
    start: usize,
    meta: *std.StringHashMap(MetaValue),
    owned: *std.ArrayList([]u8),
    is_override: bool,
    depth: usize,
) !usize {
    if (depth >= max_json_depth) return error.JsonUnexpected;
    var i: usize = try expect(json, start, '{');

    while (true) {
        i = skipWs(json, i);
        if (i >= json.len or json[i] == '}') break;
        const field_start = i;

        const key_res = try parseString(json, i);
        i = key_res.next;
        i = try expect(json, i, ':');
        i = skipWs(json, i);

        if (i >= json.len) break;

        // Recurse into nested config objects to flatten important values.
        // Always recurse into rope_parameters/rope_scaling even when already
        // inside text_config (they're doubly nested in some HF configs).
        const should_recurse = (std.mem.eql(u8, key_res.val, "rope_parameters") or
            std.mem.eql(u8, key_res.val, "rope_scaling")) or
            (!is_override and (std.mem.eql(u8, key_res.val, "text_config") or
                std.mem.eql(u8, key_res.val, "quantization") or
                std.mem.eql(u8, key_res.val, "quantization_config")));
        if (should_recurse and json[i] == '{') {
            i = try parseConfigObject(allocator, json, i, meta, owned, true, depth + 1);
        } else if (!is_override and std.mem.eql(u8, key_res.val, "vision_config") and json[i] == '{') {
            // Keep vision keys under clip.vision.* so they never clobber text_config
            // (Qwen3.8-27B: text hidden_size=5120, vision hidden_size=1152).
            i = try parseVisionConfigObject(allocator, json, i, meta, owned);
        } else if (!is_override and std.mem.eql(u8, key_res.val, "dflash_config") and json[i] == '{') {
            // DFlash2 drafter configs land under dflash.* so model init can
            // read them without colliding with top-level text keys.
            i = try parseDflashConfigObject(allocator, json, i, meta, owned);
        } else {
            const owned_key = try dupeString(allocator, owned, key_res.val);
            // text_config.eos_token_id is often pad/EOT (248044). Top-level
            // eos_token_id is [im_end, eot]; keep the chat stop id.
            const preserve_top_level = is_override and std.mem.eql(u8, key_res.val, "eos_token_id");

            switch (json[i]) {
                '"' => {
                    const val_res = try parseString(json, i);
                    i = val_res.next;
                    const owned_val = try dupeString(allocator, owned, val_res.val);
                    if (!preserve_top_level and (is_override or !meta.contains(owned_key)))
                        try meta.put(owned_key, .{ .string = owned_val });
                },
                '{' => {
                    i = try skipValue(json, i);
                },
                '[' => {
                    // For integer arrays (e.g. eos_token_id: [154820, 154827]),
                    // store the first element as a uint value.
                    const arr_start = i;
                    i += 1; // skip '['
                    i = skipWs(json, i);
                    if (i < json.len and json[i] != ']' and json[i] != '"' and json[i] != '{' and json[i] != '[') {
                        // Looks like a number, try to parse the first element.
                        const num_start = i;
                        while (i < json.len and json[i] != ',' and json[i] != ']') : (i += 1) {}
                        if (parseU64Slice(json[num_start..i])) |u| {
                            if (!preserve_top_level and (is_override or !meta.contains(owned_key)))
                                try meta.put(owned_key, .{ .uint = u });
                        } else |_| {}
                    }
                    // Skip the rest of the array.
                    i = try skipValue(json, arr_start);
                },
                't' => {
                    i = try skipValue(json, i);
                    if (!preserve_top_level and (is_override or !meta.contains(owned_key)))
                        try meta.put(owned_key, .{ .bool_val = true });
                },
                'f' => {
                    i = try skipValue(json, i);
                    if (!preserve_top_level and (is_override or !meta.contains(owned_key)))
                        try meta.put(owned_key, .{ .bool_val = false });
                },
                'n' => {
                    i = try skipValue(json, i);
                },
                else => {
                    const num_start = i;
                    while (i < json.len and json[i] != ',' and json[i] != '}' and
                        json[i] != ' ' and json[i] != '\n' and json[i] != '\r' and
                        json[i] != '\t') : (i += 1)
                    {}
                    const num_str = std.mem.trim(u8, json[num_start..i], " \t\r\n");
                    if (std.fmt.parseUnsigned(u64, num_str, 10)) |u| {
                        if (!preserve_top_level and (is_override or !meta.contains(owned_key)))
                            try meta.put(owned_key, .{ .uint = u });
                    } else |_| {
                        if (std.fmt.parseFloat(f64, num_str)) |f| {
                            if (!preserve_top_level and (is_override or !meta.contains(owned_key)))
                                try meta.put(owned_key, .{ .float = f });
                        } else |_| {}
                    }
                },
            }
        }

        i = skipWs(json, i);
        if (i < json.len and json[i] == ',') i += 1;
        if (i <= field_start) return error.JsonUnexpected;
    }
    if (i < json.len and json[i] == '}') i += 1;
    return i;
}

/// Parse a HuggingFace `dflash_config` object into `dflash.*` metadata keys
/// (DFlash2 block-diffusion drafters, e.g. z-lab/Qwen3.8-27B-DFlash2).
/// Integer arrays (target_layer_ids) are stored as comma-joined strings with a
/// `<key>_len` count, since the generic array handler keeps only the first element.
fn parseDflashConfigObject(
    allocator: Allocator,
    json: []const u8,
    start: usize,
    meta: *std.StringHashMap(MetaValue),
    owned: *std.ArrayList([]u8),
) !usize {
    var i: usize = try expect(json, start, '{');
    while (true) {
        i = skipWs(json, i);
        if (i >= json.len or json[i] == '}') break;
        const key_res = try parseString(json, i);
        i = key_res.next;
        i = try expect(json, i, ':');
        i = skipWs(json, i);
        if (i >= json.len) break;

        const owned_key = try allocator.print("dflash.{s}", .{key_res.val});
        {
            errdefer allocator.free(owned_key);
            try owned.append(allocator, owned_key);
        }

        switch (json[i]) {
            '[' => {
                // Integer list: store "v1,v2,..." plus element count.
                var vals = std.ArrayList(u64).empty;
                defer vals.deinit(allocator);
                i += 1;
                while (true) {
                    i = skipWs(json, i);
                    if (i >= json.len) break;
                    if (json[i] == ']') {
                        i += 1;
                        break;
                    }
                    const num_start = i;
                    while (i < json.len and json[i] != ',' and json[i] != ']') : (i += 1) {}
                    const num_str = std.mem.trim(u8, json[num_start..i], " \t\r\n");
                    if (std.fmt.parseUnsigned(u64, num_str, 10)) |u| {
                        try vals.append(allocator, u);
                    } else |_| {}
                    i = skipWs(json, i);
                    if (i < json.len and json[i] == ',') i += 1;
                }
                var joined = std.ArrayList(u8).empty;
                defer joined.deinit(allocator);
                for (vals.items, 0..) |v, vi| {
                    if (vi > 0) try joined.append(allocator, ',');
                    var num_buf: [24]u8 = undefined;
                    const s = std.mem.print(&num_buf, "{d}", .{v}) catch continue;
                    try joined.appendSlice(allocator, s);
                }
                const owned_val = try dupeString(allocator, owned, joined.items);
                try meta.put(owned_key, .{ .string = owned_val });
                const owned_len_key = try allocator.print("dflash.{s}_len", .{key_res.val});
                {
                    errdefer allocator.free(owned_len_key);
                    try owned.append(allocator, owned_len_key);
                }
                try meta.put(owned_len_key, .{ .uint = vals.items.len });
            },
            '"' => {
                const val_res = try parseString(json, i);
                i = val_res.next;
                const owned_val = try dupeString(allocator, owned, val_res.val);
                try meta.put(owned_key, .{ .string = owned_val });
            },
            't' => {
                i = try skipValue(json, i);
                try meta.put(owned_key, .{ .bool_val = true });
            },
            'f' => {
                i = try skipValue(json, i);
                try meta.put(owned_key, .{ .bool_val = false });
            },
            else => {
                const num_start = i;
                while (i < json.len and json[i] != ',' and json[i] != '}') : (i += 1) {}
                const num_str = std.mem.trim(u8, json[num_start..i], " \t\r\n");
                if (std.fmt.parseUnsigned(u64, num_str, 10)) |u| {
                    try meta.put(owned_key, .{ .uint = u });
                } else |_| {
                    if (std.fmt.parseFloat(f64, num_str)) |fl| {
                        try meta.put(owned_key, .{ .float = fl });
                    } else |_| {}
                }
            },
        }

        i = skipWs(json, i);
        if (i < json.len and json[i] == ',') i += 1;
    }
    if (i < json.len and json[i] == '}') i += 1;
    return i;
}

/// HuggingFace `vision_config` key → GGUF-style `clip.vision.*` metadata key.
const vision_hf_to_clip = [_]struct { []const u8, []const u8 }{
    .{ "patch_size", "clip.vision.patch_size" },
    .{ "hidden_size", "clip.vision.embedding_length" },
    .{ "intermediate_size", "clip.vision.feed_forward_length" },
    .{ "depth", "clip.vision.block_count" },
    .{ "num_hidden_layers", "clip.vision.block_count" },
    .{ "num_heads", "clip.vision.attention.head_count" },
    .{ "out_hidden_size", "clip.vision.projection_dim" },
    .{ "layer_norm_eps", "clip.vision.attention.layer_norm_epsilon" },
    .{ "rms_norm_eps", "clip.vision.attention.layer_norm_epsilon" },
    .{ "image_size", "clip.vision.image_size" },
    .{ "num_position_embeddings", "clip.vision.num_position_embeddings" },
    .{ "temporal_patch_size", "clip.vision.temporal_patch_size" },
};

fn mapVisionConfigKey(key: []const u8) ?[]const u8 {
    for (vision_hf_to_clip) |m| {
        if (std.mem.eql(u8, key, m[0])) return m[1];
    }
    return null;
}

fn metaU32(meta: *const std.StringHashMap(MetaValue), key: []const u8) ?u32 {
    const v = meta.get(key) orelse return null;
    return switch (v) {
        .uint => |u| std.math.cast(u32, u),
        else => null,
    };
}

/// Parse `vision_config` into `clip.vision.*` keys without touching text_config values.
fn parseVisionConfigObject(
    allocator: Allocator,
    json: []const u8,
    start: usize,
    meta: *std.StringHashMap(MetaValue),
    owned: *std.ArrayList([]u8),
) !usize {
    var i: usize = try expect(json, start, '{');

    while (true) {
        i = skipWs(json, i);
        if (i >= json.len or json[i] == '}') break;

        const key_res = try parseString(json, i);
        i = key_res.next;
        i = try expect(json, i, ':');
        i = skipWs(json, i);
        if (i >= json.len) break;

        const mapped = mapVisionConfigKey(key_res.val);
        if (mapped == null or json[i] == '{' or json[i] == '[') {
            i = try skipValue(json, i);
        } else {
            const owned_key = try dupeString(allocator, owned, mapped.?);
            switch (json[i]) {
                '"' => {
                    const val_res = try parseString(json, i);
                    i = val_res.next;
                    const owned_val = try dupeString(allocator, owned, val_res.val);
                    if (!meta.contains(owned_key))
                        try meta.put(owned_key, .{ .string = owned_val });
                },
                't' => {
                    i = try skipValue(json, i);
                    if (!meta.contains(owned_key))
                        try meta.put(owned_key, .{ .bool_val = true });
                },
                'f' => {
                    i = try skipValue(json, i);
                    if (!meta.contains(owned_key))
                        try meta.put(owned_key, .{ .bool_val = false });
                },
                'n' => {
                    i = try skipValue(json, i);
                },
                else => {
                    const num_start = i;
                    while (i < json.len and json[i] != ',' and json[i] != '}' and
                        json[i] != ' ' and json[i] != '\n' and json[i] != '\r' and
                        json[i] != '\t') : (i += 1)
                    {}
                    const num_str = std.mem.trim(u8, json[num_start..i], " \t\r\n");
                    if (std.fmt.parseUnsigned(u64, num_str, 10)) |u| {
                        if (!meta.contains(owned_key))
                            try meta.put(owned_key, .{ .uint = u });
                    } else |_| {
                        if (std.fmt.parseFloat(f64, num_str)) |f| {
                            if (!meta.contains(owned_key))
                                try meta.put(owned_key, .{ .float = f });
                        } else |_| {}
                    }
                },
            }
        }

        i = skipWs(json, i);
        if (i < json.len and json[i] == ',') i += 1;
    }
    if (i < json.len and json[i] == '}') i += 1;

    // image_size = sqrt(num_position_embeddings) * patch_size when the HF config
    // only stores a position-grid count (Qwen3.8: 48×48 patches × 16 = 768).
    if (metaU32(meta, "clip.vision.image_size") == null) {
        if (metaU32(meta, "clip.vision.num_position_embeddings")) |n_pos| {
            if (metaU32(meta, "clip.vision.patch_size")) |ps| {
                const side: u32 = @intFromFloat(@floor(@sqrt(@as(f64, @floatFromInt(n_pos)))));
                if (side > 0 and side * side == n_pos) {
                    const owned_key = try dupeString(allocator, owned, "clip.vision.image_size");
                    try meta.put(owned_key, .{ .uint = @as(u64, side) * @as(u64, ps) });
                }
            }
        }
    }
    return i;
}

// ── tokenizer.json parser ─────────────────────────────────────────────────────

/// Parse `tokenizer.json`, extracting `model.vocab` and `model.merges`.
///
/// `model.vocab` , JSON object: token_string → integer id
/// `model.merges`, JSON array of "A B" merge-rule strings
fn parseTokenizerJson(
    allocator: Allocator,
    json: []const u8,
    out_vocab: *?[][]u8,
    out_merges: *?[][]u8,
    owned: *std.ArrayList([]u8),
) !void {
    var i: usize = try expect(json, 0, '{');

    while (true) {
        i = skipWs(json, i);
        if (i >= json.len or json[i] == '}') break;

        const key_res = try parseString(json, i);
        i = key_res.next;
        i = try expect(json, i, ':');
        i = skipWs(json, i);

        if (std.mem.eql(u8, key_res.val, "model")) {
            i = try expect(json, i, '{');

            while (true) {
                i = skipWs(json, i);
                if (i >= json.len or json[i] == '}') break;

                const mkey_res = try parseString(json, i);
                i = mkey_res.next;
                i = try expect(json, i, ':');
                i = skipWs(json, i);

                if (std.mem.eql(u8, mkey_res.val, "vocab")) {
                    i = try parseVocab(allocator, json, i, out_vocab, owned);
                } else if (std.mem.eql(u8, mkey_res.val, "merges")) {
                    i = try parseMerges(allocator, json, i, out_merges, owned);
                } else {
                    i = try skipValue(json, i);
                }

                i = skipWs(json, i);
                if (i < json.len and json[i] == ',') i += 1;
            }
            if (i < json.len and json[i] == '}') i += 1;
        } else if (std.mem.eql(u8, key_res.val, "added_tokens")) {
            i = try parseAddedTokens(allocator, json, i, out_vocab, owned);
        } else {
            i = try skipValue(json, i);
        }

        i = skipWs(json, i);
        if (i < json.len and json[i] == ',') i += 1;
    }
}

/// Parse the `model.vocab` object (token_string → id) into a sorted array.
/// Returns position after the closing `}`.
fn parseVocab(
    allocator: Allocator,
    json: []const u8,
    start: usize,
    out_vocab: *?[][]u8,
    owned: *std.ArrayList([]u8),
) !usize {
    // First pass: find max id to size the array.
    var max_id: usize = 0;
    {
        var vi = try expect(json, start, '{');
        while (true) {
            vi = skipWs(json, vi);
            if (vi >= json.len or json[vi] == '}') break;
            const _tok = try parseString(json, vi);
            vi = _tok.next;
            vi = try expect(json, vi, ':');
            vi = skipWs(json, vi);
            const id_s = vi;
            while (vi < json.len and json[vi] != ',' and json[vi] != '}' and
                json[vi] != ' ' and json[vi] != '\n' and json[vi] != '\t') : (vi += 1)
            {}
            if (parseU64Slice(json[id_s..vi])) |id| {
                if (id > max_id) max_id = id;
            } else |_| {}
            vi = skipWs(json, vi);
            if (vi < json.len and json[vi] == ',') vi += 1;
        }
    }

    const vocab_size = std.math.add(usize, max_id, 1) catch return error.InvalidSafeTensors;
    if (vocab_size > max_vocab_size) return error.InvalidSafeTensors;
    // Reuse existing array (from added_tokens parsed earlier) if large enough,
    // otherwise allocate a new one and copy existing entries.
    const vocab_arr = if (out_vocab.*) |old| blk: {
        if (old.len >= vocab_size) break :blk old;
        const new = try allocator.alloc([]u8, vocab_size);
        @memcpy(new[0..old.len], old);
        for (new[old.len..]) |*slot| slot.* = @constCast(&[_]u8{});
        allocator.free(old);
        out_vocab.* = new;
        break :blk new;
    } else blk: {
        const new = try allocator.alloc([]u8, vocab_size);
        for (new) |*slot| slot.* = @constCast(&[_]u8{});
        out_vocab.* = new; // Set early so caller can free on error
        break :blk new;
    };

    // Second pass: populate.
    var i = try expect(json, start, '{');
    while (true) {
        i = skipWs(json, i);
        if (i >= json.len or json[i] == '}') break;
        const tok_res = try parseString(json, i);
        i = tok_res.next;
        i = try expect(json, i, ':');
        i = skipWs(json, i);
        const id_s = i;
        while (i < json.len and json[i] != ',' and json[i] != '}' and
            json[i] != ' ' and json[i] != '\n' and json[i] != '\t') : (i += 1)
        {}
        if (parseU64Slice(json[id_s..i])) |id| {
            if (id < vocab_size) {
                vocab_arr[id] = try dupeUnescaped(allocator, owned, tok_res.val);
            }
        } else |_| {}
        i = skipWs(json, i);
        if (i < json.len and json[i] == ',') i += 1;
    }
    if (i < json.len and json[i] == '}') i += 1;

    return i;
}

/// Parse the `model.merges` array of strings.
/// Returns position after the closing `]`.
fn parseMerges(
    allocator: Allocator,
    json: []const u8,
    start: usize,
    out_merges: *?[][]u8,
    owned: *std.ArrayList([]u8),
) !usize {
    var i = try expect(json, start, '[');
    var list: std.ArrayList([]u8) = .empty;
    // Elements are owned by `owned`; free only the ArrayList wrapper on error.
    errdefer list.deinit(allocator);

    while (true) {
        i = skipWs(json, i);
        if (i >= json.len or json[i] == ']') break;

        if (json[i] == '"') {
            // String format: "a b"
            const mr = try parseString(json, i);
            i = mr.next;
            const owned_m = try dupeString(allocator, owned, mr.val);
            try list.append(allocator, owned_m);
        } else if (json[i] == '[') {
            // Array format: ["a", "b"], join with space
            i += 1; // skip '['
            i = skipWs(json, i);
            const first = try parseString(json, i);
            i = first.next;
            i = skipWs(json, i);
            if (i < json.len and json[i] == ',') i += 1;
            i = skipWs(json, i);
            const second = try parseString(json, i);
            i = second.next;
            i = skipWs(json, i);
            if (i < json.len and json[i] == ']') i += 1;
            // Join "a" + " " + "b"
            const joined = try allocator.print("{s} {s}", .{ first.val, second.val });
            {
                errdefer allocator.free(joined);
                try owned.append(allocator, joined);
            }
            try list.append(allocator, joined);
        } else {
            return error.UnexpectedToken;
        }

        i = skipWs(json, i);
        if (i < json.len and json[i] == ',') i += 1;
    }
    if (i < json.len and json[i] == ']') i += 1;

    out_merges.* = try list.toOwnedSlice(allocator);
    return i;
}

/// Parse `added_tokens` array from tokenizer.json.
/// Each element is `{"id": N, "content": "...", ...}`.
/// Extends the existing vocab array to include these tokens at their IDs.
fn parseAddedTokens(
    allocator: Allocator,
    json: []const u8,
    start: usize,
    out_vocab: *?[][]u8,
    owned: *std.ArrayList([]u8),
) !usize {
    // First pass: collect (id, content) pairs and find max id.
    const Entry = struct { id: usize, content: []const u8 };
    var entries: std.ArrayList(Entry) = .empty;
    defer entries.deinit(allocator);

    var i = try expect(json, start, '[');
    while (true) {
        i = skipWs(json, i);
        if (i >= json.len or json[i] == ']') break;

        // Parse one added_token object.
        i = try expect(json, i, '{');
        var token_id: ?usize = null;
        var content: ?[]const u8 = null;
        while (true) {
            i = skipWs(json, i);
            if (i >= json.len or json[i] == '}') break;
            const fk = try parseString(json, i);
            i = fk.next;
            i = try expect(json, i, ':');
            i = skipWs(json, i);

            if (std.mem.eql(u8, fk.val, "id")) {
                const ns = i;
                while (i < json.len and json[i] != ',' and json[i] != '}') : (i += 1) {}
                // A non-integer id would otherwise become 0 and overwrite token 0.
                token_id = if (parseU64Slice(json[ns..i])) |v| std.math.cast(usize, v) else |_| null;
            } else if (std.mem.eql(u8, fk.val, "content")) {
                const cr = try parseString(json, i);
                i = cr.next;
                content = cr.val;
            } else {
                i = try skipValue(json, i);
            }
            i = skipWs(json, i);
            if (i < json.len and json[i] == ',') i += 1;
        }
        if (i < json.len and json[i] == '}') i += 1;

        if (token_id != null and content != null) {
            try entries.append(allocator, .{ .id = token_id.?, .content = content.? });
        }
        i = skipWs(json, i);
        if (i < json.len and json[i] == ',') i += 1;
    }
    if (i < json.len and json[i] == ']') i += 1;

    if (entries.items.len == 0) return i;

    // Find max id across existing vocab and added tokens.
    var max_id: usize = if (out_vocab.*) |v| v.len else 0;
    for (entries.items) |e| {
        const id_end = std.math.add(usize, e.id, 1) catch return error.InvalidSafeTensors;
        if (id_end > max_id) max_id = id_end;
    }
    if (max_id > max_vocab_size) return error.InvalidSafeTensors;

    // Extend or create vocab array.
    if (out_vocab.*) |old_vocab| {
        if (max_id > old_vocab.len) {
            const new_vocab = try allocator.alloc([]u8, max_id);
            @memcpy(new_vocab[0..old_vocab.len], old_vocab);
            for (new_vocab[old_vocab.len..]) |*slot| slot.* = @constCast(&[_]u8{});
            allocator.free(old_vocab);
            out_vocab.* = new_vocab;
        }
    } else {
        const new_vocab = try allocator.alloc([]u8, max_id);
        for (new_vocab) |*slot| slot.* = @constCast(&[_]u8{});
        out_vocab.* = new_vocab;
    }

    // Insert added tokens.
    const vocab = out_vocab.*.?;
    for (entries.items) |e| {
        if (e.id < vocab.len) {
            vocab[e.id] = try dupeUnescaped(allocator, owned, e.content);
        }
    }

    return i;
}

// ── Tests ─────────────────────────────────────────────────────────────────────

test "parseDType" {
    try std.testing.expectEqual(DType.f32, parseDType("F32"));
    try std.testing.expectEqual(DType.bf16, parseDType("BF16"));
    try std.testing.expectEqual(DType.f16, parseDType("F16"));
    try std.testing.expectEqual(DType.mlx_q, parseDType("U32"));
    try std.testing.expectEqual(DType.nvfp4, parseDType("U8"));
    // Compressed-tensors NVFP4 scale dtype
    try std.testing.expectEqual(DType.fp8_e4m3, parseDType("F8_E4M3"));
}

test "parseShardHeader basic" {
    const allocator = std.testing.allocator;
    const json =
        \\{"__metadata__":{"format":"mlx"},"model.embed_tokens.weight":{"dtype":"BF16","shape":[32000,4096],"data_offsets":[0,262144000]}}
    ;

    var tensors = std.StringHashMap(TensorEntry).init(allocator);
    defer tensors.deinit();
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    try parseShardHeader(allocator, json, 0, &tensors, &owned);

    try std.testing.expectEqual(@as(usize, 1), tensors.count());
    const entry = tensors.get("model.embed_tokens.weight") orelse return error.MissingTensor;
    try std.testing.expectEqual(DType.bf16, entry.dtype);
    try std.testing.expectEqual(@as(u32, 2), entry.n_dims);
    try std.testing.expectEqual(@as(u64, 32000), entry.dims[0]);
    try std.testing.expectEqual(@as(u64, 4096), entry.dims[1]);
    try std.testing.expectEqual(@as(usize, 0), entry.data_start);
    try std.testing.expectEqual(@as(usize, 262144000), entry.data_end);
}

test "parseConfigJson scalars" {
    const allocator = std.testing.allocator;
    const json =
        \\{"hidden_size":4096,"num_hidden_layers":32,"rms_norm_eps":1e-05,"model_type":"llama","tie_word_embeddings":true}
    ;
    var meta = std.StringHashMap(MetaValue).init(allocator);
    defer meta.deinit();
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    try parseConfigJson(allocator, json, &meta, &owned);

    const hs = meta.get("hidden_size") orelse return error.Missing;
    try std.testing.expectEqual(@as(u64, 4096), hs.uint);

    const mt = meta.get("model_type") orelse return error.Missing;
    try std.testing.expectEqualStrings("llama", mt.string);

    const tie = meta.get("tie_word_embeddings") orelse return error.Missing;
    try std.testing.expect(tie.bool_val);
}

test "parseIndexJson collects shards in order" {
    const allocator = std.testing.allocator;
    const json =
        \\{"metadata":{},"weight_map":{"a.weight":"model-00001-of-00002.safetensors","b.weight":"model-00002-of-00002.safetensors","c.weight":"model-00001-of-00002.safetensors"}}
    ;
    var shard_list: std.ArrayList([]const u8) = .empty;
    defer shard_list.deinit(allocator);
    var shard_to_idx = std.StringHashMap(usize).init(allocator);
    defer shard_to_idx.deinit();
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    try parseIndexJson(allocator, json, &shard_list, &shard_to_idx, &owned);

    try std.testing.expectEqual(@as(usize, 2), shard_list.items.len);
    try std.testing.expectEqualStrings("model-00001-of-00002.safetensors", shard_list.items[0]);
    try std.testing.expectEqualStrings("model-00002-of-00002.safetensors", shard_list.items[1]);
}

test "parseShardHeader 5D shape" {
    const allocator = std.testing.allocator;
    const json =
        \\{"__metadata__":{},"vision.proj.weight":{"dtype":"BF16","shape":[1152,2,16,16,3],"data_offsets":[0,3538944]}}
    ;

    var tensors = std.StringHashMap(TensorEntry).init(allocator);
    defer tensors.deinit();
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    try parseShardHeader(allocator, json, 0, &tensors, &owned);

    try std.testing.expectEqual(@as(usize, 1), tensors.count());
    const entry = tensors.get("vision.proj.weight") orelse return error.MissingTensor;
    try std.testing.expectEqual(DType.bf16, entry.dtype);
    // Extra dims fold into the last stored dim so the element count is preserved.
    try std.testing.expectEqual(@as(u32, 4), entry.n_dims);
    try std.testing.expectEqual(@as(u64, 1152), entry.dims[0]);
    try std.testing.expectEqual(@as(u64, 2), entry.dims[1]);
    try std.testing.expectEqual(@as(u64, 16), entry.dims[2]);
    try std.testing.expectEqual(@as(u64, 48), entry.dims[3]); // 16 * 3
    try std.testing.expectEqual(@as(u64, 1152 * 2 * 16 * 48), entry.dims[0] * entry.dims[1] * entry.dims[2] * entry.dims[3]);
}

test "dupeUnescaped surrogate pair" {
    const allocator = std.testing.allocator;
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    // \uD83D\uDE00 = U+1F600 = 😀 = F0 9F 98 80 in UTF-8
    const result = try dupeUnescaped(allocator, &owned, "\\uD83D\\uDE00");
    try std.testing.expectEqualSlices(u8, "\xF0\x9F\x98\x80", result);
}

test "dupeUnescaped lone high surrogate" {
    const allocator = std.testing.allocator;
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    // Lone high surrogate with no low surrogate following → '?'
    const result = try dupeUnescaped(allocator, &owned, "\\uD83Dhello");
    try std.testing.expectEqual(@as(u8, '?'), result[0]);
}

test "dupeUnescaped basic escapes" {
    const allocator = std.testing.allocator;
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    const result_n = try dupeUnescaped(allocator, &owned, "hello\\nworld");
    try std.testing.expectEqualSlices(u8, "hello\nworld", result_n);

    const result_t = try dupeUnescaped(allocator, &owned, "a\\tb");
    try std.testing.expectEqualSlices(u8, "a\tb", result_t);

    const result_r = try dupeUnescaped(allocator, &owned, "a\\rb");
    try std.testing.expectEqualSlices(u8, "a\rb", result_r);

    const result_bs = try dupeUnescaped(allocator, &owned, "a\\\\b");
    try std.testing.expectEqualSlices(u8, "a\\b", result_bs);

    const result_q = try dupeUnescaped(allocator, &owned, "a\\\"b");
    try std.testing.expectEqualSlices(u8, "a\"b", result_q);
}

test "ggufToHfNameIter multiple mappings" {
    // ffn_gate_inp has three mappings: mlp.router, mlp.gate, ffn.gate (DS V4)
    var buf: [name_buf_size]u8 = undefined;
    var iter = ggufToHfNameIter("blk.0.ffn_gate_inp.weight", "model.");
    const first = iter.next(&buf);
    try std.testing.expect(first != null);
    try std.testing.expectEqualStrings("model.layers.0.mlp.router.weight", first.?);
    const second = iter.next(&buf);
    try std.testing.expect(second != null);
    try std.testing.expectEqualStrings("model.layers.0.mlp.gate.weight", second.?);
    // DS V4 alternate
    const third = iter.next(&buf);
    try std.testing.expect(third != null);
    try std.testing.expectEqualStrings("model.layers.0.ffn.gate.weight", third.?);
    // No more mappings
    try std.testing.expect(iter.next(&buf) == null);
}

test "parseDType complete mapping" {
    // All known SafeTensors dtype strings
    const expected = [_]struct { []const u8, DType }{
        .{ "F32", .f32 },
        .{ "F16", .f16 },
        .{ "BF16", .bf16 },
        .{ "U32", .mlx_q },
        .{ "U8", .nvfp4 },
        .{ "F8_E4M3", .fp8_e4m3 },
        .{ "F8_E5M2", .fp8_e5m2 },
        .{ "I32", .gptq },
    };
    for (expected) |e| {
        try std.testing.expectEqual(e[1], parseDType(e[0]));
    }
    // Unknown dtypes
    const unknown_strs = [_][]const u8{ "I64", "F64", "BOOL", "U16", "I8", "I16", "", "f32", "bf16", "COMPLEX64" };
    for (unknown_strs) |s| {
        try std.testing.expectEqual(DType.unknown, parseDType(s));
    }
}

test "parseConfigJson with text_config override" {
    const allocator = std.testing.allocator;
    // Multimodal config: text_config values should override top-level
    const json =
        \\{"hidden_size":1024,"num_hidden_layers":12,"text_config":{"hidden_size":4096,"num_hidden_layers":32}}
    ;
    var meta = std.StringHashMap(MetaValue).init(allocator);
    defer meta.deinit();
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    try parseConfigJson(allocator, json, &meta, &owned);

    // text_config values should override top-level
    const hs = meta.get("hidden_size") orelse return error.Missing;
    try std.testing.expectEqual(@as(u64, 4096), hs.uint);
    const nl = meta.get("num_hidden_layers") orelse return error.Missing;
    try std.testing.expectEqual(@as(u64, 32), nl.uint);
}

test "parseConfigJson vision_config stays under clip.vision" {
    const allocator = std.testing.allocator;
    const json =
        \\{"hidden_size":5120,"num_hidden_layers":64,"text_config":{"hidden_size":5120,"num_hidden_layers":64},"vision_config":{"hidden_size":1152,"depth":27,"patch_size":16,"num_heads":16,"out_hidden_size":5120,"intermediate_size":4304,"num_position_embeddings":2304,"temporal_patch_size":2}}
    ;
    var meta = std.StringHashMap(MetaValue).init(allocator);
    defer meta.deinit();
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    try parseConfigJson(allocator, json, &meta, &owned);

    const hs = meta.get("hidden_size") orelse return error.Missing;
    try std.testing.expectEqual(@as(u64, 5120), hs.uint);
    const ve = meta.get("clip.vision.embedding_length") orelse return error.Missing;
    try std.testing.expectEqual(@as(u64, 1152), ve.uint);
    const depth = meta.get("clip.vision.block_count") orelse return error.Missing;
    try std.testing.expectEqual(@as(u64, 27), depth.uint);
    const proj = meta.get("clip.vision.projection_dim") orelse return error.Missing;
    try std.testing.expectEqual(@as(u64, 5120), proj.uint);
    const img = meta.get("clip.vision.image_size") orelse return error.Missing;
    try std.testing.expectEqual(@as(u64, 768), img.uint);
    const tps = meta.get("clip.vision.temporal_patch_size") orelse return error.Missing;
    try std.testing.expectEqual(@as(u64, 2), tps.uint);
}

test "parseConfigJson Qwen3.8 keeps top-level chat eos" {
    const allocator = std.testing.allocator;
    const json =
        \\{"eos_token_id":[248046,248044],"model_type":"qwen3_5","text_config":{"eos_token_id":248044,"head_dim":256,"hidden_size":5120,"num_attention_heads":24,"num_key_value_heads":4,"num_hidden_layers":64,"intermediate_size":17408,"linear_num_value_heads":48,"linear_num_key_heads":16,"linear_value_head_dim":128,"linear_key_head_dim":128,"full_attention_interval":4,"output_gate_type":"swish","partial_rotary_factor":0.25}}
    ;
    var meta = std.StringHashMap(MetaValue).init(allocator);
    defer meta.deinit();
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    try parseConfigJson(allocator, json, &meta, &owned);

    const eos = meta.get("eos_token_id") orelse return error.Missing;
    try std.testing.expectEqual(@as(u64, 248046), eos.uint);
    const hd = meta.get("head_dim") orelse return error.Missing;
    try std.testing.expectEqual(@as(u64, 256), hd.uint);
    const nv = meta.get("linear_num_value_heads") orelse return error.Missing;
    try std.testing.expectEqual(@as(u64, 48), nv.uint);
    const gt = meta.get("output_gate_type") orelse return error.Missing;
    try std.testing.expectEqualStrings("swish", gt.string);
    const mt = meta.get("model_type") orelse return error.Missing;
    try std.testing.expectEqualStrings("qwen3_5", mt.string);
}

test "parseConfigJson float values" {
    const allocator = std.testing.allocator;
    const json =
        \\{"rope_theta":500000.0,"rms_norm_eps":1e-05}
    ;
    var meta = std.StringHashMap(MetaValue).init(allocator);
    defer meta.deinit();
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    try parseConfigJson(allocator, json, &meta, &owned);

    const rope = meta.get("rope_theta") orelse return error.Missing;
    try std.testing.expectApproxEqAbs(@as(f64, 500000.0), rope.float, 0.1);
    const eps = meta.get("rms_norm_eps") orelse return error.Missing;
    try std.testing.expectApproxEqAbs(@as(f64, 1e-5), eps.float, 1e-10);
}

test "parseConfigJson dflash_config flattens to dflash.* keys" {
    const allocator = std.testing.allocator;
    const json =
        \\{"model_type":"qwen3","is_causal":false,"sliding_window":2048,
        \\"dflash_config":{"block_size":8,"conv_kernel_size":2,"conv_group_size":16,
        \\"mask_token_id":248070,"selector_rank":256,"selector_top_k":16,
        \\"target_layer_ids":[5,19,33,47,61]}}
    ;
    var meta = std.StringHashMap(MetaValue).init(allocator);
    defer meta.deinit();
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    try parseConfigJson(allocator, json, &meta, &owned);

    try std.testing.expectEqual(@as(u32, 8), metaU32(&meta, "dflash.block_size").?);
    try std.testing.expectEqual(@as(u32, 2), metaU32(&meta, "dflash.conv_kernel_size").?);
    try std.testing.expectEqual(@as(u32, 16), metaU32(&meta, "dflash.conv_group_size").?);
    try std.testing.expectEqual(@as(u32, 248070), metaU32(&meta, "dflash.mask_token_id").?);
    try std.testing.expectEqual(@as(u32, 256), metaU32(&meta, "dflash.selector_rank").?);
    try std.testing.expectEqual(@as(u32, 16), metaU32(&meta, "dflash.selector_top_k").?);
    // Integer arrays: comma-joined string + length key.
    const ids = meta.get("dflash.target_layer_ids") orelse return error.Missing;
    try std.testing.expectEqualStrings("5,19,33,47,61", ids.string);
    try std.testing.expectEqual(@as(u32, 5), metaU32(&meta, "dflash.target_layer_ids_len").?);
    // Top-level scalars still parse generically.
    try std.testing.expectEqual(@as(u32, 2048), metaU32(&meta, "sliding_window").?);
    const causal = meta.get("is_causal") orelse return error.Missing;
    try std.testing.expect(!causal.bool_val);
}

test "parseConfigJson null and false values" {
    const allocator = std.testing.allocator;
    const json =
        \\{"add_cross_attention":false,"output_attentions":null,"use_cache":true}
    ;
    var meta = std.StringHashMap(MetaValue).init(allocator);
    defer meta.deinit();
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    try parseConfigJson(allocator, json, &meta, &owned);

    const add = meta.get("add_cross_attention") orelse return error.Missing;
    try std.testing.expect(!add.bool_val);
    const use = meta.get("use_cache") orelse return error.Missing;
    try std.testing.expect(use.bool_val);
    // null values are not stored
    try std.testing.expect(meta.get("output_attentions") == null);
}

test "parseConfigJson array with first element" {
    const allocator = std.testing.allocator;
    const json =
        \\{"eos_token_id":[154820,154827]}
    ;
    var meta = std.StringHashMap(MetaValue).init(allocator);
    defer meta.deinit();
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    try parseConfigJson(allocator, json, &meta, &owned);

    // Array: first integer element is stored as uint
    const eos = meta.get("eos_token_id") orelse return error.Missing;
    try std.testing.expectEqual(@as(u64, 154820), eos.uint);
}

test "parseConfigJson quantization_config nested" {
    const allocator = std.testing.allocator;
    const json =
        \\{"model_type":"llama","quantization_config":{"quant_method":"awq","bits":4,"group_size":128}}
    ;
    var meta = std.StringHashMap(MetaValue).init(allocator);
    defer meta.deinit();
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    try parseConfigJson(allocator, json, &meta, &owned);

    const mt = meta.get("model_type") orelse return error.Missing;
    try std.testing.expectEqualStrings("llama", mt.string);
    // quantization_config values are flattened into top-level
    const qm = meta.get("quant_method") orelse return error.Missing;
    try std.testing.expectEqualStrings("awq", qm.string);
    const bits = meta.get("bits") orelse return error.Missing;
    try std.testing.expectEqual(@as(u64, 4), bits.uint);
}

test "parseConfigJson nested rope_parameters hits max depth" {
    const allocator = std.testing.allocator;
    const n = max_json_depth + 1;
    var json: std.ArrayList(u8) = .empty;
    defer json.deinit(allocator);
    for (0..n) |_| try json.appendSlice(allocator, "{\"rope_parameters\":");
    try json.appendSlice(allocator, "{}");
    for (0..n) |_| try json.append(allocator, '}');

    var meta = std.StringHashMap(MetaValue).init(allocator);
    defer meta.deinit();
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }
    try std.testing.expectError(error.JsonUnexpected, parseConfigJson(allocator, json.items, &meta, &owned));
}

test "ggufToHfName top-level tensors" {
    var buf: [name_buf_size]u8 = undefined;
    // token_embd → embed_tokens
    try std.testing.expectEqualStrings("model.embed_tokens.weight", ggufToHfName("token_embd.weight", &buf, "model.").?);
    // output_norm → norm
    try std.testing.expectEqualStrings("model.norm.weight", ggufToHfName("output_norm.weight", &buf, "model.").?);
    // output → lm_head
    try std.testing.expectEqualStrings("model.lm_head.weight", ggufToHfName("output.weight", &buf, "model.").?);
}

test "ggufToHfName layer tensors" {
    var buf: [name_buf_size]u8 = undefined;
    // Standard attention
    try std.testing.expectEqualStrings("model.layers.0.self_attn.q_proj.weight", ggufToHfName("blk.0.attn_q.weight", &buf, "model.").?);
    try std.testing.expectEqualStrings("model.layers.5.self_attn.k_proj.weight", ggufToHfName("blk.5.attn_k.weight", &buf, "model.").?);
    // FFN
    try std.testing.expectEqualStrings("model.layers.0.mlp.gate_proj.weight", ggufToHfName("blk.0.ffn_gate.weight", &buf, "model.").?);
    // MoE
    try std.testing.expectEqualStrings("model.layers.0.mlp.experts.gate_proj.weight", ggufToHfName("blk.0.ffn_gate_exps.weight", &buf, "model.").?);
}

test "ggufToHfName ssm_dt.bias special case" {
    var buf: [name_buf_size]u8 = undefined;
    // ssm_dt.bias → linear_attn.dt_bias (underscore, not dot)
    try std.testing.expectEqualStrings("model.layers.0.linear_attn.dt_bias", ggufToHfName("blk.0.ssm_dt.bias", &buf, "model.").?);
}

test "ggufToHfName DeltaNet SSM mappings" {
    var buf: [name_buf_size]u8 = undefined;
    try std.testing.expectEqualStrings("model.layers.0.linear_attn.in_proj_qkv.weight", ggufToHfName("blk.0.attn_qkv.weight", &buf, "model.").?);
    try std.testing.expectEqualStrings("model.layers.0.linear_attn.in_proj_z.weight", ggufToHfName("blk.0.attn_gate.weight", &buf, "model.").?);
    try std.testing.expectEqualStrings("model.layers.0.linear_attn.in_proj_a.weight", ggufToHfName("blk.0.ssm_alpha.weight", &buf, "model.").?);
    try std.testing.expectEqualStrings("model.layers.0.linear_attn.out_proj.weight", ggufToHfName("blk.0.ssm_out.weight", &buf, "model.").?);
}

test "qwen38HfAliasAt vision and MTP" {
    var buf: [name_buf_size]u8 = undefined;
    try std.testing.expectEqualStrings(
        "model.visual.blocks.3.attn.qkv.weight",
        qwen38HfAliasAt("v.blk.3.attn_qkv.weight", 64, 0, &buf).?,
    );
    try std.testing.expectEqualStrings(
        "model.visual.merger.linear_fc1.weight",
        qwen38HfAliasAt("mm.0.weight", 64, 0, &buf).?,
    );
    try std.testing.expectEqualStrings(
        "model.visual.patch_embed.proj.weight",
        qwen38HfAliasAt("v.patch_embd.weight", 64, 0, &buf).?,
    );
    try std.testing.expectEqualStrings(
        "mtp.fc.weight",
        qwen38HfAliasAt("blk.64.nextn.eh_proj.weight", 64, 0, &buf).?,
    );
    try std.testing.expectEqualStrings(
        "mtp.pre_fc_norm_embedding.weight",
        qwen38HfAliasAt("blk.64.nextn.enorm.weight", 64, 0, &buf).?,
    );
    try std.testing.expectEqualStrings(
        "mtp.layers.0.self_attn.q_proj.weight",
        qwen38HfAliasAt("blk.64.attn_q.weight", 64, 0, &buf).?,
    );
    try std.testing.expect(qwen38HfAliasAt("blk.0.attn_q.weight", 64, 0, &buf) == null);
}

test "ggufToHfName with different prefixes" {
    var buf: [name_buf_size]u8 = undefined;
    // language_model.model. prefix
    try std.testing.expectEqualStrings("language_model.model.embed_tokens.weight", ggufToHfName("token_embd.weight", &buf, "language_model.model.").?);
    // language_model. prefix
    try std.testing.expectEqualStrings("language_model.lm_head.weight", ggufToHfName("output.weight", &buf, "language_model.").?);
}

test "ggufToHfName no attribute suffix (bare component)" {
    var buf: [name_buf_size]u8 = undefined;
    // SSM A_log has no .weight suffix (bare tensor name)
    try std.testing.expectEqualStrings("model.layers.0.linear_attn.A_log", ggufToHfName("blk.0.ssm_a", &buf, "model.").?);
}

test "ggufToHfName returns null for unrecognized" {
    var buf: [name_buf_size]u8 = undefined;
    try std.testing.expect(ggufToHfName("blk.0.unknown_layer.weight", &buf, "model.") == null);
    try std.testing.expect(ggufToHfName("random.tensor.name", &buf, "model.") == null);
    // Missing layer number: dot1 at 0, so layer="" and the mapping still
    // fires. Pin the exact string: a regression that returned a plausible
    // but wrong name (or null) must fail here, not just "non-null".
    try std.testing.expectEqualStrings("model.layers..self_attn.q_proj.weight", ggufToHfName("blk..attn_q.weight", &buf, "model.").?);
}

test "ggufToHfNameIter toplevel emits alternatives" {
    var buf: [name_buf_size]u8 = undefined;
    var iter = ggufToHfNameIter("token_embd.weight", "model.");
    const first = iter.next(&buf);
    try std.testing.expect(first != null);
    try std.testing.expectEqualStrings("model.embed_tokens.weight", first.?);
    // DS V4 alternate: embed.
    const second = iter.next(&buf);
    try std.testing.expect(second != null);
    try std.testing.expectEqualStrings("model.embed.weight", second.?);
    // No more alternatives
    try std.testing.expect(iter.next(&buf) == null);
}

test "ggufToHfNameIter single mapping" {
    var buf: [name_buf_size]u8 = undefined;
    // attn_q has only one mapping
    var iter = ggufToHfNameIter("blk.0.attn_q.weight", "model.");
    const first = iter.next(&buf);
    try std.testing.expect(first != null);
    try std.testing.expectEqualStrings("model.layers.0.self_attn.q_proj.weight", first.?);
    try std.testing.expect(iter.next(&buf) == null);
}

test "ggufToHfNameIter ssm_dt.bias special" {
    var buf: [name_buf_size]u8 = undefined;
    var iter = ggufToHfNameIter("blk.3.ssm_dt.bias", "model.");
    const first = iter.next(&buf);
    try std.testing.expect(first != null);
    try std.testing.expectEqualStrings("model.layers.3.linear_attn.dt_bias", first.?);
    // After special case, no more results
    try std.testing.expect(iter.next(&buf) == null);
}

test "ggufKeyToHf translations" {
    // general.architecture → model_type
    try std.testing.expectEqualStrings("model_type", ggufKeyToHf("general.architecture").?);
    // tokenizer.ggml.eos_token_id → eos_token_id
    try std.testing.expectEqualStrings("eos_token_id", ggufKeyToHf("tokenizer.ggml.eos_token_id").?);
    // arch-prefixed keys
    try std.testing.expectEqualStrings("num_hidden_layers", ggufKeyToHf("llama.block_count").?);
    try std.testing.expectEqualStrings("hidden_size", ggufKeyToHf("gemma3.embedding_length").?);
    try std.testing.expectEqualStrings("num_attention_heads", ggufKeyToHf("qwen3_5_moe_text.attention.head_count").?);
    try std.testing.expectEqualStrings("rope_theta", ggufKeyToHf("llama.rope.freq_base").?);
    try std.testing.expectEqualStrings("num_experts_per_tok", ggufKeyToHf("deepseek2.expert_used_count").?);
    try std.testing.expectEqualStrings("vocab_size", ggufKeyToHf("llama.vocab_size").?);
    try std.testing.expectEqualStrings("output_gate_type", ggufKeyToHf("qwen3_5.output_gate_type").?);
    try std.testing.expectEqualStrings("head_dim", ggufKeyToHf("qwen3_5_text.attention.key_length").?);
    // Unknown key
    try std.testing.expect(ggufKeyToHf("llama.unknown_key") == null);
    try std.testing.expect(ggufKeyToHf("no_dots") == null);
}

test "isSafeShardName" {
    // Valid names
    try std.testing.expect(isSafeShardName("model-00001-of-00002.safetensors"));
    try std.testing.expect(isSafeShardName("model.safetensors"));
    try std.testing.expect(isSafeShardName("a"));
    // Invalid names
    try std.testing.expect(!isSafeShardName(""));
    try std.testing.expect(!isSafeShardName("../etc/passwd"));
    try std.testing.expect(!isSafeShardName("foo/bar.safetensors"));
    try std.testing.expect(!isSafeShardName("foo\\bar.safetensors"));
    try std.testing.expect(!isSafeShardName(".."));
    try std.testing.expect(!isSafeShardName("."));
    try std.testing.expect(!isSafeShardName("model..safetensors"));
}

test "parseShardHeader multiple tensors" {
    const allocator = std.testing.allocator;
    const json =
        \\{"__metadata__":{},"weight_a":{"dtype":"F32","shape":[10,20],"data_offsets":[0,800]},"weight_b":{"dtype":"F16","shape":[5],"data_offsets":[800,810]}}
    ;

    var tensors = std.StringHashMap(TensorEntry).init(allocator);
    defer tensors.deinit();
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    try parseShardHeader(allocator, json, 2, &tensors, &owned);

    try std.testing.expectEqual(@as(usize, 2), tensors.count());

    const a = tensors.get("weight_a") orelse return error.MissingTensor;
    try std.testing.expectEqual(DType.f32, a.dtype);
    try std.testing.expectEqual(@as(u32, 2), a.n_dims);
    try std.testing.expectEqual(@as(u64, 10), a.dims[0]);
    try std.testing.expectEqual(@as(u64, 20), a.dims[1]);
    try std.testing.expectEqual(@as(usize, 0), a.data_start);
    try std.testing.expectEqual(@as(usize, 800), a.data_end);
    try std.testing.expectEqual(@as(usize, 2), a.shard_idx);

    const b = tensors.get("weight_b") orelse return error.MissingTensor;
    try std.testing.expectEqual(DType.f16, b.dtype);
    try std.testing.expectEqual(@as(u32, 1), b.n_dims);
    try std.testing.expectEqual(@as(u64, 5), b.dims[0]);
    try std.testing.expectEqual(@as(usize, 800), b.data_start);
    try std.testing.expectEqual(@as(usize, 810), b.data_end);
}

test "parseShardHeader NVFP4 types" {
    const allocator = std.testing.allocator;
    const json =
        \\{"w.weight_packed":{"dtype":"U8","shape":[4096,2048],"data_offsets":[0,8388608]},"w.weight_scale":{"dtype":"F8_E4M3","shape":[4096,256],"data_offsets":[8388608,9437184]},"w.qweight":{"dtype":"I32","shape":[4096,512],"data_offsets":[9437184,17825792]}}
    ;

    var tensors = std.StringHashMap(TensorEntry).init(allocator);
    defer tensors.deinit();
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    try parseShardHeader(allocator, json, 0, &tensors, &owned);

    const wp = tensors.get("w.weight_packed") orelse return error.MissingTensor;
    try std.testing.expectEqual(DType.nvfp4, wp.dtype);

    const ws = tensors.get("w.weight_scale") orelse return error.MissingTensor;
    try std.testing.expectEqual(DType.fp8_e4m3, ws.dtype);

    const qw = tensors.get("w.qweight") orelse return error.MissingTensor;
    try std.testing.expectEqual(DType.gptq, qw.dtype);
}

test "parseIndexJson rejects path traversal" {
    const allocator = std.testing.allocator;
    const json =
        \\{"weight_map":{"a":"../evil.safetensors"}}
    ;
    var shard_list: std.ArrayList([]const u8) = .empty;
    defer shard_list.deinit(allocator);
    var shard_to_idx = std.StringHashMap(usize).init(allocator);
    defer shard_to_idx.deinit();
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    try std.testing.expectError(error.InvalidSafeTensors, parseIndexJson(allocator, json, &shard_list, &shard_to_idx, &owned));
}

test "parseIndexJson deduplicates shards" {
    const allocator = std.testing.allocator;
    const json =
        \\{"weight_map":{"a":"shard1.safetensors","b":"shard1.safetensors","c":"shard2.safetensors","d":"shard1.safetensors"}}
    ;
    var shard_list: std.ArrayList([]const u8) = .empty;
    defer shard_list.deinit(allocator);
    var shard_to_idx = std.StringHashMap(usize).init(allocator);
    defer shard_to_idx.deinit();
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    try parseIndexJson(allocator, json, &shard_list, &shard_to_idx, &owned);

    // Should only have 2 unique shards
    try std.testing.expectEqual(@as(usize, 2), shard_list.items.len);
    try std.testing.expectEqualStrings("shard1.safetensors", shard_list.items[0]);
    try std.testing.expectEqualStrings("shard2.safetensors", shard_list.items[1]);
}

test "ggufToHfName maps the core layer tensors" {
    // GGUF to HF only. The reverse direction for the same pairs is pinned in
    // gguf.zig tests "hfNameToGguf standard attention and FFN" and
    // "hfNameToGguf MoE expert mappings".
    var buf: [name_buf_size]u8 = undefined;

    // A representative subset of the map.
    const round_trips = [_]struct { gguf: []const u8, hf: []const u8 }{
        .{ .gguf = "attn_q", .hf = "self_attn.q_proj" },
        .{ .gguf = "attn_k", .hf = "self_attn.k_proj" },
        .{ .gguf = "attn_v", .hf = "self_attn.v_proj" },
        .{ .gguf = "attn_output", .hf = "self_attn.o_proj" },
        .{ .gguf = "ffn_gate", .hf = "mlp.gate_proj" },
        .{ .gguf = "ffn_up", .hf = "mlp.up_proj" },
        .{ .gguf = "ffn_down", .hf = "mlp.down_proj" },
        .{ .gguf = "ffn_gate_exps", .hf = "mlp.experts.gate_proj" },
        .{ .gguf = "ffn_up_exps", .hf = "mlp.experts.up_proj" },
        .{ .gguf = "ffn_down_exps", .hf = "mlp.experts.down_proj" },
    };
    for (round_trips) |rt| {
        // GGUF→HF: blk.0.{gguf}.weight → model.layers.0.{hf}.weight
        const gguf_name_str = std.mem.print(&buf, "blk.0.{s}.weight", .{rt.gguf}) catch unreachable;
        var name_buf2: [name_buf_size]u8 = undefined;
        const hf_result = ggufToHfName(gguf_name_str, &name_buf2, "model.") orelse {
            std.debug.print("GGUF→HF failed for: {s}\n", .{rt.gguf});
            return error.MissingMapping;
        };
        var expected_buf: [name_buf_size]u8 = undefined;
        const expected = std.mem.print(&expected_buf, "model.layers.0.{s}.weight", .{rt.hf}) catch unreachable;
        try std.testing.expectEqualStrings(expected, hf_result);
    }
}

test "dupeUnescaped BMP unicode" {
    const allocator = std.testing.allocator;
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    // é = e with acute (é) = C3 A9 in UTF-8
    const result = try dupeUnescaped(allocator, &owned, "caf\\u00E9");
    try std.testing.expectEqualSlices(u8, "caf\xC3\xA9", result);
}

test "dupeUnescaped slash and backspace escapes" {
    const allocator = std.testing.allocator;
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    // \/ → /
    const slash = try dupeUnescaped(allocator, &owned, "a\\/b");
    try std.testing.expectEqualSlices(u8, "a/b", slash);

    // \b → 0x08
    const bs = try dupeUnescaped(allocator, &owned, "a\\bb");
    try std.testing.expectEqual(@as(u8, 0x08), bs[1]);

    // \f → 0x0C
    const ff = try dupeUnescaped(allocator, &owned, "a\\fb");
    try std.testing.expectEqual(@as(u8, 0x0C), ff[1]);
}

test "dupeUnescaped no escapes passthrough" {
    const allocator = std.testing.allocator;
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    // No backslashes → fast path
    const result = try dupeUnescaped(allocator, &owned, "hello world");
    try std.testing.expectEqualSlices(u8, "hello world", result);
}

test "ggufToHfNameIter shared expert dual mappings" {
    var buf: [name_buf_size]u8 = undefined;
    // ffn_gate_shexp has multiple HF mappings: shared_experts, shared_expert, DS V4 w1
    var iter = ggufToHfNameIter("blk.0.ffn_gate_shexp.weight", "model.");
    const first = iter.next(&buf);
    try std.testing.expect(first != null);
    try std.testing.expectEqualStrings("model.layers.0.mlp.shared_experts.gate_proj.weight", first.?);
    const second = iter.next(&buf);
    try std.testing.expect(second != null);
    try std.testing.expectEqualStrings("model.layers.0.mlp.shared_expert.gate_proj.weight", second.?);
    // DS V4 packed shared expert (gate_proj, not the older w1 alias)
    const third = iter.next(&buf);
    try std.testing.expect(third != null);
    try std.testing.expectEqualStrings("model.layers.0.ffn.shared_experts.gate_proj.weight", third.?);
    // No more
    try std.testing.expect(iter.next(&buf) == null);
}

test "ggufToHfNameIter MLA attention" {
    var buf: [name_buf_size]u8 = undefined;
    // MLA attn_q_a has two mappings: V3/GLM-4 and V4
    var iter = ggufToHfNameIter("blk.0.attn_q_a.weight", "model.");
    const first = iter.next(&buf);
    try std.testing.expect(first != null);
    try std.testing.expectEqualStrings("model.layers.0.self_attn.q_a_proj.weight", first.?);
    // DS V4 alternate
    const ds4 = iter.next(&buf);
    try std.testing.expect(ds4 != null);
    try std.testing.expectEqualStrings("model.layers.0.attn.wq_a.weight", ds4.?);
    try std.testing.expect(iter.next(&buf) == null);

    // attn_kv_a_mqa has only one mapping (V3/GLM-4 only)
    var iter2 = ggufToHfNameIter("blk.0.attn_kv_a_mqa.weight", "model.");
    const first2 = iter2.next(&buf);
    try std.testing.expect(first2 != null);
    try std.testing.expectEqualStrings("model.layers.0.self_attn.kv_a_proj_with_mqa.weight", first2.?);
    try std.testing.expect(iter2.next(&buf) == null);
}

test "ggufToHfNameIter DeepSeek V4 attention" {
    var buf: [name_buf_size]u8 = undefined;
    // DS V4 combined KV projection (attn_kv → attn.wkv)
    var iter_kv = ggufToHfNameIter("blk.5.attn_kv.weight", "");
    const kv = iter_kv.next(&buf);
    try std.testing.expect(kv != null);
    try std.testing.expectEqualStrings("layers.5.attn.wkv.weight", kv.?);
    try std.testing.expect(iter_kv.next(&buf) == null);

    // DS V4 grouped LoRA output (attn_output_a → attn.wo_a)
    var iter_wo = ggufToHfNameIter("blk.0.attn_output_a.weight", "");
    const wo = iter_wo.next(&buf);
    try std.testing.expect(wo != null);
    try std.testing.expectEqualStrings("layers.0.attn.wo_a.weight", wo.?);
    try std.testing.expect(iter_wo.next(&buf) == null);

    // DS V4 hyper connection (hc_attn_fn → attn_hc.fn, and the official
    // Flash-0731 identity name hc_attn_fn → hc_attn_fn)
    var iter_hc = ggufToHfNameIter("blk.0.hc_attn_fn.weight", "");
    const hc = iter_hc.next(&buf);
    try std.testing.expect(hc != null);
    try std.testing.expectEqualStrings("layers.0.attn_hc.fn.weight", hc.?);
    const hc2 = iter_hc.next(&buf);
    try std.testing.expect(hc2 != null);
    try std.testing.expectEqualStrings("layers.0.hc_attn_fn.weight", hc2.?);
    try std.testing.expect(iter_hc.next(&buf) == null);
}

test "ggufToHfNameIter DeepSeek V4 toplevel" {
    var buf: [name_buf_size]u8 = undefined;
    // DS V4 top-level: output_hc_fn → hc_head.fn
    var iter = ggufToHfNameIter("output_hc_fn.weight", "");
    const first = iter.next(&buf);
    try std.testing.expect(first != null);
    try std.testing.expectEqualStrings("hc_head.fn.weight", first.?);
    // Official Flash-0731 stores the head as hc_head_fn (no dot, no .weight).
    const second = iter.next(&buf);
    try std.testing.expect(second != null);
    try std.testing.expectEqualStrings("hc_head_fn.weight", second.?);
    try std.testing.expect(iter.next(&buf) == null);

    // DS V4 top-level: output → lm_head then head
    var iter2 = ggufToHfNameIter("output.weight", "");
    const lm = iter2.next(&buf);
    try std.testing.expect(lm != null);
    try std.testing.expectEqualStrings("lm_head.weight", lm.?);
    const hd = iter2.next(&buf);
    try std.testing.expect(hd != null);
    try std.testing.expectEqualStrings("head.weight", hd.?);
    try std.testing.expect(iter2.next(&buf) == null);
}

test "ggufToHfNameIter DeepSeek V4 MoE w1/w2/w3" {
    var buf: [name_buf_size]u8 = undefined;
    // ffn_gate_exps has two sets of mappings: standard + DS V4
    var iter = ggufToHfNameIter("blk.0.ffn_gate_exps.weight", "");
    // Standard: mlp.experts.gate_proj
    const std_map = iter.next(&buf);
    try std.testing.expect(std_map != null);
    try std.testing.expectEqualStrings("layers.0.mlp.experts.gate_proj.weight", std_map.?);
    // DS V4 packed experts (switch_mlp, not the older w1 alias)
    const ds4_map = iter.next(&buf);
    try std.testing.expect(ds4_map != null);
    try std.testing.expectEqualStrings("layers.0.ffn.switch_mlp.gate_proj.weight", ds4_map.?);
    try std.testing.expect(iter.next(&buf) == null);
}

test "ggufKeyToHf DeepSeek V4 meta keys" {
    // DS V4: expert_shared_count → n_shared_experts
    try std.testing.expectEqualStrings("n_shared_experts", ggufKeyToHf("deepseek4.expert_shared_count").?);
    // DS V4: rope.dimension_count → qk_rope_head_dim
    try std.testing.expectEqualStrings("qk_rope_head_dim", ggufKeyToHf("deepseek4.rope.dimension_count").?);
    // DS V4: hash_layer_count → num_hash_layers
    try std.testing.expectEqualStrings("num_hash_layers", ggufKeyToHf("deepseek4.hash_layer_count").?);
    // DS V4: layernorm variant
    try std.testing.expectEqualStrings("rms_norm_eps", ggufKeyToHf("deepseek4.attention.layernorm_rms_epsilon").?);
}

test "lookupMetaAllTranslations DeepSeek V4 aliases" {
    var config = std.StringHashMap(MetaValue).init(std.testing.allocator);
    defer config.deinit();
    try config.put("o_groups", .{ .uint = 8 });
    try config.put("o_lora_rank", .{ .uint = 1024 });
    try config.put("compress_rope_theta", .{ .float = 160000.0 });
    try config.put("routed_scaling_factor", .{ .float = 1.5 });

    // attention.output_group_count → o_groups
    const og = lookupMetaAllTranslations(&config, "deepseek4.attention.output_group_count") orelse return error.Missing;
    try std.testing.expectEqual(@as(u64, 8), og.uint);
    // attention.output_lora_rank → o_lora_rank
    const olr = lookupMetaAllTranslations(&config, "deepseek4.attention.output_lora_rank") orelse return error.Missing;
    try std.testing.expectEqual(@as(u64, 1024), olr.uint);
    // attention.compress_rope_freq_base → compress_rope_theta
    const crf = lookupMetaAllTranslations(&config, "deepseek4.attention.compress_rope_freq_base") orelse return error.Missing;
    try std.testing.expectEqual(@as(f64, 160000.0), crf.float);
    // expert_weights_scale → routed_scaling_factor
    const ews = lookupMetaAllTranslations(&config, "deepseek4.expert_weights_scale") orelse return error.Missing;
    try std.testing.expectEqual(@as(f64, 1.5), ews.float);
}

test "fuseNvfp4Experts creates synthetic entries" {
    const allocator = std.testing.allocator;

    var tensors = std.StringHashMap(TensorEntry).init(allocator);
    defer tensors.deinit();
    var config_meta = std.StringHashMap(MetaValue).init(allocator);
    defer config_meta.deinit();
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    // Simulate 2 experts, 1 layer, gate_proj only.
    // weight_packed: [4, 8] U8, weight_scale: [4, 1] FP8
    // Expert 0 at offset 0, expert 1 at offset 32 (contiguous)
    const w_bytes: usize = 4 * 8; // 32 bytes per expert
    const s_bytes: usize = 4 * 1; // 4 bytes per expert

    const e0_w_name = try dupeString(allocator, &owned, "model.layers.0.mlp.experts.0.gate_proj.weight_packed");
    try tensors.put(e0_w_name, TensorEntry{
        .shard_idx = 0,
        .data_start = 0,
        .data_end = w_bytes,
        .dtype = .nvfp4,
        .n_dims = 2,
        .dims = .{ 4, 8, 0, 0 },
    });
    const e1_w_name = try dupeString(allocator, &owned, "model.layers.0.mlp.experts.1.gate_proj.weight_packed");
    try tensors.put(e1_w_name, TensorEntry{
        .shard_idx = 0,
        .data_start = w_bytes,
        .data_end = 2 * w_bytes,
        .dtype = .nvfp4,
        .n_dims = 2,
        .dims = .{ 4, 8, 0, 0 },
    });
    const e0_s_name = try dupeString(allocator, &owned, "model.layers.0.mlp.experts.0.gate_proj.weight_scale");
    try tensors.put(e0_s_name, TensorEntry{
        .shard_idx = 0,
        .data_start = 2 * w_bytes,
        .data_end = 2 * w_bytes + s_bytes,
        .dtype = .fp8_e4m3,
        .n_dims = 2,
        .dims = .{ 4, 1, 0, 0 },
    });
    const e1_s_name = try dupeString(allocator, &owned, "model.layers.0.mlp.experts.1.gate_proj.weight_scale");
    try tensors.put(e1_s_name, TensorEntry{
        .shard_idx = 0,
        .data_start = 2 * w_bytes + s_bytes,
        .data_end = 2 * w_bytes + 2 * s_bytes,
        .dtype = .fp8_e4m3,
        .n_dims = 2,
        .dims = .{ 4, 1, 0, 0 },
    });

    // Config metadata
    try config_meta.put("num_hidden_layers", .{ .uint = 1 });
    try config_meta.put("num_local_experts", .{ .uint = 2 });

    // Dummy shard_data (not used directly by fusion when contiguous)
    var shard_data = [_]ShardInfo{.{ .data = &.{}, .tensor_base = 0 }};

    var fused = std.StringHashMap(TensorEntry).init(allocator);
    defer fused.deinit();
    var repacked_f32: std.ArrayList([]f32) = .empty;
    defer {
        for (repacked_f32.items) |s| allocator.free(s);
        repacked_f32.deinit(allocator);
    }
    var repacked_u8: std.ArrayList([]align(std.heap.page_size_min) u8) = .empty;
    defer {
        const pa = std.heap.page_allocator;
        for (repacked_u8.items) |buf| pa.free(buf);
        repacked_u8.deinit(allocator);
    }

    try fuseNvfp4Experts(allocator, &tensors, &fused, &repacked_f32, &repacked_u8, &shard_data, &config_meta, &owned);

    // Fused entries go into separate fused map, not tensors
    const fused_w = fused.get("blk.0.ffn_gate_exps.weight") orelse return error.MissingTensor;
    try std.testing.expectEqual(DType.nvfp4, fused_w.dtype);
    try std.testing.expectEqual(@as(u32, 3), fused_w.n_dims);
    try std.testing.expectEqual(@as(u64, 4), fused_w.dims[0]); // rows
    try std.testing.expectEqual(@as(u64, 8), fused_w.dims[1]); // cols/2
    try std.testing.expectEqual(@as(u64, 2), fused_w.dims[2]); // n_experts
    try std.testing.expectEqual(@as(usize, 0), fused_w.data_start);
    try std.testing.expectEqual(@as(usize, 2 * w_bytes), fused_w.data_end);

    const fused_s = fused.get("blk.0.ffn_gate_exps.scales") orelse return error.MissingTensor;
    try std.testing.expectEqual(DType.fp8_e4m3, fused_s.dtype);
    try std.testing.expectEqual(@as(u32, 3), fused_s.n_dims);
    try std.testing.expectEqual(@as(u64, 4), fused_s.dims[0]); // rows
    try std.testing.expectEqual(@as(u64, 1), fused_s.dims[1]); // cols
    try std.testing.expectEqual(@as(u64, 2), fused_s.dims[2]); // n_experts
    try std.testing.expectEqual(@as(usize, 2 * w_bytes), fused_s.data_start);
    try std.testing.expectEqual(@as(usize, 2 * w_bytes + 2 * s_bytes), fused_s.data_end);
}

test "fuzz: all safetensors functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const allocator = std.testing.allocator;

            // -- SafeTensorsDir.open: requires filesystem, verify symbol exists --
            comptime {
                _ = &SafeTensorsDir.open;
            }

            // -- Build a minimal SafeTensorsDir for method testing --
            var tensors = std.StringHashMap(TensorEntry).init(allocator);
            defer tensors.deinit();

            // Insert a fuzzed tensor entry
            const n_dims = smith.valueWithHash(u2, 0);
            var dims: [4]u64 = .{ 0, 0, 0, 0 };
            for (0..@as(usize, n_dims)) |di| {
                dims[di] = @as(u64, smith.valueWithHash(u8, @intCast(di + 1))) + 1;
            }
            try tensors.put("fuzz.weight", TensorEntry{
                .shard_idx = 0,
                .data_start = 0,
                .data_end = smith.valueWithHash(u16, 2),
                .dtype = .f32,
                .n_dims = n_dims,
                .dims = dims,
            });

            var fused_tensors = std.StringHashMap(TensorEntry).init(allocator);
            defer fused_tensors.deinit();
            var repacked_f32: std.ArrayList([]f32) = .empty;
            defer repacked_f32.deinit(allocator);
            var config_meta = std.StringHashMap(MetaValue).init(allocator);
            defer config_meta.deinit();
            var owned_strings: std.ArrayList([]u8) = .empty;
            defer owned_strings.deinit(allocator);

            var shard_info = [_]ShardInfo{.{ .data = &.{}, .tensor_base = 0 }};

            var dir = SafeTensorsDir{
                .allocator = allocator,
                .tensors = tensors,
                .fused_tensors = fused_tensors,
                .repacked_f32 = repacked_f32,
                .repacked_u8 = .empty,
                .shard_data = &shard_info,
                .is_awq = smith.valueWithHash(bool, 3),
                .is_hqq = smith.valueWithHash(bool, 4),
                .config_meta = config_meta,
                .vocab = null,
                .merges = null,
                .owned_strings = owned_strings,
            };

            // -- SafeTensorsDir.tensorCount --
            const tc = dir.tensorCount();
            try std.testing.expect(tc >= 1);

            // -- SafeTensorsDir.totalParams --
            const tp = dir.totalParams();
            _ = tp; // result depends on fuzzed dims, just ensure no crash

            // -- SafeTensorsDir.totalBytes --
            const tb = dir.totalBytes();
            try std.testing.expect(tb == 0); // shard_data has empty data

            // -- SafeTensorsDir.format --
            const fmt = dir.format();
            try std.testing.expect(fmt.is_safetensors);
            try std.testing.expect(fmt.getTensor("nonexistent.tensor.xyz") == null);

            // -- SafeTensorsDir.deinit: verify symbol, don't call (would invalidate our stack vars) --
            comptime {
                _ = &SafeTensorsDir.deinit;
            }

            // ── Untrusted file-format parsers (HF shard/index/config/tokenizer JSON) ──
            // Random blobs + structure-aware wrappers so parse* paths are reached.
            var blob: [384]u8 = undefined;
            smith.bytesWithHash(&blob, 10);
            const blob_len = smith.indexWithHash(blob.len + 1, 11);

            // isSafeShardName: path traversal / null-byte rejection
            const safe = isSafeShardName(blob[0..blob_len]);
            if (safe) {
                try std.testing.expect(std.mem.find(u8, blob[0..blob_len], "..") == null);
                try std.testing.expect(std.mem.findScalar(u8, blob[0..blob_len], '/') == null);
                try std.testing.expect(std.mem.findScalar(u8, blob[0..blob_len], 0) == null);
            }

            // skipValue / parseString / parseDType on truncated + nested inputs
            _ = skipValue(blob[0..blob_len], 0) catch {};
            _ = parseString(blob[0..blob_len], 0) catch {};
            _ = parseDType(blob[0..@min(blob_len, 16)]);
            _ = parseU64Slice(blob[0..@min(blob_len, 24)]) catch {};

            // Deep nesting must hit max_json_depth and return error (no stack blowup)
            if (smith.valueWithHash(u8, 12) & 1 == 0) {
                var deep: [max_json_depth * 2 + 8]u8 = undefined;
                @memset(deep[0 .. max_json_depth + 1], '[');
                @memset(deep[max_json_depth + 1 ..][0 .. max_json_depth + 1], ']');
                try std.testing.expectError(error.JsonUnexpected, skipValue(deep[0 .. (max_json_depth + 1) * 2], 0));
            }

            // Structure-aware shard header
            {
                var hdr_json: [512]u8 = undefined;
                const inner = blob[0..@min(blob_len, 48)];
                // Sanitize so wrapper stays syntactically mostly-JSON; mutate fields separately
                var name_san: [48]u8 = undefined;
                const nlen = @min(inner.len, name_san.len);
                for (inner[0..nlen], 0..) |c, i| {
                    name_san[i] = if (c >= 0x20 and c != '"' and c != '\\') c else 'a';
                }
                const dtypes = [_][]const u8{ "F32", "F16", "BF16", "U32", "F8_E4M3", "U8", "I32", "NOPE" };
                const dt = dtypes[smith.indexWithHash(dtypes.len, 13)];
                const written = std.mem.print(&hdr_json,
                    \\{{"__metadata__":{{"x":"y"}},"{s}":{{"dtype":"{s}","shape":[{d},{d}],"data_offsets":[{d},{d}]}}}}
                , .{
                    name_san[0..nlen],
                    dt,
                    smith.valueWithHash(u8, 14),
                    smith.valueWithHash(u8, 15),
                    smith.valueWithHash(u16, 16),
                    smith.valueWithHash(u16, 17),
                }) catch null;
                if (written) |js| {
                    var parse_tensors = std.StringHashMap(TensorEntry).init(allocator);
                    defer parse_tensors.deinit();
                    var owned: std.ArrayList([]u8) = .empty;
                    defer {
                        for (owned.items) |s| allocator.free(s);
                        owned.deinit(allocator);
                    }
                    parseShardHeader(allocator, js, smith.valueWithHash(u8, 18) % 4, &parse_tensors, &owned) catch {};
                    var it = parse_tensors.valueIterator();
                    while (it.next()) |e| {
                        try std.testing.expect(e.data_end >= e.data_start);
                        try std.testing.expect(e.n_dims <= 4);
                    }
                }
                // Pure random bytes through the same entry point
                var junk_tensors = std.StringHashMap(TensorEntry).init(allocator);
                defer junk_tensors.deinit();
                var junk_owned: std.ArrayList([]u8) = .empty;
                defer {
                    for (junk_owned.items) |s| allocator.free(s);
                    junk_owned.deinit(allocator);
                }
                parseShardHeader(allocator, blob[0..blob_len], 0, &junk_tensors, &junk_owned) catch {};

                // Binary framing: u64 LE header length + overflow/bounds (mirrors open())
                var frame: [8]u8 = undefined;
                smith.bytesWithHash(&frame, 21);
                const json_len = std.mem.readInt(u64, &frame, .little);
                const total_header_size = std.math.add(u64, 8, json_len) catch null;
                if (total_header_size) |ths| {
                    const fake_file_size: u64 = smith.valueWithHash(u32, 22);
                    const reject = ths > max_header_json_size or ths > fake_file_size;
                    if (!reject and ths >= 8 and fake_file_size >= ths) {
                        // In-range length: feed the blob as if it were the JSON header
                        var framed_tensors = std.StringHashMap(TensorEntry).init(allocator);
                        defer framed_tensors.deinit();
                        var framed_owned: std.ArrayList([]u8) = .empty;
                        defer {
                            for (framed_owned.items) |s| allocator.free(s);
                            framed_owned.deinit(allocator);
                        }
                        const use_len = @min(blob_len, @as(usize, @intCast(@min(ths - 8, max_header_json_size))));
                        parseShardHeader(allocator, blob[0..use_len], 0, &framed_tensors, &framed_owned) catch {};
                    }
                }
            }

            // Index JSON (weight_map + path traversal)
            {
                var idx_json: [400]u8 = undefined;
                const paths = [_][]const u8{ "model-00001.safetensors", "../escape.safetensors", "a/b.safetensors", "ok.safetensors" };
                const shard = paths[smith.indexWithHash(paths.len, 19)];
                const written = std.mem.print(&idx_json,
                    \\{{"metadata":{{}},"weight_map":{{"w.weight":"{s}","w2.weight":"{s}"}}}}
                , .{ shard, paths[smith.indexWithHash(paths.len, 20)] }) catch null;
                if (written) |js| {
                    var shard_list: std.ArrayList([]const u8) = .empty;
                    defer shard_list.deinit(allocator);
                    var shard_to_idx = std.StringHashMap(usize).init(allocator);
                    defer shard_to_idx.deinit();
                    var owned: std.ArrayList([]u8) = .empty;
                    defer {
                        for (owned.items) |s| allocator.free(s);
                        owned.deinit(allocator);
                    }
                    parseIndexJson(allocator, js, &shard_list, &shard_to_idx, &owned) catch {};
                    for (shard_list.items) |name| {
                        try std.testing.expect(isSafeShardName(name));
                    }
                }
                var shard_list2: std.ArrayList([]const u8) = .empty;
                defer shard_list2.deinit(allocator);
                var shard_to_idx2 = std.StringHashMap(usize).init(allocator);
                defer shard_to_idx2.deinit();
                var owned2: std.ArrayList([]u8) = .empty;
                defer {
                    for (owned2.items) |s| allocator.free(s);
                    owned2.deinit(allocator);
                }
                parseIndexJson(allocator, blob[0..blob_len], &shard_list2, &shard_to_idx2, &owned2) catch {};
            }

            // config.json (nested rope_parameters / text_config)
            {
                var cfg: [400]u8 = undefined;
                const written = std.mem.print(&cfg,
                    \\{{"hidden_size":{d},"text_config":{{"num_layers":{d},"rope_parameters":{{"factor":{d}}}}},"eos_token_id":[{d},{d}],"flag":true}}
                , .{
                    smith.valueWithHash(u16, 21),
                    smith.valueWithHash(u8, 22),
                    smith.valueWithHash(u8, 23),
                    smith.valueWithHash(u16, 24),
                    smith.valueWithHash(u16, 25),
                }) catch null;
                if (written) |js| {
                    var meta = std.StringHashMap(MetaValue).init(allocator);
                    defer meta.deinit();
                    var owned: std.ArrayList([]u8) = .empty;
                    defer {
                        for (owned.items) |s| allocator.free(s);
                        owned.deinit(allocator);
                    }
                    parseConfigJson(allocator, js, &meta, &owned) catch {};
                }
                var meta2 = std.StringHashMap(MetaValue).init(allocator);
                defer meta2.deinit();
                var owned2: std.ArrayList([]u8) = .empty;
                defer {
                    for (owned2.items) |s| allocator.free(s);
                    owned2.deinit(allocator);
                }
                parseConfigJson(allocator, blob[0..blob_len], &meta2, &owned2) catch {};
            }

            // tokenizer.json (vocab + merges + added_tokens)
            {
                var tok: [400]u8 = undefined;
                const written = std.mem.print(&tok,
                    \\{{"model":{{"vocab":{{"a":{d},"b":{d}}},"merges":["a b","b c"]}},"added_tokens":[{{"id":{d},"content":"<pad>"}}]}}
                , .{
                    smith.valueWithHash(u8, 26) % 32,
                    smith.valueWithHash(u8, 27) % 32,
                    smith.valueWithHash(u8, 28) % 64,
                }) catch null;
                if (written) |js| {
                    var vocab: ?[][]u8 = null;
                    var merges: ?[][]u8 = null;
                    var owned: std.ArrayList([]u8) = .empty;
                    defer {
                        if (vocab) |v| allocator.free(v);
                        if (merges) |m| allocator.free(m);
                        for (owned.items) |s| allocator.free(s);
                        owned.deinit(allocator);
                    }
                    parseTokenizerJson(allocator, js, &vocab, &merges, &owned) catch {};
                    if (vocab) |v| try std.testing.expect(v.len <= max_vocab_size);
                }
                var vocab2: ?[][]u8 = null;
                var merges2: ?[][]u8 = null;
                var owned2: std.ArrayList([]u8) = .empty;
                defer {
                    if (vocab2) |v| allocator.free(v);
                    if (merges2) |m| allocator.free(m);
                    for (owned2.items) |s| allocator.free(s);
                    owned2.deinit(allocator);
                }
                parseTokenizerJson(allocator, blob[0..blob_len], &vocab2, &merges2, &owned2) catch {};
            }
        }
    }.f, .{});
}

test "metaFloatAsF32 rejects non-finite and f32-overflowing config values" {
    try std.testing.expectEqual(@as(?f32, 0.5), metaFloatAsF32(0.5));
    try std.testing.expectEqual(@as(?f32, null), metaFloatAsF32(1e300));
    try std.testing.expectEqual(@as(?f32, null), metaFloatAsF32(std.math.inf(f64)));
    try std.testing.expectEqual(@as(?f32, null), metaFloatAsF32(std.math.nan(f64)));
}

test "metaFloatAsU32 rejects non-integral and out-of-range config dimensions" {
    // config.json is untrusted: parseConfigJson stores 8.5 as .float. A
    // truncating cast would turn that into a layer count of 8 and load a
    // silently wrong model, so a fractional dimension is rejected outright.
    try std.testing.expectEqual(@as(?u32, 8), metaFloatAsU32(8.0));
    try std.testing.expectEqual(@as(?u32, 0), metaFloatAsU32(0.0));
    try std.testing.expectEqual(@as(?u32, 248070), metaFloatAsU32(248070.0));
    try std.testing.expectEqual(@as(?u32, null), metaFloatAsU32(8.5));
    try std.testing.expectEqual(@as(?u32, null), metaFloatAsU32(-1.0));
    try std.testing.expectEqual(@as(?u32, null), metaFloatAsU32(std.math.nan(f64)));
    try std.testing.expectEqual(@as(?u32, null), metaFloatAsU32(std.math.inf(f64)));
    try std.testing.expectEqual(@as(?u32, null), metaFloatAsU32(@as(f64, std.math.maxInt(u32)) + 1.0));
}

test "parseConfigJson rejects a fractional layer count as a u32 dimension" {
    const allocator = std.testing.allocator;
    const json =
        \\{"num_hidden_layers": 8.5}
    ;
    var meta = std.StringHashMap(MetaValue).init(allocator);
    defer meta.deinit();
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    try parseConfigJson(allocator, json, &meta, &owned);

    // The raw value still parses (it is preserved for float consumers)...
    const v = meta.get("num_hidden_layers") orelse return error.Missing;
    try std.testing.expectApproxEqAbs(@as(f64, 8.5), v.float, 1e-12);
    // ...but no u32 dimension can be derived from it.
    try std.testing.expectEqual(@as(?u32, null), metaU32(&meta, "num_hidden_layers"));
    try std.testing.expectEqual(@as(?u32, null), metaFloatAsU32(v.float));
}

fn testParseShardHeader(json: []const u8) !void {
    const allocator = std.testing.allocator;
    var tensors = std.StringHashMap(TensorEntry).init(allocator);
    defer tensors.deinit();
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }
    try parseShardHeader(allocator, json, 0, &tensors, &owned);
}

test "parseShardHeader rejects data_offsets shorter than shape x dtype" {
    // 4096 x 4096 F32 is 64 MiB; a 4-byte span would let consumers read past the shard.
    try std.testing.expectError(error.InvalidSafeTensors, testParseShardHeader(
        \\{"w":{"dtype":"F32","shape":[4096,4096],"data_offsets":[0,4]}}
    ));
    try std.testing.expectError(error.InvalidSafeTensors, testParseShardHeader(
        \\{"w":{"dtype":"U8","shape":[8],"data_offsets":[0,9]}}
    ));
    // Exact sizes still load, including a scalar and an unknown dtype.
    try testParseShardHeader(
        \\{"w":{"dtype":"F16","shape":[3,5],"data_offsets":[0,30]},"s":{"dtype":"I32","shape":[],"data_offsets":[32,36]},"x":{"dtype":"I64","shape":[2],"data_offsets":[40,41]}}
    );
}

test "parseShardHeader rejects a shape whose element count overflows" {
    try std.testing.expectError(error.InvalidSafeTensors, testParseShardHeader(
        \\{"w":{"dtype":"F32","shape":[4294967296,4294967296],"data_offsets":[0,0]}}
    ));
    try std.testing.expectError(error.InvalidSafeTensors, testParseShardHeader(
        \\{"w":{"dtype":"I64","shape":[4294967296,4294967296],"data_offsets":[0,0]}}
    ));
}

/// Write a one-tensor shard (`name`, F32, shape [1]) into `dir`.
fn testWriteShard(io: std.Io, dir: std.Io.Dir, file: []const u8, name: []const u8) !void {
    var buf: [256]u8 = undefined;
    const json = try std.mem.print(buf[8..], "{{\"{s}\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}}}", .{name});
    // Pad the header with spaces so the tensor data is 4-byte aligned.
    const json_len = std.mem.alignForward(usize, 8 + json.len, 4) - 8;
    @memset(buf[8 + json.len .. 8 + json_len], ' ');
    std.mem.writeInt(u64, buf[0..8], json_len, .little);
    @memset(buf[8 + json_len ..][0..4], 0);
    try dir.writeFile(io, .{ .sub_path = file, .data = buf[0 .. 8 + json_len + 4] });
}

test "SafeTensorsDir.open falls back to discovery when the index fails partway" {
    const allocator = std.testing.allocator;
    var threaded = std.Io.Threaded.init(allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try testWriteShard(io, tmp.dir, "model-00001-of-00002.safetensors", "a");
    try testWriteShard(io, tmp.dir, "model-00002-of-00002.safetensors", "b");
    // The first shard name is valid and present; the second is rejected, so
    // the index is unusable and both shards must come from discovery.
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data =
        \\{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"../model-00002-of-00002.safetensors"}}
    });

    var path_buf: [64]u8 = undefined;
    const dir_path = try std.mem.print(&path_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var st = try SafeTensorsDir.open(allocator, dir_path);
    defer st.deinit();
    try std.testing.expect(st.tensors.contains("a"));
    try std.testing.expect(st.tensors.contains("b"));
}

test "fuseDs4RoutedExperts leaves a slot null when an expert's scale or weight overruns" {
    const allocator = std.testing.allocator;
    const pa = std.heap.page_allocator;
    const page = std.heap.page_size_min;
    const shard_buf = try pa.alignedAlloc(u8, .fromByteUnits(page), page);
    defer pa.free(shard_buf);
    @memset(shard_buf, 0);
    var shard_data = [_]ShardInfo{.{ .data = shard_buf, .tensor_base = 0 }};

    var tensors = std.StringHashMap(TensorEntry).init(allocator);
    defer tensors.deinit();
    var fused = std.StringHashMap(TensorEntry).init(allocator);
    defer fused.deinit();
    var repacked: std.ArrayList([]align(std.heap.page_size_min) u8) = .empty;
    defer {
        for (repacked.items) |b| pa.free(b);
        repacked.deinit(allocator);
    }
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    // Weight [4, 16] packed bytes, scale [4, 1]. Expert 0 is valid. Expert 1's
    // scale starts inside the shard but its 4x1024 extent runs past it.
    // Expert 2's weight span is shorter than expert 0's shape.
    const w = TensorEntry{ .shard_idx = 0, .data_start = 0, .data_end = 64, .dtype = .unknown, .n_dims = 2, .dims = .{ 4, 16, 0, 0 } };
    var w1 = w;
    w1.data_start = 64;
    w1.data_end = 128;
    var w2 = w;
    w2.data_start = 128;
    w2.data_end = 160;
    w2.dims = .{ 2, 16, 0, 0 };
    const s = TensorEntry{ .shard_idx = 0, .data_start = 256, .data_end = 260, .dtype = .unknown, .n_dims = 2, .dims = .{ 4, 1, 0, 0 } };
    var s1 = s;
    s1.data_start = page - 8;
    s1.data_end = page - 8 + 4096;
    s1.dims = .{ 4, 1024, 0, 0 };
    var s2 = s;
    s2.data_start = 264;
    s2.data_end = 268;
    try tensors.put("layers.0.ffn.experts.0.w1.weight", w);
    try tensors.put("layers.0.ffn.experts.0.w1.scale", s);
    try tensors.put("layers.0.ffn.experts.1.w1.weight", w1);
    try tensors.put("layers.0.ffn.experts.1.w1.scale", s1);
    try tensors.put("layers.0.ffn.experts.2.w1.weight", w2);
    try tensors.put("layers.0.ffn.experts.2.w1.scale", s2);

    try fuseDs4RoutedExperts(allocator, &tensors, &fused, &repacked, &shard_data, 0, 3, "w1", "ffn_gate_exps", &owned);

    const w_tbl: [*]const u64 = @ptrFromInt(fused.get("blk.0.ffn_gate_exps.weight").?.data_start);
    const s_tbl: [*]const u64 = @ptrFromInt(fused.get("blk.0.ffn_gate_exps.scales").?.data_start);
    try std.testing.expectEqual(@as(u64, @intFromPtr(shard_buf.ptr)), w_tbl[0]);
    try std.testing.expectEqual(@as(u64, @intFromPtr(shard_buf.ptr + 256)), s_tbl[0]);
    try std.testing.expectEqual(@as(u64, 0), s_tbl[1]);
    try std.testing.expectEqual(@as(u64, 0), w_tbl[2]);
    try std.testing.expectEqual(@as(u64, 0), s_tbl[2]);
}

test "fuseOneProjection repacks non-contiguous experts and rejects a mis-sized one" {
    const allocator = std.testing.allocator;
    const pa = std.heap.page_allocator;
    const page = std.heap.page_size_min;
    const shard_buf = try pa.alignedAlloc(u8, .fromByteUnits(page), page);
    defer pa.free(shard_buf);
    for (shard_buf, 0..) |*b, i| b.* = @truncate(i);
    var shard_data = [_]ShardInfo{.{ .data = shard_buf, .tensor_base = 0 }};

    var tensors = std.StringHashMap(TensorEntry).init(allocator);
    defer tensors.deinit();
    var fused = std.StringHashMap(TensorEntry).init(allocator);
    defer fused.deinit();
    var repacked_f32: std.ArrayList([]f32) = .empty;
    defer {
        for (repacked_f32.items) |s| allocator.free(s);
        repacked_f32.deinit(allocator);
    }
    var repacked: std.ArrayList([]align(std.heap.page_size_min) u8) = .empty;
    defer {
        for (repacked.items) |b| pa.free(b);
        repacked.deinit(allocator);
    }
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }

    // Weight [2, 4] (8 bytes), scale [2, 1] (2 bytes); expert 1 sits after a gap.
    const w0 = TensorEntry{ .shard_idx = 0, .data_start = 0, .data_end = 8, .dtype = .nvfp4, .n_dims = 2, .dims = .{ 2, 4, 0, 0 } };
    var w1 = w0;
    w1.data_start = 100;
    w1.data_end = 108;
    const s0 = TensorEntry{ .shard_idx = 0, .data_start = 200, .data_end = 202, .dtype = .fp8_e4m3, .n_dims = 2, .dims = .{ 2, 1, 0, 0 } };
    var s1 = s0;
    s1.data_start = 300;
    s1.data_end = 302;
    try tensors.put("layers.0.mlp.experts.0.gate_proj.weight_packed", w0);
    try tensors.put("layers.0.mlp.experts.1.gate_proj.weight_packed", w1);
    try tensors.put("layers.0.mlp.experts.0.gate_proj.weight_scale", s0);
    try tensors.put("layers.0.mlp.experts.1.gate_proj.weight_scale", s1);

    try fuseOneProjection(allocator, &tensors, &fused, &repacked_f32, &repacked, &shard_data, &owned, "", 0, 2, "gate_proj", "ffn_gate_exps.weight", "ffn_gate_exps.scales", false);
    const fw = fused.get("blk.0.ffn_gate_exps.weight").?;
    const w_out: [*]const u8 = @ptrFromInt(fw.data_start);
    try std.testing.expectEqualSlices(u8, shard_buf[0..8], w_out[0..8]);
    try std.testing.expectEqualSlices(u8, shard_buf[100..108], w_out[8..16]);

    // Expert 1 now spans 4 bytes: copying 8 would pull in the next tensor.
    w1.data_end = 104;
    w1.dims = .{ 1, 4, 0, 0 };
    try tensors.put("layers.0.mlp.experts.1.gate_proj.weight_packed", w1);
    try std.testing.expectError(error.InvalidSafeTensors, fuseOneProjection(allocator, &tensors, &fused, &repacked_f32, &repacked, &shard_data, &owned, "", 0, 2, "gate_proj", "ffn_gate_exps.weight", "ffn_gate_exps.scales", false));

    // A missing expert must not run as zero weights.
    _ = tensors.remove("layers.0.mlp.experts.1.gate_proj.weight_packed");
    try std.testing.expectError(error.InvalidSafeTensors, fuseOneProjection(allocator, &tensors, &fused, &repacked_f32, &repacked, &shard_data, &owned, "", 0, 2, "gate_proj", "ffn_gate_exps.weight", "ffn_gate_exps.scales", false));
}

test "getTensorImpl survives an HF name that fills the name buffer" {
    const allocator = std.testing.allocator;
    var st = SafeTensorsDir{
        .allocator = allocator,
        .tensors = .init(allocator),
        .shard_data = &.{},
        .is_hqq = true,
        .config_meta = .init(allocator),
        .vocab = null,
        .merges = null,
        .owned_strings = .empty,
        .fused_tensors = .init(allocator),
        .repacked_f32 = .empty,
        .repacked_u8 = .empty,
    };
    defer {
        st.tensors.deinit();
        st.config_meta.deinit();
        st.fused_tensors.deinit();
    }
    // "layers.{225 digits}.self_attn.q_proj.weight" is exactly name_buf_size
    // bytes, so swapping ".weight" for ".qweight" needs one byte more.
    const digits: [225]u8 = @splat('1');
    const name = "blk." ++ digits ++ ".attn_q.weight";
    try std.testing.expectEqual(name_buf_size, "layers.".len + digits.len + ".self_attn.q_proj.weight".len);
    try std.testing.expectEqual(@as(?TensorInfo, null), SafeTensorsDir.getTensorImpl(&st, name));
}

fn testParseMergesOom(allocator: Allocator) !void {
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }
    var merges: ?[][]u8 = null;
    _ = try parseMerges(allocator, "[[\"a\",\"b\"],\"c d\",[\"e\",\"f\"]]", 0, &merges, &owned);
    allocator.free(merges.?);
}

test "parseMerges frees every allocation on OOM" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, testParseMergesOom, .{});
}

test "parseAddedTokens skips an entry whose id is not an integer" {
    const allocator = std.testing.allocator;
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| allocator.free(s);
        owned.deinit(allocator);
    }
    var vocab: ?[][]u8 = try allocator.alloc([]u8, 2);
    defer allocator.free(vocab.?);
    vocab.?[0] = @constCast("<unk>");
    vocab.?[1] = @constCast("a");
    _ = try parseAddedTokens(allocator, "[{\"id\":\"x\",\"content\":\"evil\"},{\"id\":1,\"content\":\"b\"}]", 0, &vocab, &owned);
    try std.testing.expectEqualStrings("<unk>", vocab.?[0]);
    try std.testing.expectEqualStrings("b", vocab.?[1]);
}
