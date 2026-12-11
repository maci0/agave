//! Model format abstraction.
//! Implementations: gguf.zig, safetensors.zig

const std = @import("std");
const builtin = @import("builtin");

/// Supported tensor data types, canonical definition in `dtype.zig`,
/// re-exported here for loader-side consumers.
pub const DType = @import("dtype.zig").DType;

/// Bounded JSON string escaping, canonical definition in `json_string.zig`,
/// re-exported here so CLI and benchmark output use the format dispatcher
/// instead of importing the server layer for a leaf codec.
pub const jsonEscapeBounded = @import("json_string.zig").jsonEscapeBounded;

pub const arch_key_buf_size: usize = 256;
const layer_name_buf_size: usize = 128;

/// Weight tensor suffixes to prefetch, covers the most bandwidth-heavy
/// tensors (GEMV projections and expert weights). Norms are tiny and
/// almost always cache-resident, so they're excluded.
const prefetch_suffixes = [_][]const u8{
    "attn_q.weight",      "attn_k.weight",        "attn_v.weight",
    "attn_qkv.weight",    "attn_output.weight",   "ffn_gate.weight",
    "ffn_up.weight",      "ffn_down.weight",      "ffn_gate_exps.weight",
    "ffn_up_exps.weight", "ffn_down_exps.weight", "ssm_in.weight",
    "ssm_out.weight",
};

fn formatNullMetaU64Array(_: *anyopaque, _: []const u8) ?[]const u64 {
    return null;
}

/// Tensor metadata from a model file
pub const TensorInfo = struct {
    name: []const u8,
    n_dims: u32,
    dims: [4]u64 = .{ 0, 0, 0, 0 },
    dtype: DType,
    data_ptr: [*]const u8,

    /// Returns the total number of elements (product of all dimensions).
    pub fn numElements(self: *const TensorInfo) usize {
        var n: usize = 1;
        for (0..self.n_dims) |i| n = std.math.mul(usize, n, std.math.cast(usize, self.dims[i]) orelse return 0) catch return 0;
        return n;
    }

    /// Compute the raw byte size of this tensor's data on disk.
    /// Accounts for quantization block structure (e.g., Q4_K = 144 bytes per
    /// 256-element super-block). Uses ceiling division to match gguf.zig's
    /// tensorBytes, correctly handles non-block-aligned element counts.
    /// Used by prefetchLayer to size madvise hints.
    pub fn dataByteLen(self: *const TensorInfo) usize {
        return self.byteLenFor(self.numElements());
    }

    /// Raw byte size of `n` elements at this tensor's dtype. Separate from
    /// `dataByteLen` so a single row can be sized for `Format.prefetchRows`.
    pub fn byteLenFor(self: *const TensorInfo, n: usize) usize {
        if (n == 0) return 0;
        const maxInt = std.math.maxInt(usize);
        return switch (self.dtype) {
            .f32 => std.math.mul(usize, n, 4) catch maxInt,
            .f16, .bf16 => std.math.mul(usize, n, 2) catch maxInt,
            .fp8_e4m3, .fp8_e5m2 => n,
            .q8_0 => std.math.mul(usize, ceilDiv(n, 32), 34) catch maxInt,
            .q4_0, .iq4_nl => std.math.mul(usize, ceilDiv(n, 32), 18) catch maxInt,
            .q4_1 => std.math.mul(usize, ceilDiv(n, 32), 20) catch maxInt,
            .q5_0 => std.math.mul(usize, ceilDiv(n, 32), 22) catch maxInt,
            .q5_1 => std.math.mul(usize, ceilDiv(n, 32), 24) catch maxInt,
            .q4_k => std.math.mul(usize, ceilDiv(n, 256), 144) catch maxInt,
            .q5_k => std.math.mul(usize, ceilDiv(n, 256), 176) catch maxInt,
            .q6_k => std.math.mul(usize, ceilDiv(n, 256), 210) catch maxInt,
            .q2_k => std.math.mul(usize, ceilDiv(n, 256), 84) catch maxInt,
            .q3_k => std.math.mul(usize, ceilDiv(n, 256), 110) catch maxInt,
            .iq4_xs => std.math.mul(usize, ceilDiv(n, 256), 136) catch maxInt,
            .iq3_xxs => std.math.mul(usize, ceilDiv(n, 256), 98) catch maxInt,
            .iq3_s => std.math.mul(usize, ceilDiv(n, 256), 110) catch maxInt,
            .iq2_xxs => std.math.mul(usize, ceilDiv(n, 256), 66) catch maxInt,
            .iq2_xs => std.math.mul(usize, ceilDiv(n, 256), 74) catch maxInt,
            .iq2_s => std.math.mul(usize, ceilDiv(n, 256), 82) catch maxInt,
            .iq1_s => std.math.mul(usize, ceilDiv(n, 256), 50) catch maxInt,
            .iq1_m => std.math.mul(usize, ceilDiv(n, 256), 56) catch maxInt,
            .tq1_0 => std.math.mul(usize, ceilDiv(n, 256), 54) catch maxInt,
            .tq2_0 => std.math.mul(usize, ceilDiv(n, 256), 66) catch maxInt,
            .mxfp4 => std.math.mul(usize, ceilDiv(n, 32), 17) catch maxInt,
            .nvfp4 => std.math.mul(usize, ceilDiv(n, 16), 9) catch maxInt,
            // HQQ: tensor dims already account for nibble packing ([n_out, k_in/2] uint8),
            // so numElements() returns the packed count. Each element = 1 byte.
            .hqq => n,
            .mlx_q, .gptq, .awq, .unknown => std.math.mul(usize, n, 4) catch maxInt,
        };
    }
};

/// Byte offset of `row` within a tensor of `total` bytes, or null when the
/// row does not fit. A hashed row index can exceed the table (a truncated or
/// mismatched file), and madvise on a range past the mapping would fail for
/// every row rather than skipping the one bad one.
fn rowSpan(row: u32, row_bytes: usize, total: usize) ?usize {
    const off = std.math.mul(usize, row, row_bytes) catch return null;
    if (off >= total or total - off < row_bytes) return null;
    return off;
}

/// Ceiling division with overflow-safe addition, matching gguf.zig's tensorBytes pattern.
/// Returns `ceil(n / bs)`, saturating to maxInt(usize) on overflow.
fn ceilDiv(n: usize, comptime bs: usize) usize {
    return (std.math.add(usize, n, bs - 1) catch std.math.maxInt(usize)) / bs;
}

/// Model format interface, all model loading goes through this
pub const Format = struct {
    ptr: *anyopaque,
    vtable: *const VTable,
    /// True when loaded from SafeTensors (HF conventions for tensor layout).
    /// False for GGUF (llama.cpp conventions). Models use this to select the
    /// correct Q/K/V split order, GQA head mapping, and weight pre-processing.
    is_safetensors: bool = false,
    /// GGUF file descriptor for pread-based SSD streaming.
    /// Set when loading from GGUF with SSD streaming enabled.
    /// Used by expert cache to pread() weights into Metal buffers.
    file_fd: i32 = -1,
    /// Base address of the mmap'd data section (for computing file offsets).
    mmap_base: ?[*]const u8 = null,

    /// Virtual function table for the Format dispatcher.
    /// Each format implementation (GGUF, SafeTensors) provides these function pointers
    /// to enable polymorphic tensor/metadata lookup without runtime type checks.
    pub const VTable = struct {
        get_tensor: *const fn (self: *anyopaque, name: []const u8) ?TensorInfo,
        get_meta_str: *const fn (self: *anyopaque, key: []const u8) ?[]const u8,
        get_meta_u32: *const fn (self: *anyopaque, key: []const u8) ?u32,
        get_meta_f32: *const fn (self: *anyopaque, key: []const u8) ?f32,
        get_meta_u32_array: *const fn (self: *anyopaque, key: []const u8) ?[]const u32,
        /// Optional: uint64 arrays (qwen4exp PLE multipliers/offsets). Default returns null.
        get_meta_u64_array: *const fn (self: *anyopaque, key: []const u8) ?[]const u64 = formatNullMetaU64Array,
        get_vocab: *const fn (self: *anyopaque) ?[]const []const u8,
        get_merges: *const fn (self: *anyopaque) ?[]const []const u8,
        /// Free large repacked weight buffers after their device uploads
        /// (CUDA path — the host copies are dead weight). No-op for formats
        /// without repacked buffers.
        release_repacked: *const fn (self: *anyopaque) void,
        /// Free one large repacked buffer (host copy) after its device upload.
        free_repacked_tensor: *const fn (self: *anyopaque, ptr: [*]const u8) void,
        /// Lazily resolve this model's per-layer prefetch ranges. Goes through
        /// the vtable so each loader keeps ownership of its allocator.
        get_prefetch_plan: *const fn (self: *anyopaque) *PrefetchPlan = formatNullPrefetchPlan,
    };

    /// Look up a tensor by name, returning its metadata and data pointer.
    pub fn getTensor(self: Format, name: []const u8) ?TensorInfo {
        return self.vtable.get_tensor(self.ptr, name);
    }
    /// Free large repacked weight buffers (host copies) after their device
    /// uploads — see SafeTensorsDir.releaseRepacked.
    pub fn releaseRepacked(self: Format) void {
        self.vtable.release_repacked(self.ptr);
    }
    /// Free one large repacked host buffer after its device upload.
    pub fn freeRepackedTensor(self: Format, ptr: [*]const u8) void {
        self.vtable.free_repacked_tensor(self.ptr, ptr);
    }
    /// Get a string metadata value by key.
    pub fn getMetaStr(self: Format, key: []const u8) ?[]const u8 {
        return self.vtable.get_meta_str(self.ptr, key);
    }
    /// Get a u32 metadata value by key.
    pub fn getMetaU32(self: Format, key: []const u8) ?u32 {
        return self.vtable.get_meta_u32(self.ptr, key);
    }
    /// Get an f32 metadata value by key.
    pub fn getMetaF32(self: Format, key: []const u8) ?f32 {
        return self.vtable.get_meta_f32(self.ptr, key);
    }
    /// Get a u32 array metadata value by key (e.g., EOG token IDs).
    pub fn getMetaU32Array(self: Format, key: []const u8) ?[]const u32 {
        return self.vtable.get_meta_u32_array(self.ptr, key);
    }
    /// Get a u64 array metadata value by key (e.g., PLE n-gram multipliers).
    pub fn getMetaU64Array(self: Format, key: []const u8) ?[]const u64 {
        return self.vtable.get_meta_u64_array(self.ptr, key);
    }
    /// Get the first element of a u32 array metadata value.
    pub fn getMetaArrayFirstU32(self: Format, key: []const u8) ?u32 {
        const arr = self.vtable.get_meta_u32_array(self.ptr, key) orelse return null;
        return if (arr.len > 0) arr[0] else null;
    }
    /// Get the tokenizer vocabulary array.
    pub fn getVocab(self: Format) ?[]const []const u8 {
        return self.vtable.get_vocab(self.ptr);
    }
    /// Get the tokenizer merge rules array.
    pub fn getMerges(self: Format) ?[]const []const u8 {
        return self.vtable.get_merges(self.ptr);
    }

    /// Get a u32 metadata value with architecture-prefixed key (e.g., "gemma3.block_count").
    pub fn getArchU32(self: Format, arch: []const u8, suffix: []const u8) ?u32 {
        var buf: [arch_key_buf_size]u8 = undefined;
        const key = std.mem.print(&buf, "{s}.{s}", .{ arch, suffix }) catch return null;
        return self.getMetaU32(key);
    }
    /// Get the first element of a u32 array metadata value with architecture-prefixed key.
    /// Used for per-layer arrays like attention.head_count_kv in Gemma 4.
    pub fn getArchArrayFirstU32(self: Format, arch: []const u8, suffix: []const u8) ?u32 {
        var buf: [arch_key_buf_size]u8 = undefined;
        const key = std.mem.print(&buf, "{s}.{s}", .{ arch, suffix }) catch return null;
        return self.getMetaArrayFirstU32(key);
    }
    /// Get an f32 metadata value with architecture-prefixed key.
    pub fn getArchF32(self: Format, arch: []const u8, suffix: []const u8) ?f32 {
        var buf: [arch_key_buf_size]u8 = undefined;
        const key = std.mem.print(&buf, "{s}.{s}", .{ arch, suffix }) catch return null;
        return self.getMetaF32(key);
    }
    /// Get a u32 array with architecture-prefixed key (e.g. "qwen4exp.ple.layers").
    pub fn getArchU32Array(self: Format, arch: []const u8, suffix: []const u8) ?[]const u32 {
        var buf: [arch_key_buf_size]u8 = undefined;
        const key = std.mem.print(&buf, "{s}.{s}", .{ arch, suffix }) catch return null;
        return self.getMetaU32Array(key);
    }
    /// Get a u64 array with architecture-prefixed key (e.g. "qwen4exp.ple.layer_multipliers").
    pub fn getArchU64Array(self: Format, arch: []const u8, suffix: []const u8) ?[]const u64 {
        var buf: [arch_key_buf_size]u8 = undefined;
        const key = std.mem.print(&buf, "{s}.{s}", .{ arch, suffix }) catch return null;
        return self.getMetaU64Array(key);
    }

    /// Look up a layer-prefixed tensor by index and suffix.
    /// E.g., layerTensor(3, "attn_q.weight") looks up "blk.3.attn_q.weight".
    pub fn layerTensor(self: Format, li: u32, suffix: []const u8) ?TensorInfo {
        var buf: [layer_name_buf_size]u8 = undefined;
        const name = std.mem.print(&buf, "blk.{d}.{s}", .{ li, suffix }) catch return null;
        return self.getTensor(name);
    }

    /// True when a conv1d weight is MLX-native `[C, K, 1]` (last dim 1).
    /// HuggingFace stores `[C, 1, K]`. MLX sanitize() also bakes RMSNorm `+1`.
    pub fn conv1dIsMlxNative(t: TensorInfo) bool {
        return t.n_dims >= 2 and t.dims[t.n_dims - 1] == 1;
    }

    /// True when Qwen3.5/3.8 SafeTensors already store shifted RMSNorm gammas
    /// (`y = w * rms(x)` with w = 1+hf_w). Detected via MLX conv1d layout.
    pub fn qwen35MlxNormsShifted(self: Format) bool {
        const conv = self.layerTensor(0, "ssm_conv1d.weight") orelse return false;
        return conv1dIsMlxNative(conv);
    }

    /// One resolved prefetch target: an already-page-aligned address range.
    /// Built once per layer on the first `prefetchLayer` call, then replayed on
    /// every later call for that layer.
    pub const PrefetchRange = struct {
        ptr: [*]u8,
        len: usize,
    };

    /// Resolved prefetch targets for every layer, built lazily on the loader
    /// behind the format vtable (see `buildPrefetchPlan` below).
    pub const PrefetchPlan = struct {
        /// Indexed by layer, each entry holds that layer's page-aligned
        /// targets. The outer slice is never reallocated, so the hot path
        /// reads it without touching the allocator.
        ranges: []const []const PrefetchRange,
        /// Highest layer index already hinted. Layers are walked in ascending
        /// order, so a request at or below this one has already been issued
        /// and the weights it names are resident: re-hinting them would cost a
        /// syscall per tensor per layer per token for no benefit. The first
        /// full forward pass still issues every hint, which is the pass that
        /// actually faults the pages in.
        issued_through: std.atomic.Value(u32) = .init(0),
        /// Owns the flat buffer the per-layer slices in `ranges` point into,
        /// so the plan frees every allocation it made.
        backing: []const PrefetchRange = &.{},

        /// Release the plan and its backing buffer. `allocator` must be the
        /// allocator `buildPrefetchPlan` was called with.
        pub fn deinit(plan: *Format.PrefetchPlan, allocator: std.mem.Allocator) void {
            if (plan.backing.len != 0) allocator.free(plan.backing);
            allocator.free(plan.ranges);
            allocator.destroy(plan);
        }
    };

    /// Hint the OS to prefetch the next layer's weight tensors into memory.
    /// Issues madvise(WILL_NEED) on all known weight tensors for the given
    /// layer index. No-op when tensors are already resident or on non-POSIX.
    /// Call with `li + 1` at the top of each layer's forward pass to overlap
    /// I/O with the current layer's computation.
    ///
    /// Cost: the per-layer ranges are resolved once and cached on the loader,
    /// and each layer is hinted at most once per process (see
    /// `PrefetchPlan.issued_through`). After the first forward pass this is a
    /// load, a compare and a branch — no string formatting, no hash lookups and
    /// no syscalls — as the hot path requires. The hints also stop being useful
    /// once the weights are resident, which is what the gate keys off.
    pub fn prefetchLayer(self: Format, layer_idx: u32) void {
        if (comptime builtin.target.os.tag == .freestanding) return;
        const plan = self.vtable.get_prefetch_plan(self.ptr);
        if (layer_idx <= plan.issued_through.load(.acquire)) return;
        // Callers pass `li + 1`, so the last layer asks for an index one past
        // the plan; anything else out of range is a miss, same as the
        // name-lookup miss this replaced. A miss must not consume the
        // one-shot gate, or the final layer would suppress every hint.
        if (layer_idx >= plan.ranges.len) return;
        for (plan.ranges[layer_idx]) |r| prefetchRegion(r.ptr, r.len);
        plan.issued_through.store(layer_idx, .release);
    }

    /// Hint the OS to fetch a scattered set of rows out of one tensor.
    ///
    /// For a table too large to page in whole, `prefetchLayer` is the wrong
    /// tool: it would pull the entire tensor for the handful of rows a token
    /// touches. Qwen4Exp's per-layer token embedding is the case that needs
    /// this, where every token reads `ple_n_heads` rows hashed out of a table
    /// in the tens of billions of parameters. Issuing the hints up front lets
    /// the kernel start all of them at once instead of taking one blocking
    /// major fault per row.
    ///
    /// `elems_per_row` is the row width in elements, not bytes. Rows past the
    /// end of the tensor are skipped. No-op on freestanding.
    ///
    /// Hot-path exception: this issues one madvise per row per call, and the
    /// caller runs it every token. The rows differ per token, so the
    /// once-per-layer gate `prefetchLayer` uses does not apply, and a lossy
    /// "already hinted" filter would stop hinting rows that were never
    /// touched. The syscalls replace blocking major faults on the same rows.
    pub fn prefetchRows(_: Format, tensor: TensorInfo, rows: []const u32, elems_per_row: usize) void {
        const row_bytes = tensor.byteLenFor(elems_per_row);
        if (row_bytes == 0) return;
        const total = tensor.dataByteLen();
        for (rows) |row| {
            const span = rowSpan(row, row_bytes, total) orelse continue;
            prefetchRegion(@as([*]u8, @ptrCast(@constCast(tensor.data_ptr))) + span, row_bytes);
        }
    }

    /// Detect the quantization scheme name by probing well-known weight tensors.
    /// Checks for SafeTensors NVFP4 scale tensors first, then probes the dtype
    /// of common layer-0/layer-1 weight tensors.
    pub fn getQuantName(self: Format) []const u8 {
        // SafeTensors NVFP4: scale tensors present alongside U8/U32 weights
        if (self.getTensor("backbone.layers.0.mixer.in_proj.scales") != null or
            self.getTensor("backbone.layers.0.mixer.in_proj.weight_scale") != null) return "NVFP4";

        // MoE expert weights first, they dominate model size and represent
        // the primary quantization for MoE architectures (GPT-OSS, Nemotron-Nano, GLM-4).
        const test_names = [_][]const u8{ "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.attn_q.weight", "blk.0.attn_qkv.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ssm_in.weight", "blk.1.ffn_up.weight", "output.weight" };
        for (test_names) |tname| {
            if (self.getTensor(tname)) |t| {
                return switch (t.dtype) {
                    .f32 => "F32",
                    .f16 => "F16",
                    .bf16 => "BF16",
                    .q2_k => "Q2_K",
                    .q3_k => "Q3_K",
                    .q4_0 => "Q4_0",
                    .q4_1 => "Q4_1",
                    .q4_k => "Q4_K",
                    .q5_0 => "Q5_0",
                    .q5_1 => "Q5_1",
                    .q5_k => "Q5_K",
                    .q6_k => "Q6_K",
                    .q8_0 => "Q8_0",
                    .iq4_xs => "IQ4_XS",
                    .iq4_nl => "IQ4_NL",
                    .iq3_xxs => "IQ3_XXS",
                    .iq3_s => "IQ3_S",
                    .iq2_xxs => "IQ2_XXS",
                    .iq2_xs => "IQ2_XS",
                    .iq2_s => "IQ2_S",
                    .iq1_s => "IQ1_S",
                    .iq1_m => "IQ1_M",
                    .fp8_e4m3 => "FP8_E4M3",
                    .fp8_e5m2 => "FP8_E5M2",
                    .nvfp4 => "NVFP4",
                    .mxfp4 => "MXFP4",
                    .tq1_0 => "TQ1_0",
                    .tq2_0 => "TQ2_0",
                    .mlx_q => "MLX-Q",
                    .gptq => "GPTQ",
                    .awq => "AWQ",
                    .hqq => "HQQ",
                    .unknown => "unknown",
                };
            }
        }
        return "unknown";
    }
};

/// Issue madvise(WILL_NEED) on a byte range to hint the OS to page it in.
/// Aligns the range to page boundaries as required by madvise.
fn prefetchRegion(data: [*]const u8, len: usize) void {
    const r = pageAlignedRange(data, len) orelse return;
    std.posix.madvise(@alignCast(@constCast(r.ptr)), r.len, std.posix.MADV.WILLNEED) catch |err| {
        std.log.debug("prefetchLayer: madvise failed: {t}", .{err});
    };
}

/// GGUF file format implementation, re-exported so callers use format.zig as the single import.
pub const GGUFFile = @import("gguf.zig").GGUFFile;
/// GGUF tensor metadata, re-exported for `lora.zig` merge code that operates
/// on `GGUFFile.tensors` directly. Distinct from `TensorInfo` above (the
/// format-agnostic view); a `gguf.TensorInfo` is not a `format.TensorInfo`.
pub const GgufTensorInfo = @import("gguf.zig").TensorInfo;
/// GGUF metadata value union, re-exported for `lora.zig` test fixtures.
pub const GgufMetaValue = @import("gguf.zig").MetaValue;
/// GGUF raw type tag, re-exported for `lora.zig` test fixtures.
pub const GgmlType = @import("gguf.zig").GGMLType;

/// Resolve the per-layer prefetch plan for a loader, building it on first use.
/// Every weight tensor's page range is resolved once here, so
/// `Format.prefetchLayer` never formats a name or hashes a lookup afterwards.
pub fn buildPrefetchPlan(
    allocator: std.mem.Allocator,
    get_tensor: *const fn (*anyopaque, []const u8) ?TensorInfo,
    ptr: *anyopaque,
    n_layers: u32,
) !*Format.PrefetchPlan {
    const plan = try allocator.create(Format.PrefetchPlan);
    errdefer allocator.destroy(plan);

    const layers = try allocator.alloc([]const Format.PrefetchRange, n_layers);
    errdefer allocator.free(layers);
    // Worst case every layer resolves every suffix; sized up front so the
    // build loop never reallocates and the resulting slices are stable.
    const total = try allocator.alloc(Format.PrefetchRange, @as(usize, n_layers) * prefetch_suffixes.len);
    errdefer allocator.free(total);

    var scratch: [layer_name_buf_size]u8 = undefined;
    var count: usize = 0;
    for (0..n_layers) |li| {
        const base = count;
        for (prefetch_suffixes) |suffix| {
            const name = std.mem.print(&scratch, "blk.{d}.{s}", .{ li, suffix }) catch continue;
            const info = (get_tensor(ptr, name) orelse continue);
            const range = pageAlignedRange(info.data_ptr, info.dataByteLen()) orelse continue;
            total[count] = range;
            count += 1;
        }
        layers[li] = total[base..count];
    }

    plan.* = .{ .ranges = layers, .backing = total };
    return plan;
}

fn formatNullPrefetchPlan(_: *anyopaque) *Format.PrefetchPlan {
    // Reached only when an implementation leaves `get_prefetch_plan` unset;
    // an empty plan makes prefetchLayer a no-op instead of a crash.
    return &empty_prefetch_plan;
}

/// Shared empty plan returned when a loader has no plan to offer.
pub var empty_prefetch_plan: Format.PrefetchPlan = .{ .ranges = &.{} };

/// Page-align a byte range for madvise, or null when it is empty or overflows.
fn pageAlignedRange(data: [*]const u8, len: usize) ?Format.PrefetchRange {
    if (comptime builtin.target.os.tag == .freestanding) return null;
    if (len == 0) return null;
    const page = std.heap.page_size_min;
    const addr = @intFromPtr(data);
    const start = std.mem.alignBackward(usize, addr, page);
    const addr_end = std.math.add(usize, addr, len) catch return null;
    const end = std.mem.alignForward(usize, addr_end, page);
    return .{ .ptr = @ptrFromInt(start), .len = end - start };
}

/// SafeTensors directory loader, re-exported so callers use format.zig as the single import.
pub const SafeTensorsDir = @import("safetensors.zig").SafeTensorsDir;

// ── Tests ─────────────────────────────────────────────────────────

test "TensorInfo numElements" {
    var dummy: u8 = 0;
    const t = TensorInfo{
        .name = "test",
        .n_dims = 2,
        .dims = .{ 3, 4, 0, 0 },
        .dtype = .f32,
        .data_ptr = @as([*]const u8, @ptrCast(&dummy)),
    };
    try std.testing.expectEqual(@as(usize, 12), t.numElements());
}

test "conv1dIsMlxNative last dim 1 vs HuggingFace last dim K" {
    var dummy: u8 = 0;
    const mlx = TensorInfo{
        .name = "blk.0.ssm_conv1d.weight",
        .n_dims = 3,
        .dims = .{ 10240, 4, 1, 0 },
        .dtype = .bf16,
        .data_ptr = @as([*]const u8, @ptrCast(&dummy)),
    };
    const hf = TensorInfo{
        .name = "blk.0.ssm_conv1d.weight",
        .n_dims = 3,
        .dims = .{ 10240, 1, 4, 0 },
        .dtype = .bf16,
        .data_ptr = @as([*]const u8, @ptrCast(&dummy)),
    };
    try std.testing.expect(Format.conv1dIsMlxNative(mlx));
    try std.testing.expect(!Format.conv1dIsMlxNative(hf));
}

test "TensorInfo numElements scalar" {
    var dummy: u8 = 0;
    const t = TensorInfo{
        .name = "scalar",
        .n_dims = 0,
        .dims = .{ 0, 0, 0, 0 },
        .dtype = .f32,
        .data_ptr = @as([*]const u8, @ptrCast(&dummy)),
    };
    try std.testing.expectEqual(@as(usize, 1), t.numElements());
}

test "TensorInfo numElements 1D" {
    var dummy: u8 = 0;
    const t = TensorInfo{
        .name = "vec",
        .n_dims = 1,
        .dims = .{ 128, 0, 0, 0 },
        .dtype = .f32,
        .data_ptr = @as([*]const u8, @ptrCast(&dummy)),
    };
    try std.testing.expectEqual(@as(usize, 128), t.numElements());
}

test "TensorInfo numElements 4D" {
    var dummy: u8 = 0;
    const t = TensorInfo{
        .name = "weight",
        .n_dims = 4,
        .dims = .{ 2, 3, 4, 5 },
        .dtype = .f32,
        .data_ptr = @as([*]const u8, @ptrCast(&dummy)),
    };
    try std.testing.expectEqual(@as(usize, 120), t.numElements());
}

test "TensorInfo dataByteLen f32" {
    var dummy: u8 = 0;
    const t = TensorInfo{ .name = "w", .n_dims = 1, .dims = .{ 256, 0, 0, 0 }, .dtype = .f32, .data_ptr = @as([*]const u8, @ptrCast(&dummy)) };
    try std.testing.expectEqual(@as(usize, 256 * 4), t.dataByteLen());
}

test "TensorInfo dataByteLen f16" {
    var dummy: u8 = 0;
    const t = TensorInfo{ .name = "w", .n_dims = 1, .dims = .{ 256, 0, 0, 0 }, .dtype = .f16, .data_ptr = @as([*]const u8, @ptrCast(&dummy)) };
    try std.testing.expectEqual(@as(usize, 256 * 2), t.dataByteLen());
}

test "TensorInfo dataByteLen q4_0" {
    var dummy: u8 = 0;
    // Q4_0: 18 bytes per 32-element block
    const t = TensorInfo{ .name = "w", .n_dims = 1, .dims = .{ 256, 0, 0, 0 }, .dtype = .q4_0, .data_ptr = @as([*]const u8, @ptrCast(&dummy)) };
    try std.testing.expectEqual(@as(usize, (256 / 32) * 18), t.dataByteLen());
}

test "TensorInfo dataByteLen q4_k" {
    var dummy: u8 = 0;
    // Q4_K: 144 bytes per 256-element super-block
    const t = TensorInfo{ .name = "w", .n_dims = 1, .dims = .{ 256, 0, 0, 0 }, .dtype = .q4_k, .data_ptr = @as([*]const u8, @ptrCast(&dummy)) };
    try std.testing.expectEqual(@as(usize, 144), t.dataByteLen());
}

test "TensorInfo dataByteLen q8_0" {
    var dummy: u8 = 0;
    // Q8_0: 34 bytes per 32-element block
    const t = TensorInfo{ .name = "w", .n_dims = 1, .dims = .{ 256, 0, 0, 0 }, .dtype = .q8_0, .data_ptr = @as([*]const u8, @ptrCast(&dummy)) };
    try std.testing.expectEqual(@as(usize, (256 / 32) * 34), t.dataByteLen());
}

test "TensorInfo dataByteLen zero elements" {
    var dummy: u8 = 0;
    const t = TensorInfo{ .name = "w", .n_dims = 1, .dims = .{ 0, 0, 0, 0 }, .dtype = .f32, .data_ptr = @as([*]const u8, @ptrCast(&dummy)) };
    try std.testing.expectEqual(@as(usize, 0), t.dataByteLen());
}

test "TensorInfo dataByteLen q6_k" {
    var dummy: u8 = 0;
    // Q6_K: 210 bytes per 256-element super-block
    const t = TensorInfo{ .name = "w", .n_dims = 1, .dims = .{ 512, 0, 0, 0 }, .dtype = .q6_k, .data_ptr = @as([*]const u8, @ptrCast(&dummy)) };
    try std.testing.expectEqual(@as(usize, (512 / 256) * 210), t.dataByteLen());
}

test "TensorInfo dataByteLen all quantized dtypes" {
    var dummy: u8 = 0;
    const ptr: [*]const u8 = @ptrCast(&dummy);

    // Each test: 256 elements, verify byte calculation
    const quant_tests = [_]struct { DType, usize }{
        // Scalar types
        .{ .f32, 256 * 4 },
        .{ .f16, 256 * 2 },
        .{ .bf16, 256 * 2 },
        .{ .fp8_e4m3, 256 },
        .{ .fp8_e5m2, 256 },
        // 32-element block types
        .{ .q8_0, (256 / 32) * 34 },
        .{ .q4_0, (256 / 32) * 18 },
        .{ .iq4_nl, (256 / 32) * 18 },
        .{ .q4_1, (256 / 32) * 20 },
        .{ .q5_0, (256 / 32) * 22 },
        .{ .q5_1, (256 / 32) * 24 },
        .{ .mxfp4, (256 / 32) * 17 },
        // 256-element super-block types
        .{ .q4_k, 144 },
        .{ .q5_k, 176 },
        .{ .q6_k, 210 },
        .{ .q2_k, 84 },
        .{ .q3_k, 110 },
        .{ .iq4_xs, 136 },
        .{ .tq1_0, 54 },
        .{ .tq2_0, 66 },
        // NVFP4: 16-element group, 9 bytes per group
        .{ .nvfp4, (256 / 16) * 9 },
    };
    for (quant_tests) |qt| {
        const t = TensorInfo{ .name = "w", .n_dims = 1, .dims = .{ 256, 0, 0, 0 }, .dtype = qt[0], .data_ptr = ptr };
        try std.testing.expectEqual(qt[1], t.dataByteLen());
    }
}

test "TensorInfo dataByteLen 2D tensor" {
    var dummy: u8 = 0;
    // 2D tensor: 4096 x 4096 = 16M elements in Q4_K
    const t = TensorInfo{
        .name = "w",
        .n_dims = 2,
        .dims = .{ 4096, 4096, 0, 0 },
        .dtype = .q4_k,
        .data_ptr = @as([*]const u8, @ptrCast(&dummy)),
    };
    const n = 4096 * 4096;
    try std.testing.expectEqual(@as(usize, n), t.numElements());
    // Q4_K: 256 elements per block, 144 bytes per block
    try std.testing.expectEqual(@as(usize, (n / 256) * 144), t.dataByteLen());
}

test "TensorInfo dataByteLen unknown and packed types" {
    var dummy: u8 = 0;
    const ptr: [*]const u8 = @ptrCast(&dummy);

    // unknown, mlx_q, gptq, awq all use n*4 (treated as 4 bytes per element)
    const packed_types = [_]DType{ .unknown, .mlx_q, .gptq, .awq };
    // HQQ uses n*1 (uint8, 2 nibbles/byte, companion scale/zero separate)
    const t_hqq = TensorInfo{ .name = "w", .n_dims = 1, .dims = .{ 256, 0, 0, 0 }, .dtype = .hqq, .data_ptr = ptr };
    try std.testing.expectEqual(@as(usize, 256), t_hqq.dataByteLen());
    for (packed_types) |dt| {
        const t = TensorInfo{ .name = "w", .n_dims = 1, .dims = .{ 100, 0, 0, 0 }, .dtype = dt, .data_ptr = ptr };
        try std.testing.expectEqual(@as(usize, 400), t.dataByteLen());
    }
}

test "prefetch plan resolves layers once and gates repeats" {
    // Two page-backed regions stand in for two layers' weight tensors.
    const span: usize = 8192;
    var layer0: [span]u8 = undefined;
    var layer1: [span]u8 = undefined;
    @memset(&layer0, 0);
    @memset(&layer1, 0);

    const Mock = struct {
        layer0: [*]const u8,
        layer1: [*]const u8,
        fn get(ptr: *anyopaque, name: []const u8) ?TensorInfo {
            const regions: *@This() = @ptrCast(@alignCast(ptr));
            const data: ?[*]const u8 = if (std.mem.eql(u8, name, "blk.0.attn_q.weight"))
                regions.layer0
            else if (std.mem.eql(u8, name, "blk.1.attn_q.weight"))
                regions.layer1
            else
                null;
            const p = data orelse return null;
            return .{ .name = name, .n_dims = 1, .dims = .{ span / 4, 0, 0, 0 }, .dtype = .f32, .data_ptr = p };
        }
    };
    var regions: Mock = .{ .layer0 = &layer0, .layer1 = &layer1 };

    const plan = try buildPrefetchPlan(std.testing.allocator, Mock.get, @ptrCast(&regions), 2);
    defer plan.deinit(std.testing.allocator);

    // Only the resolved suffix appears: one range per layer that had a tensor.
    try std.testing.expectEqual(@as(usize, 2), plan.ranges.len);
    try std.testing.expectEqual(@as(usize, 1), plan.ranges[0].len);
    try std.testing.expectEqual(@as(usize, 1), plan.ranges[1].len);
    // The range is page-aligned and covers the whole tensor.
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(plan.ranges[0][0].ptr) % std.heap.page_size_min);
    try std.testing.expect(plan.ranges[0][0].len >= span);
    // Nothing issued until prefetchLayer runs.
    try std.testing.expectEqual(@as(u32, 0), plan.issued_through.load(.acquire));

    // Drive the gate through Format.prefetchLayer: an in-range layer above
    // the gate advances it, and a past-the-end request (the last layer asks
    // for `li + 1`) must not consume it.
    var mock = TestFormat{ .plan = plan };
    const f = mock.format();
    f.prefetchLayer(1);
    try std.testing.expectEqual(@as(u32, 1), plan.issued_through.load(.acquire));
    f.prefetchLayer(2);
    try std.testing.expectEqual(@as(u32, 1), plan.issued_through.load(.acquire));
    f.prefetchLayer(0);
    try std.testing.expectEqual(@as(u32, 1), plan.issued_through.load(.acquire));
}

/// Format backed by fixed answers, recording the last name or key asked for.
const TestFormat = struct {
    plan: *Format.PrefetchPlan = &empty_prefetch_plan,
    last: [arch_key_buf_size]u8 = undefined,
    last_len: usize = 0,

    const vtable = Format.VTable{
        .get_tensor = getTensor,
        .get_meta_str = getMetaStr,
        .get_meta_u32 = getMetaU32,
        .get_meta_f32 = getMetaF32,
        .get_meta_u32_array = getMetaU32Array,
        .get_vocab = getNone,
        .get_merges = getNone,
        .release_repacked = releaseRepacked,
        .free_repacked_tensor = freeRepackedTensor,
        .get_prefetch_plan = getPlan,
    };

    fn format(self: *TestFormat) Format {
        return .{ .ptr = self, .vtable = &vtable };
    }
    fn record(ptr: *anyopaque, name: []const u8) *TestFormat {
        const self: *TestFormat = @ptrCast(@alignCast(ptr));
        @memcpy(self.last[0..name.len], name);
        self.last_len = name.len;
        return self;
    }
    fn lastName(self: *const TestFormat) []const u8 {
        return self.last[0..self.last_len];
    }
    fn getTensor(ptr: *anyopaque, name: []const u8) ?TensorInfo {
        _ = record(ptr, name);
        return null;
    }
    fn getMetaStr(ptr: *anyopaque, key: []const u8) ?[]const u8 {
        _ = record(ptr, key);
        return null;
    }
    fn getMetaU32(ptr: *anyopaque, key: []const u8) ?u32 {
        _ = record(ptr, key);
        return 7;
    }
    fn getMetaF32(ptr: *anyopaque, key: []const u8) ?f32 {
        _ = record(ptr, key);
        return 0.5;
    }
    fn getMetaU32Array(ptr: *anyopaque, key: []const u8) ?[]const u32 {
        _ = record(ptr, key);
        return null;
    }
    fn getNone(_: *anyopaque) ?[]const []const u8 {
        return null;
    }
    fn releaseRepacked(_: *anyopaque) void {}
    fn freeRepackedTensor(_: *anyopaque, _: [*]const u8) void {}
    fn getPlan(ptr: *anyopaque) *Format.PrefetchPlan {
        const self: *TestFormat = @ptrCast(@alignCast(ptr));
        return self.plan;
    }
};

test "TensorInfo numElements overflow protection" {
    var dummy: u8 = 0;
    // Huge dimensions that would overflow usize multiplication
    const t = TensorInfo{
        .name = "huge",
        .n_dims = 2,
        .dims = .{ std.math.maxInt(u64), 2, 0, 0 },
        .dtype = .f32,
        .data_ptr = @as([*]const u8, @ptrCast(&dummy)),
    };
    // Should return 0 on overflow, not crash
    try std.testing.expectEqual(@as(usize, 0), t.numElements());
}

test "Format getArchU32 and getArchF32 formatting" {
    var mock = TestFormat{};
    const f = mock.format();
    try std.testing.expectEqual(@as(?u32, 7), f.getArchU32("gemma3", "block_count"));
    try std.testing.expectEqualStrings("gemma3.block_count", mock.lastName());
    try std.testing.expectEqual(@as(?f32, 0.5), f.getArchF32("qwen3_5_moe_text", "attention.head_count"));
    try std.testing.expectEqualStrings("qwen3_5_moe_text.attention.head_count", mock.lastName());
}

test "Format layerTensor name formatting" {
    var mock = TestFormat{};
    const f = mock.format();
    try std.testing.expect(f.layerTensor(0, "attn_q.weight") == null);
    try std.testing.expectEqualStrings("blk.0.attn_q.weight", mock.lastName());
    try std.testing.expect(f.layerTensor(42, "ffn_gate_exps.weight") == null);
    try std.testing.expectEqualStrings("blk.42.ffn_gate_exps.weight", mock.lastName());
}

test "fuzz: all format functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            // -- pub const arch_key_buf_size --
            comptime {
                std.debug.assert(arch_key_buf_size == 256);
            }

            // -- pub const GGUFFile, SafeTensorsDir (re-exports) --
            comptime {
                _ = GGUFFile;
                _ = SafeTensorsDir;
            }

            // -- pub enum DType: exercise all variants via random tag --
            const dtype_int = smith.valueWithHash(u5, 0);
            const all_dtypes = comptime std.enums.values(DType);
            const dtype = all_dtypes[@as(usize, dtype_int) % all_dtypes.len];
            _ = @tagName(dtype);

            // -- pub fn TensorInfo.numElements --
            var dummy_data: [4]u8 = .{ 0, 0, 0, 0 };
            const n_dims = smith.valueWithHash(u3, 1) % 5; // 0..4
            const d0 = smith.valueWithHash(u16, 2);
            const d1 = smith.valueWithHash(u16, 3);
            const d2 = smith.valueWithHash(u8, 4);
            const d3 = smith.valueWithHash(u8, 5);
            const ti = TensorInfo{
                .name = "fuzz",
                .n_dims = @as(u32, n_dims),
                .dims = .{ @as(u64, d0), @as(u64, d1), @as(u64, d2), @as(u64, d3) },
                .dtype = dtype,
                .data_ptr = @as([*]const u8, @ptrCast(&dummy_data)),
            };
            const num_el = ti.numElements();

            // -- pub fn TensorInfo.dataByteLen --
            const byte_len = ti.dataByteLen();
            // dataByteLen returns 0 when numElements is 0
            if (num_el == 0) {
                std.debug.assert(byte_len == 0);
            }

            // -- Mock VTable for all Format methods --
            const MockVTable = struct {
                fn getTensor(_: *anyopaque, _: []const u8) ?TensorInfo {
                    return null;
                }
                fn getMetaStr(_: *anyopaque, _: []const u8) ?[]const u8 {
                    return null;
                }
                fn getMetaU32(_: *anyopaque, _: []const u8) ?u32 {
                    return null;
                }
                fn getMetaF32(_: *anyopaque, _: []const u8) ?f32 {
                    return null;
                }
                fn getMetaU32Array(_: *anyopaque, _: []const u8) ?[]const u32 {
                    return null;
                }
                fn getVocab(_: *anyopaque) ?[]const []const u8 {
                    return null;
                }
                fn getMerges(_: *anyopaque) ?[]const []const u8 {
                    return null;
                }
            };
            const vtable = Format.VTable{
                .get_tensor = MockVTable.getTensor,
                .get_meta_str = MockVTable.getMetaStr,
                .get_meta_u32 = MockVTable.getMetaU32,
                .get_meta_f32 = MockVTable.getMetaF32,
                .get_meta_u32_array = MockVTable.getMetaU32Array,
                .get_vocab = MockVTable.getVocab,
                .get_merges = MockVTable.getMerges,
                .release_repacked = struct {
                    fn f(_: *anyopaque) void {}
                }.f,
                .free_repacked_tensor = struct {
                    fn f(_: *anyopaque, _: [*]const u8) void {}
                }.f,
            };
            var mock_state: u8 = 0;
            const fmt = Format{
                .ptr = @ptrCast(&mock_state),
                .vtable = &vtable,
                .is_safetensors = smith.valueWithHash(bool, 6),
            };

            // -- pub fn Format.getTensor --
            std.debug.assert(fmt.getTensor("fuzz_tensor") == null);

            // -- pub fn Format.getMetaStr --
            std.debug.assert(fmt.getMetaStr("fuzz_key") == null);

            // -- pub fn Format.getMetaU32 --
            std.debug.assert(fmt.getMetaU32("fuzz_key") == null);

            // -- pub fn Format.getMetaF32 --
            std.debug.assert(fmt.getMetaF32("fuzz_key") == null);

            // -- pub fn Format.getMetaU32Array --
            std.debug.assert(fmt.getMetaU32Array("fuzz_key") == null);

            // -- pub fn Format.getMetaArrayFirstU32 --
            std.debug.assert(fmt.getMetaArrayFirstU32("fuzz_key") == null);

            // -- pub fn Format.getVocab --
            std.debug.assert(fmt.getVocab() == null);

            // -- pub fn Format.getMerges --
            std.debug.assert(fmt.getMerges() == null);

            // -- pub fn Format.getArchU32 --
            const arch_byte = smith.valueWithHash(u8, 7);
            var arch_buf: [3]u8 = .{ 'a', @truncate(arch_byte >> 4), @truncate(arch_byte & 0xf) };
            const arch_slice: []const u8 = &arch_buf;
            std.debug.assert(fmt.getArchU32(arch_slice, "block_count") == null);

            // -- pub fn Format.getArchArrayFirstU32 --
            std.debug.assert(fmt.getArchArrayFirstU32(arch_slice, "head_count") == null);

            // -- pub fn Format.getArchF32 --
            std.debug.assert(fmt.getArchF32(arch_slice, "rope_theta") == null);

            // -- pub fn Format.layerTensor --
            const layer_idx = smith.valueWithHash(u32, 8);
            std.debug.assert(fmt.layerTensor(layer_idx, "attn_q.weight") == null);

            // -- pub fn Format.prefetchLayer --
            // With mock returning null tensors, this is a no-op but exercises the loop
            fmt.prefetchLayer(smith.valueWithHash(u32, 9));

            // -- pub fn Format.getQuantName --
            const qname = fmt.getQuantName();
            std.debug.assert(qname.len > 0);
        }
    }.f, .{});
}

test "rowSpan skips rows that do not fit the tensor" {
    // A hashed PLE row index can land past a truncated table. One bad row
    // must not take the whole prefetch down with it.
    try std.testing.expectEqual(@as(?usize, 0), rowSpan(0, 64, 256));
    try std.testing.expectEqual(@as(?usize, 192), rowSpan(3, 64, 256));
    try std.testing.expectEqual(@as(?usize, null), rowSpan(4, 64, 256));
    // Last row is short by one byte.
    try std.testing.expectEqual(@as(?usize, null), rowSpan(3, 64, 255));
    try std.testing.expectEqual(@as(?usize, null), rowSpan(std.math.maxInt(u32), 1 << 40, 256));
}

test "byteLenFor sizes one row at the tensor dtype" {
    const t = TensorInfo{ .name = "t", .dtype = .q4_k, .dims = .{ 256, 4, 1, 1 }, .n_dims = 2, .data_ptr = undefined };
    // Q4_K packs 256 elements into 144 bytes, so a 256-wide row is one block.
    try std.testing.expectEqual(@as(usize, 144), t.byteLenFor(256));
    try std.testing.expectEqual(@as(usize, 4 * 144), t.dataByteLen());
    try std.testing.expectEqual(@as(usize, 0), t.byteLenFor(0));
}
