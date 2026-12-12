//! Metal GPU backend for Apple Silicon.
//! Compiles MSL kernels at init, dispatches compute via command buffers.
//! On Apple Silicon the CPU and GPU share unified memory, so Metal buffers
//! wrapping existing allocations require no copies on the GPU side.
//!
//! Command buffer batching: multiple kernel dispatches share a single command
//! buffer. The buffer is committed only when `flush()` is called, which happens
//! just before the CPU needs to read results. Multi-pass ops (softmax = 3 passes,
//! l2Norm = 2 passes) batch in a single commit, reducing GPU round-trips.
//! rmsNorm uses a fused single-dispatch kernel.

const std = @import("std");
const objc = @import("objc.zig");
const backend_mod = @import("backend.zig");
const TensorData = backend_mod.TensorData;
const math_ops = @import("../ops/math.zig");
const DType = backend_mod.DType;
const CpuBackend = @import("cpu.zig").CpuBackend;
const KvQuantType = backend_mod.KvQuantType;
const PagedKvView = backend_mod.PagedKvView;
const ThreadPool = @import("../thread_pool.zig").ThreadPool;
const kv_quant = @import("../ops/kv_quant.zig");
const mlx_ops = @import("../ops/mlx.zig");

const msl_source = @embedFile("kernels/metal/common.metal") ++
    @embedFile("kernels/metal/elementwise.metal") ++
    @embedFile("kernels/metal/norm.metal") ++
    @embedFile("kernels/metal/rope.metal") ++
    @embedFile("kernels/metal/gemv.metal") ++
    @embedFile("kernels/metal/gemv_iq.metal") ++
    @embedFile("kernels/metal/gemm.metal") ++
    @embedFile("kernels/metal/sdpa.metal") ++
    @embedFile("kernels/metal/sdpa_tree.metal") ++
    @embedFile("kernels/metal/deltanet.metal") ++
    @embedFile("kernels/metal/hc.metal") ++
    @embedFile("kernels/metal/moe.metal") ++
    @embedFile("kernels/metal/gemv_tiled.metal") ++
    @embedFile("kernels/metal/megakernel.metal") ++
    @embedFile("kernels/metal/mega_common.metal") ++
    @embedFile("kernels/metal/mega_qwen35_q8.metal") ++
    @embedFile("kernels/metal/mega_gemma_q4k.metal") ++
    @embedFile("kernels/metal/mega_gemma_q8.metal") ++
    @embedFile("kernels/metal/mega_qwen35_q4k.metal") ++
    @embedFile("kernels/metal/ds4.metal");

const page_size = std.heap.page_size_min;

/// Enumerate Metal GPUs without creating a compute context.
/// Used by `devices/discovery.zig` via `backend.listMetalDevices` so ObjC types
/// stay inside this file.
pub fn listDevices(out: []backend_mod.MetalDeviceListEntry) usize {
    if (out.len == 0) return 0;
    // Foundation missing (very early boot / broken runtime): no devices to list.
    _ = objc.getClass("NSArray") orelse return 0;

    const devices_arr: ?objc.id = objc.MTLCopyAllDevices();
    if (devices_arr == null) {
        const default_dev = objc.MTLCreateSystemDefaultDevice() orelse return 0;
        fillListedDevice(&out[0], default_dev);
        return 1;
    }
    const arr = devices_arr.?;
    defer objc.msgSend(void, arr, objc.sel("release"), .{});
    const count: u64 = objc.msgSend(u64, arr, objc.sel("count"), .{});
    if (count == 0) return 0;
    var n: usize = 0;
    var i: u64 = 0;
    while (i < count and n < out.len) : (i += 1) {
        const dev: objc.id = objc.msgSend(objc.id, arr, objc.sel("objectAtIndex:"), .{i});
        fillListedDevice(&out[n], dev);
        n += 1;
    }
    return n;
}

fn fillListedDevice(entry: *backend_mod.MetalDeviceListEntry, mtl_dev: objc.id) void {
    entry.* = .{};
    const name_ns: objc.id = objc.msgSend(objc.id, mtl_dev, objc.sel("name"), .{});
    const name_cstr: ?[*:0]const u8 = objc.msgSend(?[*:0]const u8, name_ns, objc.sel("UTF8String"), .{});
    if (name_cstr) |cstr| {
        const name_slice = std.mem.sliceTo(cstr, 0);
        const copy_len = @min(name_slice.len, backend_mod.metal_list_name_buf_size);
        @memcpy(entry.name[0..copy_len], name_slice[0..copy_len]);
        entry.name_len = copy_len;
    }
    entry.total_mem = objc.msgSend(u64, mtl_dev, objc.sel("recommendedMaxWorkingSetSize"), .{});
}

// ── Tuning constants ────────────────────────────────────────────
// These thresholds control when the Metal backend falls back to CPU
// or caps kernel dispatch sizes. Tuned for Apple Silicon M-series.

/// Threadgroup size for reduction/GEMV kernels (matches MSL `[[ threads_per_threadgroup ]]`).
const threadgroup_size: usize = 256;
/// Metal `dispatchThreadgroups` grid limits (Apple docs): width at most
/// 2^31-1 threadgroups, height and depth at most 65535. Encode helpers
/// fail closed past these instead of letting the driver drop the grid tail.
const max_threadgroups_x: usize = 2_147_483_647;
const max_threadgroups_yz: usize = 65_535;
/// Softmax inputs smaller than this threshold run on CPU (GPU dispatch overhead dominates).
const softmax_cpu_threshold: usize = 128;
/// Upper bound on DeltaNet value heads, shared with the CPU kernel.
const max_deltanet_v_heads = @import("kernels/cpu/deltanet.zig").max_deltanet_v_heads;
/// rmsNorm inputs at or below this many elements run on the CPU (deliberate
/// CPU route, see `MetalBackend.rmsNorm`).
const rms_norm_cpu_max_elems: usize = 8192;
/// clampedSiluMul inputs at or below this many elements run on the CPU
/// (deliberate CPU route); larger ones use the GPU kernel.
const clamped_silu_mul_cpu_max_elems: usize = 16384;
/// Maximum sequence length for the fused SDPA kernel.
/// The kernel tiles over sl via sdpa_block_size=16 blocks, no per-element threadgroup allocation,
/// so the true limit is the buffer size passed in (kv_cache allocation), not a kernel constraint.
/// 65536 = 64K tokens; real limit is --ctx-size / KV cache allocation.
const sdpa_max_seq_len: usize = 65536;
/// Maximum per-head dimension for the fused SDPA kernel.
/// hd ≤ 256 uses sdpa_fa2 (block_size=16), hd ≤ 512 uses sdpa_fa2_hd512 (block_size=8).
const sdpa_max_head_dim: usize = 512;
/// Largest head dim the block_size=16 `sdpa_fa2` kernels take; above it, `sdpa_fa2_hd512`.
const sdpa_fa2_max_head_dim: usize = 256;
/// Bytes in `MetalBackend.scratch_buf`: 4 f32 slots, the most any user indexes.
const scratch_buf_bytes: usize = 4 * @sizeOf(f32);
/// Number of output rows processed per threadgroup in Q4_0 GEMV (must match q4_0_nr in gemv.metal).
const q4_0_nr: usize = 4;
/// Number of output rows processed per threadgroup in Q8_0 GEMV (must match q8_0_nr in gemv.metal).
const q8_0_nr: usize = 4;
/// Output rows per threadgroup in Q4_K/Q5_K/Q6_K GEMV, one simdgroup each
/// (must match kq_nr in gemv.metal).
const kquant_nr: usize = 4;

/// Lanes per row in Q4_K/Q5_K/Q6_K GEMV: the smallest power of two covering
/// the row's 64-element units, at most 32 (must match kq_lanes in gemv.metal).
fn kquantLanes(k: usize) usize {
    return laneGroup(@divCeil(k, quant_super_block_elems) * 4);
}

/// The smallest power of two covering `units`, at most `simd_width`
/// (must match nt_lanes in gemm.metal).
fn laneGroup(units: usize) usize {
    var w: usize = simd_width;
    while (w > 1 and w / 2 >= units) w /= 2;
    return w;
}

/// Most tokens one multi-token GEMV dispatch carries (GEMM_NT in gemm.metal).
const gemm_nt_max: usize = 8;
/// Widest batch the narrow gemm_nt4_* kernels take (index 0 of `pipe_gemm_*`).
const gemm_nt_narrow: usize = 4;
/// Rows per lane group in the multi-token GEMV (GEMM_NR in gemm.metal).
const gemm_nt_rows: usize = 2;
/// Number of output rows processed per threadgroup in Q2_K GEMV (must match q2_k_nr in gemv.metal).
const q2_k_nr: usize = 2;
/// Number of output rows processed per threadgroup in Q3_K GEMV (must match q3_k_nr in gemv.metal).
const q3_k_nr: usize = 2;
/// Number of output rows processed per threadgroup in BF16 GEMV (must match bf16_nr in gemv.metal).
const bf16_nr: usize = 2;
/// Number of output rows per threadgroup in the codebook (IQ1/IQ2/IQ3) GEMV kernels
/// (must match iq_nr in gemv_iq.metal).
const iq_codebook_nr: usize = 8;
/// Rows each simdgroup of a `gemv_*_id` expert kernel computes from one x
/// load; matches `iq_expert_rows` in gemv_iq.metal.
const iq_expert_rows: usize = 4;
/// Comptime branch budget for the loops that walk every `pipe_` field.
const pipe_scan_quota: u32 = 4000;
/// Router limits of `moe_route` (must match moe.metal).
const moe_max_experts: usize = 1024;
const moe_max_active: usize = 16;
/// Number of output rows processed per threadgroup in F16 GEMV (must match f16_nr in gemv.metal).
const f16_nr: usize = 2;
/// Elements per small quantization block (Q4_0, Q8_0, etc.).
const quant_block_elems: usize = backend_mod.quant_block_elems;
/// Bytes per Q8_0 block: 2 bytes f16 scale + 32 bytes i8 data.
const q8_0_block_bytes: usize = backend_mod.q8_0_block_bytes;
/// Elements per large quantization super-block (Q4_K, Q5_K, Q6_K, etc.).
const quant_super_block_elems: usize = backend_mod.quant_super_block_elems;
/// Elements per MLX group (64-element groups for MLX 4-bit quantization).
const mlx_group_size: usize = mlx_ops.mlx_group_size;
/// Elements per MXFP4 group (16-element groups per NVIDIA MXFP4 / GPT-OSS SafeTensors).
const mxfp4_group_size: usize = mlx_ops.mxfp4_group_size;
/// SIMD group width on Apple Silicon GPUs (threads per SIMD group).
const simd_width: usize = 32;
/// GPU SDPA threadgroup size (threads per query head, smaller than general threadgroup_size
/// to fit per-head accumulation state within threadgroup memory).
const sdpa_threadgroup_size: usize = 128;
/// Words per group for MLX 2-bit quantization (64 elems × 2 bits / 32 = 4 words).
const mlx_words_per_group_q2: usize = 4;
/// Words per group for MLX 4-bit quantization (64 elems / 8 nibbles per word).
const mlx_words_per_group_q4: usize = 8;
/// MLX 6-bit: 64 elements × 6 bits / 32 bits per word = 12 words per group.
const mlx_words_per_group_q6: usize = 12;
/// Words per group for MLX 8-bit quantization (64 elems / 4 values per word).
const mlx_words_per_group_q8: usize = 16;
/// Words per group for MXFP4 quantization (16 nibbles / 8 per word = 2).
const mxfp4_words_per_group: usize = mxfp4_group_size * 4 / 32;
/// MTLGPUFamily value for Metal 4 (M5+ with macOS 26.2+).
const metal4_gpu_family: u32 = 5002;

/// Reference to a cached Metal buffer with a byte offset.
/// Allows sub-region access (e.g. per-head slices) without creating separate
/// Metal buffer objects, the parent buffer is reused with an offset.
const BufRef = struct {
    buf: objc.id,
    offset: usize,
};

/// Cached Metal buffer info, keyed by page-aligned base address.
const BufferInfo = struct {
    metal_buf: objc.id,
    /// Bytes from the key's page to the end of `metal_buf`.
    len: usize,
    /// Byte offset of the key's page inside `metal_buf`. Nonzero marks an
    /// alias: a page inside an enclosing wrapper, which this entry does not own.
    base_off: usize = 0,
};

/// Pages `getBufRef` walks back from an uncached page looking for a cached
/// wrapper that already covers the request (16 MiB at 16 KiB pages).
const enclosing_walk_pages: usize = 1024;

/// Metal GPU backend state.
pub const MetalBackend = struct {
    device: objc.id,
    queue: objc.id,
    library: objc.id,
    // Pipeline states for each kernel
    pipe_silu: objc.id,
    pipe_add: objc.id,
    pipe_mul: objc.id,
    pipe_rms_ss: objc.id,
    pipe_rms_apply: objc.id,
    pipe_softmax_max: objc.id,
    pipe_softmax_exp_sum: objc.id,
    pipe_softmax_div: objc.id,
    pipe_rope: objc.id,
    pipe_l2_apply: objc.id,
    pipe_gemv_f32: objc.id,
    pipe_gemv_q8_0: objc.id,
    pipe_gemv_q4_0: objc.id,
    pipe_gemv_q4_1: objc.id,
    pipe_gemv_bf16: objc.id,
    pipe_gemv_f16: objc.id,
    pipe_gemv_nvfp4_st: objc.id,
    pipe_split_qgate: objc.id,
    pipe_gemv_q4_k: objc.id,
    pipe_gemv_tiled_q4_k: objc.id,
    pipe_gemv_tiled_q8_0: objc.id,
    pipe_gemv_q6_k: objc.id,
    pipe_gemv_q2_k: objc.id,
    pipe_gemv_q3_k: objc.id,
    pipe_gemv_q5_0: objc.id,
    pipe_gemv_iq4_nl: objc.id,
    pipe_gemv_iq4_xs: objc.id,
    pipe_gemv_q5_k: objc.id,
    pipe_gemv_mlx_q2: objc.id,
    pipe_gemv_mlx_q4: objc.id,
    pipe_gemv_mlx_q4_exact: objc.id,
    pipe_gemv_mlx_q6: objc.id,
    pipe_gemv_mlx_q8: objc.id,
    pipe_gemv_mxfp4: objc.id,
    pipe_gemv_mxfp4_st: objc.id,
    pipe_gemv_mxfp4_st_exact: objc.id,
    pipe_gemv_fp8_e4m3: objc.id,
    pipe_gemv_fp8_e5m2: objc.id,
    pipe_gemv_gptq: objc.id,
    pipe_gemv_awq: objc.id,
    pipe_gemv_hqq: objc.id,
    pipe_gemv_tq1_0: objc.id,
    pipe_gemv_tq2_0: objc.id,
    pipe_gemv_iq2_xxs: objc.id,
    pipe_gemv_iq2_xs: objc.id,
    pipe_gemv_iq2_s: objc.id,
    pipe_gemv_iq3_xxs: objc.id,
    pipe_gemv_iq3_s: objc.id,
    pipe_gemv_iq1_s: objc.id,
    pipe_gemv_iq1_m: objc.id,
    pipe_gemm_f32: [2]objc.id,
    pipe_gemm_bf16: [2]objc.id,
    /// See sdpaStatsRefs: where the SDPA kernels put their per-head softmax
    /// stats when nobody asked for them.
    sdpa_stats_scratch_max: [sdpa_max_heads]f32 = @splat(0),
    sdpa_stats_scratch_sum: [sdpa_max_heads]f32 = @splat(0),
    /// deltaNet gate/beta kernel outputs. Written here, not into the
    /// caller's alpha/beta inputs, so those stay untouched for a re-run.
    dn_gate_scratch: [max_deltanet_v_heads]f32 = @splat(0),
    dn_beta_scratch: [max_deltanet_v_heads]f32 = @splat(0),
    pipe_gemm_q8_0: [2]objc.id,
    pipe_gemm_q4_0: objc.id,
    pipe_gemm_q4_k: [2]objc.id,
    pipe_gemm_q6_k: objc.id,
    pipe_gemm_q5_k: objc.id,
    pipe_rope_batched: objc.id,
    pipe_sdpa_prefill: objc.id,
    pipe_copy_f32: objc.id,
    pipe_gelu: objc.id,
    pipe_sigmoid_mul: objc.id,
    pipe_add_scaled: objc.id,
    pipe_gemv_t_q8_0: objc.id,
    pipe_deinterleave: objc.id,
    pipe_silu_mul: objc.id,
    pipe_clamped_silu_mul: objc.id,
    pipe_gelu_mul: objc.id,
    pipe_rms_norm_fused: objc.id,
    pipe_add_rms_norm_fused: objc.id,
    pipe_rms_norm_add: objc.id,
    pipe_kv_append: objc.id,
    pipe_sdpa: objc.id,
    pipe_sdpa_tree: objc.id,
    pipe_sdpa_tree_turbo: objc.id,
    pipe_sdpa_turbo: objc.id,
    pipe_sdpa_hd512: objc.id,
    pipe_sdpa_paged: objc.id,
    pipe_dn_gate_beta: objc.id,
    pipe_dn_conv1d: objc.id,
    pipe_dn_l2_norm: objc.id,
    pipe_dn_recurrence: objc.id,
    pipe_dn_conv1d_batch: objc.id,
    pipe_dn_recurrence_batch: objc.id,
    pipe_hc_grouped_rms: objc.id,
    pipe_hc_scaled_silu: objc.id,
    pipe_hc_collapse: objc.id,
    pipe_hc_combine: objc.id,
    pipe_gemv_iq2_xxs_id: objc.id,
    pipe_gemv_iq2_xs_id: objc.id,
    pipe_gemv_iq2_s_id: objc.id,
    pipe_gemv_iq3_xxs_id: objc.id,
    pipe_gemv_iq3_s_id: objc.id,
    pipe_gemv_iq1_s_id: objc.id,
    pipe_gemv_iq1_m_id: objc.id,
    pipe_moe_route: objc.id,
    pipe_moe_weighted_sum: objc.id,
    pipe_add_sigmoid_dot: objc.id,
    pipe_fused_ffn_q8: objc.id,
    pipe_fused_ffn_q4_k: objc.id,
    pipe_fused_ffn_q4_0: objc.id,
    pipe_mega_qwen35_q8: objc.id,
    pipe_mega_gemma_q4k: objc.id,
    pipe_mega_gemma_q8: objc.id,
    pipe_mega_qwen35_q4k: objc.id,
    /// Auto-composed megakernel pipeline (null until compileComposedMegakernel called).
    pipe_mega_auto: ?objc.id = null,
    pipe_fused_ffn_silu_mlx_q4: objc.id,
    pipe_fused_ffn_gelu_q8: objc.id,
    pipe_fused_ffn_gelu_q4_k: objc.id,
    pipe_fused_ffn_gelu_q4_0: objc.id,
    pipe_fused_ffn_q6_k: objc.id,
    pipe_fused_ffn_gelu_q6_k: objc.id,
    pipe_fused_ffn_q5_k: objc.id,
    pipe_fused_ffn_gelu_q5_k: objc.id,
    pipe_fused_ffn_clamped_silu_q2_k: objc.id,
    pipe_fused_ffn_clamped_silu_mxfp4: objc.id,
    // DS4 hyper-connection and turbo hd512 pipelines
    pipe_ds4_sdpa_turbo_hd512: objc.id,
    /// Scratch buffer for multi-pass reductions, `scratch_buf_bytes` long.
    /// Softmax (3-pass): max at byte 0, sum at byte 4. l2Norm (2-pass):
    /// sum-of-squares at byte 0.
    scratch_buf: objc.id,
    /// Persistent command buffer for batching multiple dispatches.
    /// Created lazily on first encode, committed and cleared on flush().
    active_cmd: ?objc.id = null,
    /// Autorelease pool pushed with `active_cmd` and popped by flush().
    autorelease_pool: ?*anyopaque = null,
    /// Persistent compute encoder reused across dispatches within one command buffer.
    /// Memory barriers between dispatches ensure write visibility.
    /// Ended and cleared on flush(). Eliminates per-op encoder overhead.
    active_enc: ?objc.id = null,
    /// Label of the most-recently-set pipeline (for Metal System Trace visibility).
    /// Set on the encoder so Instruments shows kernel names in GPU timelines.
    active_pipeline_label: ?[*:0]const u8 = null,
    /// Cache of MTLBuffer objects keyed by data pointer (usize).
    /// Avoids recreating wrapBuffer objects for stable pointers (mmap'd weights,
    /// model activation buffers) on every GEMV / norm / elementwise call.
    /// Cached buffers live for the model's lifetime and are released in deinit().
    buf_cache: std.AutoHashMap(usize, BufferInfo),
    pending_release: std.ArrayList(objc.id),
    /// When true, enables GPU-safe SSD streaming:
    /// - Weight buffers (>256KB) are copied into Metal-managed memory via
    ///   newBufferWithBytes and stored in stable_cache (never flushed)
    /// - Small activation buffers use normal wrap+cache (flushed on sync)
    /// - GPU always reads from Metal-owned memory → no page eviction issues
    volatile_weights: bool = false,
    /// Persistent cache for Metal-managed buffer copies (not flushed on sync).
    /// Used in volatile_weights mode for weight data copied from mmap.
    /// These buffers contain copied data that is always valid regardless of
    /// whether the source mmap pages are evicted by the OS.
    stable_cache: std.AutoHashMap(usize, BufferInfo),

    /// Volatile buffer tracking: list of uncached Metal buffers to release on sync.
    /// Host allocator for staging buffers (paged SDPA flats). Not used for
    /// page-aligned GPU zero-copy maps (those stay on page_allocator).
    allocator: std.mem.Allocator,
    /// When true, memory barriers between dispatches are suppressed to allow
    /// the GPU to overlap independent operations. Set by beginBatch(), cleared
    /// by endBatch() which inserts a single barrier.
    batch_mode: bool = false,
    /// Optional thread pool for parallelizing CPU fallback work (e.g. unsupported dtypes).
    /// Set by the caller after init, Metal doesn't own the pool.
    pool: ?*ThreadPool = null,

    /// Cached staging buffers for paged SDPA (avoid hot-path allocation).
    sdpa_flat_keys: ?[]f32 = null,
    sdpa_flat_vals: ?[]f32 = null,

    /// Dispatch/barrier/sync counters, active only when profiling is enabled.
    dispatch_count: u32 = 0,
    barrier_count: u32 = 0,
    sync_count: u32 = 0,
    /// Summed GPU execution time of committed command buffers, seconds.
    gpu_time_s: f64 = 0,
    profile_counters: bool = false,

    // ── Init / deinit ─────────────────────────────────────────

    /// Errors from `init`.
    pub const InitError = std.mem.Allocator.Error || error{ NoMetalDevice, CommandQueueFailed, NoFoundation, StringFailed, ShaderCompileFailed, KernelNotFound, PipelineFailed };

    /// Pipelines created by init, in creation order, so a failed init can release them.
    const BuiltPipelines = struct {
        pipes: [n_pipelines]objc.id = undefined,
        n: usize = 0,

        fn add(b: *BuiltPipelines, p: objc.id) objc.id {
            b.pipes[b.n] = p;
            b.n += 1;
            return p;
        }
    };

    /// Initialize the Metal backend: get device, compile shaders, create pipelines.
    /// Caller owns the result and must call `deinit`. On error everything
    /// created so far is released.
    pub fn init(allocator: std.mem.Allocator) InitError!MetalBackend {
        const device = objc.MTLCreateSystemDefaultDevice() orelse return error.NoMetalDevice;
        errdefer release(device);

        const queue = objc.msgSend(?objc.id, device, objc.sel("newCommandQueue"), .{}) orelse
            return error.CommandQueueFailed;
        errdefer release(queue);

        // Compile MSL source via NSString + newLibraryWithSource:options:error:
        const NSString = objc.getClass("NSString") orelse return error.NoFoundation;
        const source_ns = objc.msgSend(
            ?objc.id,
            NSString,
            objc.sel("stringWithUTF8String:"),
            .{@as([*:0]const u8, @ptrCast(msl_source.ptr))},
        ) orelse return error.StringFailed;

        var compile_err: ?objc.id = null;
        const library = objc.msgSend(
            ?objc.id,
            device,
            objc.sel("newLibraryWithSource:options:error:"),
            .{ source_ns, @as(?objc.id, null), @as(*?objc.id, &compile_err) },
        ) orelse {
            if (compile_err) |err_obj| {
                const desc_ns = objc.msgSend(?objc.id, err_obj, objc.sel("localizedDescription"), .{});
                if (desc_ns) |ns| {
                    const cstr = objc.msgSend(?[*:0]const u8, ns, objc.sel("UTF8String"), .{});
                    if (cstr) |d| std.log.err("Metal shader compile error: {s}", .{d});
                }
            }
            return error.ShaderCompileFailed;
        };
        errdefer release(library);

        // Scratch buffer, MTLResourceStorageModeShared (0)
        const scratch_buf = objc.msgSend(
            objc.id,
            device,
            objc.sel("newBufferWithLength:options:"),
            .{ @as(objc.NSUInteger, scratch_buf_bytes), @as(objc.NSUInteger, 0) },
        );
        errdefer release(scratch_buf);

        var self = MetalBackend{
            .device = device,
            .queue = queue,
            .library = library,
            .pipe_silu = undefined,
            .pipe_add = undefined,
            .pipe_mul = undefined,
            .pipe_rms_ss = undefined,
            .pipe_rms_apply = undefined,
            .pipe_softmax_max = undefined,
            .pipe_softmax_exp_sum = undefined,
            .pipe_softmax_div = undefined,
            .pipe_rope = undefined,
            .pipe_l2_apply = undefined,
            .pipe_gemv_f32 = undefined,
            .pipe_gemv_q8_0 = undefined,
            .pipe_gemv_q4_0 = undefined,
            .pipe_gemv_q4_1 = undefined,
            .pipe_gemv_bf16 = undefined,
            .pipe_gemv_f16 = undefined,
            .pipe_gemv_mlx_q2 = undefined,
            .pipe_gemv_mlx_q4 = undefined,
            .pipe_gemv_mlx_q4_exact = undefined,
            .pipe_gemv_mlx_q6 = undefined,
            .pipe_gemv_mlx_q8 = undefined,
            .pipe_gemv_mxfp4 = undefined,
            .pipe_gemv_mxfp4_st = undefined,
            .pipe_gemv_mxfp4_st_exact = undefined,
            .pipe_gemv_nvfp4_st = undefined,
            .pipe_split_qgate = undefined,
            .pipe_gemv_q4_k = undefined,
            .pipe_gemv_tiled_q4_k = undefined,
            .pipe_gemv_tiled_q8_0 = undefined,
            .pipe_gemv_q6_k = undefined,
            .pipe_gemv_q2_k = undefined,
            .pipe_gemv_q3_k = undefined,
            .pipe_gemv_q5_0 = undefined,
            .pipe_gemv_iq4_nl = undefined,
            .pipe_gemv_iq4_xs = undefined,
            .pipe_gemv_q5_k = undefined,
            .pipe_gemv_fp8_e4m3 = undefined,
            .pipe_gemv_fp8_e5m2 = undefined,
            .pipe_gemv_gptq = undefined,
            .pipe_gemv_awq = undefined,
            .pipe_gemv_hqq = undefined,
            .pipe_gemv_tq1_0 = undefined,
            .pipe_gemv_tq2_0 = undefined,
            .pipe_gemv_iq2_xxs = undefined,
            .pipe_gemv_iq2_xs = undefined,
            .pipe_gemv_iq2_s = undefined,
            .pipe_gemv_iq3_xxs = undefined,
            .pipe_gemv_iq3_s = undefined,
            .pipe_gemv_iq1_s = undefined,
            .pipe_gemv_iq1_m = undefined,
            .pipe_gemm_f32 = undefined,
            .pipe_gemm_bf16 = undefined,
            .pipe_gemm_q8_0 = undefined,
            .pipe_gemm_q4_0 = undefined,
            .pipe_gemm_q4_k = undefined,
            .pipe_gemm_q6_k = undefined,
            .pipe_gemm_q5_k = undefined,
            .pipe_rope_batched = undefined,
            .pipe_sdpa_prefill = undefined,
            .pipe_copy_f32 = undefined,
            .pipe_gelu = undefined,
            .pipe_sigmoid_mul = undefined,
            .pipe_add_scaled = undefined,
            .pipe_gemv_t_q8_0 = undefined,
            .pipe_deinterleave = undefined,
            .pipe_silu_mul = undefined,
            .pipe_clamped_silu_mul = undefined,
            .pipe_gelu_mul = undefined,
            .pipe_rms_norm_fused = undefined,
            .pipe_add_rms_norm_fused = undefined,
            .pipe_rms_norm_add = undefined,
            .pipe_kv_append = undefined,
            .pipe_sdpa = undefined,
            .pipe_sdpa_tree = undefined,
            .pipe_sdpa_tree_turbo = undefined,
            .pipe_sdpa_turbo = undefined,
            .pipe_sdpa_hd512 = undefined,
            .pipe_sdpa_paged = undefined,
            .pipe_dn_gate_beta = undefined,
            .pipe_dn_conv1d = undefined,
            .pipe_dn_l2_norm = undefined,
            .pipe_dn_recurrence = undefined,
            .pipe_dn_conv1d_batch = undefined,
            .pipe_dn_recurrence_batch = undefined,
            .pipe_hc_grouped_rms = undefined,
            .pipe_hc_scaled_silu = undefined,
            .pipe_hc_collapse = undefined,
            .pipe_hc_combine = undefined,
            .pipe_gemv_iq2_xxs_id = undefined,
            .pipe_gemv_iq2_xs_id = undefined,
            .pipe_gemv_iq2_s_id = undefined,
            .pipe_gemv_iq3_xxs_id = undefined,
            .pipe_gemv_iq3_s_id = undefined,
            .pipe_gemv_iq1_s_id = undefined,
            .pipe_gemv_iq1_m_id = undefined,
            .pipe_moe_route = undefined,
            .pipe_moe_weighted_sum = undefined,
            .pipe_add_sigmoid_dot = undefined,
            .pipe_fused_ffn_q8 = undefined,
            .pipe_fused_ffn_q4_k = undefined,
            .pipe_fused_ffn_q4_0 = undefined,
            .pipe_mega_qwen35_q8 = undefined,
            .pipe_mega_gemma_q4k = undefined,
            .pipe_mega_gemma_q8 = undefined,
            .pipe_mega_qwen35_q4k = undefined,
            .pipe_fused_ffn_silu_mlx_q4 = undefined,
            .pipe_fused_ffn_gelu_q8 = undefined,
            .pipe_fused_ffn_gelu_q4_k = undefined,
            .pipe_fused_ffn_gelu_q4_0 = undefined,
            .pipe_fused_ffn_q6_k = undefined,
            .pipe_fused_ffn_gelu_q6_k = undefined,
            .pipe_fused_ffn_q5_k = undefined,
            .pipe_fused_ffn_gelu_q5_k = undefined,
            .pipe_fused_ffn_clamped_silu_q2_k = undefined,
            .pipe_fused_ffn_clamped_silu_mxfp4 = undefined,
            .pipe_ds4_sdpa_turbo_hd512 = undefined,
            .scratch_buf = scratch_buf,
            .active_cmd = null,
            .buf_cache = std.AutoHashMap(usize, BufferInfo).init(allocator),
            .pending_release = .empty,
            .stable_cache = std.AutoHashMap(usize, BufferInfo).init(allocator),

            .allocator = allocator,
        };
        // Pre-allocate capacity so hot-path buf_cache.put() calls won't need to grow.
        try self.buf_cache.ensureTotalCapacity(backend_mod.buf_cache_initial_capacity);
        errdefer self.buf_cache.deinit();
        // Pipelines built so far, released if a later one fails.
        var built: BuiltPipelines = .{};
        errdefer for (built.pipes[0..built.n]) |p| release(p);

        self.pipe_silu = built.add(try self.makePipeline("silu_f32"));
        self.pipe_add = built.add(try self.makePipeline("add_f32"));
        self.pipe_mul = built.add(try self.makePipeline("mul_f32"));
        self.pipe_rms_ss = built.add(try self.makePipeline("rms_norm_ss"));
        self.pipe_rms_apply = built.add(try self.makePipeline("rms_norm_apply"));
        self.pipe_softmax_max = built.add(try self.makePipeline("softmax_max"));
        self.pipe_softmax_exp_sum = built.add(try self.makePipeline("softmax_exp_sum"));
        self.pipe_softmax_div = built.add(try self.makePipeline("softmax_div"));
        self.pipe_rope = built.add(try self.makePipeline("rope_f32"));
        self.pipe_l2_apply = built.add(try self.makePipeline("l2_norm_apply"));
        self.pipe_gemv_f32 = built.add(try self.makePipeline("gemv_f32"));
        self.pipe_gemv_q8_0 = built.add(try self.makePipeline("gemv_q8_0"));
        self.pipe_gemv_q4_0 = built.add(try self.makePipeline("gemv_q4_0"));
        self.pipe_gemv_q4_1 = built.add(try self.makePipeline("gemv_q4_1"));
        self.pipe_gemv_bf16 = built.add(try self.makePipeline("gemv_bf16"));
        self.pipe_gemv_f16 = built.add(try self.makePipeline("gemv_f16"));
        self.pipe_gemv_mlx_q2 = built.add(try self.makePipeline("gemv_mlx_q2"));
        self.pipe_gemv_mlx_q4 = built.add(try self.makePipeline("gemv_mlx_q4"));
        self.pipe_gemv_mlx_q4_exact = built.add(try self.makePipeline("gemv_mlx_q4_exact"));
        self.pipe_gemv_mlx_q6 = built.add(try self.makePipeline("gemv_mlx_q6"));
        self.pipe_gemv_mlx_q8 = built.add(try self.makePipeline("gemv_mlx_q8"));
        self.pipe_gemv_mxfp4 = built.add(try self.makePipeline("gemv_mxfp4"));
        self.pipe_gemv_mxfp4_st = built.add(try self.makePipeline("gemv_mxfp4_st"));
        self.pipe_gemv_mxfp4_st_exact = built.add(try self.makePipeline("gemv_mxfp4_st_exact"));
        self.pipe_gemv_nvfp4_st = built.add(try self.makePipeline("gemv_nvfp4_st"));
        self.pipe_split_qgate = built.add(try self.makePipeline("split_qgate"));
        self.pipe_gemv_q4_k = built.add(try self.makePipeline("gemv_q4_k"));
        self.pipe_gemv_tiled_q4_k = built.add(try self.makePipeline("gemv_tiled_q4_k"));
        self.pipe_gemv_tiled_q8_0 = built.add(try self.makePipeline("gemv_tiled_q8_0"));
        self.pipe_gemv_q6_k = built.add(try self.makePipeline("gemv_q6_k"));
        self.pipe_gemv_q2_k = built.add(try self.makePipeline("gemv_q2_k"));
        self.pipe_gemv_q3_k = built.add(try self.makePipeline("gemv_q3_k"));
        self.pipe_gemv_q5_0 = built.add(try self.makePipeline("gemv_q5_0"));
        self.pipe_gemv_iq4_nl = built.add(try self.makePipeline("gemv_iq4_nl"));
        self.pipe_gemv_iq4_xs = built.add(try self.makePipeline("gemv_iq4_xs"));
        self.pipe_gemv_q5_k = built.add(try self.makePipeline("gemv_q5_k"));
        self.pipe_gemv_fp8_e4m3 = built.add(try self.makePipeline("gemv_fp8_e4m3"));
        self.pipe_gemv_fp8_e5m2 = built.add(try self.makePipeline("gemv_fp8_e5m2"));
        self.pipe_gemv_gptq = built.add(try self.makePipeline("gemv_gptq"));
        self.pipe_gemv_awq = built.add(try self.makePipeline("gemv_awq"));
        self.pipe_gemv_hqq = built.add(try self.makePipeline("gemv_hqq"));
        self.pipe_gemv_tq1_0 = built.add(try self.makePipeline("gemv_tq1_0"));
        self.pipe_gemv_tq2_0 = built.add(try self.makePipeline("gemv_tq2_0"));
        self.pipe_gemv_iq2_xxs = built.add(try self.makePipeline("gemv_iq2_xxs"));
        self.pipe_gemv_iq2_xs = built.add(try self.makePipeline("gemv_iq2_xs"));
        self.pipe_gemv_iq2_s = built.add(try self.makePipeline("gemv_iq2_s"));
        self.pipe_gemv_iq3_xxs = built.add(try self.makePipeline("gemv_iq3_xxs"));
        self.pipe_gemv_iq3_s = built.add(try self.makePipeline("gemv_iq3_s"));
        self.pipe_gemv_iq1_s = built.add(try self.makePipeline("gemv_iq1_s"));
        self.pipe_gemv_iq1_m = built.add(try self.makePipeline("gemv_iq1_m"));
        self.pipe_gemm_f32 = .{ built.add(try self.makePipeline("gemm_nt4_f32")), built.add(try self.makePipeline("gemm_nt8_f32")) };
        self.pipe_gemm_bf16 = .{ built.add(try self.makePipeline("gemm_nt4_bf16")), built.add(try self.makePipeline("gemm_nt8_bf16")) };
        self.pipe_gemm_q8_0 = .{ built.add(try self.makePipeline("gemm_nt4_q8_0")), built.add(try self.makePipeline("gemm_nt8_q8_0")) };
        self.pipe_gemm_q4_0 = built.add(try self.makePipeline("gemm_q4_0"));
        self.pipe_gemm_q4_k = .{ built.add(try self.makePipeline("gemm_nt4_q4_k")), built.add(try self.makePipeline("gemm_nt8_q4_k")) };
        self.pipe_gemm_q6_k = built.add(try self.makePipeline("gemm_nt4_q6_k"));
        self.pipe_gemm_q5_k = built.add(try self.makePipeline("gemm_nt4_q5_k"));
        self.pipe_rope_batched = built.add(try self.makePipeline("rope_batched_f32"));
        self.pipe_sdpa_prefill = built.add(try self.makePipeline("sdpa_prefill_fa2"));
        self.pipe_copy_f32 = built.add(try self.makePipeline("copy_f32"));
        self.pipe_gelu = built.add(try self.makePipeline("gelu_f32"));
        self.pipe_sigmoid_mul = built.add(try self.makePipeline("sigmoid_mul_f32"));
        self.pipe_add_scaled = built.add(try self.makePipeline("add_scaled_f32"));
        self.pipe_gemv_t_q8_0 = built.add(try self.makePipeline("gemv_t_q8_0"));
        self.pipe_deinterleave = built.add(try self.makePipeline("deinterleave_f32"));
        self.pipe_silu_mul = built.add(try self.makePipeline("silu_mul_f32"));
        self.pipe_clamped_silu_mul = built.add(try self.makePipeline("clamped_silu_mul_f32"));
        self.pipe_gelu_mul = built.add(try self.makePipeline("gelu_mul_f32"));
        self.pipe_rms_norm_fused = built.add(try self.makePipeline("rms_norm_fused_f32"));
        self.pipe_add_rms_norm_fused = built.add(try self.makePipeline("add_rms_norm_fused_f32"));
        self.pipe_rms_norm_add = built.add(try self.makePipeline("rms_norm_add_f32"));
        self.pipe_kv_append = built.add(try self.makePipeline("kv_append"));
        self.pipe_sdpa = built.add(try self.makePipeline("sdpa_fa2"));
        self.pipe_sdpa_tree = built.add(try self.makePipeline("sdpa_tree_fa2"));
        self.pipe_sdpa_tree_turbo = built.add(try self.makePipeline("sdpa_tree_fa2_turbo"));
        self.pipe_sdpa_turbo = built.add(try self.makePipeline("sdpa_fa2_turbo"));
        self.pipe_sdpa_hd512 = built.add(try self.makePipeline("sdpa_fa2_hd512"));
        self.pipe_sdpa_paged = built.add(try self.makePipeline("sdpa_fa2_paged"));
        self.pipe_dn_gate_beta = built.add(try self.makePipeline("deltanet_gate_beta"));
        self.pipe_dn_conv1d = built.add(try self.makePipeline("deltanet_conv1d"));
        self.pipe_dn_l2_norm = built.add(try self.makePipeline("deltanet_l2_norm"));
        self.pipe_dn_recurrence = built.add(try self.makePipeline("deltanet_recurrence"));
        self.pipe_dn_conv1d_batch = built.add(try self.makePipeline("deltanet_conv1d_batch"));
        self.pipe_dn_recurrence_batch = built.add(try self.makePipeline("deltanet_recurrence_batch"));
        self.pipe_hc_grouped_rms = built.add(try self.makePipeline("hc_grouped_rms"));
        self.pipe_hc_scaled_silu = built.add(try self.makePipeline("hc_scaled_silu"));
        self.pipe_hc_collapse = built.add(try self.makePipeline("hc_collapse"));
        self.pipe_hc_combine = built.add(try self.makePipeline("hc_combine"));
        self.pipe_gemv_iq2_xxs_id = built.add(try self.makePipeline("gemv_iq2_xxs_id"));
        self.pipe_gemv_iq2_xs_id = built.add(try self.makePipeline("gemv_iq2_xs_id"));
        self.pipe_gemv_iq2_s_id = built.add(try self.makePipeline("gemv_iq2_s_id"));
        self.pipe_gemv_iq3_xxs_id = built.add(try self.makePipeline("gemv_iq3_xxs_id"));
        self.pipe_gemv_iq3_s_id = built.add(try self.makePipeline("gemv_iq3_s_id"));
        self.pipe_gemv_iq1_s_id = built.add(try self.makePipeline("gemv_iq1_s_id"));
        self.pipe_gemv_iq1_m_id = built.add(try self.makePipeline("gemv_iq1_m_id"));
        self.pipe_moe_route = built.add(try self.makePipeline("moe_route"));
        self.pipe_moe_weighted_sum = built.add(try self.makePipeline("moe_weighted_sum"));
        self.pipe_add_sigmoid_dot = built.add(try self.makePipeline("add_sigmoid_dot"));
        self.pipe_fused_ffn_q8 = built.add(try self.makePipeline("fused_ffn_gate_up_silu_q8"));
        self.pipe_fused_ffn_q4_k = built.add(try self.makePipeline("fused_ffn_gate_up_silu_q4_k"));
        self.pipe_fused_ffn_q4_0 = built.add(try self.makePipeline("fused_ffn_gate_up_silu_q4_0"));
        self.pipe_mega_qwen35_q8 = built.add(try self.makePipeline("megakernel_qwen35_q8"));
        self.pipe_mega_gemma_q4k = built.add(try self.makePipeline("megakernel_gemma_q4k"));
        self.pipe_mega_gemma_q8 = built.add(try self.makePipeline("megakernel_gemma_q8"));
        self.pipe_mega_qwen35_q4k = built.add(try self.makePipeline("megakernel_qwen35_q4k"));
        self.pipe_fused_ffn_silu_mlx_q4 = built.add(try self.makePipeline("fused_ffn_gate_up_silu_mlx_q4"));
        self.pipe_fused_ffn_gelu_q8 = built.add(try self.makePipeline("fused_ffn_gate_up_gelu_q8"));
        self.pipe_fused_ffn_gelu_q4_k = built.add(try self.makePipeline("fused_ffn_gate_up_gelu_q4_k"));
        self.pipe_fused_ffn_gelu_q4_0 = built.add(try self.makePipeline("fused_ffn_gate_up_gelu_q4_0"));
        self.pipe_fused_ffn_q6_k = built.add(try self.makePipeline("fused_ffn_gate_up_silu_q6_k"));
        self.pipe_fused_ffn_gelu_q6_k = built.add(try self.makePipeline("fused_ffn_gate_up_gelu_q6_k"));
        self.pipe_fused_ffn_q5_k = built.add(try self.makePipeline("fused_ffn_gate_up_silu_q5_k"));
        self.pipe_fused_ffn_gelu_q5_k = built.add(try self.makePipeline("fused_ffn_gate_up_gelu_q5_k"));
        self.pipe_fused_ffn_clamped_silu_q2_k = built.add(try self.makePipeline("fused_ffn_gate_up_clamped_silu_q2_k"));
        self.pipe_fused_ffn_clamped_silu_mxfp4 = built.add(try self.makePipeline("fused_ffn_gate_up_clamped_silu_mxfp4"));
        self.pipe_ds4_sdpa_turbo_hd512 = built.add(try self.makePipeline("sdpa_fa2_turbo_hd512"));

        return self;
    }

    /// Number of MSL compute pipelines compiled at init: one per non-optional
    /// `pipe_` field, two for a `[2]objc.id` pair (`pipe_mega_auto` is built
    /// later, on demand). A literal so
    /// scripts/check-docs.py can compare it with docs/KERNELS.md; the comptime
    /// block below keeps it equal to the field count.
    pub const n_pipelines: u32 = 120;
    comptime {
        @setEvalBranchQuota(pipe_scan_quota);
        var count: u32 = 0;
        for (@typeInfo(MetalBackend).@"struct".field_names, @typeInfo(MetalBackend).@"struct".field_types) |name, T| {
            if (!std.mem.startsWith(u8, name, "pipe_")) continue;
            if (T == objc.id) count += 1;
            if (T == [2]objc.id) count += 2;
        }
        std.debug.assert(count == n_pipelines);
    }

    /// Returns the Metal device name (e.g., "Apple M4 Pro").
    pub fn deviceName(self: *const MetalBackend) []const u8 {
        const ns_name = objc.msgSend(objc.id, self.device, objc.sel("name"), .{});
        return std.mem.span(objc.msgSend([*:0]const u8, ns_name, objc.sel("UTF8String"), .{}));
    }

    /// Returns backend startup information for display.
    pub fn backendInfo(self: *const MetalBackend) backend_mod.BackendInfo {
        const total: u64 = objc.msgSend(u64, self.device, objc.sel("recommendedMaxWorkingSetSize"), .{});
        const allocated: u64 = objc.msgSend(u64, self.device, objc.sel("currentAllocatedSize"), .{});
        return .{
            .name = "Metal",
            .device_name = self.deviceName(),
            .lib_name = "Metal.framework",
            .n_gpu_kernels = n_pipelines,
            .kernel_type = "MSL",
            .total_mem = total,
            .avail_mem = if (total > allocated) total - allocated else 0,
            .is_uma = true,
            .driver_version = self.detectMetalFamily(),
        };
    }

    /// Detect the highest supported Metal GPU family.
    /// Metal 4 (see `metal4_gpu_family`) is available on M5 chips with macOS 26.2+.
    /// Metal 4 adds TensorOps (neural accelerators) accessible via MTLTensorOp.
    /// Agave detects Metal 4 support and will route eligible operations to TensorOps
    /// when the API is stable. For now, Metal 4 is reported in --verbose output.
    fn detectMetalFamily(self: *const MetalBackend) []const u8 {
        // MTLGPUFamily enum values (Apple-defined)
        const families = [_]struct { val: c_long, name: []const u8 }{
            .{ .val = metal4_gpu_family, .name = "Metal 4 (M5 TensorOps)" }, // macOS 26.2+
            .{ .val = 5001, .name = "Metal 3" },
            .{ .val = 1009, .name = "Apple Family 9" },
            .{ .val = 1008, .name = "Apple Family 8" },
            .{ .val = 1007, .name = "Apple Family 7" },
        };
        for (families) |fam| {
            if (objc.msgSend(bool, self.device, objc.sel("supportsFamily:"), .{fam.val}))
                return fam.name;
        }
        return "";
    }

    /// Compile a named MSL kernel into a compute pipeline state.
    fn makePipeline(self: *MetalBackend, name: [*:0]const u8) error{ StringFailed, KernelNotFound, PipelineFailed }!objc.id {
        const NSString = objc.getClass("NSString").?;
        const ns_name = objc.msgSend(
            ?objc.id,
            NSString,
            objc.sel("stringWithUTF8String:"),
            .{name},
        ) orelse return error.StringFailed;

        const func = objc.msgSend(
            ?objc.id,
            self.library,
            objc.sel("newFunctionWithName:"),
            .{ns_name},
        ) orelse {
            std.log.err("Metal kernel not found: {s}", .{name});
            return error.KernelNotFound;
        };
        defer release(func); // newFunctionWithName: returns +1 retain; balance it.

        var err: ?objc.id = null;
        return objc.msgSend(
            ?objc.id,
            self.device,
            objc.sel("newComputePipelineStateWithFunction:error:"),
            .{ func, @as(*?objc.id, &err) },
        ) orelse {
            std.log.err("Metal pipeline failed for kernel: {s}", .{name});
            if (err) |err_obj| {
                const desc_ns = objc.msgSend(?objc.id, err_obj, objc.sel("localizedDescription"), .{});
                if (desc_ns) |ns| {
                    const cstr = objc.msgSend(?[*:0]const u8, ns, objc.sel("UTF8String"), .{});
                    if (cstr) |d| std.log.err("  Detail: {s}", .{d});
                }
            }
            return error.PipelineFailed;
        };
    }

    // ── Buffer helpers ────────────────────────────────────────

    /// Create a Metal buffer by copying `len` bytes from `ptr`.
    /// MTLResourceStorageModeShared = 0.
    fn makeBuffer(self: *MetalBackend, ptr: *const anyopaque, len: usize) objc.id {
        return objc.msgSend(
            objc.id,
            self.device,
            objc.sel("newBufferWithBytes:length:options:"),
            .{ ptr, @as(objc.NSUInteger, len), @as(objc.NSUInteger, 0) },
        );
    }

    /// Wrap existing memory as a Metal buffer with zero copy (Apple Silicon unified memory).
    /// The caller retains ownership of the memory, Metal will not free it.
    /// `ptr` MUST be page-aligned; returns null if Metal rejects the pointer.
    fn wrapBuffer(self: *MetalBackend, ptr: *const anyopaque, len: usize) ?objc.id {
        return objc.msgSend(
            ?objc.id,
            self.device,
            objc.sel("newBufferWithBytesNoCopy:length:options:deallocator:"),
            .{ ptr, @as(objc.NSUInteger, len), @as(objc.NSUInteger, 0), @as(?objc.id, null) },
        );
    }

    /// Queue `buf` for release after the next GPU sync. If the queue cannot grow,
    /// log and leak: releasing before sync is a use-after-free on the GPU.
    fn queueRelease(self: *MetalBackend, buf: objc.id) void {
        self.pending_release.append(self.allocator, buf) catch |err| {
            std.log.warn("Metal pending_release append failed: {}", .{err});
        };
    }

    /// Move a cached buffer onto pending_release. False means the queue could not
    /// grow; the caller must leave the cache entry in place so deinit still frees it.
    fn deferCachedRelease(self: *MetalBackend, buf: objc.id) bool {
        self.pending_release.append(self.allocator, buf) catch |err| {
            std.log.warn("Metal pending_release append failed: {}", .{err});
            return false;
        };
        return true;
    }

    /// Copy `len` bytes for this dispatch only and release the copy after sync.
    fn oneShotCopy(self: *MetalBackend, ptr: *const anyopaque, len: usize) BufRef {
        const copy = self.makeBuffer(ptr, len);
        self.queueRelease(copy);
        return .{ .buf = copy, .offset = 0 };
    }

    /// Cache `buf`, or queue it for post-sync release if the map cannot grow.
    fn cacheOrDefer(
        self: *MetalBackend,
        cache: *std.AutoHashMap(usize, BufferInfo),
        key: usize,
        buf: objc.id,
        len: usize,
    ) void {
        cache.put(key, .{ .metal_buf = buf, .len = len }) catch |err| {
            std.log.warn("Metal buffer cache put failed: {}", .{err});
            self.queueRelease(buf);
        };
    }

    /// Release all cached buffers, pipeline states, the scratch buffer, and free the cache map.
    /// Call this when the MetalBackend is no longer needed.
    pub fn deinit(self: *MetalBackend) void {
        @setEvalBranchQuota(pipe_scan_quota);
        // Release all compute pipeline states created during init.
        inline for (@typeInfo(MetalBackend).@"struct".field_names, @typeInfo(MetalBackend).@"struct".field_types) |field_name, field_type| {
            if (comptime std.mem.startsWith(u8, field_name, "pipe_")) {
                if (field_type == objc.id) {
                    release(@field(self, field_name));
                } else if (field_type == ?objc.id) {
                    if (@field(self, field_name)) |p| release(p);
                }
            }
        }
        release(self.scratch_buf);
        if (self.sdpa_flat_keys) |buf| self.allocator.free(buf);
        if (self.sdpa_flat_vals) |buf| self.allocator.free(buf);
        for (self.pending_release.items) |buf| release(buf);
        self.pending_release.deinit(self.allocator);
        var it = self.buf_cache.valueIterator();
        while (it.next()) |info| if (info.base_off == 0) release(info.metal_buf);
        self.buf_cache.deinit();
        var it_s = self.stable_cache.valueIterator();
        while (it_s.next()) |info| release(info.metal_buf);
        self.stable_cache.deinit();
    }

    /// Flush all cached Metal buffer objects. Called when volatile_weights is
    /// first enabled to clear any stale references from prior model loads.
    pub fn flushBufferCache(self: *MetalBackend) void {
        var it = self.buf_cache.valueIterator();
        while (it.next()) |info| if (info.base_off == 0) release(info.metal_buf);
        self.buf_cache.clearRetainingCapacity();
    }

    /// Return a BufRef (Metal buffer + byte offset) for `ptr`.
    ///
    /// Page-aligned pointers are wrapped zero-copy via newBufferWithBytesNoCopy.
    /// Non-page-aligned pointers are handled by wrapping the enclosing page-aligned
    /// region and returning an offset, so sub-regions (e.g. per-head slices) reuse
    /// the parent buffer instead of creating isolated copies.
    ///
    /// Cached by page-aligned base address. Subsequent calls for the same page
    /// skip ObjC allocation entirely. An uncached page inside a cached wrapper
    /// (a per-token row of a batch buffer) reuses that wrapper through an alias
    /// entry: two wrappers over the same memory see each other's GPU writes
    /// only after `sync` (test "MetalBackend.deltaNet matches CPU"). A page no
    /// cached wrapper covers still gets its own wrapper.
    fn getBufRef(self: *MetalBackend, ptr: *const anyopaque, len: usize) BufRef {
        const addr = @intFromPtr(ptr);
        const aligned_base = addr & ~(@as(usize, page_size - 1));
        const offset = addr - aligned_base;
        const needed = offset + len;

        // In volatile_weights mode (SSD streaming), use newBufferWithBytes (copy)
        // for weight-sized buffers. The copy reads from mmap (triggering CPU page
        // faults for evicted pages), then stores in Metal-managed memory immune to
        // OS page eviction. Uses stable_cache (not flushed on sync) so copies
        // persist across tokens, only re-copied when buffer is too small.
        if (self.volatile_weights and needed >= volatile_weight_threshold) {
            if (self.stable_cache.get(aligned_base)) |cached| {
                if (cached.len >= needed) return .{ .buf = cached.metal_buf, .offset = offset };
                if (!self.deferCachedRelease(cached.metal_buf)) {
                    return self.oneShotCopy(ptr, len);
                }
                _ = self.stable_cache.remove(aligned_base);
            }
            const aligned_len = (needed + page_size - 1) & ~(@as(usize, page_size - 1));
            const aligned_ptr: *const anyopaque = @ptrFromInt(aligned_base);
            const buf = self.makeBuffer(aligned_ptr, aligned_len);
            self.cacheOrDefer(&self.stable_cache, aligned_base, buf, aligned_len);
            return .{ .buf = buf, .offset = offset };
        }

        // Check cache for this page-aligned base
        if (self.buf_cache.get(aligned_base)) |cached| {
            if (cached.len >= needed) return .{ .buf = cached.metal_buf, .offset = cached.base_off + offset };
            if (cached.base_off != 0) {
                // An alias too short for this request: drop it, keep its owner.
                _ = self.buf_cache.remove(aligned_base);
            } else {
                // Buffer too small (e.g. KV cache grew), release old, recreate below
                if (!self.deferCachedRelease(cached.metal_buf)) {
                    return self.oneShotCopy(ptr, len);
                }
                _ = self.buf_cache.remove(aligned_base);
                self.dropAliases(cached.metal_buf);
            }
        }
        if (self.enclosingRef(aligned_base, needed)) |ref| return .{ .buf = ref.buf, .offset = ref.offset + offset };

        const aligned_len = (needed + page_size - 1) & ~(@as(usize, page_size - 1));
        const aligned_ptr: *const anyopaque = @ptrFromInt(aligned_base);
        if (self.wrapBuffer(aligned_ptr, aligned_len)) |buf| {
            self.buf_cache.put(aligned_base, .{ .metal_buf = buf, .len = aligned_len }) catch |err| {
                // Wrap buffer was never submitted; safe to release now.
                std.log.warn("Metal buf_cache put failed: {}", .{err});
                release(buf);
                return self.oneShotCopy(ptr, len);
            };
            return .{ .buf = buf, .offset = offset };
        }
        // No copy fallback: getBufRef also binds kernel outputs, and GPU
        // writes into a copy never reach host memory.
        std.log.err("Metal newBufferWithBytesNoCopy rejected {x}+{d}", .{ aligned_base, aligned_len });
        @panic("Metal: cannot wrap host memory for GPU access");
    }

    /// A cached wrapper covering `needed` bytes from `aligned_base`, found by
    /// walking back up to `enclosing_walk_pages` pages, with an alias entry
    /// cached for `aligned_base`. The offset is that of `aligned_base`.
    fn enclosingRef(self: *MetalBackend, aligned_base: usize, needed: usize) ?BufRef {
        var back: usize = 1;
        while (back <= enclosing_walk_pages and back * page_size <= aligned_base) : (back += 1) {
            const dist = back * page_size;
            const info = self.buf_cache.get(aligned_base - dist) orelse continue;
            if (dist + needed > info.len) continue;
            const alias = BufferInfo{ .metal_buf = info.metal_buf, .len = info.len - dist, .base_off = info.base_off + dist };
            // Without the alias the next call walks again; the result is the same.
            self.buf_cache.put(aligned_base, alias) catch {};
            return .{ .buf = alias.metal_buf, .offset = alias.base_off };
        }
        return null;
    }

    /// Remove every alias entry into `buf` (its owner entry is going away).
    fn dropAliases(self: *MetalBackend, buf: objc.id) void {
        while (true) {
            var it = self.buf_cache.iterator();
            const key = while (it.next()) |kv| {
                if (kv.value_ptr.base_off != 0 and kv.value_ptr.metal_buf == buf) break kv.key_ptr.*;
            } else return;
            _ = self.buf_cache.remove(key);
        }
    }

    /// Get a BufRef for weight data using makeBuffer (copy to Metal-managed memory).
    /// Unlike getBufRef which uses wrapBuffer (zero-copy), this always copies the
    /// data. The copy triggers CPU page faults for mmap'd data (CPU CAN page-fault),
    /// then the GPU reads from the Metal-managed copy which is immune to OS eviction.
    /// Cached in stable_cache (persists across sync, only re-copied if buffer grows).
    fn getWeightBufRef(self: *MetalBackend, ptr: *const anyopaque, len: usize) BufRef {
        const addr = @intFromPtr(ptr);
        const aligned_base = addr & ~(@as(usize, page_size - 1));
        const offset = addr - aligned_base;
        const needed = offset + len;

        // Check stable_cache first (persists across sync)
        if (self.stable_cache.get(aligned_base)) |cached| {
            if (cached.len >= needed) return .{ .buf = cached.metal_buf, .offset = offset };
            if (!self.deferCachedRelease(cached.metal_buf)) {
                return self.oneShotCopy(ptr, len);
            }
            _ = self.stable_cache.remove(aligned_base);
        }
        // Also check buf_cache (from getBufRef calls for same data)
        if (self.buf_cache.get(aligned_base)) |cached| {
            if (cached.len >= needed) return .{ .buf = cached.metal_buf, .offset = cached.base_off + offset };
        }

        // Copy data to Metal-managed buffer (triggers CPU page faults for mmap'd pages)
        const aligned_len = (needed + page_size - 1) & ~(@as(usize, page_size - 1));
        const aligned_ptr: *const anyopaque = @ptrFromInt(aligned_base);
        const buf = self.makeBuffer(aligned_ptr, aligned_len);
        self.cacheOrDefer(&self.stable_cache, aligned_base, buf, aligned_len);
        return .{ .buf = buf, .offset = offset };
    }

    /// Bind a BufRef (buffer + offset) at the given argument index.
    fn setBuf(enc: objc.id, ref: BufRef, index: u32) void {
        objc.msgSend(void, enc, objc.sel("setBuffer:offset:atIndex:"), .{
            ref.buf, @as(objc.NSUInteger, ref.offset), @as(objc.NSUInteger, index),
        });
    }

    /// Release an ObjC object (decrements retain count).
    fn release(obj: objc.id) void {
        objc.msgSend(void, obj, objc.sel("release"), .{});
    }

    // ── Dispatch helpers ──────────────────────────────────────

    /// Get or reuse the active compute command encoder.
    /// Creates command buffer and encoder lazily. Reuses the same encoder
    /// across dispatches, pipeline state is swapped via setComputePipelineState.
    /// Memory barriers between dispatches ensure write visibility.
    fn getEncoder(self: *MetalBackend, pipeline: objc.id) objc.id {
        if (self.active_cmd == null) {
            // commandBuffer, computeCommandEncoder and label strings are
            // autoreleased; `flush` pops this pool once the buffer completes,
            // or they pile up in the thread's pool for the process lifetime.
            self.autorelease_pool = objc.autoreleasePoolPush();
            self.active_cmd = objc.msgSend(objc.id, self.queue, objc.sel("commandBuffer"), .{});
        }
        if (self.active_enc == null) {
            self.active_enc = objc.msgSend(objc.id, self.active_cmd.?, objc.sel("computeCommandEncoder"), .{});
        }
        objc.msgSend(void, self.active_enc.?, objc.sel("setComputePipelineState:"), .{pipeline});
        // Label the encoder with the current pipeline name for Metal System Trace visibility.
        // This makes kernel names appear in Instruments GPU timelines (xctrace --template "Metal System Trace").
        // Only under --profile (an NSString per dispatch otherwise); the label
        // is consumed here so a later unlabelled op does not inherit it.
        if (self.active_pipeline_label) |lbl| {
            self.active_pipeline_label = null;
            if (self.profile_counters) {
                const NSString = objc.getClass("NSString").?;
                const ns_lbl = objc.msgSend(?objc.id, NSString, objc.sel("stringWithUTF8String:"), .{lbl});
                if (ns_lbl) |ns| objc.msgSend(void, self.active_enc.?, objc.sel("setLabel:"), .{ns});
            }
        }
        return self.active_enc.?;
    }

    /// Bind a Metal buffer at the given slot with zero offset.
    fn setBuffer(enc: objc.id, buf: objc.id, index: u32) void {
        objc.msgSend(void, enc, objc.sel("setBuffer:offset:atIndex:"), .{
            buf, @as(objc.NSUInteger, 0), @as(objc.NSUInteger, index),
        });
    }

    /// Bind a Metal buffer at the given slot with a byte offset.
    fn setBufferOffset(enc: objc.id, buf: objc.id, offset: usize, index: u32) void {
        objc.msgSend(void, enc, objc.sel("setBuffer:offset:atIndex:"), .{
            buf, @as(objc.NSUInteger, offset), @as(objc.NSUInteger, index),
        });
    }

    /// Push a small constant directly into the argument table (avoids a buffer alloc).
    fn setBytes(enc: objc.id, ptr: *const anyopaque, len: usize, index: u32) void {
        objc.msgSend(void, enc, objc.sel("setBytes:length:atIndex:"), .{
            ptr, @as(objc.NSUInteger, len), @as(objc.NSUInteger, index),
        });
    }

    /// MTLBarrierScope.Buffers, ensures buffer writes from one dispatch
    /// are visible to subsequent dispatches within the same encoder.
    const barrier_scope_buffers: objc.NSUInteger = 1;

    /// Create a 1-D MTLSize (height=1, depth=1).
    inline fn mtlSize1D(width: usize) objc.MTLSize {
        return .{ .width = width, .height = 1, .depth = 1 };
    }

    /// Insert a buffer memory barrier (unless batch_mode defers it) and update profiling counters.
    fn insertBarrier(self: *MetalBackend, enc: objc.id) void {
        if (self.profile_counters) self.dispatch_count += 1;
        if (!self.batch_mode) {
            objc.msgSend(void, enc, objc.sel("memoryBarrierWithScope:"), .{barrier_scope_buffers});
            if (self.profile_counters) self.barrier_count += 1;
        }
    }

    /// Dispatch threadgroups with a memory barrier (unless batch_mode is active,
    /// in which case the barrier is deferred until endBatch).
    fn endEncodeThreadgroups(self: *MetalBackend, enc: objc.id, n_groups: usize, tg_size: usize) void {
        if (n_groups == 0) return;
        if (n_groups > max_threadgroups_x) @panic("Metal: threadgroup grid exceeds max_threadgroups_x (2^31-1), chunk the op");
        objc.msgSend(void, enc, objc.sel("dispatchThreadgroups:threadsPerThreadgroup:"), .{
            mtlSize1D(n_groups), mtlSize1D(tg_size),
        });
        self.insertBarrier(enc);
    }

    /// Dispatch a `width` x `height` thread grid, `width`-major threadgroups.
    fn endEncode2D(self: *MetalBackend, enc: objc.id, pipeline: objc.id, width: usize, height: usize) void {
        if (width == 0 or height == 0) return;
        const max_tpg = objc.msgSend(objc.NSUInteger, pipeline, objc.sel("maxTotalThreadsPerThreadgroup"), .{});
        objc.msgSend(void, enc, objc.sel("dispatchThreads:threadsPerThreadgroup:"), .{
            objc.MTLSize{ .width = width, .height = height, .depth = 1 }, mtlSize1D(@min(max_tpg, width)),
        });
        self.insertBarrier(enc);
    }

    /// Dispatch a `gx` x `gy` threadgroup grid of `tg_size` threads each.
    fn endEncodeThreadgroups2D(self: *MetalBackend, enc: objc.id, gx: usize, gy: usize, tg_size: usize) void {
        if (gx == 0 or gy == 0) return;
        if (gx > max_threadgroups_x or gy > max_threadgroups_yz) @panic("Metal: threadgroup grid exceeds dispatchThreadgroups limits, chunk the op");
        objc.msgSend(void, enc, objc.sel("dispatchThreadgroups:threadsPerThreadgroup:"), .{
            objc.MTLSize{ .width = gx, .height = gy, .depth = 1 }, mtlSize1D(tg_size),
        });
        self.insertBarrier(enc);
    }

    /// Dispatch grid_size threads (1-D) with conditional barrier.
    fn endEncode1D(self: *MetalBackend, enc: objc.id, pipeline: objc.id, grid_size: usize) void {
        if (grid_size == 0) return;
        const max_tpg = objc.msgSend(
            objc.NSUInteger,
            pipeline,
            objc.sel("maxTotalThreadsPerThreadgroup"),
            .{},
        );
        const tg = @min(max_tpg, grid_size);
        objc.msgSend(void, enc, objc.sel("dispatchThreads:threadsPerThreadgroup:"), .{
            mtlSize1D(grid_size), mtlSize1D(tg),
        });
        self.insertBarrier(enc);
    }

    /// Dispatch exactly one threadgroup with conditional barrier.
    fn endEncodeOneThreadgroup(self: *MetalBackend, enc: objc.id, tg_size: usize) void {
        objc.msgSend(void, enc, objc.sel("dispatchThreadgroups:threadsPerThreadgroup:"), .{
            mtlSize1D(1), mtlSize1D(tg_size),
        });
        self.insertBarrier(enc);
    }

    /// Commit the active command buffer and block until the GPU finishes.
    /// After this returns, all GPU writes are visible to the CPU.
    /// Sets active_cmd to null so the next getEncoder() starts a fresh buffer.
    fn flush(self: *MetalBackend) void {
        if (self.active_enc) |enc| {
            objc.msgSend(void, enc, objc.sel("endEncoding"), .{});
            self.active_enc = null;
        }
        if (self.active_cmd) |cmd| {
            objc.msgSend(void, cmd, objc.sel("commit"), .{});
            objc.msgSend(void, cmd, objc.sel("waitUntilCompleted"), .{});
            if (self.profile_counters) {
                const t0 = objc.msgSend(f64, cmd, objc.sel("GPUStartTime"), .{});
                const t1 = objc.msgSend(f64, cmd, objc.sel("GPUEndTime"), .{});
                self.gpu_time_s += t1 - t0;
            }
            self.active_cmd = null;
        }
        if (self.autorelease_pool) |pool| {
            objc.autoreleasePoolPop(pool);
            self.autorelease_pool = null;
        }
    }

    /// Flush pending GPU work and return a CPU backend for fallback.
    /// Call this instead of constructing CpuBackend directly so that
    /// GPU writes (e.g. rmsNorm output) are visible before the CPU reads.
    fn cpuFallback(self: *MetalBackend) CpuBackend {
        self.flush();
        return CpuBackend{ .pool = self.pool };
    }

    // ── KV cache allocation ────────────────────────────────────

    /// Allocate a KV cache slice using page-aligned memory for zero-copy GPU access.
    /// On Apple Silicon's UMA, page-aligned buffers can be wrapped via
    /// newBufferWithBytesNoCopy without any data copies. Pre-registers the
    /// allocation in buf_cache so GPU ops use the buffer without lazy creation.
    pub fn allocKvSlice(self: *MetalBackend, _: std.mem.Allocator, n: usize) error{OutOfMemory}![]u8 {
        const byte_len = n;
        // Round up to page boundary for newBufferWithBytesNoCopy compatibility
        const aligned_bytes = std.mem.alignForward(usize, byte_len, page_size);
        const raw = std.heap.page_allocator.alloc(u8, aligned_bytes) catch return error.OutOfMemory;
        errdefer std.heap.page_allocator.free(raw);
        @memset(raw, 0);
        // Pre-register in buf_cache, wraps as Metal buffer for zero-copy GPU access.
        const addr = @intFromPtr(raw.ptr);
        const metal_buf = objc.msgSend(
            ?objc.id,
            self.device,
            objc.sel("newBufferWithBytesNoCopy:length:options:deallocator:"),
            .{
                @as(*anyopaque, @ptrCast(raw.ptr)),
                @as(objc.NSUInteger, aligned_bytes),
                @as(objc.NSUInteger, 0), // MTLResourceStorageModeShared
                @as(?objc.id, null), // no deallocator, we manage lifetime
            },
        ) orelse return error.OutOfMemory;
        self.buf_cache.put(addr, .{ .metal_buf = metal_buf, .len = aligned_bytes }) catch {
            release(metal_buf);
            return error.OutOfMemory;
        };
        return raw[0..n];
    }

    /// Free a KV cache slice allocated via allocKvSlice.
    /// Removes the Metal buffer from buf_cache and releases page-aligned memory.
    pub fn freeKvSlice(self: *MetalBackend, _: std.mem.Allocator, slice: []u8) void {
        if (slice.len == 0) return;
        const addr = @intFromPtr(slice.ptr);
        if (self.buf_cache.fetchRemove(addr)) |entry| {
            self.dropAliases(entry.value.metal_buf);
            release(entry.value.metal_buf);
        }
        const byte_len = slice.len;
        const aligned_bytes = std.mem.alignForward(usize, byte_len, page_size);
        std.heap.page_allocator.free(@as([*]align(std.heap.pageSize()) u8, @ptrCast(@alignCast(slice.ptr)))[0..aligned_bytes]);
    }

    /// Unified memory: the GPU reads host pages directly through
    /// `newBufferWithBytesNoCopy`, so there is no host-to-device transfer to
    /// accelerate and nothing to page-lock. Returning false is the correct
    /// answer here, not a missing feature.
    pub fn hostRegister(_: *MetalBackend, _: [*]const u8, _: usize) bool {
        return false;
    }

    pub fn hostUnregister(_: *MetalBackend, _: [*]const u8, _: usize) void {}

    // ── Weight size helper ────────────────────────────────────

    const weightBytes = backend_mod.weightBytes;

    // ── GEMV ──────────────────────────────────────────────────

    /// y[n] = W[n,k] @ x[k].  Dispatches a Metal kernel per supported dtype.
    /// IQ2_XXS uses a native Metal kernel. Other IQ2/IQ3/IQ1 codebook formats are not yet implemented.
    pub fn gemv(self: *MetalBackend, x: [*]const f32, w: TensorData, y: [*]f32, n: usize, k: usize) void {
        if (n == 0) return;
        // Label the encoder so kernel names appear in Metal System Trace (xctrace GPU profiling)
        self.active_pipeline_label = switch (w.dtype) {
            .f32 => "gemv_f32",
            .q8_0 => "gemv_q8_0",
            .q4_0 => "gemv_q4_0",
            .q4_1 => "gemv_q4_1",
            .q4_k => "gemv_q4_k",
            .q5_k => "gemv_q5_k",
            .q6_k => "gemv_q6_k",
            .q2_k => "gemv_q2_k",
            .q3_k => "gemv_q3_k",
            .q5_0 => "gemv_q5_0",
            .iq4_nl => "gemv_iq4_nl",
            .iq4_xs => "gemv_iq4_xs",
            .bf16 => "gemv_bf16",
            .f16 => "gemv_f16",
            .fp8_e4m3 => "gemv_fp8_e4m3",
            .fp8_e5m2 => "gemv_fp8_e5m2",
            .mxfp4 => "gemv_mxfp4",
            .tq1_0 => "gemv_tq1_0",
            .tq2_0 => "gemv_tq2_0",
            .iq2_xxs => "gemv_iq2_xxs",
            .iq2_xs => "gemv_iq2_xs",
            .iq2_s => "gemv_iq2_s",
            .iq3_xxs => "gemv_iq3_xxs",
            .iq3_s => "gemv_iq3_s",
            .iq1_s => "gemv_iq1_s",
            .iq1_m => "gemv_iq1_m",
            else => "gemv",
        };
        const pipeline: objc.id = switch (w.dtype) {
            .f32 => self.pipe_gemv_f32,
            .q8_0 => self.pipe_gemv_q8_0,
            .q4_0 => self.pipe_gemv_q4_0,
            .q4_1 => self.pipe_gemv_q4_1,
            .q4_k => self.pipe_gemv_q4_k,
            .q5_k => self.pipe_gemv_q5_k,
            .q6_k => self.pipe_gemv_q6_k,
            .q2_k => self.pipe_gemv_q2_k,
            .q3_k => self.pipe_gemv_q3_k,
            .q5_0 => self.pipe_gemv_q5_0,
            .iq4_nl => self.pipe_gemv_iq4_nl,
            .iq4_xs => self.pipe_gemv_iq4_xs,
            .bf16 => self.pipe_gemv_bf16,
            .f16 => self.pipe_gemv_f16,
            .fp8_e4m3 => self.pipe_gemv_fp8_e4m3,
            .fp8_e5m2 => self.pipe_gemv_fp8_e5m2,
            .mxfp4 => self.pipe_gemv_mxfp4,
            .tq1_0 => self.pipe_gemv_tq1_0,
            .tq2_0 => self.pipe_gemv_tq2_0,
            .iq2_xxs => self.pipe_gemv_iq2_xxs,
            .iq2_xs => self.pipe_gemv_iq2_xs,
            .iq2_s => self.pipe_gemv_iq2_s,
            .iq3_xxs => self.pipe_gemv_iq3_xxs,
            .iq3_s => self.pipe_gemv_iq3_s,
            .iq1_s => self.pipe_gemv_iq1_s,
            .iq1_m => self.pipe_gemv_iq1_m,
            else => std.debug.panic("Metal GEMV: unsupported dtype {t}, add a GPU kernel", .{w.dtype}),
        };

        switch (w.dtype) {
            .iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s, .iq1_s, .iq1_m => if (k % quant_super_block_elems != 0) @panic("Metal GEMV: codebook kernels need k divisible by 256"),
            else => {},
        }
        const w_bytes = weightBytes(w.dtype, n, k);
        const x_ref = self.getBufRef(@ptrCast(x), k * @sizeOf(f32));
        const w_ref = self.getBufRef(@ptrCast(w.data), w_bytes);
        const y_ref = self.getBufRef(@ptrCast(y), n * @sizeOf(f32));

        const n_val: u32 = @intCast(n);
        const k_val: u32 = @intCast(k);

        const enc = self.getEncoder(pipeline);
        setBuf(enc, x_ref, 0);
        setBuf(enc, w_ref, 1);
        setBuf(enc, y_ref, 2);
        setBytes(enc, @ptrCast(&n_val), @sizeOf(u32), 3);
        setBytes(enc, @ptrCast(&k_val), @sizeOf(u32), 4);

        // Adaptive threadgroup size: match block count to avoid idle threads.
        // Block-based formats have nb blocks/row; threads beyond nb are wasted.
        const tg = gemvThreadgroupSize(w.dtype, k);
        const n_groups = gemvThreadgroups(w.dtype, n, k);
        self.endEncodeThreadgroups(enc, n_groups, tg);
    }

    /// Compute optimal threadgroup size for GEMV based on dtype and k.
    /// For block-based quantization, threads beyond block count are idle.
    /// Returns a multiple of 32 (SIMD group width) capped at threadgroup_size.
    fn gemvThreadgroupSize(dtype: DType, k: usize) usize {
        const nb: usize = switch (dtype) {
            // 32-element block formats
            .q4_0, .q4_1, .q5_0, .q8_0, .iq4_nl => @divCeil(k, quant_block_elems),
            // 256-element superblock formats
            .q2_k, .q3_k, .iq4_xs => @divCeil(k, quant_super_block_elems),
            // One simdgroup per row, kquant_nr rows per threadgroup.
            .q4_k, .q5_k, .q6_k => kquant_nr * simd_width,
            // One simdgroup per row, iq_codebook_nr rows per threadgroup.
            .iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s, .iq1_s, .iq1_m => iq_codebook_nr * simd_width,
            // MLX 4-bit: 64-element groups, each thread processes one group
            .mlx_q => @divCeil(k, mlx_group_size),
            // Element-level formats, always fully utilized at 256 threads
            else => threadgroup_size,
        };
        // Round up to SIMD group boundary, clamp to [simd_width, threadgroup_size]
        const rounded = (nb + simd_width - 1) & ~(simd_width - 1);
        return @min(threadgroup_size, @max(simd_width, rounded));
    }

    /// Number of threadgroups to dispatch for GEMV. Multi-row kernels
    /// (e.g. Q4_0 with NR=4) process multiple output rows per threadgroup.
    fn gemvThreadgroups(dtype: DType, n: usize, k: usize) usize {
        return switch (dtype) {
            .q4_0 => @divCeil(n, q4_0_nr),
            .q8_0 => @divCeil(n, q8_0_nr),
            .q4_k, .q5_k, .q6_k => @divCeil(n, kquant_nr * (simd_width / kquantLanes(k))),
            .q2_k => @divCeil(n, q2_k_nr),
            .q3_k => @divCeil(n, q3_k_nr),
            .bf16 => @divCeil(n, bf16_nr),
            .f16 => @divCeil(n, f16_nr),
            .iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s, .iq1_s, .iq1_m => @divCeil(n, iq_codebook_nr),
            else => n,
        };
    }

    // ── RMS Norm ──────────────────────────────────────────────

    /// output = rms_norm(input, weight, n, eps).
    /// Up to `rms_norm_cpu_max_elems` elements this runs on the CPU after
    /// committing pending GPU work; above it, one fused dispatch
    /// (sum-of-squares and normalize in one threadgroup).
    pub fn rmsNorm(self: *MetalBackend, input: [*]const f32, weight: [*]const f32, output: [*]f32, n: usize, eps: f32) void {
        if (n == 0) return;
        if (n <= rms_norm_cpu_max_elems) {
            if (self.active_cmd != null) self.sync();
            var cpu = CpuBackend{ .pool = self.pool };
            cpu.rmsNorm(input, weight, output, n, eps);
            return;
        }
        self.active_pipeline_label = "rms_norm";
        const in_ref = self.getBufRef(@ptrCast(input), n * @sizeOf(f32));
        const w_ref = self.getBufRef(@ptrCast(weight), n * @sizeOf(f32));
        const out_ref = self.getBufRef(@ptrCast(output), n * @sizeOf(f32));

        const n_val: u32 = @intCast(n);
        const eps_val: f32 = eps;

        const tg = @min(threadgroup_size, n);
        const enc = self.getEncoder(self.pipe_rms_norm_fused);
        setBuf(enc, in_ref, 0);
        setBuf(enc, w_ref, 1);
        setBuf(enc, out_ref, 2);
        setBytes(enc, @ptrCast(&n_val), @sizeOf(u32), 3);
        setBytes(enc, @ptrCast(&eps_val), @sizeOf(f32), 4);
        self.endEncodeThreadgroups(enc, 1, tg);
    }

    /// Fused add + rms_norm: a[i] = a[i] + b[i], output[i] = rms_norm(a+b, weight, eps).
    /// Single dispatch replaces separate add + rmsNorm (saves one dispatch + barrier).
    pub fn addRmsNorm(self: *MetalBackend, a: [*]f32, b: [*]const f32, weight: [*]const f32, output: [*]f32, n: usize, eps: f32) void {
        if (n == 0) return;
        const a_ref = self.getBufRef(@ptrCast(a), n * @sizeOf(f32));
        const b_ref = self.getBufRef(@ptrCast(b), n * @sizeOf(f32));
        const w_ref = self.getBufRef(@ptrCast(weight), n * @sizeOf(f32));
        const out_ref = self.getBufRef(@ptrCast(output), n * @sizeOf(f32));

        const n_val: u32 = @intCast(n);
        const eps_val: f32 = eps;

        const tg = @min(threadgroup_size, n);
        const enc = self.getEncoder(self.pipe_add_rms_norm_fused);
        setBuf(enc, a_ref, 0);
        setBuf(enc, b_ref, 1);
        setBuf(enc, w_ref, 2);
        setBuf(enc, out_ref, 3);
        setBytes(enc, @ptrCast(&n_val), @sizeOf(u32), 4);
        setBytes(enc, @ptrCast(&eps_val), @sizeOf(f32), 5);
        self.endEncodeThreadgroups(enc, 1, tg);
    }

    /// Fused rmsNorm + accumulate: b[i] += norm(a, weight, eps)[i].
    /// Replaces rmsNorm(a, weight, a) + add(b, a, b), saves one dispatch per post-FFN norm boundary.
    pub fn rmsNormAdd(self: *MetalBackend, a: [*]const f32, weight: [*]const f32, b: [*]f32, n: usize, eps: f32) void {
        if (n == 0) return;
        const a_ref = self.getBufRef(@ptrCast(a), n * @sizeOf(f32));
        const w_ref = self.getBufRef(@ptrCast(weight), n * @sizeOf(f32));
        const b_ref = self.getBufRef(@ptrCast(b), n * @sizeOf(f32));

        const n_val: u32 = @intCast(n);
        const eps_val: f32 = eps;

        const tg = @min(threadgroup_size, n);
        const enc = self.getEncoder(self.pipe_rms_norm_add);
        setBuf(enc, a_ref, 0);
        setBuf(enc, w_ref, 1);
        setBuf(enc, b_ref, 2);
        setBytes(enc, @ptrCast(&n_val), @sizeOf(u32), 3);
        setBytes(enc, @ptrCast(&eps_val), @sizeOf(f32), 4);
        self.endEncodeThreadgroups(enc, 1, tg);
    }

    // ── Element-wise dispatch helpers ─────────────────────────

    /// Dispatch a unary element-wise kernel: out[i] = f(a[i]).
    fn dispatchUnaryOp(self: *MetalBackend, pipeline: objc.id, a: [*]const f32, out: [*]f32, n: usize) void {
        const a_ref = self.getBufRef(@ptrCast(a), n * @sizeOf(f32));
        const o_ref = self.getBufRef(@ptrCast(out), n * @sizeOf(f32));
        const n_val: u32 = @intCast(n);
        const enc = self.getEncoder(pipeline);
        setBuf(enc, a_ref, 0);
        setBuf(enc, o_ref, 1);
        setBytes(enc, @ptrCast(&n_val), @sizeOf(u32), 2);
        self.endEncode1D(enc, pipeline, n);
    }

    /// Dispatch a binary element-wise kernel: out[i] = f(a[i], b[i]).
    fn dispatchBinaryOp(self: *MetalBackend, pipeline: objc.id, a: [*]const f32, b: [*]const f32, out: [*]f32, n: usize) void {
        const a_ref = self.getBufRef(@ptrCast(a), n * @sizeOf(f32));
        const b_ref = self.getBufRef(@ptrCast(b), n * @sizeOf(f32));
        const o_ref = self.getBufRef(@ptrCast(out), n * @sizeOf(f32));
        const n_val: u32 = @intCast(n);
        const enc = self.getEncoder(pipeline);
        setBuf(enc, a_ref, 0);
        setBuf(enc, b_ref, 1);
        setBuf(enc, o_ref, 2);
        setBytes(enc, @ptrCast(&n_val), @sizeOf(u32), 3);
        self.endEncode1D(enc, pipeline, n);
    }

    // ── SiLU ──────────────────────────────────────────────────

    /// output[i] = input[i] * sigmoid(input[i])
    pub fn silu(self: *MetalBackend, input: [*]const f32, output: [*]f32, n: usize) void {
        if (n == 0) return;
        self.dispatchUnaryOp(self.pipe_silu, input, output, n);
    }

    // ── GELU ─────────────────────────────────────────────────

    /// GELU activation: y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715*x³)))
    pub fn gelu(self: *MetalBackend, input: [*]const f32, output: [*]f32, n: usize) void {
        if (n == 0) return;
        self.dispatchUnaryOp(self.pipe_gelu, input, output, n);
    }

    // ── SiLU Mul (fused) ──────────────────────────────────────

    /// out[i] = silu(a[i]) * b[i], fused SwiGLU activation.
    /// Replaces separate silu + mul dispatches (2 dispatches → 1).
    pub fn siluMul(self: *MetalBackend, a: [*]const f32, b: [*]const f32, out: [*]f32, n: usize) void {
        if (n == 0) return;
        self.dispatchBinaryOp(self.pipe_silu_mul, a, b, out, n);
    }

    /// Clamped SiLU×mul: gate and up clamped to [-10,10], out = silu(gate)*up.
    pub fn clampedSiluMul(self: *MetalBackend, gate: [*]const f32, up: [*]const f32, out: [*]f32, n: usize) void {
        if (n <= clamped_silu_mul_cpu_max_elems) {
            if (self.active_cmd != null) self.sync();
            var cpu = CpuBackend{ .pool = self.pool };
            cpu.clampedSiluMul(gate, up, out, n);
            return;
        }
        self.dispatchBinaryOp(self.pipe_clamped_silu_mul, gate, up, out, n);
    }

    /// out[i] = gelu(a[i]) * b[i], fused GeGLU activation.
    pub fn geluMul(self: *MetalBackend, a: [*]const f32, b: [*]const f32, out: [*]f32, n: usize) void {
        if (n == 0) return;
        self.dispatchBinaryOp(self.pipe_gelu_mul, a, b, out, n);
    }

    // ── Fused FFN Gate+Up+SiLU (megakernel) ──────────────────────

    /// Fused FFN: computes silu(W_gate @ x) * (W_up @ x) in a single dispatch.
    /// Replaces 3 dispatches (gate GEMV + up GEMV + siluMul) with 1.
    /// Only supports Q8_0 weights. x is f32[k], output is f32[n].
    pub fn fusedFfnGateUpSiluQ8(
        self: *MetalBackend,
        x: [*]const f32,
        w_gate: [*]const u8,
        w_up: [*]const u8,
        ff_out: [*]f32,
        n_ff: usize,
        n_embd: usize,
    ) void {
        if (n_ff == 0) return;
        const w_bytes = weightBytes(.q8_0, n_ff, n_embd);
        const x_ref = self.getBufRef(@ptrCast(x), n_embd * @sizeOf(f32));
        const gate_ref = self.getBufRef(w_gate, w_bytes);
        const up_ref = self.getBufRef(w_up, w_bytes);
        const out_ref = self.getBufRef(@ptrCast(ff_out), n_ff * @sizeOf(f32));

        const nf: u32 = @intCast(n_ff);
        const ne: u32 = @intCast(n_embd);

        const enc = self.getEncoder(self.pipe_fused_ffn_q8);
        setBuf(enc, x_ref, 0);
        setBuf(enc, gate_ref, 1);
        setBuf(enc, up_ref, 2);
        setBuf(enc, out_ref, 3);
        setBytes(enc, @ptrCast(&nf), @sizeOf(u32), 4);
        setBytes(enc, @ptrCast(&ne), @sizeOf(u32), 5);

        const tg = gemvThreadgroupSize(.q8_0, n_embd);
        self.endEncodeThreadgroups(enc, n_ff, tg);
    }

    /// Fused FFN for Q4_K weights. Same as fusedFfnGateUpSiluQ8 but Q4_K quant.
    pub fn fusedFfnGateUpSiluQ4K(
        self: *MetalBackend,
        x: [*]const f32,
        w_gate: [*]const u8,
        w_up: [*]const u8,
        ff_out: [*]f32,
        n_ff: usize,
        n_embd: usize,
    ) void {
        const w_bytes = weightBytes(.q4_k, n_ff, n_embd);
        const x_ref = self.getBufRef(@ptrCast(x), n_embd * @sizeOf(f32));
        const gate_ref = self.getBufRef(w_gate, w_bytes);
        const up_ref = self.getBufRef(w_up, w_bytes);
        const out_ref = self.getBufRef(@ptrCast(ff_out), n_ff * @sizeOf(f32));

        const nf: u32 = @intCast(n_ff);
        const ne: u32 = @intCast(n_embd);

        const enc = self.getEncoder(self.pipe_fused_ffn_q4_k);
        setBuf(enc, x_ref, 0);
        setBuf(enc, gate_ref, 1);
        setBuf(enc, up_ref, 2);
        setBuf(enc, out_ref, 3);
        setBytes(enc, @ptrCast(&nf), @sizeOf(u32), 4);
        setBytes(enc, @ptrCast(&ne), @sizeOf(u32), 5);

        const tg = gemvThreadgroupSize(.q4_k, n_embd);
        self.endEncodeThreadgroups(enc, n_ff, tg);
    }

    /// Fused FFN for Q4_0 weights. Same pattern, Q4_0 quant.
    pub fn fusedFfnGateUpSiluQ40(
        self: *MetalBackend,
        x: [*]const f32,
        w_gate: [*]const u8,
        w_up: [*]const u8,
        ff_out: [*]f32,
        n_ff: usize,
        n_embd: usize,
    ) void {
        const w_bytes = weightBytes(.q4_0, n_ff, n_embd);
        const x_ref = self.getBufRef(@ptrCast(x), n_embd * @sizeOf(f32));
        const gate_ref = self.getBufRef(w_gate, w_bytes);
        const up_ref = self.getBufRef(w_up, w_bytes);
        const out_ref = self.getBufRef(@ptrCast(ff_out), n_ff * @sizeOf(f32));

        const nf: u32 = @intCast(n_ff);
        const ne: u32 = @intCast(n_embd);

        const enc = self.getEncoder(self.pipe_fused_ffn_q4_0);
        setBuf(enc, x_ref, 0);
        setBuf(enc, gate_ref, 1);
        setBuf(enc, up_ref, 2);
        setBuf(enc, out_ref, 3);
        setBytes(enc, @ptrCast(&nf), @sizeOf(u32), 4);
        setBytes(enc, @ptrCast(&ne), @sizeOf(u32), 5);

        const tg = gemvThreadgroupSize(.q4_0, n_embd);
        self.endEncodeThreadgroups(enc, n_ff, tg);
    }

    /// Fused FFN with SiLU for MLX Q4 weights (GLM-4, Qwen MLX).
    /// 10 buffer args: x, gate_w/s/b, up_w/s/b, out, n_ff, n_embd.
    pub fn fusedFfnGateUpSiluMlxQ4(
        self: *MetalBackend,
        x: [*]const f32,
        gate_w: [*]const u8,
        gate_s: [*]const u8,
        gate_b: [*]const u8,
        up_w: [*]const u8,
        up_s: [*]const u8,
        up_b: [*]const u8,
        ff_out: [*]f32,
        n_ff: usize,
        n_embd: usize,
    ) void {
        const gpr = @divCeil(n_embd, mlx_group_size);
        const w_bytes = n_ff * gpr * mlx_words_per_group_q4 * @sizeOf(u32);
        const sb_bytes = n_ff * gpr * @sizeOf(u16);
        const x_ref = self.getBufRef(@ptrCast(x), n_embd * @sizeOf(f32));
        const gw_ref = self.getBufRef(gate_w, w_bytes);
        const gs_ref = self.getBufRef(gate_s, sb_bytes);
        const gb_ref = self.getBufRef(gate_b, sb_bytes);
        const uw_ref = self.getBufRef(up_w, w_bytes);
        const us_ref = self.getBufRef(up_s, sb_bytes);
        const ub_ref = self.getBufRef(up_b, sb_bytes);
        const out_ref = self.getBufRef(@ptrCast(ff_out), n_ff * @sizeOf(f32));
        const nf: u32 = @intCast(n_ff);
        const ne: u32 = @intCast(n_embd);
        const enc = self.getEncoder(self.pipe_fused_ffn_silu_mlx_q4);
        setBuf(enc, x_ref, 0);
        setBuf(enc, gw_ref, 1);
        setBuf(enc, gs_ref, 2);
        setBuf(enc, gb_ref, 3);
        setBuf(enc, uw_ref, 4);
        setBuf(enc, us_ref, 5);
        setBuf(enc, ub_ref, 6);
        setBuf(enc, out_ref, 7);
        setBytes(enc, @ptrCast(&nf), @sizeOf(u32), 8);
        setBytes(enc, @ptrCast(&ne), @sizeOf(u32), 9);
        const tg = gemvThreadgroupSize(.mlx_q, n_embd);
        self.endEncodeThreadgroups(enc, n_ff, tg);
    }

    /// Fused FFN with GELU for Q8_0 weights. gelu(gate) * up in 1 dispatch.
    pub fn fusedFfnGateUpGeluQ8(
        self: *MetalBackend,
        x: [*]const f32,
        w_gate: [*]const u8,
        w_up: [*]const u8,
        ff_out: [*]f32,
        n_ff: usize,
        n_embd: usize,
    ) void {
        const w_bytes = weightBytes(.q8_0, n_ff, n_embd);
        const x_ref = self.getBufRef(@ptrCast(x), n_embd * @sizeOf(f32));
        const gate_ref = self.getBufRef(w_gate, w_bytes);
        const up_ref = self.getBufRef(w_up, w_bytes);
        const out_ref = self.getBufRef(@ptrCast(ff_out), n_ff * @sizeOf(f32));
        const nf: u32 = @intCast(n_ff);
        const ne: u32 = @intCast(n_embd);
        const enc = self.getEncoder(self.pipe_fused_ffn_gelu_q8);
        setBuf(enc, x_ref, 0);
        setBuf(enc, gate_ref, 1);
        setBuf(enc, up_ref, 2);
        setBuf(enc, out_ref, 3);
        setBytes(enc, @ptrCast(&nf), @sizeOf(u32), 4);
        setBytes(enc, @ptrCast(&ne), @sizeOf(u32), 5);
        const tg = gemvThreadgroupSize(.q8_0, n_embd);
        self.endEncodeThreadgroups(enc, n_ff, tg);
    }

    /// Fused FFN with GELU for Q4_K (Gemma 3/4). gelu(gate) * up in 1 dispatch.
    pub fn fusedFfnGateUpGeluQ4K(
        self: *MetalBackend,
        x: [*]const f32,
        w_gate: [*]const u8,
        w_up: [*]const u8,
        ff_out: [*]f32,
        n_ff: usize,
        n_embd: usize,
    ) void {
        const w_bytes = weightBytes(.q4_k, n_ff, n_embd);
        const x_ref = self.getBufRef(@ptrCast(x), n_embd * @sizeOf(f32));
        const gate_ref = self.getBufRef(w_gate, w_bytes);
        const up_ref = self.getBufRef(w_up, w_bytes);
        const out_ref = self.getBufRef(@ptrCast(ff_out), n_ff * @sizeOf(f32));
        const nf: u32 = @intCast(n_ff);
        const ne: u32 = @intCast(n_embd);
        const enc = self.getEncoder(self.pipe_fused_ffn_gelu_q4_k);
        setBuf(enc, x_ref, 0);
        setBuf(enc, gate_ref, 1);
        setBuf(enc, up_ref, 2);
        setBuf(enc, out_ref, 3);
        setBytes(enc, @ptrCast(&nf), @sizeOf(u32), 4);
        setBytes(enc, @ptrCast(&ne), @sizeOf(u32), 5);
        const tg = gemvThreadgroupSize(.q4_k, n_embd);
        self.endEncodeThreadgroups(enc, n_ff, tg);
    }

    /// Fused FFN with GELU for Q4_0 (Gemma 3). gelu(gate) * up in 1 dispatch.
    pub fn fusedFfnGateUpGeluQ40(
        self: *MetalBackend,
        x: [*]const f32,
        w_gate: [*]const u8,
        w_up: [*]const u8,
        ff_out: [*]f32,
        n_ff: usize,
        n_embd: usize,
    ) void {
        const w_bytes = weightBytes(.q4_0, n_ff, n_embd);
        const x_ref = self.getBufRef(@ptrCast(x), n_embd * @sizeOf(f32));
        const gate_ref = self.getBufRef(w_gate, w_bytes);
        const up_ref = self.getBufRef(w_up, w_bytes);
        const out_ref = self.getBufRef(@ptrCast(ff_out), n_ff * @sizeOf(f32));
        const nf: u32 = @intCast(n_ff);
        const ne: u32 = @intCast(n_embd);
        const enc = self.getEncoder(self.pipe_fused_ffn_gelu_q4_0);
        setBuf(enc, x_ref, 0);
        setBuf(enc, gate_ref, 1);
        setBuf(enc, up_ref, 2);
        setBuf(enc, out_ref, 3);
        setBytes(enc, @ptrCast(&nf), @sizeOf(u32), 4);
        setBytes(enc, @ptrCast(&ne), @sizeOf(u32), 5);
        const tg = gemvThreadgroupSize(.q4_0, n_embd);
        self.endEncodeThreadgroups(enc, n_ff, tg);
    }

    /// Fused FFN with SiLU for Q6_K weights. silu(gate) * up in 1 dispatch.
    pub fn fusedFfnGateUpSiluQ6K(
        self: *MetalBackend,
        x: [*]const f32,
        w_gate: [*]const u8,
        w_up: [*]const u8,
        ff_out: [*]f32,
        n_ff: usize,
        n_embd: usize,
    ) void {
        const w_bytes = weightBytes(.q6_k, n_ff, n_embd);
        const x_ref = self.getBufRef(@ptrCast(x), n_embd * @sizeOf(f32));
        const gate_ref = self.getBufRef(w_gate, w_bytes);
        const up_ref = self.getBufRef(w_up, w_bytes);
        const out_ref = self.getBufRef(@ptrCast(ff_out), n_ff * @sizeOf(f32));
        const nf: u32 = @intCast(n_ff);
        const ne: u32 = @intCast(n_embd);
        const enc = self.getEncoder(self.pipe_fused_ffn_q6_k);
        setBuf(enc, x_ref, 0);
        setBuf(enc, gate_ref, 1);
        setBuf(enc, up_ref, 2);
        setBuf(enc, out_ref, 3);
        setBytes(enc, @ptrCast(&nf), @sizeOf(u32), 4);
        setBytes(enc, @ptrCast(&ne), @sizeOf(u32), 5);
        const tg = gemvThreadgroupSize(.q6_k, n_embd);
        self.endEncodeThreadgroups(enc, n_ff, tg);
    }

    /// Fused FFN with GELU for Q6_K weights. gelu(gate) * up in 1 dispatch.
    pub fn fusedFfnGateUpGeluQ6K(
        self: *MetalBackend,
        x: [*]const f32,
        w_gate: [*]const u8,
        w_up: [*]const u8,
        ff_out: [*]f32,
        n_ff: usize,
        n_embd: usize,
    ) void {
        const w_bytes = weightBytes(.q6_k, n_ff, n_embd);
        const x_ref = self.getBufRef(@ptrCast(x), n_embd * @sizeOf(f32));
        const gate_ref = self.getBufRef(w_gate, w_bytes);
        const up_ref = self.getBufRef(w_up, w_bytes);
        const out_ref = self.getBufRef(@ptrCast(ff_out), n_ff * @sizeOf(f32));
        const nf: u32 = @intCast(n_ff);
        const ne: u32 = @intCast(n_embd);
        const enc = self.getEncoder(self.pipe_fused_ffn_gelu_q6_k);
        setBuf(enc, x_ref, 0);
        setBuf(enc, gate_ref, 1);
        setBuf(enc, up_ref, 2);
        setBuf(enc, out_ref, 3);
        setBytes(enc, @ptrCast(&nf), @sizeOf(u32), 4);
        setBytes(enc, @ptrCast(&ne), @sizeOf(u32), 5);
        const tg = gemvThreadgroupSize(.q6_k, n_embd);
        self.endEncodeThreadgroups(enc, n_ff, tg);
    }

    /// Fused FFN with SiLU for Q5_K weights. silu(gate) * up in 1 dispatch.
    pub fn fusedFfnGateUpSiluQ5K(
        self: *MetalBackend,
        x: [*]const f32,
        w_gate: [*]const u8,
        w_up: [*]const u8,
        ff_out: [*]f32,
        n_ff: usize,
        n_embd: usize,
    ) void {
        const w_bytes = weightBytes(.q5_k, n_ff, n_embd);
        const x_ref = self.getBufRef(@ptrCast(x), n_embd * @sizeOf(f32));
        const gate_ref = self.getBufRef(w_gate, w_bytes);
        const up_ref = self.getBufRef(w_up, w_bytes);
        const out_ref = self.getBufRef(@ptrCast(ff_out), n_ff * @sizeOf(f32));
        const nf: u32 = @intCast(n_ff);
        const ne: u32 = @intCast(n_embd);
        const enc = self.getEncoder(self.pipe_fused_ffn_q5_k);
        setBuf(enc, x_ref, 0);
        setBuf(enc, gate_ref, 1);
        setBuf(enc, up_ref, 2);
        setBuf(enc, out_ref, 3);
        setBytes(enc, @ptrCast(&nf), @sizeOf(u32), 4);
        setBytes(enc, @ptrCast(&ne), @sizeOf(u32), 5);
        const tg = gemvThreadgroupSize(.q5_k, n_embd);
        self.endEncodeThreadgroups(enc, n_ff, tg);
    }

    /// Fused FFN with GELU for Q5_K weights. gelu(gate) * up in 1 dispatch.
    pub fn fusedFfnGateUpGeluQ5K(
        self: *MetalBackend,
        x: [*]const f32,
        w_gate: [*]const u8,
        w_up: [*]const u8,
        ff_out: [*]f32,
        n_ff: usize,
        n_embd: usize,
    ) void {
        const w_bytes = weightBytes(.q5_k, n_ff, n_embd);
        const x_ref = self.getBufRef(@ptrCast(x), n_embd * @sizeOf(f32));
        const gate_ref = self.getBufRef(w_gate, w_bytes);
        const up_ref = self.getBufRef(w_up, w_bytes);
        const out_ref = self.getBufRef(@ptrCast(ff_out), n_ff * @sizeOf(f32));
        const nf: u32 = @intCast(n_ff);
        const ne: u32 = @intCast(n_embd);
        const enc = self.getEncoder(self.pipe_fused_ffn_gelu_q5_k);
        setBuf(enc, x_ref, 0);
        setBuf(enc, gate_ref, 1);
        setBuf(enc, up_ref, 2);
        setBuf(enc, out_ref, 3);
        setBytes(enc, @ptrCast(&nf), @sizeOf(u32), 4);
        setBytes(enc, @ptrCast(&ne), @sizeOf(u32), 5);
        const tg = gemvThreadgroupSize(.q5_k, n_embd);
        self.endEncodeThreadgroups(enc, n_ff, tg);
    }

    /// Fused FFN for Q2_K weights with clamped SiLU (DeepSeek V4).
    /// out[i] = clampedSilu(W_gate[i,:] @ x) * clamp(W_up[i,:] @ x, -10, 10).
    pub fn fusedFfnGateUpClampedSiluQ2K(
        self: *MetalBackend,
        x: [*]const f32,
        w_gate: [*]const u8,
        w_up: [*]const u8,
        ff_out: [*]f32,
        n_ff: usize,
        n_embd: usize,
    ) void {
        const w_bytes = weightBytes(.q2_k, n_ff, n_embd);
        const x_ref = self.getBufRef(@ptrCast(x), n_embd * @sizeOf(f32));
        const gate_ref = self.getBufRef(w_gate, w_bytes);
        const up_ref = self.getBufRef(w_up, w_bytes);
        const out_ref = self.getBufRef(@ptrCast(ff_out), n_ff * @sizeOf(f32));
        const nf: u32 = @intCast(n_ff);
        const ne: u32 = @intCast(n_embd);
        const enc = self.getEncoder(self.pipe_fused_ffn_clamped_silu_q2_k);
        setBuf(enc, x_ref, 0);
        setBuf(enc, gate_ref, 1);
        setBuf(enc, up_ref, 2);
        setBuf(enc, out_ref, 3);
        setBytes(enc, @ptrCast(&nf), @sizeOf(u32), 4);
        setBytes(enc, @ptrCast(&ne), @sizeOf(u32), 5);
        const tg = gemvThreadgroupSize(.q2_k, n_embd);
        self.endEncodeThreadgroups(enc, n_ff, tg);
    }

    /// Fused FFN for MXFP4 GGUF weights with clamped SiLU (DeepSeek V4).
    pub fn fusedFfnGateUpClampedSiluMxfp4(
        self: *MetalBackend,
        x: [*]const f32,
        w_gate: [*]const u8,
        w_up: [*]const u8,
        ff_out: [*]f32,
        n_ff: usize,
        n_embd: usize,
    ) void {
        const w_bytes = weightBytes(.mxfp4, n_ff, n_embd);
        const x_ref = self.getBufRef(@ptrCast(x), n_embd * @sizeOf(f32));
        const gate_ref = self.getBufRef(w_gate, w_bytes);
        const up_ref = self.getBufRef(w_up, w_bytes);
        const out_ref = self.getBufRef(@ptrCast(ff_out), n_ff * @sizeOf(f32));
        const nf: u32 = @intCast(n_ff);
        const ne: u32 = @intCast(n_embd);
        const enc = self.getEncoder(self.pipe_fused_ffn_clamped_silu_mxfp4);
        setBuf(enc, x_ref, 0);
        setBuf(enc, gate_ref, 1);
        setBuf(enc, up_ref, 2);
        setBuf(enc, out_ref, 3);
        setBytes(enc, @ptrCast(&nf), @sizeOf(u32), 4);
        setBytes(enc, @ptrCast(&ne), @sizeOf(u32), 5);
        const tg = gemvThreadgroupSize(.mxfp4, n_embd);
        self.endEncodeThreadgroups(enc, n_ff, tg);
    }

    // ── True Megakernel Dispatch ──────────────────────────────────

    /// Dispatch the Qwen 3.5 Q8_0 true megakernel: single launch for all layers.
    /// All 8 buffers bound directly; params passed as constant buffer.
    /// weights: mmap'd GGUF weight base pointer (buffer 0).
    /// layer_offsets: [n_layers * 160 bytes] packed LayerOffsets (buffer 1).
    /// kv_keys/kv_values: KV cache (buffers 2-3, Phase 2).
    /// hidden: [n_embd] f32 hidden state (buffer 4).
    /// scratch: intermediate buffers (buffer 5).
    /// sync_ctrs: [32] atomic_uint grid sync counters (buffer 6).
    /// params: MegaQwen35Params struct (buffer 7).
    pub fn dispatchMegakernelQwen35Q8(
        self: *MetalBackend,
        weights: [*]const u8,
        weights_size: usize,
        layer_offsets: [*]const u8,
        layer_offsets_size: usize,
        kv_keys: [*]f32,
        kv_keys_size: usize,
        kv_values: [*]f32,
        kv_values_size: usize,
        hidden: [*]f32,
        hidden_size: usize,
        scratch: [*]f32,
        scratch_size: usize,
        sync_ctrs: [*]f32,
        sync_ctrs_size: usize,
        params: *const anyopaque,
        params_size: usize,
        n_tgs: u32,
    ) void {
        const w_ref = self.getBufRef(weights, weights_size);
        const lo_ref = self.getBufRef(layer_offsets, layer_offsets_size);
        const kk_ref = self.getBufRef(@ptrCast(kv_keys), kv_keys_size);
        const kv_ref = self.getBufRef(@ptrCast(kv_values), kv_values_size);
        const h_ref = self.getBufRef(@ptrCast(hidden), hidden_size);
        const s_ref = self.getBufRef(@ptrCast(scratch), scratch_size);
        const sc_ref = self.getBufRef(@ptrCast(sync_ctrs), sync_ctrs_size);

        const enc = self.getEncoder(self.pipe_mega_qwen35_q8);
        setBuf(enc, w_ref, 0);
        setBuf(enc, lo_ref, 1);
        setBuf(enc, kk_ref, 2);
        setBuf(enc, kv_ref, 3);
        setBuf(enc, h_ref, 4);
        setBuf(enc, s_ref, 5);
        setBuf(enc, sc_ref, 6);
        setBytes(enc, params, params_size, 7);

        self.endEncodeThreadgroups(enc, n_tgs, threadgroup_size);
    }

    /// Dispatch the Gemma 3/4 Q4_K true megakernel: single launch for all layers.
    /// Same 8-buffer binding as Qwen 3.5, but with Gemma-specific params struct.
    pub fn dispatchMegakernelGemmaQ4K(
        self: *MetalBackend,
        weights: [*]const u8,
        weights_size: usize,
        layer_offsets: [*]const u8,
        layer_offsets_size: usize,
        kv_keys: [*]f32,
        kv_keys_size: usize,
        kv_values: [*]f32,
        kv_values_size: usize,
        hidden: [*]f32,
        hidden_size: usize,
        scratch: [*]f32,
        scratch_size: usize,
        sync_ctrs: [*]f32,
        sync_ctrs_size: usize,
        params: *const anyopaque,
        params_size: usize,
        n_tgs: u32,
    ) void {
        const w_ref = self.getBufRef(weights, weights_size);
        const lo_ref = self.getBufRef(layer_offsets, layer_offsets_size);
        const kk_ref = self.getBufRef(@ptrCast(kv_keys), kv_keys_size);
        const kv_ref = self.getBufRef(@ptrCast(kv_values), kv_values_size);
        const h_ref = self.getBufRef(@ptrCast(hidden), hidden_size);
        const s_ref = self.getBufRef(@ptrCast(scratch), scratch_size);
        const sc_ref = self.getBufRef(@ptrCast(sync_ctrs), sync_ctrs_size);

        const enc = self.getEncoder(self.pipe_mega_gemma_q4k);
        setBuf(enc, w_ref, 0);
        setBuf(enc, lo_ref, 1);
        setBuf(enc, kk_ref, 2);
        setBuf(enc, kv_ref, 3);
        setBuf(enc, h_ref, 4);
        setBuf(enc, s_ref, 5);
        setBuf(enc, sc_ref, 6);
        setBytes(enc, params, params_size, 7);

        self.endEncodeThreadgroups(enc, n_tgs, threadgroup_size);
    }

    /// Dispatch the Qwen 3.5 Q4_K true megakernel: single launch for all layers.
    /// Same structure as Q8_0 variant but with Q4_K dequantization in GEMV stages.
    pub fn dispatchMegakernelQwen35Q4K(
        self: *MetalBackend,
        weights: [*]const u8,
        weights_size: usize,
        layer_offsets: [*]const u8,
        layer_offsets_size: usize,
        kv_keys: [*]f32,
        kv_keys_size: usize,
        kv_values: [*]f32,
        kv_values_size: usize,
        hidden: [*]f32,
        hidden_size: usize,
        scratch: [*]f32,
        scratch_size: usize,
        sync_ctrs: [*]f32,
        sync_ctrs_size: usize,
        params: *const anyopaque,
        params_size: usize,
        n_tgs: u32,
    ) void {
        const w_ref = self.getBufRef(weights, weights_size);
        const lo_ref = self.getBufRef(layer_offsets, layer_offsets_size);
        const kk_ref = self.getBufRef(@ptrCast(kv_keys), kv_keys_size);
        const kv_ref = self.getBufRef(@ptrCast(kv_values), kv_values_size);
        const h_ref = self.getBufRef(@ptrCast(hidden), hidden_size);
        const s_ref = self.getBufRef(@ptrCast(scratch), scratch_size);
        const sc_ref = self.getBufRef(@ptrCast(sync_ctrs), sync_ctrs_size);

        const enc = self.getEncoder(self.pipe_mega_qwen35_q4k);
        setBuf(enc, w_ref, 0);
        setBuf(enc, lo_ref, 1);
        setBuf(enc, kk_ref, 2);
        setBuf(enc, kv_ref, 3);
        setBuf(enc, h_ref, 4);
        setBuf(enc, s_ref, 5);
        setBuf(enc, sc_ref, 6);
        setBytes(enc, params, params_size, 7);

        self.endEncodeThreadgroups(enc, n_tgs, threadgroup_size);
    }

    // ── Composed Megakernel (auto-generated from model metadata) ──

    /// Compile a composed megakernel from MSL source generated by mega_compose.zig.
    /// The source is appended to the base MSL (which provides building blocks).
    /// Call this at model init when --megakernel is enabled.
    pub fn compileComposedMegakernel(self: *MetalBackend, composed_msl: []const u8) error{ NoFoundation, OutOfMemory, StringFailed, ShaderCompileFailed, FunctionNotFound, PipelineCreationFailed }!void {
        const NSString = objc.getClass("NSString") orelse return error.NoFoundation;

        // Concatenate base MSL (building blocks) + composed kernel at runtime.
        // msl_source is a comptime-known sentinel-terminated string; composed_msl
        // is a runtime slice, so we must allocate a joined null-terminated buffer.
        const base: []const u8 = msl_source[0..msl_source.len];
        const full_len = base.len + composed_msl.len;
        const full_buf = self.allocator.alloc(u8, full_len + 1) catch return error.OutOfMemory;
        defer self.allocator.free(full_buf);
        @memcpy(full_buf[0..base.len], base);
        @memcpy(full_buf[base.len..][0..composed_msl.len], composed_msl);
        full_buf[full_len] = 0; // null-terminate for stringWithUTF8String:

        const source_ns = objc.msgSend(
            ?objc.id,
            NSString,
            objc.sel("stringWithUTF8String:"),
            .{@as([*:0]const u8, @ptrCast(full_buf.ptr))},
        ) orelse return error.StringFailed;

        var compile_err: ?objc.id = null;
        const lib = objc.msgSend(
            ?objc.id,
            self.device,
            objc.sel("newLibraryWithSource:options:error:"),
            .{ source_ns, @as(?objc.id, null), @as(*?objc.id, &compile_err) },
        ) orelse {
            if (compile_err) |err_obj| {
                const desc_ns = objc.msgSend(?objc.id, err_obj, objc.sel("localizedDescription"), .{});
                if (desc_ns) |ns| {
                    const cstr = objc.msgSend(?[*:0]const u8, ns, objc.sel("UTF8String"), .{});
                    if (cstr) |d| std.log.err("Composed megakernel compile error: {s}", .{d});
                }
            }
            return error.ShaderCompileFailed;
        };
        defer release(lib);

        // Look up the auto-generated kernel function
        const fn_name_ns = objc.msgSend(
            ?objc.id,
            NSString,
            objc.sel("stringWithUTF8String:"),
            .{@as([*:0]const u8, "megakernel_auto")},
        ) orelse return error.StringFailed;

        const func = objc.msgSend(
            ?objc.id,
            lib,
            objc.sel("newFunctionWithName:"),
            .{fn_name_ns},
        ) orelse return error.FunctionNotFound;
        defer release(func);

        var pipe_err: ?objc.id = null;
        const pipe = objc.msgSend(
            ?objc.id,
            self.device,
            objc.sel("newComputePipelineStateWithFunction:error:"),
            .{ func, @as(*?objc.id, &pipe_err) },
        ) orelse {
            if (pipe_err) |err_obj| {
                const desc_ns = objc.msgSend(?objc.id, err_obj, objc.sel("localizedDescription"), .{});
                if (desc_ns) |ns| {
                    const cstr = objc.msgSend(?[*:0]const u8, ns, objc.sel("UTF8String"), .{});
                    if (cstr) |d| std.log.err("Composed megakernel pipeline error: {s}", .{d});
                }
            }
            return error.PipelineCreationFailed;
        };
        if (self.pipe_mega_auto) |old| release(old);
        self.pipe_mega_auto = pipe;
    }

    /// Dispatch the auto-composed megakernel. Same 8-buffer binding as the
    /// hand-written megakernels.
    pub fn dispatchMegakernelAuto(
        self: *MetalBackend,
        weights: [*]const u8,
        weights_size: usize,
        layer_offsets: [*]const u8,
        layer_offsets_size: usize,
        kv_keys: [*]f32,
        kv_keys_size: usize,
        kv_values: [*]f32,
        kv_values_size: usize,
        hidden: [*]f32,
        hidden_size: usize,
        scratch: [*]f32,
        scratch_size: usize,
        sync_ctrs: [*]f32,
        sync_ctrs_size: usize,
        params: *const anyopaque,
        params_size: usize,
        n_tgs: u32,
    ) void {
        const pipe = self.pipe_mega_auto orelse @panic("composed megakernel not compiled, call compileComposedMegakernel first");
        const w_ref = self.getBufRef(weights, weights_size);
        const lo_ref = self.getBufRef(layer_offsets, layer_offsets_size);
        const kk_ref = self.getBufRef(@ptrCast(kv_keys), kv_keys_size);
        const kv_ref = self.getBufRef(@ptrCast(kv_values), kv_values_size);
        const h_ref = self.getBufRef(@ptrCast(hidden), hidden_size);
        const s_ref = self.getBufRef(@ptrCast(scratch), scratch_size);
        const sc_ref = self.getBufRef(@ptrCast(sync_ctrs), sync_ctrs_size);

        const enc = self.getEncoder(pipe);
        setBuf(enc, w_ref, 0);
        setBuf(enc, lo_ref, 1);
        setBuf(enc, kk_ref, 2);
        setBuf(enc, kv_ref, 3);
        setBuf(enc, h_ref, 4);
        setBuf(enc, s_ref, 5);
        setBuf(enc, sc_ref, 6);
        setBytes(enc, params, params_size, 7);

        self.endEncodeThreadgroups(enc, n_tgs, threadgroup_size);
    }

    // ── Per-Head RMS Norm ──────────────────────────────────────

    /// In-place rmsNorm applied to n_heads independent heads (each of head_dim
    /// elements), using the same weight vector. Single dispatch:
    /// n_heads threadgroups × head_dim threads (capped at 256).
    pub fn rmsNormMulti(self: *MetalBackend, data: [*]f32, weight: [*]const f32, n_heads: usize, head_dim: usize, eps: f32) void {
        if (n_heads == 0 or head_dim == 0) return;
        const total = n_heads * head_dim;
        const d_ref = self.getBufRef(@ptrCast(data), total * @sizeOf(f32));
        const w_ref = self.getBufRef(@ptrCast(weight), head_dim * @sizeOf(f32));

        const hd_val: u32 = @intCast(head_dim);
        const eps_val: f32 = eps;

        const tg = @min(threadgroup_size, head_dim);
        const enc = self.getEncoder(self.pipe_rms_norm_fused);
        setBuf(enc, d_ref, 0); // input
        setBuf(enc, w_ref, 1); // weight
        setBuf(enc, d_ref, 2); // output (in-place)
        setBytes(enc, @ptrCast(&hd_val), @sizeOf(u32), 3);
        setBytes(enc, @ptrCast(&eps_val), @sizeOf(f32), 4);
        self.endEncodeThreadgroups(enc, n_heads, tg);
    }

    // ── Sigmoid Mul ──────────────────────────────────────────

    /// data[i] *= sigmoid(gate[i]), in-place sigmoid-gated multiply.
    pub fn sigmoidMul(self: *MetalBackend, data: [*]f32, gate: [*]const f32, n: usize) void {
        if (n == 0) return;
        self.dispatchBinaryOp(self.pipe_sigmoid_mul, @ptrCast(data), gate, data, n);
    }

    // ── Deinterleave ─────────────────────────────────────────

    /// Split interleaved pairs: input[n_pairs * 2 * stride] → out_a[n_pairs * stride] + out_b[n_pairs * stride].
    /// For each pair h: out_a[h*stride..+stride] = input[h*2*stride..+stride],
    ///                  out_b[h*stride..+stride] = input[h*2*stride+stride..+stride].
    pub fn deinterleave(self: *MetalBackend, input: [*]const f32, out_a: [*]f32, out_b: [*]f32, stride: usize, n_pairs: usize) void {
        if (n_pairs == 0 or stride == 0) return;
        const total = n_pairs * stride;
        const in_ref = self.getBufRef(@ptrCast(input), n_pairs * 2 * stride * @sizeOf(f32));
        const a_ref = self.getBufRef(@ptrCast(out_a), total * @sizeOf(f32));
        const b_ref = self.getBufRef(@ptrCast(out_b), total * @sizeOf(f32));

        const stride_val: u32 = @intCast(stride);
        const pairs_val: u32 = @intCast(n_pairs);

        const enc = self.getEncoder(self.pipe_deinterleave);
        setBuf(enc, in_ref, 0);
        setBuf(enc, a_ref, 1);
        setBuf(enc, b_ref, 2);
        setBytes(enc, @ptrCast(&stride_val), @sizeOf(u32), 3);
        setBytes(enc, @ptrCast(&pairs_val), @sizeOf(u32), 4);
        self.endEncode1D(enc, self.pipe_deinterleave, total);
    }

    /// Split concatenated Q+gate per head into separate Q and gate arrays.
    /// Input layout: [Q0..Q_{hd-1}, G0..G_{hd-1}] × nh heads.
    /// Output: q_out[nh*hd], g_out[nh*hd].
    pub fn splitQGate(self: *MetalBackend, qg: [*]const f32, q_out: [*]f32, g_out: [*]f32, hd: usize, nh: usize) void {
        if (hd == 0 or nh == 0) return;
        const total = nh * hd;
        const in_ref = self.getBufRef(@ptrCast(qg), nh * hd * 2 * @sizeOf(f32));
        const q_ref = self.getBufRef(@ptrCast(q_out), total * @sizeOf(f32));
        const g_ref = self.getBufRef(@ptrCast(g_out), total * @sizeOf(f32));
        const hd_val: u32 = @intCast(hd);
        const nh_val: u32 = @intCast(nh);
        const enc = self.getEncoder(self.pipe_split_qgate);
        setBuf(enc, in_ref, 0);
        setBuf(enc, q_ref, 1);
        setBuf(enc, g_ref, 2);
        setBytes(enc, @ptrCast(&hd_val), @sizeOf(u32), 3);
        setBytes(enc, @ptrCast(&nh_val), @sizeOf(u32), 4);
        self.endEncode1D(enc, self.pipe_split_qgate, total);
    }

    // ── Add ───────────────────────────────────────────────────

    /// out[i] = a[i] + b[i]
    pub fn add(self: *MetalBackend, a: [*]const f32, b: [*]const f32, out: [*]f32, n: usize) void {
        if (n == 0) return;
        self.dispatchBinaryOp(self.pipe_add, a, b, out, n);
    }

    // ── Transposed GEMV (Q8_0) ─────────────────────────────────

    /// Transposed GEMV: y[out_dim] = W^T @ x[in_dim] for Q8_0 3D multi-head weights.
    /// W is stored as [in_dim rows, out_dim cols] in Q8_0 blocks.
    pub fn gemvT(self: *MetalBackend, x: [*]const f32, w: [*]const u8, y: [*]f32, out_dim: usize, in_dim: usize) void {
        if (out_dim == 0) return;
        const x_ref = self.getBufRef(@ptrCast(x), in_dim * @sizeOf(f32));
        const blocks_per_row = @divCeil(out_dim, simd_width);
        const w_bytes = in_dim * blocks_per_row * q8_0_block_bytes;
        const w_ref = self.getBufRef(w, w_bytes);
        const y_ref = self.getBufRef(@ptrCast(y), out_dim * @sizeOf(f32));
        const od: u32 = @intCast(out_dim);
        const id: u32 = @intCast(in_dim);
        const enc = self.getEncoder(self.pipe_gemv_t_q8_0);
        setBuf(enc, x_ref, 0);
        setBuf(enc, w_ref, 1);
        setBuf(enc, y_ref, 2);
        setBytes(enc, @ptrCast(&od), @sizeOf(u32), 3);
        setBytes(enc, @ptrCast(&id), @sizeOf(u32), 4);
        // One threadgroup per output element: the kernel reads `tgid` as the
        // output index and strides the threadgroup's threads over `in_dim`
        // before a threadgroup reduction. `endEncode1D` dispatches `out_dim`
        // *threads*, which gave `ceil(out_dim / tg)` groups instead, so all
        // but the first few outputs were never written. Its threadgroup size
        // is also the pipeline maximum, which on Apple GPUs is 1024 and
        // overruns the kernel's 8-entry reduction scratch; `threadgroup_size`
        // is the 256 that scratch is sized for.
        self.endEncodeThreadgroups(enc, out_dim, threadgroup_size);
    }

    // ── Add Scaled ────────────────────────────────────────────

    /// dst[i] += src[i] * scale
    pub fn addScaled(self: *MetalBackend, src: [*]const f32, dst: [*]f32, scale: f32, n: usize) void {
        if (n == 0) return;
        const src_ref = self.getBufRef(@ptrCast(src), n * @sizeOf(f32));
        const dst_ref = self.getBufRef(@ptrCast(dst), n * @sizeOf(f32));
        const s = scale;
        const n_val: u32 = @intCast(n);
        const enc = self.getEncoder(self.pipe_add_scaled);
        setBuf(enc, src_ref, 0);
        setBuf(enc, dst_ref, 1);
        setBytes(enc, @ptrCast(&s), @sizeOf(f32), 2);
        setBytes(enc, @ptrCast(&n_val), @sizeOf(u32), 3);
        self.endEncode1D(enc, self.pipe_add_scaled, n);
    }

    // ── Mul ───────────────────────────────────────────────────

    /// out[i] = a[i] * b[i]
    pub fn mul(self: *MetalBackend, a: [*]const f32, b: [*]const f32, out: [*]f32, n: usize) void {
        if (n == 0) return;
        self.dispatchBinaryOp(self.pipe_mul, a, b, out, n);
    }

    // ── Softmax ───────────────────────────────────────────────

    /// In-place softmax.
    /// Three passes: (1) find max, (2) exp(x - max) and sum, (3) divide by sum.
    /// All three passes share one command buffer, single commit instead of three.
    /// Uses scratch_buf as two adjacent f32 slots: [0..4]=max, [4..8]=sum.
    pub fn softmax(self: *MetalBackend, data: [*]f32, n: usize) void {
        if (n == 0) return;
        // For very small n the GPU dispatch overhead isn't worth it.
        if (n < softmax_cpu_threshold) {
            var cpu = self.cpuFallback();
            cpu.softmax(data, n);
            return;
        }

        const d_ref = self.getBufRef(@ptrCast(data), n * @sizeOf(f32));

        const n_val: u32 = @intCast(n);

        // Pass 1: max reduction → scratch_buf offset 0
        const enc1 = self.getEncoder(self.pipe_softmax_max);
        setBuf(enc1, d_ref, 0);
        setBufferOffset(enc1, self.scratch_buf, 0, 1); // max_out
        setBytes(enc1, @ptrCast(&n_val), @sizeOf(u32), 2);
        self.endEncodeOneThreadgroup(enc1, threadgroup_size);

        // Pass 2: exp(x - max) in-place, sum → scratch_buf offset 4
        // (same command buffer, no commit between passes)
        const enc2 = self.getEncoder(self.pipe_softmax_exp_sum);
        setBuf(enc2, d_ref, 0);
        setBufferOffset(enc2, self.scratch_buf, 0, 1); // max_buf  (read)
        setBufferOffset(enc2, self.scratch_buf, 4, 2); // sum_out  (write)
        setBytes(enc2, @ptrCast(&n_val), @sizeOf(u32), 3);
        self.endEncodeOneThreadgroup(enc2, threadgroup_size);

        // Pass 3: divide by sum
        // (same command buffer, no commit between passes)
        const enc3 = self.getEncoder(self.pipe_softmax_div);
        setBuf(enc3, d_ref, 0);
        setBufferOffset(enc3, self.scratch_buf, 4, 1); // sum_buf
        setBytes(enc3, @ptrCast(&n_val), @sizeOf(u32), 2);
        self.endEncode1D(enc3, self.pipe_softmax_div, n);
    }

    // ── RoPE ──────────────────────────────────────────────────

    /// Apply rotary position embedding in-place.
    /// Grid = n_heads × rope_dim / 2 threads; each thread rotates one (re, im) pair.
    pub fn rope(self: *MetalBackend, x: [*]f32, pos: usize, n_heads: usize, head_dim: usize, rope_dim: usize, theta: f32) void {
        if (n_heads == 0 or rope_dim == 0) return;
        self.active_pipeline_label = "rope";
        const total = n_heads * head_dim;
        const x_ref = self.getBufRef(@ptrCast(x), total * @sizeOf(f32));

        const pos_val: u32 = @intCast(pos);
        const nh_val: u32 = @intCast(n_heads);
        const hd_val: u32 = @intCast(head_dim);
        const rd_val: u32 = @intCast(rope_dim);
        const theta_val: f32 = theta;

        const grid = n_heads * rope_dim / 2;
        const enc = self.getEncoder(self.pipe_rope);
        setBuf(enc, x_ref, 0);
        setBytes(enc, @ptrCast(&pos_val), @sizeOf(u32), 1);
        setBytes(enc, @ptrCast(&nh_val), @sizeOf(u32), 2);
        setBytes(enc, @ptrCast(&hd_val), @sizeOf(u32), 3);
        setBytes(enc, @ptrCast(&rd_val), @sizeOf(u32), 4);
        setBytes(enc, @ptrCast(&theta_val), @sizeOf(f32), 5);
        self.endEncode1D(enc, self.pipe_rope, grid);
    }

    /// Interleaved 3D multimodal RoPE. Apple Silicon UMA: sync then CPU kernel.
    pub fn ropeMrope(self: *MetalBackend, x: [*]f32, t_pos: usize, h_pos: usize, w_pos: usize, n_heads: usize, head_dim: usize, rope_dim: usize, theta: f32) void {
        if (t_pos == h_pos and h_pos == w_pos) {
            self.rope(x, t_pos, n_heads, head_dim, rope_dim, theta);
            return;
        }
        self.sync();
        var cpu = CpuBackend{ .pool = self.pool };
        cpu.ropeMrope(x, t_pos, h_pos, w_pos, n_heads, head_dim, rope_dim, theta);
    }

    // ── Embedding lookup, CPU fallback ───────────────────────

    /// Embedding lookup is a single-row read; CPU is faster than GPU dispatch overhead.
    pub fn embLookup(self: *MetalBackend, table: TensorData, token_id: u32, output: [*]f32, dim: usize) void {
        if (dim == 0) return;
        if (self.active_cmd != null) self.sync();
        var cpu = CpuBackend{ .pool = self.pool };
        cpu.embLookup(table, token_id, output, dim);
    }

    // ── L2 Norm ───────────────────────────────────────────────

    /// L2 normalize in-place.
    /// Two-pass: (1) sum-of-squares via rms_norm_ss kernel, (2) l2_norm_apply.
    /// Both passes share one command buffer, single commit instead of two.
    pub fn l2Norm(self: *MetalBackend, x: [*]f32, n: usize, eps: f32) void {
        if (n == 0) return;
        const x_ref = self.getBufRef(@ptrCast(x), n * @sizeOf(f32));

        const n_val: u32 = @intCast(n);
        const eps_val: f32 = eps;

        // Pass 1: sum of squares → scratch_buf[0]
        const enc1 = self.getEncoder(self.pipe_rms_ss);
        setBuf(enc1, x_ref, 0);
        setBuffer(enc1, self.scratch_buf, 1);
        setBytes(enc1, @ptrCast(&n_val), @sizeOf(u32), 2);
        self.endEncodeOneThreadgroup(enc1, threadgroup_size);

        // Pass 2: normalize in-place
        // (same command buffer, no commit between passes)
        const enc2 = self.getEncoder(self.pipe_l2_apply);
        setBuf(enc2, x_ref, 0);
        setBuffer(enc2, self.scratch_buf, 1);
        setBytes(enc2, @ptrCast(&n_val), @sizeOf(u32), 2);
        setBytes(enc2, @ptrCast(&eps_val), @sizeOf(f32), 3);
        self.endEncode1D(enc2, self.pipe_l2_apply, n);
    }

    // ── NVFP4 SafeTensors GEMV ─────────────────────────────────

    /// NVFP4 SafeTensors GEMV with GPU acceleration.
    /// Weight nibbles and FP8 E4M3 scales are in separate buffers.
    /// One threadgroup per output row, 256 threads per threadgroup.
    pub fn gemvNvfp4St(self: *MetalBackend, x: [*]const f32, weight: [*]const u8, scale: [*]const u8, y: [*]f32, n: usize, k: usize) void {
        if (n == 0) return;
        const w_bytes = n * (k / 2);
        const s_bytes = n * (k / 16);
        const x_ref = self.getBufRef(@ptrCast(x), k * @sizeOf(f32));
        const w_ref = self.getBufRef(@ptrCast(weight), w_bytes);
        const s_ref = self.getBufRef(@ptrCast(scale), s_bytes);
        const y_ref = self.getBufRef(@ptrCast(y), n * @sizeOf(f32));

        const n_val: u32 = @intCast(n);
        const k_val: u32 = @intCast(k);

        const enc = self.getEncoder(self.pipe_gemv_nvfp4_st);
        setBuf(enc, x_ref, 0);
        setBuf(enc, w_ref, 1);
        setBuf(enc, s_ref, 2);
        setBuf(enc, y_ref, 3);
        setBytes(enc, @ptrCast(&n_val), @sizeOf(u32), 4);
        setBytes(enc, @ptrCast(&k_val), @sizeOf(u32), 5);
        self.endEncodeThreadgroups(enc, n, threadgroup_size);
    }

    /// MLX affine quantized GEMV (2/4/6/8-bit) on CPU, so weights that are not
    /// GPU-safe (mmap'd, evictable) still get a correct result.
    /// `gemvMlxQGpu` is the native-Metal path for the 3-buffer MLX-Q layout
    /// (packed u32 weights + bf16 scales + bf16 biases, group_size=64).
    pub fn gemvMlxQ(self: *MetalBackend, x: [*]const f32, weight: [*]const u8, scales: [*]const u8, biases: [*]const u8, y: [*]f32, n: usize, k: usize, bits: u32, gs: u32) void {
        if (n == 0) return;
        if (self.active_cmd != null) self.sync();
        var cpu = CpuBackend{ .pool = self.pool };
        cpu.gemvMlxQ(x, weight, scales, biases, y, n, k, bits, gs);
    }

    /// GPU-native MLX-Q GEMV for heap-resident weight data.
    /// The caller guarantees that weight/scales/biases pointers are heap-allocated
    /// (not mmap'd), e.g. via heapTensorData. This ensures Metal GPU can safely
    /// access the data without page-fault risk from OS eviction.
    /// Verified: produces L0 norms identical to CPU (hidden2=1.92, q_comp=1.21).
    pub fn gemvMlxQGpu(self: *MetalBackend, x: [*]const f32, weight: [*]const u8, scales: [*]const u8, biases: [*]const u8, y: [*]f32, n: usize, k: usize, bits: u32, gs: u32) void {
        if (n == 0) return;
        const actual_gs: u32 = if (gs > 0) gs else 64;
        const gpr: usize = (k + @as(usize, actual_gs) - 1) / @as(usize, actual_gs);
        const wpg: usize = @as(usize, actual_gs) * @as(usize, bits) / 32;
        const w_bytes = n * gpr * wpg * 4;
        const sb_bytes = n * gpr * 2;
        const x_ref = self.getBufRef(@ptrCast(x), k * @sizeOf(f32));
        const w_ref = self.getWeightBufRef(@ptrCast(weight), w_bytes);
        const s_ref = self.getWeightBufRef(@ptrCast(scales), sb_bytes);
        const b_ref = self.getWeightBufRef(@ptrCast(biases), sb_bytes);
        const y_ref = self.getBufRef(@ptrCast(y), n * @sizeOf(f32));
        const n_val: u32 = @intCast(n);
        const k_val: u32 = @intCast(k);
        const gs_val: u32 = actual_gs;
        const pipeline = switch (bits) {
            2 => self.pipe_gemv_mlx_q2,
            4 => self.pipe_gemv_mlx_q4,
            6 => self.pipe_gemv_mlx_q6,
            8 => self.pipe_gemv_mlx_q8,
            else => std.debug.panic("Metal MLX GEMV: unsupported bits {d}", .{bits}),
        };
        self.active_pipeline_label = "gemv_mlx_q_gpu";
        const enc = self.getEncoder(pipeline);
        setBuf(enc, x_ref, 0);
        setBuf(enc, w_ref, 1);
        setBuf(enc, s_ref, 2);
        setBuf(enc, b_ref, 3);
        setBuf(enc, y_ref, 4);
        setBytes(enc, @ptrCast(&n_val), @sizeOf(u32), 5);
        setBytes(enc, @ptrCast(&k_val), @sizeOf(u32), 6);
        setBytes(enc, @ptrCast(&gs_val), @sizeOf(u32), 7);
        self.endEncodeThreadgroups(enc, n, threadgroup_size);
    }

    /// GPU-native MXFP4 SafeTensors GEMV for heap-resident weight data.
    pub fn gemvMxfp4StGpu(self: *MetalBackend, x: [*]const f32, weight: [*]const u8, scale: [*]const u8, y: [*]f32, n: usize, k: usize, gs: usize, sf: @import("../ops/mlx.zig").Mxfp4ScaleFormat) void {
        if (n == 0) return;
        const gpr: usize = @divCeil(k, gs);
        const wpg: usize = gs / 8;
        const w_bytes = n * gpr * wpg * 4;
        const s_bytes = n * gpr;
        const x_ref = self.getBufRef(@ptrCast(x), k * @sizeOf(f32));
        const w_ref = self.getWeightBufRef(@ptrCast(weight), w_bytes);
        const s_ref = self.getWeightBufRef(@ptrCast(scale), s_bytes);
        const y_ref = self.getBufRef(@ptrCast(y), n * @sizeOf(f32));
        const n_val: u32 = @intCast(n);
        const k_val: u32 = @intCast(k);
        const gs_val: u32 = @intCast(gs);
        const sf_val: u32 = if (sf == .e8m0) @as(u32, 1) else @as(u32, 0);
        self.active_pipeline_label = "gemv_mxfp4_st_gpu";
        const enc = self.getEncoder(self.pipe_gemv_mxfp4_st);
        setBuf(enc, x_ref, 0);
        setBuf(enc, w_ref, 1);
        setBuf(enc, s_ref, 2);
        setBuf(enc, y_ref, 3);
        setBytes(enc, @ptrCast(&n_val), @sizeOf(u32), 4);
        setBytes(enc, @ptrCast(&k_val), @sizeOf(u32), 5);
        setBytes(enc, @ptrCast(&gs_val), @sizeOf(u32), 6);
        setBytes(enc, @ptrCast(&sf_val), @sizeOf(u32), 7);
        self.endEncodeThreadgroups(enc, n, threadgroup_size);
    }

    /// MXFP4 SafeTensors GEMV on GPU.
    /// U32-packed nibbles with FP8 E4M3 per-group scales (no bias).
    /// group_size=16, 2 words per group (8 nibbles per word × 2 = 16 values).
    pub fn gemvMxfp4St(self: *MetalBackend, x: [*]const f32, weight: [*]const u8, scale: [*]const u8, y: [*]f32, n: usize, k: usize, gs: usize, sf: @import("../ops/mlx.zig").Mxfp4ScaleFormat) void {
        if (n == 0) return;
        if (self.active_cmd != null) self.sync();
        var cpu = CpuBackend{ .pool = self.pool };
        cpu.gemvMxfp4St(x, weight, scale, y, n, k, gs, sf);
    }

    /// GPTQ INT4 GEMV on Metal GPU.
    pub fn gemvGptq(self: *MetalBackend, x: [*]const f32, qweight: [*]const u32, scales: [*]const u16, qzeros: [*]const u32, y: [*]f32, n: usize, k: usize, group_size: u32) void {
        if (n == 0) return;
        const words_per_row = k / 8;
        const n_groups = @divCeil(k, group_size);

        const x_ref = self.getBufRef(@ptrCast(x), k * @sizeOf(f32));
        const w_ref = self.getBufRef(@ptrCast(qweight), n * words_per_row * @sizeOf(u32));
        const s_ref = self.getBufRef(@ptrCast(scales), n * n_groups * @sizeOf(u16));
        const z_ref = self.getBufRef(@ptrCast(qzeros), n_groups * ((n + 7) / 8) * @sizeOf(u32));
        const y_ref = self.getBufRef(@ptrCast(y), n * @sizeOf(f32));

        const n_val: u32 = @intCast(n);
        const k_val: u32 = @intCast(k);
        const gs_val: u32 = group_size;

        const enc = self.getEncoder(self.pipe_gemv_gptq);
        setBuf(enc, x_ref, 0);
        setBuf(enc, w_ref, 1);
        setBuf(enc, s_ref, 2);
        setBuf(enc, z_ref, 3);
        setBuf(enc, y_ref, 4);
        setBytes(enc, @ptrCast(&n_val), @sizeOf(u32), 5);
        setBytes(enc, @ptrCast(&k_val), @sizeOf(u32), 6);
        setBytes(enc, @ptrCast(&gs_val), @sizeOf(u32), 7);
        self.endEncodeThreadgroups(enc, n, threadgroup_size);
    }

    /// HQQ INT4 GEMV on Metal GPU.
    /// w_q: [n, k/2] packed nibbles; scale/zero: [n, k/group_size] bf16 stored as u8 pairs.
    pub fn gemvHqq(self: *MetalBackend, x: [*]const f32, w_q: [*]const u8, scale: [*]const u8, zero: [*]const u8, y: [*]f32, n: usize, k: usize, group_size: u32) void {
        if (n == 0) return;
        const n_groups = @divCeil(k, group_size);

        const x_ref = self.getBufRef(@ptrCast(x), k * @sizeOf(f32));
        const w_ref = self.getBufRef(@ptrCast(w_q), n * (k / 2) * @sizeOf(u8));
        const s_ref = self.getBufRef(@ptrCast(scale), n * n_groups * @sizeOf(u16));
        const z_ref = self.getBufRef(@ptrCast(zero), n * n_groups * @sizeOf(u16));
        const y_ref = self.getBufRef(@ptrCast(y), n * @sizeOf(f32));

        const n_val: u32 = @intCast(n);
        const k_val: u32 = @intCast(k);
        const gs_val: u32 = group_size;

        const enc = self.getEncoder(self.pipe_gemv_hqq);
        setBuf(enc, x_ref, 0);
        setBuf(enc, w_ref, 1);
        setBuf(enc, s_ref, 2);
        setBuf(enc, z_ref, 3);
        setBuf(enc, y_ref, 4);
        setBytes(enc, @ptrCast(&n_val), @sizeOf(u32), 5);
        setBytes(enc, @ptrCast(&k_val), @sizeOf(u32), 6);
        setBytes(enc, @ptrCast(&gs_val), @sizeOf(u32), 7);
        self.endEncodeThreadgroups(enc, n, threadgroup_size);
    }

    /// AWQ INT4 GEMV on Metal GPU.
    pub fn gemvAwq(self: *MetalBackend, x: [*]const f32, qweight: [*]const u32, scales: [*]const u16, qzeros: [*]const u32, y: [*]f32, n: usize, k: usize, group_size: u32) void {
        if (n == 0) return;
        const n_words = n / 8;
        const n_groups = @divCeil(k, group_size);

        const x_ref = self.getBufRef(@ptrCast(x), k * @sizeOf(f32));
        const w_ref = self.getBufRef(@ptrCast(qweight), k * n_words * @sizeOf(u32));
        const s_ref = self.getBufRef(@ptrCast(scales), n_groups * n * @sizeOf(u16));
        const z_ref = self.getBufRef(@ptrCast(qzeros), n_groups * n_words * @sizeOf(u32));
        const y_ref = self.getBufRef(@ptrCast(y), n * @sizeOf(f32));

        const n_val: u32 = @intCast(n);
        const k_val: u32 = @intCast(k);
        const gs_val: u32 = group_size;

        const enc = self.getEncoder(self.pipe_gemv_awq);
        setBuf(enc, x_ref, 0);
        setBuf(enc, w_ref, 1);
        setBuf(enc, s_ref, 2);
        setBuf(enc, z_ref, 3);
        setBuf(enc, y_ref, 4);
        setBytes(enc, @ptrCast(&n_val), @sizeOf(u32), 5);
        setBytes(enc, @ptrCast(&k_val), @sizeOf(u32), 6);
        setBytes(enc, @ptrCast(&gs_val), @sizeOf(u32), 7);
        self.endEncodeThreadgroups(enc, n, threadgroup_size);
    }

    /// Batched GEMV: dispatches all ops sharing input x without inter-dispatch
    /// memory barriers. Only a single barrier is placed after the last dispatch.
    /// This allows the GPU to overlap independent GEMV dispatches.
    pub fn gemvMulti(self: *MetalBackend, x: [*]const f32, ops: []const backend_mod.GemvOp, k: usize) void {
        if (ops.len == 0) return;
        const x_ref = self.getBufRef(@ptrCast(x), k * @sizeOf(f32));
        const k_val: u32 = @intCast(k);

        for (ops, 0..) |op, idx| {
            const is_last = (idx == ops.len - 1);

            // MLX quantized weights, dispatch MLX-Q kernel with companion buffers
            if (op.mlx_scales != null) {
                const bits = op.mlx_bits;
                const gs: u32 = if (op.mlx_group_size > 0) op.mlx_group_size else @intCast(mlx_group_size);
                const gpr = (k + @as(usize, gs) - 1) / @as(usize, gs);
                const wpg: usize = switch (bits) {
                    8 => mlx_words_per_group_q8,
                    6 => mlx_words_per_group_q6,
                    4 => mlx_words_per_group_q4,
                    2 => mlx_words_per_group_q2,
                    else => std.debug.panic("Metal MLX GEMV: unsupported bits {d}", .{bits}),
                };
                const w_bytes_mlx = op.n * gpr * wpg * @sizeOf(u32);
                const sb_bytes = op.n * gpr * @sizeOf(u16); // bf16 scales/biases

                const w_ref = self.getBufRef(@ptrCast(op.w.data), w_bytes_mlx);
                const y_ref = self.getBufRef(@ptrCast(op.y), op.n * @sizeOf(f32));
                const s_ref = self.getBufRef(@ptrCast(op.mlx_scales.?), sb_bytes);
                const b_ref = self.getBufRef(@ptrCast(op.mlx_biases.?), sb_bytes);
                const n_val: u32 = @intCast(op.n);

                const pipe = switch (bits) {
                    8 => self.pipe_gemv_mlx_q8,
                    6 => self.pipe_gemv_mlx_q6,
                    4 => self.pipe_gemv_mlx_q4,
                    2 => self.pipe_gemv_mlx_q2,
                    else => std.debug.panic("Metal MLX GEMV: unsupported bits {d}", .{bits}),
                };
                const enc = self.getEncoder(pipe);
                setBuf(enc, x_ref, 0);
                setBuf(enc, w_ref, 1);
                setBuf(enc, s_ref, 2);
                setBuf(enc, b_ref, 3);
                setBuf(enc, y_ref, 4);
                setBytes(enc, @ptrCast(&n_val), @sizeOf(u32), 5);
                setBytes(enc, @ptrCast(&k_val), @sizeOf(u32), 6);
                setBytes(enc, @ptrCast(&gs), @sizeOf(u32), 7);

                const tg = gemvThreadgroupSize(.mlx_q, k);
                if (is_last) {
                    self.endEncodeThreadgroups(enc, op.n, tg);
                } else {
                    objc.msgSend(void, enc, objc.sel("dispatchThreadgroups:threadsPerThreadgroup:"), .{
                        mtlSize1D(op.n), mtlSize1D(tg),
                    });
                    if (self.profile_counters) self.dispatch_count += 1;
                }
                continue;
            }

            const pipeline: objc.id = switch (op.w.dtype) {
                .f32 => self.pipe_gemv_f32,
                .q8_0 => self.pipe_gemv_q8_0,
                .q4_0 => self.pipe_gemv_q4_0,
                .q4_1 => self.pipe_gemv_q4_1,
                .q4_k => self.pipe_gemv_q4_k,
                .q5_k => self.pipe_gemv_q5_k,
                .q6_k => self.pipe_gemv_q6_k,
                .q2_k => self.pipe_gemv_q2_k,
                .q3_k => self.pipe_gemv_q3_k,
                .q5_0 => self.pipe_gemv_q5_0,
                .iq4_nl => self.pipe_gemv_iq4_nl,
                .iq4_xs => self.pipe_gemv_iq4_xs,
                .bf16 => self.pipe_gemv_bf16,
                .f16 => self.pipe_gemv_f16,
                .fp8_e4m3 => self.pipe_gemv_fp8_e4m3,
                .fp8_e5m2 => self.pipe_gemv_fp8_e5m2,
                .mxfp4 => self.pipe_gemv_mxfp4,
                else => {
                    self.gemv(x, op.w, op.y, op.n, k);
                    continue;
                },
            };

            const w_bytes = weightBytes(op.w.dtype, op.n, k);
            const w_ref = self.getBufRef(@ptrCast(op.w.data), w_bytes);
            const y_ref = self.getBufRef(@ptrCast(op.y), op.n * @sizeOf(f32));

            const n_val: u32 = @intCast(op.n);
            const enc = self.getEncoder(pipeline);
            setBuf(enc, x_ref, 0);
            setBuf(enc, w_ref, 1);
            setBuf(enc, y_ref, 2);
            setBytes(enc, @ptrCast(&n_val), @sizeOf(u32), 3);
            setBytes(enc, @ptrCast(&k_val), @sizeOf(u32), 4);

            const tg = gemvThreadgroupSize(op.w.dtype, k);
            const n_groups = gemvThreadgroups(op.w.dtype, op.n, k);
            if (is_last) {
                self.endEncodeThreadgroups(enc, n_groups, tg);
            } else {
                objc.msgSend(void, enc, objc.sel("dispatchThreadgroups:threadsPerThreadgroup:"), .{
                    mtlSize1D(n_groups), mtlSize1D(tg),
                });
                if (self.profile_counters) self.dispatch_count += 1;
            }
        }
    }

    // ── Hyper-connection streams (qwen4exp) ──────────────────

    /// `out[s*e+i] = x[s*e+i] * rsqrt(mean_i x[s*e+i]^2 + eps) * w[s*e+i]` for
    /// each of `hc` streams of `e` floats. `x`, `w` and `out` are whole buffers.
    pub fn hcGroupedRms(self: *MetalBackend, x: [*]const f32, w: [*]const f32, out: [*]f32, e: usize, hc: usize, eps: f32, n_tok: usize) void {
        const total = e * hc * @sizeOf(f32);
        const x_ref = self.getBufRef(@ptrCast(x), n_tok * total);
        const w_ref = self.getBufRef(@ptrCast(w), total);
        const out_ref = self.getBufRef(@ptrCast(out), n_tok * total);
        const e_val: u32 = @intCast(e);
        const enc = self.getEncoder(self.pipe_hc_grouped_rms);
        setBuf(enc, x_ref, 0);
        setBuf(enc, w_ref, 1);
        setBuf(enc, out_ref, 2);
        setBytes(enc, @ptrCast(&e_val), @sizeOf(u32), 3);
        setBytes(enc, @ptrCast(&eps), @sizeOf(f32), 4);
        self.endEncodeThreadgroups2D(enc, hc, n_tok, threadgroup_size);
    }

    /// `x[i] = silu(x[i] * scale)` in place over `n` floats in each of
    /// `n_tok` rows `stride` floats apart.
    pub fn hcScaledSilu(self: *MetalBackend, x: [*]f32, n: usize, scale: f32, n_tok: usize, stride: usize) void {
        const x_ref = self.getBufRef(@ptrCast(x), ((n_tok - 1) * stride + n) * @sizeOf(f32));
        const n_val: u32 = @intCast(n);
        const stride_val: u32 = @intCast(stride);
        const enc = self.getEncoder(self.pipe_hc_scaled_silu);
        setBuf(enc, x_ref, 0);
        setBytes(enc, @ptrCast(&n_val), @sizeOf(u32), 1);
        setBytes(enc, @ptrCast(&scale), @sizeOf(f32), 2);
        setBytes(enc, @ptrCast(&stride_val), @sizeOf(u32), 3);
        self.endEncode2D(enc, self.pipe_hc_scaled_silu, n, n_tok);
    }

    /// `out[i] = (1/hc) * sum_s gate[s*e+i] * sigmoid(up[s*e+i])`.
    pub fn hcCollapse(self: *MetalBackend, gate: [*]const f32, up: [*]const f32, out: [*]f32, e: usize, hc: usize, n_tok: usize) void {
        const total = n_tok * e * hc * @sizeOf(f32);
        const g_ref = self.getBufRef(@ptrCast(gate), total);
        const u_ref = self.getBufRef(@ptrCast(up), total);
        const o_ref = self.getBufRef(@ptrCast(out), n_tok * e * @sizeOf(f32));
        const e_val: u32 = @intCast(e);
        const hc_val: u32 = @intCast(hc);
        const enc = self.getEncoder(self.pipe_hc_collapse);
        setBuf(enc, g_ref, 0);
        setBuf(enc, u_ref, 1);
        setBuf(enc, o_ref, 2);
        setBytes(enc, @ptrCast(&e_val), @sizeOf(u32), 3);
        setBytes(enc, @ptrCast(&hc_val), @sizeOf(u32), 4);
        self.endEncode2D(enc, self.pipe_hc_collapse, e, n_tok);
    }

    /// `res[s*e+i] += block[i] * 2 * sigmoid(inject[s] / hc)` for `n_tok`
    /// tokens: res rows e*hc apart, block rows e, inject rows `inject_stride`.
    pub fn hcCombine(self: *MetalBackend, res: [*]f32, block: [*]const f32, inject: [*]const f32, e: usize, hc: usize, n_tok: usize, inject_stride: usize) void {
        const r_ref = self.getBufRef(@ptrCast(res), n_tok * e * hc * @sizeOf(f32));
        const b_ref = self.getBufRef(@ptrCast(block), n_tok * e * @sizeOf(f32));
        const i_ref = self.getBufRef(@ptrCast(inject), ((n_tok - 1) * inject_stride + hc) * @sizeOf(f32));
        const is_val: u32 = @intCast(inject_stride);
        const e_val: u32 = @intCast(e);
        const hc_val: u32 = @intCast(hc);
        const enc = self.getEncoder(self.pipe_hc_combine);
        setBuf(enc, r_ref, 0);
        setBuf(enc, b_ref, 1);
        setBuf(enc, i_ref, 2);
        setBytes(enc, @ptrCast(&e_val), @sizeOf(u32), 3);
        setBytes(enc, @ptrCast(&hc_val), @sizeOf(u32), 4);
        setBytes(enc, @ptrCast(&is_val), @sizeOf(u32), 5);
        self.endEncode2D(enc, self.pipe_hc_combine, e * hc, n_tok);
    }

    // ── Batched MoE decode ───────────────────────────────────

    /// Whether `gemvExperts` has an expert-indexed kernel for `dt`.
    pub fn hasExpertKernel(_: *const MetalBackend, dt: DType) bool {
        return switch (dt) {
            .iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s, .iq1_s, .iq1_m => true,
            else => false,
        };
    }

    /// For each of `n_slots` slots s: `y[s*n..][0..n] = W_e . x_s`, where `W_e`
    /// is expert `ids[s]` of the stacked tensor `w` (`expert_stride` bytes
    /// apart) and `x_s = x + (s / x_group) * x_stride` (0 shares one input). `ids` is a
    /// GPU-written buffer of `n_experts` u32; `w` covers all `n_experts`.
    /// Panics on a dtype `hasExpertKernel` rejects or k not divisible by 256.
    pub fn gemvExperts(self: *MetalBackend, x: [*]const f32, x_stride: usize, x_group: usize, w: TensorData, n_experts: usize, expert_stride: usize, ids: [*]const u32, n_slots: usize, y: [*]f32, n: usize, k: usize) void {
        std.debug.assert(x_group > 0);
        const pipeline: objc.id = switch (w.dtype) {
            .iq2_xxs => self.pipe_gemv_iq2_xxs_id,
            .iq2_xs => self.pipe_gemv_iq2_xs_id,
            .iq2_s => self.pipe_gemv_iq2_s_id,
            .iq3_xxs => self.pipe_gemv_iq3_xxs_id,
            .iq3_s => self.pipe_gemv_iq3_s_id,
            .iq1_s => self.pipe_gemv_iq1_s_id,
            .iq1_m => self.pipe_gemv_iq1_m_id,
            else => std.debug.panic("Metal gemvExperts: no expert kernel for {s}", .{@tagName(w.dtype)}),
        };
        if (k % quant_super_block_elems != 0) @panic("Metal gemvExperts: codebook kernels need k divisible by 256");
        const x_ref = self.getBufRef(@ptrCast(x), (((n_slots - 1) / x_group) * x_stride + k) * @sizeOf(f32));
        const w_ref = self.getBufRef(@ptrCast(w.data), n_experts * expert_stride);
        const y_ref = self.getBufRef(@ptrCast(y), n_slots * n * @sizeOf(f32));
        const ids_ref = self.getBufRef(@ptrCast(ids), n_slots * @sizeOf(u32));
        const n_val: u32 = @intCast(n);
        const k_val: u32 = @intCast(k);
        const stride_val: u64 = expert_stride;
        const xs_val: u32 = @intCast(x_stride);
        const xg_val: u32 = @intCast(x_group);
        const enc = self.getEncoder(pipeline);
        setBuf(enc, x_ref, 0);
        setBuf(enc, w_ref, 1);
        setBuf(enc, y_ref, 2);
        setBytes(enc, @ptrCast(&n_val), @sizeOf(u32), 3);
        setBytes(enc, @ptrCast(&k_val), @sizeOf(u32), 4);
        setBuf(enc, ids_ref, 5);
        setBytes(enc, @ptrCast(&stride_val), @sizeOf(u64), 6);
        setBytes(enc, @ptrCast(&xs_val), @sizeOf(u32), 7);
        setBytes(enc, @ptrCast(&xg_val), @sizeOf(u32), 8);
        objc.msgSend(void, enc, objc.sel("dispatchThreadgroups:threadsPerThreadgroup:"), .{
            objc.MTLSize{ .width = @divCeil(n, iq_codebook_nr * iq_expert_rows), .height = n_slots, .depth = 1 },
            mtlSize1D(iq_codebook_nr * simd_width),
        });
        self.insertBarrier(enc);
    }

    /// `ids[0..k]` = indices of the k largest `logits` (lowest index wins a
    /// tie), `weights[0..k]` = their softmax renormalized over the k.
    /// n_exp <= 1024, k <= 16 (moe.metal). `n_tok` tokens: logits rows
    /// n_exp apart, ids and weights rows k apart.
    pub fn moeRoute(self: *MetalBackend, logits: [*]const f32, ids: [*]u32, weights: [*]f32, n_exp: usize, k: usize, n_tok: usize) void {
        std.debug.assert(n_exp <= moe_max_experts and k <= moe_max_active);
        const l_ref = self.getBufRef(@ptrCast(logits), n_tok * n_exp * @sizeOf(f32));
        const i_ref = self.getBufRef(@ptrCast(ids), n_tok * k * @sizeOf(u32));
        const w_ref = self.getBufRef(@ptrCast(weights), n_tok * k * @sizeOf(f32));
        const n_val: u32 = @intCast(n_exp);
        const k_val: u32 = @intCast(k);
        const enc = self.getEncoder(self.pipe_moe_route);
        setBuf(enc, l_ref, 0);
        setBuf(enc, i_ref, 1);
        setBuf(enc, w_ref, 2);
        setBytes(enc, @ptrCast(&n_val), @sizeOf(u32), 3);
        setBytes(enc, @ptrCast(&k_val), @sizeOf(u32), 4);
        self.endEncodeThreadgroups(enc, n_tok, threadgroup_size);
    }

    /// `out[i] = sum_s weights[s] * y[s*e + i]` over k slots, for `n_tok`
    /// tokens (y rows k*e apart, weights k, out e).
    pub fn moeWeightedSum(self: *MetalBackend, y: [*]const f32, weights: [*]const f32, out: [*]f32, e: usize, k: usize, n_tok: usize) void {
        const y_ref = self.getBufRef(@ptrCast(y), n_tok * k * e * @sizeOf(f32));
        const w_ref = self.getBufRef(@ptrCast(weights), n_tok * k * @sizeOf(f32));
        const o_ref = self.getBufRef(@ptrCast(out), n_tok * e * @sizeOf(f32));
        const e_val: u32 = @intCast(e);
        const k_val: u32 = @intCast(k);
        const enc = self.getEncoder(self.pipe_moe_weighted_sum);
        setBuf(enc, y_ref, 0);
        setBuf(enc, w_ref, 1);
        setBuf(enc, o_ref, 2);
        setBytes(enc, @ptrCast(&e_val), @sizeOf(u32), 3);
        setBytes(enc, @ptrCast(&k_val), @sizeOf(u32), 4);
        self.endEncode2D(enc, self.pipe_moe_weighted_sum, e, n_tok);
    }

    /// `dst[i] += src[i] * sigmoid(gw . x)` over `k` inputs, f32 `gw`, for
    /// `n_tok` tokens (src/dst rows n apart, x rows k apart).
    pub fn addSigmoidDot(self: *MetalBackend, src: [*]const f32, dst: [*]f32, gw: [*]const f32, x: [*]const f32, n: usize, k: usize, n_tok: usize) void {
        const s_ref = self.getBufRef(@ptrCast(src), n_tok * n * @sizeOf(f32));
        const d_ref = self.getBufRef(@ptrCast(dst), n_tok * n * @sizeOf(f32));
        const g_ref = self.getBufRef(@ptrCast(gw), k * @sizeOf(f32));
        const x_ref = self.getBufRef(@ptrCast(x), n_tok * k * @sizeOf(f32));
        const n_val: u32 = @intCast(n);
        const k_val: u32 = @intCast(k);
        const enc = self.getEncoder(self.pipe_add_sigmoid_dot);
        setBuf(enc, s_ref, 0);
        setBuf(enc, d_ref, 1);
        setBuf(enc, g_ref, 2);
        setBuf(enc, x_ref, 3);
        setBytes(enc, @ptrCast(&n_val), @sizeOf(u32), 4);
        setBytes(enc, @ptrCast(&k_val), @sizeOf(u32), 5);
        self.endEncodeThreadgroups2D(enc, @divCeil(n, threadgroup_size), n_tok, threadgroup_size);
    }

    /// `dst[0..n] = src[0..n]` on the GPU, ordered with the surrounding dispatches.
    pub fn copyF32(self: *MetalBackend, src: [*]const f32, dst: [*]f32, n: usize) void {
        const s_ref = self.getBufRef(@ptrCast(src), n * @sizeOf(f32));
        const d_ref = self.getBufRef(@ptrCast(dst), n * @sizeOf(f32));
        const enc = self.getEncoder(self.pipe_copy_f32);
        setBuf(enc, s_ref, 0);
        setBuf(enc, d_ref, 1);
        self.endEncode1D(enc, self.pipe_copy_f32, n);
    }

    // ── Sync ─────────────────────────────────────────────────

    /// Begin a batch of independent GPU dispatches. Suppresses per-dispatch
    /// memory barriers so the GPU can overlap execution of independent ops.
    pub fn beginBatch(self: *MetalBackend) void {
        self.batch_mode = true;
    }

    /// End a batch and insert a single memory barrier for all preceding dispatches.
    pub fn endBatch(self: *MetalBackend) void {
        self.batch_mode = false;
        if (self.active_enc) |enc|
            objc.msgSend(void, enc, objc.sel("memoryBarrierWithScope:"), .{barrier_scope_buffers});
    }

    /// Minimum buffer size considered a "weight" buffer for volatile flush.
    /// Activation buffers (hidden, q_full, norms) are heap-allocated and stable.
    /// Weight buffers from mmap'd GGUF files can go stale when pages are evicted.
    const volatile_weight_threshold: usize = 256 * 1024;

    /// Commit all pending GPU commands and wait for completion.
    /// Call before CPU code reads from buffers written by GPU ops.
    /// On Apple Silicon's unified memory, this is the only synchronization
    /// needed, zero-copy buffers mean no data transfer, just a fence.
    /// Whether `gemv` has a kernel for `dt`. Metal covers every codebook dtype.
    pub fn hasGemvKernel(_: *const MetalBackend, _: backend_mod.DType) bool {
        return true;
    }

    pub fn sync(self: *MetalBackend) void {
        // Fast path: skip all work when no GPU commands or pending releases.
        if (self.active_cmd == null and self.active_enc == null) {
            if (self.pending_release.items.len == 0) return;
        }
        self.flush();
        if (self.profile_counters) self.sync_count += 1;
        for (self.pending_release.items) |buf| release(buf);
        self.pending_release.clearRetainingCapacity();
        // DO NOT flush buf_cache on sync. Wrapped buffers use
        // newBufferWithBytesNoCopy (shared UMA memory), they always
        // point to the same physical memory as CPU. Flushing forces
        // expensive re-wrapping and breaks mixed CPU/Metal dispatch.
        // Only pread-based expert loading needs explicit invalidation
        // (which uses stable_cache, not buf_cache).
    }

    /// Reset dispatch counters and enable counting (call at start of profiled token).
    pub fn resetCounters(self: *MetalBackend) void {
        self.dispatch_count = 0;
        self.barrier_count = 0;
        self.sync_count = 0;
        self.gpu_time_s = 0;
        self.profile_counters = true;
    }

    // ── SDPA ─────────────────────────────────────────────────

    /// Scaled dot-product attention with KV cache append.
    /// Appends k_new/v_new to KV cache, then runs FlashAttention-2 on GPU.
    /// Supports f32 KV cache (existing fast path) and TurboQuant 2/3/4-bit
    /// KV cache (native GPU dequant, no CPU fallback for SDPA compute).
    /// KV append for non-f32 types uses CPU quantization (once per token per layer,
    /// not the SDPA hot path). Supports f32, turbo2/3/4, and q8_0 KV types.
    /// SDPA CPU-path threshold: for short decode sequences, CPU SDPA is faster
    /// than GPU dispatch + sync overhead (~50µs). At sl=1-2, SDPA is just
    /// nh dot products of hd dims + nh×hd V copy, ~10µs on CPU NEON.
    /// GPU only wins when parallelism across many positions amortizes dispatch.
    /// Positions up to this threshold take the GPU path (and batch with the
    /// surrounding GPU GEMVs in the same command buffer); only head_dim above
    /// `sdpa_max_head_dim` falls back to the CPU.
    const sdpa_gpu_threshold: usize = 8192;

    /// Scratch the SDPA kernels write their per-head softmax stats into when
    /// the caller did not ask for them. The kernels always write, so there
    /// has to be somewhere; sizing it by the head count the dispatch uses
    /// keeps it a single small allocation on the backend rather than a
    /// per-call one on the hot path.
    const sdpa_max_heads: usize = 128;

    const SdpaStatsRefs = struct { max_ref: BufRef, sum_ref: BufRef };

    /// Hand an SDPA call to the CPU, carrying the stats request with it.
    ///
    /// `sdpaInner` delegates to the CPU for short sequences, for KV layouts
    /// with no Metal kernel, and for oversized heads. Each of those used to
    /// call `cpu.sdpa`, which leaves the stats buffers untouched: the caller
    /// then merges against a zero denominator, which drops the partial
    /// entirely.
    fn cpuSdpaCarryingStats(
        pool: ?*ThreadPool,
        q: [*]const f32,
        keys: []u8,
        values: []u8,
        k_new: [*]const f32,
        v_new: [*]const f32,
        output: [*]f32,
        head_max: ?[*]f32,
        head_sum: ?[*]f32,
        nh: usize,
        nkv: usize,
        hd: usize,
        seq_len: usize,
        scale: f32,
        kv_type_k: backend_mod.KvQuantType,
        kv_type_v: backend_mod.KvQuantType,
    ) void {
        var cpu = CpuBackend{ .pool = pool };
        if (head_max) |hm| {
            cpu.sdpaWithStats(q, keys, values, k_new, v_new, output, hm, head_sum.?, nh, nkv, hd, seq_len, scale, kv_type_k, kv_type_v);
        } else {
            cpu.sdpa(q, keys, values, k_new, v_new, output, nh, nkv, hd, seq_len, scale, kv_type_k, kv_type_v);
        }
    }

    /// Buffers for buffers 9/10 (f32 path) or 13/14 (turbo path): the
    /// caller's when it wants the stats, otherwise the backend's scratch.
    fn sdpaStatsRefs(self: *MetalBackend, head_max: ?[*]f32, head_sum: ?[*]f32, nh: usize) SdpaStatsRefs {
        const bytes = nh * @sizeOf(f32);
        const max_ptr = head_max orelse @as([*]f32, &self.sdpa_stats_scratch_max);
        const sum_ptr = head_sum orelse @as([*]f32, &self.sdpa_stats_scratch_sum);
        return .{
            .max_ref = self.getBufRef(@ptrCast(max_ptr), bytes),
            .sum_ref = self.getBufRef(@ptrCast(sum_ptr), bytes),
        };
    }

    pub fn sdpa(self: *MetalBackend, q: [*]const f32, keys: []u8, values: []u8, k_new: [*]const f32, v_new: [*]const f32, output: [*]f32, nh: usize, nkv: usize, hd: usize, seq_len: usize, scale: f32, kv_type_k: backend_mod.KvQuantType, kv_type_v: backend_mod.KvQuantType) void {
        self.sdpaInner(q, keys, values, k_new, v_new, output, null, null, nh, nkv, hd, seq_len, scale, kv_type_k, kv_type_v);
    }

    fn sdpaInner(self: *MetalBackend, q: [*]const f32, keys: []u8, values: []u8, k_new: [*]const f32, v_new: [*]const f32, output: [*]f32, head_max: ?[*]f32, head_sum: ?[*]f32, nh: usize, nkv: usize, hd: usize, seq_len: usize, scale: f32, kv_type_k: backend_mod.KvQuantType, kv_type_v: backend_mod.KvQuantType) void {
        self.active_pipeline_label = if (kv_type_k.isTurbo()) "sdpa_turbo" else if (kv_type_k == .q8_0) "sdpa_turbo" else "sdpa_fa2";
        // f16 goes down the same in-kernel dequant path as q8_0 and turbo.
        // It is not a block format, so the kernel reads `turboBits() == 16`
        // as a width tag and indexes elements directly. Before this it fell
        // past every branch into the unsupported-type panic, which made
        // `--kv-type f16` unusable on Metal even though it is the default.
        const is_turbo_k = kv_type_k.isTurbo() or kv_type_k == .q8_0 or kv_type_k == .f16;
        const is_turbo_v = kv_type_v.isTurbo() or kv_type_v == .q8_0 or kv_type_v == .f16;
        const is_f32_k = (kv_type_k == .f32);
        const is_f32_v = (kv_type_v == .f32);

        // nvfp4_ds_mla: packed NoPE NVFP4 + f16 RoPE. No Metal SDPA kernel.
        // DS4 MLA (hd=512) already scores compressed positions via CPU kvDot;
        // uncompressed decode uses the same path. CPU is faster than a GPU
        // round-trip for single-token decode of this layout.
        if (kv_type_k.cpuSdpaOnly() or kv_type_v.cpuSdpaOnly()) {
            // Commit first: q and k_new may still be pending GPU GEMV outputs.
            if (self.active_cmd != null) self.sync();
            cpuSdpaCarryingStats(self.pool, q, keys, values, k_new, v_new, output, head_max, head_sum, nh, nkv, hd, seq_len, scale, kv_type_k, kv_type_v);
            return;
        }

        // Non-turbo, non-f32, non-q8_0 quantized KV: not supported
        if ((!is_f32_k and !is_turbo_k) or (!is_f32_v and !is_turbo_v))
            @panic("Metal SDPA: unsupported KV type, use --kv-type f32, q8_0, or turbo");

        const kvd = nkv * hd;
        const sl = seq_len + 1;

        // CPU fast path for short decode sequences: avoids GPU dispatch + sync overhead.
        // CPU SDPA handles hd≤512 (max_head_dim=512) and all quantized KV types natively.
        // Without caller stats buffers the GPU kernels write into the
        // backend's `sdpa_max_heads`-sized scratch, so more heads than that
        // take the CPU too rather than write past it.
        if ((sl <= sdpa_gpu_threshold or (head_max == null and nh > sdpa_max_heads)) and hd <= sdpa_max_head_dim) {
            if (self.active_cmd != null) self.sync();
            cpuSdpaCarryingStats(self.pool, q, keys, values, k_new, v_new, output, head_max, head_sum, nh, nkv, hd, seq_len, scale, kv_type_k, kv_type_v);
            return;
        }
        if (head_max == null and nh > sdpa_max_heads) @panic("Metal SDPA: head count exceeds sdpa_max_heads and head_dim exceeds the CPU limit");

        if (sl > sdpa_max_seq_len) @panic("Metal SDPA: sequence length exceeds GPU limit (" ++ std.fmt.comptimePrint("{d}", .{sdpa_max_seq_len}) ++ "), reduce --ctx-size");

        if (hd > sdpa_max_head_dim) @panic("Metal SDPA: head_dim exceeds sdpa_max_head_dim");

        // sdpa_fa2_turbo sizes its threadgroup arrays for sdpa_fa2_max_head_dim.
        // Above that, turbo/q8_0 on both sides runs the DS4 hd512 kernel. f16,
        // mixed f32/quantized KV, and callers that need stats (the hd512
        // kernel reports none) take the CPU, which panics past its own
        // max_sdpa_seq_len instead of reading out of bounds.
        if (hd > sdpa_fa2_max_head_dim and !(is_f32_k and is_f32_v)) {
            const hd512_kv = !is_f32_k and !is_f32_v and kv_type_k != .f16 and kv_type_v != .f16;
            if (!hd512_kv or head_max != null) {
                if (self.active_cmd != null) self.sync();
                cpuSdpaCarryingStats(self.pool, q, keys, values, k_new, v_new, output, head_max, head_sum, nh, nkv, hd, seq_len, scale, kv_type_k, kv_type_v);
                return;
            }
            self.ds4SdpaTurboHd512(q, keys, values, k_new, v_new, output, nh, nkv, hd, seq_len, scale, kv_type_k, kv_type_v);
            return;
        }

        // ── KV append ──
        if (is_f32_k and is_f32_v) {
            // f32 path: GPU KV append via compute kernel
            const f32_keys: [*]f32 = @ptrCast(@alignCast(keys.ptr));
            const f32_values: [*]f32 = @ptrCast(@alignCast(values.ptr));
            const k_ref = self.getBufRef(@ptrCast(k_new), kvd * @sizeOf(f32));
            const v_ref = self.getBufRef(@ptrCast(v_new), kvd * @sizeOf(f32));
            const keys_ref = self.getBufRef(@ptrCast(f32_keys), keys.len);
            const vals_ref = self.getBufRef(@ptrCast(f32_values), values.len);
            const enc = self.getEncoder(self.pipe_kv_append);
            setBuf(enc, k_ref, 0);
            setBuf(enc, v_ref, 1);
            setBuf(enc, keys_ref, 2);
            setBuf(enc, vals_ref, 3);
            const kvd_u: u32 = @intCast(kvd);
            const kv_off_u: u32 = @intCast(seq_len * kvd);
            setBytes(enc, @ptrCast(&kvd_u), @sizeOf(u32), 4);
            setBytes(enc, @ptrCast(&kv_off_u), @sizeOf(u32), 5);
            self.endEncode1D(enc, self.pipe_kv_append, kvd);
        } else {
            // Turbo/mixed path: CPU quantization for KV append (once per token,
            // not the SDPA hot path, acceptable per AGENTS.md).
            self.sync();
            const k_off = kv_quant.kvByteOffset(kv_type_k, seq_len * kvd);
            const v_off = kv_quant.kvByteOffset(kv_type_v, seq_len * kvd);
            kv_quant.kvStore(keys.ptr + k_off, k_new, kvd, kv_type_k);
            kv_quant.kvStore(values.ptr + v_off, v_new, kvd, kv_type_v);
        }

        // ── GPU SDPA: FlashAttention-2 ──
        if (is_f32_k and is_f32_v) {
            // Pure f32 path: select kernel by head dim (hd>256 → hd512 variant with block_size=8)
            const sdpa_pipe = if (hd > sdpa_fa2_max_head_dim) self.pipe_sdpa_hd512 else self.pipe_sdpa;
            const f32_keys: [*]f32 = @ptrCast(@alignCast(keys.ptr));
            const f32_values: [*]f32 = @ptrCast(@alignCast(values.ptr));
            const q_ref = self.getBufRef(@ptrCast(q), nh * hd * @sizeOf(f32));
            const keys_ref = self.getBufRef(@ptrCast(f32_keys), keys.len);
            const vals_ref = self.getBufRef(@ptrCast(f32_values), values.len);
            const out_ref = self.getBufRef(@ptrCast(output), nh * hd * @sizeOf(f32));
            const enc = self.getEncoder(sdpa_pipe);
            setBuf(enc, q_ref, 0);
            setBuf(enc, keys_ref, 1);
            setBuf(enc, vals_ref, 2);
            setBuf(enc, out_ref, 3);
            const nh_u: u32 = @intCast(nh);
            const nkv_u: u32 = @intCast(nkv);
            const hd_u: u32 = @intCast(hd);
            const sl_u: u32 = @intCast(sl);
            setBytes(enc, @ptrCast(&nh_u), @sizeOf(u32), 4);
            setBytes(enc, @ptrCast(&nkv_u), @sizeOf(u32), 5);
            setBytes(enc, @ptrCast(&hd_u), @sizeOf(u32), 6);
            setBytes(enc, @ptrCast(&sl_u), @sizeOf(u32), 7);
            setBytes(enc, @ptrCast(&scale), @sizeOf(f32), 8);
            const stats = self.sdpaStatsRefs(head_max, head_sum, nh);
            setBuf(enc, stats.max_ref, 9);
            setBuf(enc, stats.sum_ref, 10);
            self.endEncodeThreadgroups(enc, nh, sdpa_threadgroup_size);
        } else {
            // Turbo or mixed path: use sdpa_fa2_turbo kernel with in-GPU dequant
            const k_cache_bytes = kv_quant.kvSliceBytes(kv_type_k, sl * kvd);
            const v_cache_bytes = kv_quant.kvSliceBytes(kv_type_v, sl * kvd);
            const q_ref = self.getBufRef(@ptrCast(q), nh * hd * @sizeOf(f32));
            const keys_ref = self.getBufRef(@ptrCast(keys.ptr), k_cache_bytes);
            const vals_ref = self.getBufRef(@ptrCast(values.ptr), v_cache_bytes);
            const out_ref = self.getBufRef(@ptrCast(output), nh * hd * @sizeOf(f32));
            const enc = self.getEncoder(self.pipe_sdpa_turbo);
            setBuf(enc, q_ref, 0);
            setBuf(enc, keys_ref, 1);
            setBuf(enc, vals_ref, 2);
            setBuf(enc, out_ref, 3);
            const nh_u: u32 = @intCast(nh);
            const nkv_u: u32 = @intCast(nkv);
            const hd_u: u32 = @intCast(hd);
            const sl_u: u32 = @intCast(sl);
            const bits_k_u: u32 = kv_type_k.turboBits();
            const bits_v_u: u32 = kv_type_v.turboBits();
            const bb_k_u: u32 = kv_type_k.turboBlockByteSize();
            const bb_v_u: u32 = kv_type_v.turboBlockByteSize();
            setBytes(enc, @ptrCast(&nh_u), @sizeOf(u32), 4);
            setBytes(enc, @ptrCast(&nkv_u), @sizeOf(u32), 5);
            setBytes(enc, @ptrCast(&hd_u), @sizeOf(u32), 6);
            setBytes(enc, @ptrCast(&sl_u), @sizeOf(u32), 7);
            setBytes(enc, @ptrCast(&scale), @sizeOf(f32), 8);
            setBytes(enc, @ptrCast(&bits_k_u), @sizeOf(u32), 9);
            setBytes(enc, @ptrCast(&bits_v_u), @sizeOf(u32), 10);
            setBytes(enc, @ptrCast(&bb_k_u), @sizeOf(u32), 11);
            setBytes(enc, @ptrCast(&bb_v_u), @sizeOf(u32), 12);
            const stats = self.sdpaStatsRefs(head_max, head_sum, nh);
            setBuf(enc, stats.max_ref, 13);
            setBuf(enc, stats.sum_ref, 14);
            self.endEncodeThreadgroups(enc, nh, sdpa_threadgroup_size);
        }
    }

    /// Paged SDPA: block-table-indexed attention for non-contiguous KV cache.
    /// Appends k_new/v_new to paged cache, gathers blocks into flat contiguous
    /// buffers, then dispatches the GPU sdpa_fa2_paged kernel.
    /// f32 KV only (paged cache stores f32).
    pub fn sdpaPaged(self: *MetalBackend, q: [*]const f32, kv_view: PagedKvView, k_new: [*]const f32, v_new: [*]const f32, output: [*]f32, nh: usize, nkv: usize, hd: usize, scale: f32, _: KvQuantType, _: KvQuantType) void {
        const kvd = nkv * hd;
        const sl = kv_view.seq_len + 1;

        if (sl > sdpa_max_seq_len) @panic("Metal sdpaPaged: sequence length exceeds GPU limit (" ++ std.fmt.comptimePrint("{d}", .{sdpa_max_seq_len}) ++ ")");
        if (hd > sdpa_max_head_dim) @panic("Metal sdpaPaged: head_dim exceeds GPU limit (" ++ std.fmt.comptimePrint("{d}", .{sdpa_max_head_dim}) ++ ")");

        // Flush pending GPU work so CPU memcpy is safe
        self.sync();

        // Append k_new/v_new at current seq_len position (CPU-side via PagedKvView)
        @memcpy(kv_view.keyPtrMut(kv_view.seq_len)[0..kvd], k_new[0..kvd]);
        @memcpy(kv_view.valuePtrMut(kv_view.seq_len)[0..kvd], v_new[0..kvd]);

        // Gather scattered blocks into flat contiguous buffers for the GPU kernel.
        // K_flat/V_flat layout: block i at [i * block_size * kvd .. (i+1) * block_size * kvd].
        const n_logical_blocks = (std.math.add(usize, sl, @as(usize, kv_view.block_size) - 1) catch @panic("Metal sdpaPaged: size overflows usize")) / @as(usize, kv_view.block_size);
        var max_phys: u32 = 0;
        for (kv_view.block_table[0..n_logical_blocks]) |phys_id| max_phys = @max(max_phys, phys_id);
        const n_phys_blocks: usize = std.math.add(usize, @as(usize, max_phys), 1) catch @panic("Metal sdpaPaged: size overflows usize");
        const block_stride = std.math.mul(usize, @as(usize, kv_view.block_size), kvd) catch @panic("Metal sdpaPaged: size overflows usize");
        const flat_elems = std.math.mul(usize, n_phys_blocks, block_stride) catch @panic("Metal sdpaPaged: size overflows usize");
        const flat_bytes = std.math.mul(usize, flat_elems, @sizeOf(f32)) catch @panic("Metal sdpaPaged: size overflows usize");

        // Grow with 2x capacity so decode rarely re-allocates as block count rises.
        if (self.sdpa_flat_keys == null or self.sdpa_flat_keys.?.len < flat_elems) {
            const doubled = if (self.sdpa_flat_keys) |old| std.math.mul(usize, old.len, 2) catch flat_elems else flat_elems;
            const new_cap = @max(flat_elems, doubled);
            const new_buf = self.allocator.alloc(f32, new_cap) catch @panic("Metal sdpaPaged: out of memory for flat key staging buffer");
            if (self.sdpa_flat_keys) |old| self.allocator.free(old);
            self.sdpa_flat_keys = new_buf;
        }
        if (self.sdpa_flat_vals == null or self.sdpa_flat_vals.?.len < flat_elems) {
            const doubled_v = if (self.sdpa_flat_vals) |old| std.math.mul(usize, old.len, 2) catch flat_elems else flat_elems;
            const new_cap_v = @max(flat_elems, doubled_v);
            const new_buf_v = self.allocator.alloc(f32, new_cap_v) catch @panic("Metal sdpaPaged: out of memory for flat value staging buffer");
            if (self.sdpa_flat_vals) |old| self.allocator.free(old);
            self.sdpa_flat_vals = new_buf_v;
        }
        const flat_keys = self.sdpa_flat_keys.?;
        const flat_vals = self.sdpa_flat_vals.?;

        for (kv_view.block_table[0..n_logical_blocks]) |phys_id| {
            const dst_off = @as(usize, phys_id) * block_stride;
            const blk = kv_view.blocks[phys_id];
            @memcpy(flat_keys[dst_off..][0..block_stride], blk.keys[0..block_stride]);
            @memcpy(flat_vals[dst_off..][0..block_stride], blk.values[0..block_stride]);
        }

        // GPU dispatch: sdpa_fa2_paged kernel
        const q_ref = self.getBufRef(@ptrCast(q), nh * hd * @sizeOf(f32));
        const k_ref = self.getBufRef(@ptrCast(flat_keys.ptr), flat_bytes);
        const v_ref = self.getBufRef(@ptrCast(flat_vals.ptr), flat_bytes);
        const out_ref = self.getBufRef(@ptrCast(output), nh * hd * @sizeOf(f32));
        const bt_ref = self.getBufRef(@ptrCast(kv_view.block_table.ptr), n_logical_blocks * @sizeOf(u32));

        const nh_u: u32 = @intCast(nh);
        const nkv_u: u32 = @intCast(nkv);
        const hd_u: u32 = @intCast(hd);
        const sl_u: u32 = @intCast(sl);
        const paged_bs_u: u32 = kv_view.block_size;

        const enc = self.getEncoder(self.pipe_sdpa_paged);
        setBuf(enc, q_ref, 0);
        setBuf(enc, k_ref, 1);
        setBuf(enc, v_ref, 2);
        setBuf(enc, out_ref, 3);
        setBuf(enc, bt_ref, 4);
        setBytes(enc, @ptrCast(&nh_u), @sizeOf(u32), 5);
        setBytes(enc, @ptrCast(&nkv_u), @sizeOf(u32), 6);
        setBytes(enc, @ptrCast(&hd_u), @sizeOf(u32), 7);
        setBytes(enc, @ptrCast(&sl_u), @sizeOf(u32), 8);
        setBytes(enc, @ptrCast(&scale), @sizeOf(f32), 9);
        setBytes(enc, @ptrCast(&paged_bs_u), @sizeOf(u32), 10);
        self.endEncodeThreadgroups(enc, nh, sdpa_threadgroup_size);
    }

    /// SDPA that also reports each head's softmax running max and
    /// denominator, so a partial over one slice of the sequence can be
    /// merged with a partial over another (`splitSdpaMerge`). The kernels
    /// write the real values; identity stats (max=0, sum=1) would weight
    /// the two partials wrongly.
    pub fn sdpaWithStats(self: *MetalBackend, q: [*]const f32, keys: []u8, values: []u8, k_new: [*]const f32, v_new: [*]const f32, output: [*]f32, head_max: [*]f32, head_sum: [*]f32, nh: usize, nkv: usize, hd: usize, seq_len: usize, scale: f32, kv_type_k: KvQuantType, kv_type_v: KvQuantType) void {
        if (nh > sdpa_max_heads) {
            // Beyond the scratch bound the dispatch below is still fine, but
            // the CPU path is the one that can size itself; fall back rather
            // than report stats this backend cannot bound.
            var cpu = self.cpuFallback();
            cpu.sdpaWithStats(q, keys, values, k_new, v_new, output, head_max, head_sum, nh, nkv, hd, seq_len, scale, kv_type_k, kv_type_v);
            return;
        }
        self.sdpaInner(q, keys, values, k_new, v_new, output, head_max, head_sum, nh, nkv, hd, seq_len, scale, kv_type_k, kv_type_v);
        // The stats live in the caller's buffers only after the GPU is done.
        self.sync();
    }

    pub fn ds4SdpaTurboHd512(
        self: *MetalBackend,
        q: [*]const f32,
        keys: []u8,
        values: []u8,
        k_new: [*]const f32,
        v_new: [*]const f32,
        output: [*]f32,
        nh: usize,
        nkv: usize,
        hd: usize,
        seq_len: usize,
        scale: f32,
        kv_type_k: KvQuantType,
        kv_type_v: KvQuantType,
    ) void {
        self.active_pipeline_label = "sdpa_turbo_hd512";
        const is_turbo_k = kv_type_k.isTurbo() or kv_type_k == .q8_0;
        const is_turbo_v = kv_type_v.isTurbo() or kv_type_v == .q8_0;
        if (!is_turbo_k or !is_turbo_v)
            @panic("Metal ds4SdpaTurboHd512: requires turbo or q8_0 KV types");

        const kvd = nkv * hd;
        const sl = seq_len + 1;

        // CPU KV append (quantized, once per token, not hot path)
        self.sync();
        const k_off = kv_quant.kvByteOffset(kv_type_k, seq_len * kvd);
        const v_off = kv_quant.kvByteOffset(kv_type_v, seq_len * kvd);
        kv_quant.kvStore(keys.ptr + k_off, k_new, kvd, kv_type_k);
        kv_quant.kvStore(values.ptr + v_off, v_new, kvd, kv_type_v);

        // GPU SDPA with turbo hd512 kernel
        const k_cache_bytes = kv_quant.kvSliceBytes(kv_type_k, sl * kvd);
        const v_cache_bytes = kv_quant.kvSliceBytes(kv_type_v, sl * kvd);
        const q_ref = self.getBufRef(@ptrCast(q), nh * hd * @sizeOf(f32));
        const keys_ref = self.getBufRef(@ptrCast(keys.ptr), k_cache_bytes);
        const vals_ref = self.getBufRef(@ptrCast(values.ptr), v_cache_bytes);
        const out_ref = self.getBufRef(@ptrCast(output), nh * hd * @sizeOf(f32));
        const nh_u: u32 = @intCast(nh);
        const nkv_u: u32 = @intCast(nkv);
        const hd_u: u32 = @intCast(hd);
        const sl_u: u32 = @intCast(sl);
        const bits_k_u: u32 = kv_type_k.turboBits();
        const bits_v_u: u32 = kv_type_v.turboBits();
        const bb_k_u: u32 = kv_type_k.turboBlockByteSize();
        const bb_v_u: u32 = kv_type_v.turboBlockByteSize();
        const enc = self.getEncoder(self.pipe_ds4_sdpa_turbo_hd512);
        setBuf(enc, q_ref, 0);
        setBuf(enc, keys_ref, 1);
        setBuf(enc, vals_ref, 2);
        setBuf(enc, out_ref, 3);
        setBytes(enc, @ptrCast(&nh_u), @sizeOf(u32), 4);
        setBytes(enc, @ptrCast(&nkv_u), @sizeOf(u32), 5);
        setBytes(enc, @ptrCast(&hd_u), @sizeOf(u32), 6);
        setBytes(enc, @ptrCast(&sl_u), @sizeOf(u32), 7);
        setBytes(enc, @ptrCast(&scale), @sizeOf(f32), 8);
        setBytes(enc, @ptrCast(&bits_k_u), @sizeOf(u32), 9);
        setBytes(enc, @ptrCast(&bits_v_u), @sizeOf(u32), 10);
        setBytes(enc, @ptrCast(&bb_k_u), @sizeOf(u32), 11);
        setBytes(enc, @ptrCast(&bb_v_u), @sizeOf(u32), 12);
        self.endEncodeThreadgroups(enc, nh, sdpa_threadgroup_size);
    }

    // ── Batched prefill ops ────────────────────────────────────

    /// GEMM: Y[n_tok × n_out] = X[n_tok × n_in] @ W[n_out × n_in]^T.
    pub fn gemm(self: *MetalBackend, x: [*]const f32, w: TensorData, y: [*]f32, n_tok: usize, n_out: usize, n_in: usize) void {
        self.gemmStrided(x, n_in, w, y, n_tok, n_out, n_in);
    }

    /// `gemm` with token rows `x_stride` floats apart (a multiple of 4).
    /// F32, BF16, Q8_0 and Q4_K/Q5_K/Q6_K run the multi-token GEMV, up to
    /// `gemm_nt_max` tokens per weight pass. Packed Q4_0 rows run the tiled
    /// GEMM; everything else loops the GEMV.
    pub fn gemmStrided(self: *MetalBackend, x: [*]const f32, x_stride: usize, w: TensorData, y: [*]f32, n_tok: usize, n_out: usize, n_in: usize) void {
        std.debug.assert(x_stride >= n_in and x_stride % 4 == 0);
        if (n_tok <= 1) {
            self.gemv(x, w, y, n_out, n_in);
            return;
        }
        const nt_pipes: ?[2]objc.id = switch (w.dtype) {
            .f32 => self.pipe_gemm_f32,
            .bf16 => self.pipe_gemm_bf16,
            .q8_0 => self.pipe_gemm_q8_0,
            .q4_k => self.pipe_gemm_q4_k,
            // Narrow only: `chunk` keeps these at gemm_nt_narrow tokens.
            .q5_k => .{ self.pipe_gemm_q5_k, self.pipe_gemm_q5_k },
            .q6_k => .{ self.pipe_gemm_q6_k, self.pipe_gemm_q6_k },
            else => null,
        };
        if (nt_pipes) |pipes| {
            const units = switch (w.dtype) {
                .q4_k, .q5_k, .q6_k => @divCeil(n_in, quant_super_block_elems) * 4,
                else => @divCeil(n_in, quant_block_elems),
            };
            const n_groups = @divCeil(n_out, kquant_nr * (simd_width / laneGroup(units)) * gemm_nt_rows);
            const w_ref = self.getBufRef(@ptrCast(w.data), weightBytes(w.dtype, n_out, n_in));
            const n_out_val: u32 = @intCast(n_out);
            const n_in_val: u32 = @intCast(n_in);
            const xs_val: u32 = @intCast(x_stride);
            // Measured: an eight-token Q5_K/Q6_K pass costs as much as two
            // four-token passes, so they have only the narrow kernel.
            const chunk: usize = if (w.dtype == .q5_k or w.dtype == .q6_k) gemm_nt_narrow else gemm_nt_max;
            // Every chunk binds the base wrappers at an offset: a chunk pointer
            // past a page boundary would resolve to its own wrapper, which
            // Metal's per-buffer hazard tracking does not order against a
            // later whole-buffer reader.
            const x_base = self.getBufRef(@ptrCast(x), ((n_tok - 1) * x_stride + n_in) * @sizeOf(f32));
            const y_base = self.getBufRef(@ptrCast(y), n_tok * n_out * @sizeOf(f32));
            var t0: usize = 0;
            while (t0 < n_tok) : (t0 += chunk) {
                const nt = @min(chunk, n_tok - t0);
                const nt_val: u32 = @intCast(nt);
                const pipeline = pipes[@intFromBool(nt > gemm_nt_narrow)];
                const x_ref: BufRef = .{ .buf = x_base.buf, .offset = x_base.offset + t0 * x_stride * @sizeOf(f32) };
                const y_ref: BufRef = .{ .buf = y_base.buf, .offset = y_base.offset + t0 * n_out * @sizeOf(f32) };
                const enc = self.getEncoder(pipeline);
                setBuf(enc, x_ref, 0);
                setBuf(enc, w_ref, 1);
                setBuf(enc, y_ref, 2);
                setBytes(enc, @ptrCast(&n_out_val), @sizeOf(u32), 3);
                setBytes(enc, @ptrCast(&n_in_val), @sizeOf(u32), 4);
                setBytes(enc, @ptrCast(&nt_val), @sizeOf(u32), 5);
                setBytes(enc, @ptrCast(&xs_val), @sizeOf(u32), 6);
                self.endEncodeThreadgroups(enc, n_groups, kquant_nr * simd_width);
            }
            return;
        }
        // The tiled kernel wastes most of its TILE_T=8 tile below 4 tokens,
        // where independent GEMVs (no barriers between them) are faster.
        if (w.dtype != .q4_0 or n_tok <= 3 or x_stride != n_in) {
            self.beginBatch();
            for (0..n_tok) |t| self.gemv(x + t * x_stride, w, y + t * n_out, n_out, n_in);
            self.endBatch();
            return;
        }
        const x_ref = self.getBufRef(@ptrCast(x), n_tok * n_in * @sizeOf(f32));
        const w_ref = self.getBufRef(@ptrCast(w.data), weightBytes(w.dtype, n_out, n_in));
        const y_ref = self.getBufRef(@ptrCast(y), n_tok * n_out * @sizeOf(f32));
        const n_out_val: u32 = @intCast(n_out);
        const n_in_val: u32 = @intCast(n_in);
        const n_tok_val: u32 = @intCast(n_tok);
        const enc = self.getEncoder(self.pipe_gemm_q4_0);
        setBuf(enc, x_ref, 0);
        setBuf(enc, w_ref, 1);
        setBuf(enc, y_ref, 2);
        setBytes(enc, @ptrCast(&n_out_val), @sizeOf(u32), 3);
        setBytes(enc, @ptrCast(&n_in_val), @sizeOf(u32), 4);
        setBytes(enc, @ptrCast(&n_tok_val), @sizeOf(u32), 5);
        self.endEncodeThreadgroups(enc, n_out, gemvThreadgroupSize(w.dtype, n_in));
    }

    /// Batched RMSNorm: GPU dispatch using rms_norm_fused_f32 with n_tok threadgroups.
    /// Each threadgroup normalizes one row of dim elements, sharing the same weight.
    pub fn rmsNormBatched(self: *MetalBackend, input: [*]const f32, weight: [*]const f32, output: [*]f32, n_tok: usize, dim: usize, eps: f32) void {
        const total = n_tok * dim;
        const in_ref = self.getBufRef(@ptrCast(input), total * @sizeOf(f32));
        const w_ref = self.getBufRef(@ptrCast(weight), dim * @sizeOf(f32));
        const out_ref = self.getBufRef(@ptrCast(output), total * @sizeOf(f32));

        const dim_val: u32 = @intCast(dim);
        const eps_val: f32 = eps;

        const tg = @min(threadgroup_size, dim);
        const enc = self.getEncoder(self.pipe_rms_norm_fused);
        setBuf(enc, in_ref, 0);
        setBuf(enc, w_ref, 1);
        setBuf(enc, out_ref, 2);
        setBytes(enc, @ptrCast(&dim_val), @sizeOf(u32), 3);
        setBytes(enc, @ptrCast(&eps_val), @sizeOf(f32), 4);
        self.endEncodeThreadgroups(enc, n_tok, tg);
    }

    /// Batched RoPE: single GPU dispatch for all n_tok tokens at different positions.
    pub fn ropeBatched(self: *MetalBackend, x: [*]f32, positions: [*]const u32, n_tok: usize, n_heads: usize, head_dim: usize, rope_dim: usize, theta: f32) void {
        const half_rope = rope_dim / 2;
        const stride = n_heads * head_dim;
        const x_ref = self.getBufRef(@ptrCast(x), n_tok * stride * @sizeOf(f32));
        const pos_ref = self.getBufRef(@ptrCast(positions), n_tok * @sizeOf(u32));

        const n_tok_val: u32 = @intCast(n_tok);
        const nh_val: u32 = @intCast(n_heads);
        const hd_val: u32 = @intCast(head_dim);
        const rd_val: u32 = @intCast(rope_dim);
        const theta_val: f32 = theta;

        const enc = self.getEncoder(self.pipe_rope_batched);
        setBuf(enc, x_ref, 0);
        setBuf(enc, pos_ref, 1);
        setBytes(enc, @ptrCast(&n_tok_val), @sizeOf(u32), 2);
        setBytes(enc, @ptrCast(&nh_val), @sizeOf(u32), 3);
        setBytes(enc, @ptrCast(&hd_val), @sizeOf(u32), 4);
        setBytes(enc, @ptrCast(&rd_val), @sizeOf(u32), 5);
        setBytes(enc, @ptrCast(&theta_val), @sizeOf(f32), 6);

        const grid_size = n_tok * n_heads * half_rope;
        self.endEncode1D(enc, self.pipe_rope_batched, grid_size);
    }

    /// Tree-masked SDPA for DDTree verification. GPU-accelerated for f32 and TurboQuant KV.
    pub fn sdpaTree(self: *MetalBackend, q_all: [*]const f32, prefix_keys: [*]const u8, prefix_values: [*]const u8, tree_keys: [*]const f32, tree_values: [*]const f32, output: [*]f32, ancestor_masks: [*]const [8]u64, nh: usize, nkv: usize, hd: usize, prefix_len: usize, n_nodes: u32, scale: f32, kv_type_k: backend_mod.KvQuantType, kv_type_v: backend_mod.KvQuantType) void {
        if (n_nodes == 0) return;
        // q8_0 has a Metal decode SDPA kernel, but no tree kernel. DS4 default KV
        // is q8_0; tree verify must not panic.
        if (kv_type_k.discreteGpuUsesCpuSdpa() or kv_type_v.discreteGpuUsesCpuSdpa()) {
            var cpu = self.cpuFallback();
            cpu.sdpaTree(q_all, prefix_keys, prefix_values, tree_keys, tree_values, output, ancestor_masks, nh, nkv, hd, prefix_len, n_nodes, scale, kv_type_k, kv_type_v);
            return;
        }
        const is_turbo_k = kv_type_k.isTurbo();
        const is_turbo_v = kv_type_v.isTurbo();
        const is_f32_k = (kv_type_k == .f32);
        const is_f32_v = (kv_type_v == .f32);

        if ((is_f32_k or is_turbo_k) and (is_f32_v or is_turbo_v)) {
            const kvd = nkv * hd;
            const q_ref = self.getBufRef(@ptrCast(q_all), n_nodes * nh * hd * @sizeOf(f32));
            const pk_sz = if (is_f32_k) prefix_len * kvd * @sizeOf(f32) else kv_quant.kvSliceBytes(kv_type_k, prefix_len * kvd);
            const pv_sz = if (is_f32_v) prefix_len * kvd * @sizeOf(f32) else kv_quant.kvSliceBytes(kv_type_v, prefix_len * kvd);
            const pk_ref = self.getBufRef(@ptrCast(prefix_keys), pk_sz);
            const pv_ref = self.getBufRef(@ptrCast(prefix_values), pv_sz);
            const tk_ref = self.getBufRef(@ptrCast(tree_keys), n_nodes * kvd * @sizeOf(f32));
            const tv_ref = self.getBufRef(@ptrCast(tree_values), n_nodes * kvd * @sizeOf(f32));
            const out_ref = self.getBufRef(@ptrCast(output), n_nodes * nh * hd * @sizeOf(f32));
            const mask_ref = self.getBufRef(@ptrCast(ancestor_masks), n_nodes * 8 * @sizeOf(u64));

            const nh_val: u32 = @intCast(nh);
            const nkv_val: u32 = @intCast(nkv);
            const hd_val: u32 = @intCast(hd);
            const pl_val: u32 = @intCast(prefix_len);
            const nn_val: u32 = n_nodes;
            const sc_val: f32 = scale;

            if (is_f32_k and is_f32_v) {
                const enc = self.getEncoder(self.pipe_sdpa_tree);
                setBuf(enc, q_ref, 0);
                setBuf(enc, pk_ref, 1);
                setBuf(enc, pv_ref, 2);
                setBuf(enc, tk_ref, 3);
                setBuf(enc, tv_ref, 4);
                setBuf(enc, out_ref, 5);
                setBuf(enc, mask_ref, 6);
                setBytes(enc, @ptrCast(&nh_val), @sizeOf(u32), 7);
                setBytes(enc, @ptrCast(&nkv_val), @sizeOf(u32), 8);
                setBytes(enc, @ptrCast(&hd_val), @sizeOf(u32), 9);
                setBytes(enc, @ptrCast(&pl_val), @sizeOf(u32), 10);
                setBytes(enc, @ptrCast(&nn_val), @sizeOf(u32), 11);
                setBytes(enc, @ptrCast(&sc_val), @sizeOf(f32), 12);
                self.endEncodeThreadgroups(enc, n_nodes * nh, threadgroup_size);
            } else {
                const bits_k_val: u32 = if (is_turbo_k) kv_type_k.turboBits() else 0;
                const bits_v_val: u32 = if (is_turbo_v) kv_type_v.turboBits() else 0;
                const bbk_val: u32 = if (is_turbo_k) kv_type_k.turboBlockByteSize() else 0;
                const bbv_val: u32 = if (is_turbo_v) kv_type_v.turboBlockByteSize() else 0;
                const enc = self.getEncoder(self.pipe_sdpa_tree_turbo);
                setBuf(enc, q_ref, 0);
                setBuf(enc, pk_ref, 1);
                setBuf(enc, pv_ref, 2);
                setBuf(enc, tk_ref, 3);
                setBuf(enc, tv_ref, 4);
                setBuf(enc, out_ref, 5);
                setBuf(enc, mask_ref, 6);
                setBytes(enc, @ptrCast(&nh_val), @sizeOf(u32), 7);
                setBytes(enc, @ptrCast(&nkv_val), @sizeOf(u32), 8);
                setBytes(enc, @ptrCast(&hd_val), @sizeOf(u32), 9);
                setBytes(enc, @ptrCast(&pl_val), @sizeOf(u32), 10);
                setBytes(enc, @ptrCast(&nn_val), @sizeOf(u32), 11);
                setBytes(enc, @ptrCast(&sc_val), @sizeOf(f32), 12);
                setBytes(enc, @ptrCast(&bits_k_val), @sizeOf(u32), 13);
                setBytes(enc, @ptrCast(&bits_v_val), @sizeOf(u32), 14);
                setBytes(enc, @ptrCast(&bbk_val), @sizeOf(u32), 15);
                setBytes(enc, @ptrCast(&bbv_val), @sizeOf(u32), 16);
                self.endEncodeThreadgroups(enc, n_nodes * nh, threadgroup_size);
            }
            return;
        }
        @panic("Metal sdpaTree: unsupported KV type (need f32 or turbo); use --kv-type f32/turbo* or --backend cpu");
    }

    /// Prefill SDPA: zero-flush GPU pipeline.
    /// FA2 reads old K/V from cache, new K/V from pf_k/pf_v (no copy needed
    /// for attention). Then GPU copy kernel writes pf_k/pf_v into the KV cache
    /// for future chunks/decode. All dispatches in one command buffer.
    ///
    /// For turbo KV types: CPU-side KV append + sequential GPU turbo SDPA per token.
    /// For f32 KV: dual-source FA2 prefill on GPU, then GPU copy into the cache.
    /// `nvfp4_ds_mla` and q8_0 use CPU SDPA. FA2 prefill is f32-only; q8_0 is
    /// DS4's default KV and has no Metal prefill kernel.
    /// Other quantized KV types panic (fail closed; no silent CPU fallback).
    pub fn sdpaPrefill(self: *MetalBackend, q: [*]const f32, k: [*]const f32, v: [*]const f32, kv_keys: []u8, kv_values: []u8, output: [*]f32, nh: usize, nkv: usize, hd: usize, prev_len: usize, n_tok: usize, scale: f32, kv_type_k: KvQuantType, kv_type_v: KvQuantType) void {
        if (kv_type_k.discreteGpuUsesCpuSdpa() or kv_type_v.discreteGpuUsesCpuSdpa()) {
            var cpu = self.cpuFallback();
            cpu.sdpaPrefill(q, k, v, kv_keys, kv_values, output, nh, nkv, hd, prev_len, n_tok, scale, kv_type_k, kv_type_v);
            return;
        }
        const is_turbo_k = kv_type_k.isTurbo();
        const is_turbo_v = kv_type_v.isTurbo();
        const is_f32_k = (kv_type_k == .f32);
        const is_f32_v = (kv_type_v == .f32);

        // Turbo/mixed prefill: CPU KV append + sequential GPU turbo SDPA per token.
        // The GPU turbo kernel handles the SDPA compute; CPU does the quantization
        // for KV append (once per position, not the SDPA hot path).
        if ((is_turbo_k or is_f32_k) and (is_turbo_v or is_f32_v) and (is_turbo_k or is_turbo_v)) {
            self.sync();
            const kvd = nkv * hd;
            // Append all n_tok keys/values to KV cache on CPU
            for (0..n_tok) |t| {
                const src_off = t * kvd;
                const dst_elem = (prev_len + t) * kvd;
                const dst_byte_k = kv_quant.kvByteOffset(kv_type_k, dst_elem);
                const dst_byte_v = kv_quant.kvByteOffset(kv_type_v, dst_elem);
                kv_quant.kvStore(kv_keys.ptr + dst_byte_k, k + src_off, kvd, kv_type_k);
                kv_quant.kvStore(kv_values.ptr + dst_byte_v, v + src_off, kvd, kv_type_v);
            }
            // Sequential GPU SDPA per token (each uses turbo kernel over full history)
            const k_cache_bytes = kv_quant.kvSliceBytes(kv_type_k, (prev_len + n_tok) * kvd);
            const v_cache_bytes = kv_quant.kvSliceBytes(kv_type_v, (prev_len + n_tok) * kvd);
            for (0..n_tok) |t| {
                const sl = prev_len + t + 1;
                const q_off = t * nh * hd;
                const out_off = t * nh * hd;
                const q_ref = self.getBufRef(@ptrCast(q + q_off), nh * hd * @sizeOf(f32));
                const keys_ref = self.getBufRef(@ptrCast(kv_keys.ptr), k_cache_bytes);
                const vals_ref = self.getBufRef(@ptrCast(kv_values.ptr), v_cache_bytes);
                const out_ref = self.getBufRef(@ptrCast(output + out_off), nh * hd * @sizeOf(f32));
                const enc = self.getEncoder(self.pipe_sdpa_turbo);
                setBuf(enc, q_ref, 0);
                setBuf(enc, keys_ref, 1);
                setBuf(enc, vals_ref, 2);
                setBuf(enc, out_ref, 3);
                const nh_u: u32 = @intCast(nh);
                const nkv_u: u32 = @intCast(nkv);
                const hd_u: u32 = @intCast(hd);
                const sl_u: u32 = @intCast(sl);
                const scale_val: f32 = scale;
                const bits_k_u: u32 = kv_type_k.turboBits();
                const bits_v_u: u32 = kv_type_v.turboBits();
                const bb_k_u: u32 = kv_type_k.turboBlockByteSize();
                const bb_v_u: u32 = kv_type_v.turboBlockByteSize();
                setBytes(enc, @ptrCast(&nh_u), @sizeOf(u32), 4);
                setBytes(enc, @ptrCast(&nkv_u), @sizeOf(u32), 5);
                setBytes(enc, @ptrCast(&hd_u), @sizeOf(u32), 6);
                setBytes(enc, @ptrCast(&sl_u), @sizeOf(u32), 7);
                setBytes(enc, @ptrCast(&scale_val), @sizeOf(f32), 8);
                setBytes(enc, @ptrCast(&bits_k_u), @sizeOf(u32), 9);
                setBytes(enc, @ptrCast(&bits_v_u), @sizeOf(u32), 10);
                setBytes(enc, @ptrCast(&bb_k_u), @sizeOf(u32), 11);
                setBytes(enc, @ptrCast(&bb_v_u), @sizeOf(u32), 12);
                self.endEncodeThreadgroups(enc, nh, sdpa_threadgroup_size);
            }
            return;
        }

        // Non-turbo, non-f32 quantized KV: not supported
        if (kv_type_k != .f32 or kv_type_v != .f32)
            @panic("Metal SDPA prefill: unsupported KV type, use --kv-type f32 or turbo2/3/4");

        const kvd = nkv * hd;
        const f32_keys: [*]f32 = @ptrCast(@alignCast(kv_keys.ptr));
        const f32_values: [*]f32 = @ptrCast(@alignCast(kv_values.ptr));
        const copy_elems = n_tok * kvd;

        // GPU dispatch 1: FA2 with dual K/V sources (cache + new)
        const q_ref = self.getBufRef(@ptrCast(q), n_tok * nh * hd * @sizeOf(f32));
        const kc_ref = self.getBufRef(@ptrCast(f32_keys), (prev_len + n_tok) * kvd * @sizeOf(f32));
        const vc_ref = self.getBufRef(@ptrCast(f32_values), (prev_len + n_tok) * kvd * @sizeOf(f32));
        const kn_ref = self.getBufRef(@ptrCast(k), copy_elems * @sizeOf(f32));
        const vn_ref = self.getBufRef(@ptrCast(v), copy_elems * @sizeOf(f32));
        const o_ref = self.getBufRef(@ptrCast(output), n_tok * nh * hd * @sizeOf(f32));

        const nh_val: u32 = @intCast(nh);
        const nkv_val: u32 = @intCast(nkv);
        const hd_val: u32 = @intCast(hd);
        const prev_val: u32 = @intCast(prev_len);
        const ntok_val: u32 = @intCast(n_tok);
        const scale_val: f32 = scale;

        {
            const enc = self.getEncoder(self.pipe_sdpa_prefill);
            setBuf(enc, q_ref, 0);
            setBuf(enc, kc_ref, 1); // K_cache (old positions)
            setBuf(enc, vc_ref, 2); // V_cache (old positions)
            setBuf(enc, kn_ref, 3); // K_new (this chunk)
            setBuf(enc, vn_ref, 4); // V_new (this chunk)
            setBuf(enc, o_ref, 5);
            setBytes(enc, @ptrCast(&nh_val), @sizeOf(u32), 6);
            setBytes(enc, @ptrCast(&nkv_val), @sizeOf(u32), 7);
            setBytes(enc, @ptrCast(&hd_val), @sizeOf(u32), 8);
            setBytes(enc, @ptrCast(&prev_val), @sizeOf(u32), 9);
            setBytes(enc, @ptrCast(&ntok_val), @sizeOf(u32), 10);
            setBytes(enc, @ptrCast(&scale_val), @sizeOf(f32), 11);
            self.endEncodeThreadgroups(enc, n_tok * nh, sdpa_threadgroup_size);
        }

        // GPU dispatch 2: copy pf_k/pf_v → KV cache at prev_len offset
        // Contiguous: pf_k[0..n_tok*kvd] → kv_keys[prev_len*kvd..]
        {
            const dst_k = self.getBufRef(@ptrCast(f32_keys + prev_len * kvd), copy_elems * @sizeOf(f32));
            const dst_v = self.getBufRef(@ptrCast(f32_values + prev_len * kvd), copy_elems * @sizeOf(f32));
            // Copy keys
            const enc_k = self.getEncoder(self.pipe_copy_f32);
            setBuf(enc_k, kn_ref, 0);
            setBuf(enc_k, dst_k, 1);
            self.endEncode1D(enc_k, self.pipe_copy_f32, copy_elems);
            // Copy values
            const enc_v = self.getEncoder(self.pipe_copy_f32);
            setBuf(enc_v, vn_ref, 0);
            setBuf(enc_v, dst_v, 1);
            self.endEncode1D(enc_v, self.pipe_copy_f32, copy_elems);
        }
    }

    /// DeltaNet SSM, all 4 kernels on GPU, no CPU sync per layer.
    /// GPU handles gate/beta, conv1d, L2 norm, recurrence+gated output.
    pub fn deltaNet(self: *MetalBackend, conv_in: [*]const f32, conv_out: [*]f32, z_buf: [*]const f32, alpha_buf: [*]const f32, beta_buf: [*]const f32, output: [*]f32, conv_state: [*]f32, ssm_state: []f32, ssm_a: [*]const f32, dt_bias: [*]const f32, conv_w: [*]const f32, ssm_norm_w: [*]const f32, p: backend_mod.DeltaNetParams) void {
        // GPU DeltaNet: all 4 kernels run on GPU without CPU sync.

        const conv_ch: usize = p.conv_ch;
        const num_v_heads: usize = p.num_v_heads;
        const num_k_heads: usize = p.num_k_heads;
        const head_k_dim: usize = p.head_k_dim;
        const head_v_dim: usize = p.head_v_dim;

        // ── GPU Kernel 1: gate & beta ──
        if (num_v_heads > max_deltanet_v_heads) @panic("Metal deltaNet: num_v_heads exceeds max_deltanet_v_heads");
        const alpha_ref = self.getBufRef(@ptrCast(alpha_buf), num_v_heads * @sizeOf(f32));
        const beta_ref = self.getBufRef(@ptrCast(beta_buf), num_v_heads * @sizeOf(f32));
        const ssm_a_ref = self.getBufRef(@ptrCast(ssm_a), num_v_heads * @sizeOf(f32));
        const dt_bias_ref = self.getBufRef(@ptrCast(dt_bias), num_v_heads * @sizeOf(f32));
        const gate_ref = self.getBufRef(@ptrCast(&self.dn_gate_scratch), num_v_heads * @sizeOf(f32));
        const beta_out_ref = self.getBufRef(@ptrCast(&self.dn_beta_scratch), num_v_heads * @sizeOf(f32));
        {
            const n_heads_val: u32 = @intCast(num_v_heads);
            const enc = self.getEncoder(self.pipe_dn_gate_beta);
            setBuf(enc, alpha_ref, 0);
            setBuf(enc, beta_ref, 1);
            setBuf(enc, ssm_a_ref, 2);
            setBuf(enc, dt_bias_ref, 3);
            setBuf(enc, gate_ref, 4);
            setBuf(enc, beta_out_ref, 5);
            setBytes(enc, @ptrCast(&n_heads_val), @sizeOf(u32), 6);
            self.endEncodeOneThreadgroup(enc, num_v_heads);
        }

        // ── GPU Kernel 2: conv1d + SiLU ──
        const conv_in_ref = self.getBufRef(@ptrCast(conv_in), conv_ch * @sizeOf(f32));
        const cs_ref = self.getBufRef(@ptrCast(conv_state), (p.d_conv - 1) * conv_ch * @sizeOf(f32));
        const cw_ref = self.getBufRef(@ptrCast(conv_w), conv_ch * p.d_conv * @sizeOf(f32));
        const co_ref = self.getBufRef(@ptrCast(conv_out), conv_ch * @sizeOf(f32));
        {
            const conv_ch_val: u32 = @intCast(conv_ch);
            const d_conv_val: u32 = p.d_conv;
            const enc = self.getEncoder(self.pipe_dn_conv1d);
            setBuf(enc, conv_in_ref, 0);
            setBuf(enc, cs_ref, 1);
            setBuf(enc, cw_ref, 2);
            setBuf(enc, co_ref, 3);
            setBytes(enc, @ptrCast(&conv_ch_val), @sizeOf(u32), 4);
            setBytes(enc, @ptrCast(&d_conv_val), @sizeOf(u32), 5);
            const n_groups = @divCeil(conv_ch, threadgroup_size);
            self.endEncodeThreadgroups(enc, n_groups, threadgroup_size);
        }

        // ── GPU Kernel 3: L2 norm Q & K ──
        {
            const hd_val: u32 = @intCast(head_k_dim);
            const nk_val: u32 = @intCast(num_k_heads);
            const eps_val: f32 = p.rms_eps;
            const q_off_val: u32 = if (p.kqv_order) @intCast(num_k_heads * head_k_dim) else 0;
            const k_off_val: u32 = if (p.kqv_order) 0 else @intCast(num_k_heads * head_k_dim);
            const enc = self.getEncoder(self.pipe_dn_l2_norm);
            setBuf(enc, co_ref, 0);
            setBytes(enc, @ptrCast(&hd_val), @sizeOf(u32), 1);
            setBytes(enc, @ptrCast(&nk_val), @sizeOf(u32), 2);
            setBytes(enc, @ptrCast(&eps_val), @sizeOf(f32), 3);
            setBytes(enc, @ptrCast(&q_off_val), @sizeOf(u32), 4);
            setBytes(enc, @ptrCast(&k_off_val), @sizeOf(u32), 5);
            const l2_tg_size: usize = @min(threadgroup_size, @max(simd_width, (head_k_dim + simd_width - 1) & ~(simd_width - 1)));
            self.endEncodeThreadgroups(enc, 2 * num_k_heads, l2_tg_size);
        }

        // ── GPU Kernel 4: recurrence + gated output ──
        // Q/K/V are sub-regions of conv_out, reuse co_ref.buf with byte offsets
        // so GPU writes from conv1d + L2 norm are visible (same Metal buffer).
        {
            const qk_dim = num_k_heads * head_k_dim * @sizeOf(f32);
            const v_byte_off = 2 * num_k_heads * head_k_dim * @sizeOf(f32);
            const q_byte_off: usize = if (p.kqv_order) qk_dim else 0;
            const k_byte_off: usize = if (p.kqv_order) 0 else qk_dim;
            const q_ref = BufRef{ .buf = co_ref.buf, .offset = co_ref.offset + q_byte_off };
            const k_ref = BufRef{ .buf = co_ref.buf, .offset = co_ref.offset + k_byte_off };
            const v_ref = BufRef{ .buf = co_ref.buf, .offset = co_ref.offset + v_byte_off };
            const state_ref = self.getBufRef(@ptrCast(ssm_state.ptr), ssm_state.len * @sizeOf(f32));
            const z_ref = self.getBufRef(@ptrCast(z_buf), num_v_heads * head_v_dim * @sizeOf(f32));
            const nw_ref = self.getBufRef(@ptrCast(ssm_norm_w), head_v_dim * @sizeOf(f32));
            const out_ref = self.getBufRef(@ptrCast(output), num_v_heads * head_v_dim * @sizeOf(f32));

            const hvd_val: u32 = @intCast(head_v_dim);
            const hkd_val: u32 = @intCast(head_k_dim);
            const nk_val: u32 = @intCast(num_k_heads);
            const nv_val: u32 = @intCast(num_v_heads);
            const qs_val: f32 = p.q_scale;
            const eps_val: f32 = p.rms_eps;

            const enc = self.getEncoder(self.pipe_dn_recurrence);
            setBuf(enc, q_ref, 0);
            setBuf(enc, k_ref, 1);
            setBuf(enc, v_ref, 2);
            setBuf(enc, state_ref, 3);
            setBuf(enc, gate_ref, 4);
            setBuf(enc, beta_out_ref, 5);
            setBuf(enc, z_ref, 6);
            setBuf(enc, nw_ref, 7);
            setBuf(enc, out_ref, 8);
            setBytes(enc, @ptrCast(&hvd_val), @sizeOf(u32), 9);
            setBytes(enc, @ptrCast(&hkd_val), @sizeOf(u32), 10);
            setBytes(enc, @ptrCast(&nk_val), @sizeOf(u32), 11);
            setBytes(enc, @ptrCast(&nv_val), @sizeOf(u32), 12);
            setBytes(enc, @ptrCast(&qs_val), @sizeOf(f32), 13);
            setBytes(enc, @ptrCast(&eps_val), @sizeOf(f32), 14);
            const k_head_tiled: u32 = @intFromBool(p.k_head_tiled);
            setBytes(enc, @ptrCast(&k_head_tiled), @sizeOf(u32), 15);
            const out_gate_sigmoid: u32 = @intFromBool(p.out_gate_sigmoid);
            setBytes(enc, @ptrCast(&out_gate_sigmoid), @sizeOf(u32), 16);
            const rec_tg_size: usize = @min(threadgroup_size, @max(simd_width, (head_v_dim + simd_width - 1) & ~(simd_width - 1)));
            self.endEncodeThreadgroups(enc, num_v_heads, rec_tg_size);
        }
    }

    /// `deltaNet` for `n_tok` consecutive tokens of one layer in two
    /// dispatches. Token t reads row `qkvz + t * row_stride`
    /// ([conv input (conv_ch) | z (num_v_heads * head_v_dim)]; the conv
    /// output overwrites the conv input) and `ba + t * ba_stride`
    /// ([beta | alpha], num_v_heads each), and writes
    /// `output + t * out_stride`. With `ckpt` set, the conv and SSM states
    /// after tokens 0..n_ckpt-1 are also written there, `ckpt.stride` floats
    /// per token. Same per-token math and reduction order as `deltaNet`.
    pub fn deltaNetBatch(
        self: *MetalBackend,
        qkvz: [*]f32,
        row_stride: usize,
        ba: [*]const f32,
        ba_stride: usize,
        output: [*]f32,
        out_stride: usize,
        conv_state: [*]f32,
        ssm_state: []f32,
        ssm_a: [*]const f32,
        dt_bias: [*]const f32,
        conv_w: [*]const f32,
        ssm_norm_w: [*]const f32,
        p: backend_mod.DeltaNetParams,
        n_tok: usize,
        ckpt: ?backend_mod.DeltaNetCkpt,
    ) void {
        std.debug.assert(n_tok > 0);
        const conv_ch: usize = p.conv_ch;
        const nv: usize = p.num_v_heads;
        const hvd: usize = p.head_v_dim;
        const hist: usize = p.d_conv - 1;
        if (nv > max_deltanet_v_heads) @panic("Metal deltaNetBatch: num_v_heads exceeds max_deltanet_v_heads");
        const n_ckpt: usize = if (ckpt) |c| c.n else 0;
        const ck_stride: usize = if (ckpt) |c| c.stride else 0;
        const qkvz_ref = self.getBufRef(@ptrCast(qkvz), ((n_tok - 1) * row_stride + conv_ch + nv * hvd) * @sizeOf(f32));
        const cs_ref = self.getBufRef(@ptrCast(conv_state), hist * conv_ch * @sizeOf(f32));
        const state_ref = self.getBufRef(@ptrCast(ssm_state.ptr), ssm_state.len * @sizeOf(f32));
        // Without checkpoints the kernels never touch these; bind the live states.
        const ckc_ref = if (ckpt) |c| self.getBufRef(@ptrCast(c.conv), ((n_ckpt - 1) * ck_stride + hist * conv_ch) * @sizeOf(f32)) else cs_ref;
        const cks_ref = if (ckpt) |c| self.getBufRef(@ptrCast(c.ssm), ((n_ckpt - 1) * ck_stride + ssm_state.len) * @sizeOf(f32)) else state_ref;
        const u = struct {
            fn v(x: usize) u32 {
                return @intCast(x);
            }
        }.v;
        {
            const vals = [_]u32{ u(conv_ch), p.d_conv, u(row_stride), u(n_tok), u(n_ckpt), u(ck_stride) };
            const enc = self.getEncoder(self.pipe_dn_conv1d_batch);
            setBuf(enc, qkvz_ref, 0);
            setBuf(enc, cs_ref, 1);
            setBuf(enc, self.getBufRef(@ptrCast(conv_w), conv_ch * p.d_conv * @sizeOf(f32)), 2);
            setBuf(enc, ckc_ref, 3);
            for (&vals, 4..) |*val, i| setBytes(enc, @ptrCast(val), @sizeOf(u32), @intCast(i));
            self.endEncodeThreadgroups(enc, @divCeil(conv_ch, threadgroup_size), threadgroup_size);
        }
        {
            const enc = self.getEncoder(self.pipe_dn_recurrence_batch);
            setBuf(enc, qkvz_ref, 0);
            setBuf(enc, self.getBufRef(@ptrCast(ba), ((n_tok - 1) * ba_stride + 2 * nv) * @sizeOf(f32)), 1);
            setBuf(enc, state_ref, 2);
            setBuf(enc, self.getBufRef(@ptrCast(ssm_a), nv * @sizeOf(f32)), 3);
            setBuf(enc, self.getBufRef(@ptrCast(dt_bias), nv * @sizeOf(f32)), 4);
            setBuf(enc, self.getBufRef(@ptrCast(ssm_norm_w), hvd * @sizeOf(f32)), 5);
            setBuf(enc, self.getBufRef(@ptrCast(output), ((n_tok - 1) * out_stride + nv * hvd) * @sizeOf(f32)), 6);
            setBuf(enc, cks_ref, 7);
            const head = [_]u32{ u(hvd), p.head_k_dim, p.num_k_heads, u(nv) };
            for (&head, 8..) |*val, i| setBytes(enc, @ptrCast(val), @sizeOf(u32), @intCast(i));
            const fl = [_]f32{ p.q_scale, p.rms_eps };
            for (&fl, 12..) |*val, i| setBytes(enc, @ptrCast(val), @sizeOf(f32), @intCast(i));
            const tail = [_]u32{ @intFromBool(p.k_head_tiled), @intFromBool(p.out_gate_sigmoid), u(conv_ch), u(row_stride), u(ba_stride), u(out_stride), u(n_tok), u(n_ckpt), u(ck_stride), @intFromBool(p.kqv_order) };
            for (&tail, 14..) |*val, i| setBytes(enc, @ptrCast(val), @sizeOf(u32), @intCast(i));
            const rec_tg_size: usize = @min(threadgroup_size, @max(simd_width, (hvd + simd_width - 1) & ~(simd_width - 1)));
            self.endEncodeThreadgroups(enc, nv, rec_tg_size);
        }
    }
};

// ── Tests ─────────────────────────────────────────────────────────

const builtin = @import("builtin");

test "Metal backend init and silu" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var metal = MetalBackend.init(allocator) catch |err| {
        if (err == error.NoMetalDevice) return error.SkipZigTest;
        return err;
    };
    defer metal.deinit();

    var input = [_]f32{ 0.0, 1.0, -1.0, 2.0 };
    var output: [4]f32 = undefined;
    metal.silu(&input, &output, 4);
    metal.sync();

    // SiLU(0) = 0
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), output[0], 0.001);
    // SiLU(1) ≈ 0.7311
    try std.testing.expectApproxEqAbs(@as(f32, 0.7311), output[1], 0.01);
    // SiLU(-1) ≈ -0.2689
    try std.testing.expectApproxEqAbs(@as(f32, -0.2689), output[2], 0.01);
    // SiLU(2) ≈ 1.7616
    try std.testing.expectApproxEqAbs(@as(f32, 1.7616), output[3], 0.01);
}

test "Metal backend rmsNorm" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var metal = MetalBackend.init(allocator) catch |err| {
        if (err == error.NoMetalDevice) return error.SkipZigTest;
        return err;
    };
    defer metal.deinit();

    var input = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var weight = [_]f32{ 1.0, 2.0, 0.5, 3.0 };
    var output: [4]f32 = undefined;
    metal.rmsNorm(&input, &weight, &output, 4, 1e-6);
    metal.sync();

    // RMS = sqrt((1+4+9+16)/4) = sqrt(7.5) ≈ 2.7386
    // output[i] = input[i] * weight[i] / RMS
    try std.testing.expectApproxEqAbs(@as(f32, 0.3651), output[0], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 1.4606), output[1], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5477), output[2], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 4.3818), output[3], 0.01);
}

test "Metal backend add" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var metal = MetalBackend.init(allocator) catch |err| {
        if (err == error.NoMetalDevice) return error.SkipZigTest;
        return err;
    };
    defer metal.deinit();

    var a = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var b = [_]f32{ 10.0, 20.0, 30.0, 40.0 };
    var output: [4]f32 = undefined;
    metal.add(&a, &b, &output, 4);
    metal.sync();

    try std.testing.expectApproxEqAbs(@as(f32, 11.0), output[0], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 22.0), output[1], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 33.0), output[2], 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 44.0), output[3], 0.001);
}

test "Metal backend gemvNvfp4St basic" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var metal = MetalBackend.init(allocator) catch |err| {
        if (err == error.NoMetalDevice) return error.SkipZigTest;
        return err;
    };
    defer metal.deinit();

    // 1x16 GEMV: one output row, 16 input elements (one group).
    // x = [1.0, 0, 0, ..., 0]
    var x = [16]f32{ 1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    // nibble 0x2 = e2m1(2) = 1.0. byte[0] low nibble = elem[0] = 1.0.
    var weight = [8]u8{ 0x02, 0, 0, 0, 0, 0, 0, 0 };
    // scale = 0x38 = FP8 E4M3 for 1.0
    var scale = [1]u8{0x38};
    var y = [1]f32{0};
    metal.gemvNvfp4St(&x, &weight, &scale, &y, 1, 16);
    metal.sync();
    // x[0]=1.0 * e2m1(2)=1.0 * fp8(0x38)=1.0 = 1.0
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), y[0], 1e-6);
}

test "Metal backend gemvNvfp4St multi-row" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var metal = MetalBackend.init(allocator) catch |err| {
        if (err == error.NoMetalDevice) return error.SkipZigTest;
        return err;
    };
    defer metal.deinit();

    // 2x16 GEMV: two output rows.
    var x = [16]f32{ 1.0, 1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    // Row 0: byte[0] = 0x42 → low=2 (1.0), high=4 (2.0)
    // Row 1: byte[0] = 0x24 → low=4 (2.0), high=2 (1.0)
    var weight = [16]u8{ 0x42, 0, 0, 0, 0, 0, 0, 0, 0x24, 0, 0, 0, 0, 0, 0, 0 };
    var scale = [2]u8{ 0x38, 0x40 }; // row 0 scale=1.0, row 1 scale=2.0
    var y = [2]f32{ 0, 0 };
    metal.gemvNvfp4St(&x, &weight, &scale, &y, 2, 16);
    metal.sync();
    // Row 0: (1.0*1.0 + 1.0*2.0) * scale(1.0) = 3.0
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), y[0], 1e-6);
    // Row 1: (1.0*2.0 + 1.0*1.0) * scale(2.0) = 6.0
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), y[1], 1e-6);
}

test "Metal backend gemvMlxQ4 basic" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var metal = MetalBackend.init(allocator) catch |err| {
        if (err == error.NoMetalDevice) return error.SkipZigTest;
        return err;
    };
    defer metal.deinit();

    // 1x64 GEMV: one output row, 64 input elements (one group).
    // x = [1.0, 1.0, 0, 0, ...], first two elements set
    var x: [64]f32 = @splat(0);
    x[0] = 1.0;
    x[1] = 1.0;
    // Weight: u32 word[0] nibbles: elem[0]=3, elem[1]=5, rest=0.
    // word[0] = 0x00000053 (nibble[0]=3, nibble[1]=5)
    var weight: [8]u32 = @splat(0);
    weight[0] = 0x53; // nibble[0]=3, nibble[1]=5
    // Scale = bf16 1.0 = 0x3F80 (lo=0x80, hi=0x3F)
    var sc = [2]u8{ 0x80, 0x3F };
    // Bias = bf16 0.5 = 0x3F00 (lo=0x00, hi=0x3F)
    var bi = [2]u8{ 0x00, 0x3F };
    var y = [1]f32{0};
    // y = scale*sum(x*q) + bias*sum(x)
    //   = 1.0*(1.0*3 + 1.0*5) + 0.5*(1.0+1.0)
    //   = 8.0 + 1.0 = 9.0
    metal.gemvMlxQ(&x, @ptrCast(&weight), @ptrCast(&sc), @ptrCast(&bi), &y, 1, 64, 4, 64);
    metal.sync();
    try std.testing.expectApproxEqAbs(@as(f32, 9.0), y[0], 1e-4);
}

test "Metal backend gemvMlxQ4 matches CPU" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var metal = MetalBackend.init(allocator) catch |err| {
        if (err == error.NoMetalDevice) return error.SkipZigTest;
        return err;
    };
    defer metal.deinit();

    // Test with k=128 (2 groups), n=4 rows
    const k = 128;
    const n = 4;
    const gpr = @divCeil(k, mlx_group_size); // = 2
    const wpg = 8;

    // Fill x with a pattern
    var x: [k]f32 = undefined;
    for (0..k) |i| x[i] = @as(f32, @floatFromInt(i % 7)) * 0.3 - 1.0;

    // Fill weight with a pattern (u32 words, 4 nibbles give values 0-15)
    var weight: [n * gpr * wpg]u32 = undefined;
    for (0..weight.len) |i| weight[i] = @truncate((i * 0x37) ^ 0x1234);

    // Fill scales and biases (bf16 as u16)
    var sc16: [n * gpr]u16 = undefined;
    var bi16: [n * gpr]u16 = undefined;
    for (0..sc16.len) |i| {
        sc16[i] = 0x3C00 + @as(u16, @truncate(i * 0x80)); // small positive bf16
        bi16[i] = 0x3800 + @as(u16, @truncate(i * 0x40));
    }

    // CPU reference
    var y_cpu: [n]f32 = undefined;
    mlx_ops.mlxGemvRaw(&x, &weight, &sc16, &bi16, &y_cpu, n, k, 4, mlx_group_size);

    // Metal
    var y_metal: [n]f32 = undefined;
    metal.gemvMlxQGpu(&x, @ptrCast(&weight), @ptrCast(&sc16), @ptrCast(&bi16), &y_metal, n, k, 4, 64);
    metal.sync();

    for (0..n) |i| {
        try std.testing.expectApproxEqRel(y_cpu[i], y_metal[i], 1e-3);
    }
}

test "Metal backend gemvMlxQ4 large matrix" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    const al = std.testing.allocator;
    var metal = MetalBackend.init(al) catch |err| {
        if (err == error.NoMetalDevice) return error.SkipZigTest;
        return err;
    };
    defer metal.deinit();

    const k = 2560;
    const n = 64;
    const gpr = @divCeil(k, mlx_group_size); // 40
    const wpg = 8;

    const x = try al.alloc(f32, k);
    defer al.free(x);
    const weight = try al.alloc(u32, n * gpr * wpg);
    defer al.free(weight);
    const sc16 = try al.alloc(u16, n * gpr);
    defer al.free(sc16);
    const bi16 = try al.alloc(u16, n * gpr);
    defer al.free(bi16);

    // Fill with deterministic pattern, scales near 1.0, biases near 0 to avoid non-finite outputs
    for (0..k) |i| x[i] = @as(f32, @floatFromInt(i % 13)) * 0.2 - 1.2;
    for (0..weight.len) |i| weight[i] = @truncate((i *% 0xDEAD) ^ 0x1234ABCD);
    for (0..sc16.len) |i| sc16[i] = @bitCast(@as(f16, @floatCast(0.5 + @as(f32, @floatFromInt(i % 7)) * 0.2)));
    for (0..bi16.len) |i| bi16[i] = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(i % 5)) * 0.1 - 0.2)));

    const y_cpu = try al.alloc(f32, n);
    defer al.free(y_cpu);
    const y_metal = try al.alloc(f32, n);
    defer al.free(y_metal);

    mlx_ops.mlxGemvRaw(x.ptr, weight.ptr, sc16.ptr, bi16.ptr, y_cpu.ptr, n, k, 4, mlx_group_size);
    metal.gemvMlxQGpu(x.ptr, @ptrCast(weight.ptr), @ptrCast(sc16.ptr), @ptrCast(bi16.ptr), y_metal.ptr, n, k, 4, 64);
    metal.sync();

    for (0..n) |i| {
        try std.testing.expectApproxEqRel(y_cpu[i], y_metal[i], 1e-3);
    }
}

test "Metal gemvThreadgroupSize calculations" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;

    // Q4_0: 32-element blocks, k=256 means 8 blocks -> round up to 32 (SIMD width)
    try testing.expectEqual(@as(usize, 32), MetalBackend.gemvThreadgroupSize(.q4_0, 256));
    // Q4_0: k=8192 means 256 blocks -> capped at threadgroup_size=256
    try testing.expectEqual(@as(usize, 256), MetalBackend.gemvThreadgroupSize(.q4_0, 8192));
    // Q4_K: kquant_nr simdgroups at every k (lane groups split rows, not threads)
    try testing.expectEqual(kquant_nr * simd_width, MetalBackend.gemvThreadgroupSize(.q4_k, 256));
    try testing.expectEqual(kquant_nr * simd_width, MetalBackend.gemvThreadgroupSize(.q4_k, 4096));
    // f32: always 256
    try testing.expectEqual(@as(usize, 256), MetalBackend.gemvThreadgroupSize(.f32, 1024));
    // bf16: always 256
    try testing.expectEqual(@as(usize, 256), MetalBackend.gemvThreadgroupSize(.bf16, 1024));
}

test "Metal gemvThreadgroups calculations" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;

    // Q4_0 with NR=4
    try testing.expectEqual(@as(usize, 1), MetalBackend.gemvThreadgroups(.q4_0, 1, 4096));
    try testing.expectEqual(@as(usize, 1), MetalBackend.gemvThreadgroups(.q4_0, 4, 4096));
    try testing.expectEqual(@as(usize, 2), MetalBackend.gemvThreadgroups(.q4_0, 5, 4096));

    // Q4_K: 4 simdgroups per threadgroup, one row each at k >= 2048
    try testing.expectEqual(@as(usize, 1), MetalBackend.gemvThreadgroups(.q4_k, 4, 2048));
    try testing.expectEqual(@as(usize, 2), MetalBackend.gemvThreadgroups(.q4_k, 5, 2048));
    // k = 256 is 4 units: 4 lanes per row, 8 rows per simdgroup, 32 per threadgroup
    try testing.expectEqual(@as(usize, 4), kquantLanes(256));
    try testing.expectEqual(@as(usize, 16), kquantLanes(900));
    try testing.expectEqual(@as(usize, 32), kquantLanes(2048));
    try testing.expectEqual(@as(usize, 1), MetalBackend.gemvThreadgroups(.q4_k, 32, 256));
    try testing.expectEqual(@as(usize, 256), MetalBackend.gemvThreadgroups(.q4_k, 8192, 256));

    // BF16 with NR=2
    try testing.expectEqual(@as(usize, 1), MetalBackend.gemvThreadgroups(.bf16, 1, 4096));
    try testing.expectEqual(@as(usize, 1), MetalBackend.gemvThreadgroups(.bf16, 2, 4096));
    try testing.expectEqual(@as(usize, 2), MetalBackend.gemvThreadgroups(.bf16, 3, 4096));

    // f32: 1 threadgroup per output row
    try testing.expectEqual(@as(usize, 100), MetalBackend.gemvThreadgroups(.f32, 100, 4096));
}

test "Metal tuning constants are valid" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    const testing = std.testing;

    try testing.expect(threadgroup_size > 0);
    try testing.expect(threadgroup_size <= 1024);
    try testing.expectEqual(@as(usize, 2_147_483_647), max_threadgroups_x);
    try testing.expectEqual(@as(usize, 65_535), max_threadgroups_yz);
    try testing.expect(softmax_cpu_threshold > 0);
    try testing.expect(sdpa_max_seq_len >= 1024);
    try testing.expect(sdpa_max_head_dim >= 64);

    try testing.expect(q4_0_nr > 0);
    try testing.expect(q8_0_nr > 0);
    try testing.expect(kquant_nr > 0);
    try testing.expect(q2_k_nr > 0);
    try testing.expect(q3_k_nr > 0);
    try testing.expect(bf16_nr > 0);
    try testing.expect(f16_nr > 0);

    try testing.expectEqual(@as(usize, 32), simd_width);
    try testing.expect(sdpa_threadgroup_size > 0);
    try testing.expect(sdpa_threadgroup_size <= threadgroup_size);

    try testing.expect(mlx_words_per_group_q2 > 0);
    try testing.expect(mlx_words_per_group_q4 > 0);
    try testing.expect(mlx_words_per_group_q6 > 0);
    try testing.expect(mlx_words_per_group_q8 > 0);
    try testing.expect(mxfp4_words_per_group > 0);
}

test "Metal n_pipelines count" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    try std.testing.expectEqual(@as(u32, 120), MetalBackend.n_pipelines);
}

// ── Helper to get a Metal backend or skip the test ──────────────
fn getTestBackend() !MetalBackend {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    return MetalBackend.init(std.testing.allocator) catch |err| {
        if (err == error.NoMetalDevice) return error.SkipZigTest;
        return err;
    };
}

// ── Per-function behavioral tests ─────────────────────────────────

/// Three decode steps of `deltaNet` on Metal and on CPU from the same inputs;
/// output and recurrent state must agree after every step.
fn expectDeltaNetMatchesCpu(tiled_sigmoid: bool) !void {
    var metal = try getTestBackend();
    defer metal.deinit();
    var cpu = CpuBackend{};
    const a = std.testing.allocator;
    const nk = 16;
    const nv = 32;
    const hk = 128;
    const hv = 128;
    const d_conv = 4;
    const conv_ch = 2 * nk * hk + nv * hv;
    const p = backend_mod.DeltaNetParams{
        .conv_ch = conv_ch,
        .d_conv = d_conv,
        .d_inner = nv * hv,
        .num_k_heads = nk,
        .head_k_dim = hk,
        .num_v_heads = nv,
        .head_v_dim = hv,
        .q_scale = 1.0 / @sqrt(@as(f32, hk)),
        .rms_eps = 1e-6,
        .k_head_tiled = tiled_sigmoid,
        .out_gate_sigmoid = tiled_sigmoid,
    };
    var prng = std.Random.DefaultPrng.init(7);
    const r = prng.random();
    // conv_in, z, alpha, beta, ssm_a, dt_bias, conv_w, norm_w: shared inputs.
    const conv_w = try a.alloc(f32, conv_ch * d_conv);
    defer a.free(conv_w);
    for (conv_w) |*v| v.* = r.float(f32) - 0.5;
    var ssm_a: [nv]f32 = undefined;
    var dt_bias: [nv]f32 = undefined;
    var norm_w: [hv]f32 = undefined;
    for (&ssm_a) |*v| v.* = -r.float(f32);
    for (&dt_bias) |*v| v.* = r.float(f32) - 0.5;
    for (&norm_w) |*v| v.* = r.float(f32) + 0.5;
    // Per-backend state and scratch.
    var bufs: [2]struct { conv_state: []f32, ssm: []f32, conv_out: []f32, out: []f32 } = undefined;
    for (&bufs) |*b| {
        b.conv_state = try a.alloc(f32, conv_ch * (d_conv - 1));
        @memset(b.conv_state, 0);
        b.ssm = try a.alloc(f32, nv * hv * hk);
        @memset(b.ssm, 0);
        b.conv_out = try a.alloc(f32, conv_ch);
        b.out = try a.alloc(f32, nv * hv);
    }
    defer for (&bufs) |*b| {
        a.free(b.conv_state);
        a.free(b.ssm);
        a.free(b.conv_out);
        a.free(b.out);
    };
    const src = try a.alloc(f32, conv_ch + nv * hv);
    defer a.free(src);
    const conv_in = try a.alloc(f32, conv_ch + nv * hv);
    defer a.free(conv_in);
    var src_ab: [2 * nv]f32 = undefined;
    var ab: [2 * nv]f32 = undefined;
    for (0..3) |_| {
        for (src) |*v| v.* = r.float(f32) * 2 - 1;
        for (&src_ab) |*v| v.* = r.float(f32) * 2 - 1;
        // The GPU writes the inputs whole, as the model's merged GEMVs do; z
        // rides behind conv_in and beta/alpha share one buffer. z sits pages
        // into conv_in, so it reads through its own wrapper: sync first
        // (getBufRef). Without the sync z reads stale zeros.
        @memset(conv_in, 0);
        @memset(&ab, 0);
        metal.addScaled(src.ptr, conv_in.ptr, 1.0, conv_in.len);
        metal.addScaled(&src_ab, &ab, 1.0, ab.len);
        metal.sync();
        metal.deltaNet(conv_in.ptr, bufs[0].conv_out.ptr, conv_in.ptr + conv_ch, ab[nv..].ptr, &ab, bufs[0].out.ptr, bufs[0].conv_state.ptr, bufs[0].ssm, &ssm_a, &dt_bias, conv_w.ptr, &norm_w, p);
        metal.sync();
        cpu.deltaNet(src.ptr, bufs[1].conv_out.ptr, src.ptr + conv_ch, src_ab[nv..].ptr, &src_ab, bufs[1].out.ptr, bufs[1].conv_state.ptr, bufs[1].ssm, &ssm_a, &dt_bias, conv_w.ptr, &norm_w, p);
        for (bufs[1].out, bufs[0].out) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-4);
        for (bufs[1].ssm, bufs[0].ssm) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-4);
    }
}

test "MetalBackend.addSigmoidDot matches dst += src * sigmoid(gw . x)" {
    var metal = try getTestBackend();
    defer metal.deinit();
    const a = std.heap.page_allocator;
    const n = 2048 + 5; // a partial last threadgroup
    const k = 2048;
    var prng = std.Random.DefaultPrng.init(3);
    const r = prng.random();
    const src = try a.alloc(f32, n);
    defer a.free(src);
    const dst = try a.alloc(f32, n);
    defer a.free(dst);
    const gw = try a.alloc(f32, k);
    defer a.free(gw);
    const x = try a.alloc(f32, k);
    defer a.free(x);
    for (src) |*v| v.* = r.float(f32) - 0.5;
    for (dst) |*v| v.* = r.float(f32) - 0.5;
    for (gw) |*v| v.* = (r.float(f32) - 0.5) * 0.1;
    for (x) |*v| v.* = r.float(f32) - 0.5;
    var want: [n]f32 = undefined;
    var dot: f32 = 0;
    for (gw, x) |g, xv| dot += g * xv;
    const s = 1.0 / (1.0 + @exp(-dot));
    for (&want, src, dst) |*w, sv, dv| w.* = dv + sv * s;
    metal.addSigmoidDot(src.ptr, dst.ptr, gw.ptr, x.ptr, n, k, 1);
    metal.sync();
    for (want, dst) |w, got| try std.testing.expectApproxEqAbs(w, got, 1e-5);
}

test "MetalBackend.gemmStrided multi-token GEMV matches CPU per-token GEMV" {
    var metal = try getTestBackend();
    defer metal.deinit();
    var cpu = CpuBackend{};
    const a = std.heap.page_allocator;
    const n_tok = gemm_nt_max + 1; // a full chunk and a partial one
    const n = 4 * gemm_nt_rows * kquant_nr + 3; // a partial last row group
    const k = 512 + 64; // a partial K-quant super-block
    const xs = k + 4;
    var prng = std.Random.DefaultPrng.init(5);
    const r = prng.random();
    const x = try a.alloc(f32, n_tok * xs);
    defer a.free(x);
    for (x) |*v| v.* = r.float(f32) - 0.5;
    const want = try a.alloc(f32, n_tok * n);
    defer a.free(want);
    const got = try a.alloc(f32, n_tok * n);
    defer a.free(got);
    // Scales a small fixed f16 (0.0625), so random bytes stay finite.
    const scale_lo: u8 = 0x00;
    const scale_hi: u8 = 0x2C;
    // One weight buffer for every dtype: a freed and reallocated page can be
    // served the cached Metal wrapper of its previous mapping.
    const w_all = try a.alloc(u8, backend_mod.weightBytes(.f32, n, k));
    defer a.free(w_all);
    for ([_]DType{ .q4_k, .q5_k, .q6_k, .q8_0, .f32, .bf16 }) |dt| {
        const w = w_all[0..backend_mod.weightBytes(dt, n, k)];
        r.bytes(w);
        switch (dt) {
            .q4_k, .q5_k => {
                const bb: usize = if (dt == .q4_k) 144 else 176;
                var i: usize = 0;
                while (i < w.len) : (i += bb) {
                    w[i] = scale_lo;
                    w[i + 1] = scale_hi;
                    w[i + 2] = scale_lo;
                    w[i + 3] = scale_hi;
                }
            },
            .q6_k => {
                var i: usize = 0;
                while (i < w.len) : (i += 210) {
                    w[i + 208] = scale_lo;
                    w[i + 209] = scale_hi;
                }
            },
            .q8_0 => {
                var i: usize = 0;
                while (i < w.len) : (i += 34) {
                    w[i] = scale_lo;
                    w[i + 1] = scale_hi;
                }
            },
            .f32 => for (std.mem.bytesAsSlice(f32, w)) |*v| {
                v.* = r.float(f32) - 0.5;
            },
            .bf16 => for (std.mem.bytesAsSlice(u16, w)) |*v| {
                v.* = @truncate(@as(u32, @bitCast(r.float(f32) - 0.5)) >> 16);
            },
            else => unreachable,
        }
        const td = TensorData{ .data = w.ptr, .dtype = dt };
        for (0..n_tok) |t| cpu.gemv(x.ptr + t * xs, td, want.ptr + t * n, n, k);
        @memset(got, std.math.nan(f32));
        metal.gemmStrided(x.ptr, xs, td, got.ptr, n_tok, n, k);
        metal.sync();
        for (want, got) |wv, gv| try std.testing.expectApproxEqAbs(wv, gv, 1e-3 * @max(1.0, @abs(wv)));
    }
}

test "MetalBackend batched MoE (moeRoute, gemvExperts, moeWeightedSum) matches a CPU expert loop" {
    var metal = try getTestBackend();
    defer metal.deinit();
    var cpu = CpuBackend{};
    const a = std.testing.allocator;
    const n_exp = 16;
    const top_k = 4;
    const e = 512; // input width, whole IQ2_XXS super-blocks
    const ff = 64; // expert rows
    const bpb = backend_mod.iq2_xxs_block_bytes;
    const stride = ff * (e / quant_super_block_elems) * bpb;
    const w = try a.alloc(u8, n_exp * stride);
    defer a.free(w);
    var prng = std.Random.DefaultPrng.init(11);
    const r = prng.random();
    r.bytes(w);
    // Pin every block's f16 scale finite (0x2100 ~ 0.0098).
    var off: usize = 0;
    while (off < w.len) : (off += bpb) {
        w[off] = 0x00;
        w[off + 1] = 0x21;
    }
    var x: [e]f32 = undefined;
    for (&x) |*v| v.* = r.float(f32) * 2 - 1;
    var logits: [n_exp]f32 = undefined;
    for (&logits) |*v| v.* = r.float(f32) * 4 - 2;

    // CPU reference: softmax top-k, renormalized, weighted expert sum.
    var p: [n_exp]f32 = undefined;
    const mx = std.mem.max(f32, &logits);
    var tot: f32 = 0;
    for (&p, logits) |*pi, l| {
        pi.* = @exp(l - mx);
        tot += pi.*;
    }
    var top_ids: [top_k]usize = undefined;
    var top_p: [top_k]f32 = undefined;
    math_ops.topKExperts(&p, top_k, &top_ids, &top_p);
    var sel: f32 = 0;
    for (top_p) |v| sel += v;
    var want: [ff]f32 = @splat(0);
    for (top_ids, top_p) |ei, pv| {
        var yo: [ff]f32 = undefined;
        cpu.gemv(&x, .{ .data = w.ptr + ei * stride, .dtype = .iq2_xxs }, &yo, ff, e);
        for (&want, yo) |*o, v| o.* += v * (pv / sel);
    }

    var ids: [top_k]u32 = undefined;
    var weights: [top_k]f32 = undefined;
    var ys: [top_k * ff]f32 = undefined;
    var got: [ff]f32 = undefined;
    metal.moeRoute(&logits, &ids, &weights, n_exp, top_k, 1);
    metal.gemvExperts(&x, 0, 1, .{ .data = w.ptr, .dtype = .iq2_xxs }, n_exp, stride, &ids, top_k, &ys, ff, e);
    metal.moeWeightedSum(&ys, &weights, &got, ff, top_k, 1);
    metal.sync();
    // topKExperts does not order its picks; compare the selected set.
    for (top_ids) |want_id| try std.testing.expect(std.mem.findScalar(u32, &ids, @intCast(want_id)) != null);
    for (want, got) |wv, gv| try std.testing.expectApproxEqAbs(wv, gv, 1e-4);
}

test "MetalBackend gemvExperts with repeated experts matches CPU per slot" {
    var metal = try getTestBackend();
    defer metal.deinit();
    var cpu = CpuBackend{};
    const a = std.testing.allocator;
    const n_exp = 4;
    const e = 512;
    const ff = 24; // not a multiple of iq_codebook_nr
    const x_group = 2;
    // Expert 1 fills 11 slots: more than one 8-slot group.
    var ids = [_]u32{ 1, 3, 1, 1, 0, 1, 1, 3, 1, 1, 1, 2, 1, 1, 1 };
    const n_slots = ids.len;
    const n_x = (n_slots + x_group - 1) / x_group;
    var prng = std.Random.DefaultPrng.init(23);
    const r = prng.random();
    var xs: [n_x * e]f32 = undefined;
    for (&xs) |*v| v.* = r.float(f32) * 2 - 1;
    const Case = struct { dtype: DType, bpb: usize };
    const cases = [_]Case{
        .{ .dtype = .iq2_xxs, .bpb = backend_mod.iq2_xxs_block_bytes },
        .{ .dtype = .iq2_xs, .bpb = backend_mod.iq2_xs_block_bytes },
        .{ .dtype = .iq2_s, .bpb = backend_mod.iq2_s_block_bytes },
        .{ .dtype = .iq3_xxs, .bpb = backend_mod.iq3_xxs_block_bytes },
    };
    // One buffer for every case: a freed and remapped allocation at the same
    // address would reuse a cached no-copy wrapper of the old pages.
    const max_bpb = backend_mod.iq3_xxs_block_bytes;
    const w_all = try a.alloc(u8, n_exp * ff * (e / quant_super_block_elems) * max_bpb);
    defer a.free(w_all);
    for (cases) |c| {
        const stride = ff * (e / quant_super_block_elems) * c.bpb;
        const w = w_all[0 .. n_exp * stride];
        r.bytes(w);
        // Pin every block's leading f16 scale finite (0x2100 ~ 0.0098).
        var off: usize = 0;
        while (off < w.len) : (off += c.bpb) {
            w[off] = 0x00;
            w[off + 1] = 0x21;
        }
        var got: [n_slots * ff]f32 = undefined;
        metal.gemvExperts(&xs, e, x_group, .{ .data = w.ptr, .dtype = c.dtype }, n_exp, stride, &ids, n_slots, &got, ff, e);
        metal.sync();
        for (ids, 0..) |id, s| {
            var want: [ff]f32 = undefined;
            cpu.gemv(xs[(s / x_group) * e ..].ptr, .{ .data = w.ptr + id * stride, .dtype = c.dtype }, &want, ff, e);
            for (want, got[s * ff ..][0..ff]) |wv, gv| try std.testing.expectApproxEqAbs(wv, gv, 1e-3);
        }
    }
}

test "MetalBackend.deltaNet matches CPU (grouped heads, SiLU gate)" {
    try expectDeltaNetMatchesCpu(false);
}

test "MetalBackend.deltaNet matches CPU (tiled heads, sigmoid gate)" {
    try expectDeltaNetMatchesCpu(true);
}

test "MetalBackend.deviceName" {
    var be = try getTestBackend();
    defer be.deinit();
    const name = be.deviceName();
    // Device name should be non-empty on any Mac with Metal
    try std.testing.expect(name.len > 0);
}

test "MetalBackend.backendInfo" {
    var be = try getTestBackend();
    defer be.deinit();
    const info = be.backendInfo();
    try std.testing.expectEqualStrings("Metal", info.name);
    try std.testing.expect(info.total_mem > 0);
    try std.testing.expect(info.is_uma);
    try std.testing.expectEqual(MetalBackend.n_pipelines, info.n_gpu_kernels);
    try std.testing.expectEqualStrings("MSL", info.kernel_type);
    try std.testing.expect(info.device_name.len > 0);
}

test "MetalBackend.allocKvSlice and freeKvSlice" {
    var be = try getTestBackend();
    defer be.deinit();
    const slice = try be.allocKvSlice(std.testing.allocator, 4096);
    // Slice should be zeroed
    for (slice) |b| try std.testing.expectEqual(@as(u8, 0), b);
    // Should be page-aligned
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(slice.ptr) % std.heap.page_size_min);
    be.freeKvSlice(std.testing.allocator, slice);
}

test "MetalBackend.freeKvSlice empty" {
    var be = try getTestBackend();
    defer be.deinit();
    // Freeing an empty slice should be a no-op
    const empty: []u8 = &.{};
    be.freeKvSlice(std.testing.allocator, empty);
}

test "MetalBackend.gelu" {
    var be = try getTestBackend();
    defer be.deinit();
    var input = [_]f32{ 0.0, 1.0, -1.0, 2.0 };
    var output: [4]f32 = undefined;
    be.gelu(&input, &output, 4);
    be.sync();
    // GELU(0) = 0
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), output[0], 0.001);
    // GELU(1) ~ 0.8412
    try std.testing.expectApproxEqAbs(@as(f32, 0.8412), output[1], 0.01);
    // GELU(-1) ~ -0.1588
    try std.testing.expectApproxEqAbs(@as(f32, -0.1588), output[2], 0.01);
    // GELU(2) ~ 1.9545
    try std.testing.expectApproxEqAbs(@as(f32, 1.9545), output[3], 0.01);
}

test "MetalBackend.siluMul" {
    var be = try getTestBackend();
    defer be.deinit();
    var a = [_]f32{ 0.0, 1.0, -1.0, 2.0 };
    var b = [_]f32{ 1.0, 2.0, 3.0, 0.5 };
    var out: [4]f32 = undefined;
    be.siluMul(&a, &b, &out, 4);
    be.sync();
    // siluMul(a,b) = silu(a) * b
    // silu(0)*1 = 0, silu(1)*2 ~ 1.4623, silu(-1)*3 ~ -0.8068, silu(2)*0.5 ~ 0.8808
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), out[0], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 1.4623), out[1], 0.02);
    try std.testing.expectApproxEqAbs(@as(f32, -0.8068), out[2], 0.02);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8808), out[3], 0.02);
}

test "MetalBackend.geluMul" {
    var be = try getTestBackend();
    defer be.deinit();
    var a = [_]f32{ 0.0, 1.0, -1.0, 2.0 };
    var b = [_]f32{ 1.0, 2.0, 3.0, 0.5 };
    var out: [4]f32 = undefined;
    be.geluMul(&a, &b, &out, 4);
    be.sync();
    // geluMul(a,b) = gelu(a) * b
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), out[0], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 1.6824), out[1], 0.02);
    try std.testing.expectApproxEqAbs(@as(f32, -0.4763), out[2], 0.02);
    try std.testing.expectApproxEqAbs(@as(f32, 0.9773), out[3], 0.02);
}

test "MetalBackend.mul" {
    var be = try getTestBackend();
    defer be.deinit();
    var a = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var b = [_]f32{ 5.0, 6.0, 7.0, 8.0 };
    var out: [4]f32 = undefined;
    be.mul(&a, &b, &out, 4);
    be.sync();
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), out[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 12.0), out[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 21.0), out[2], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 32.0), out[3], 1e-4);
}

test "MetalBackend.addScaled" {
    var be = try getTestBackend();
    defer be.deinit();
    var src = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var dst = [_]f32{ 10.0, 20.0, 30.0, 40.0 };
    be.addScaled(&src, &dst, 0.5, 4);
    be.sync();
    // dst[i] += src[i] * 0.5
    try std.testing.expectApproxEqAbs(@as(f32, 10.5), dst[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 21.0), dst[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 31.5), dst[2], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 42.0), dst[3], 1e-4);
}

test "MetalBackend.softmax" {
    var be = try getTestBackend();
    defer be.deinit();
    // Use n >= softmax_cpu_threshold (128) to exercise GPU path
    var data: [256]f32 = undefined;
    for (0..256) |i| data[i] = @as(f32, @floatFromInt(i)) * 0.01 - 1.28;
    be.softmax(&data, 256);
    be.sync();
    // Softmax outputs should sum to 1.0
    var sum: f32 = 0;
    for (data) |v| sum += v;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-3);
    // All values should be >= 0
    for (data) |v| try std.testing.expect(v >= 0.0);
}

test "MetalBackend.softmax small n CPU fallback" {
    var be = try getTestBackend();
    defer be.deinit();
    // n < softmax_cpu_threshold (128) triggers CPU fallback
    var data = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    be.softmax(&data, 4);
    be.sync();
    var sum: f32 = 0;
    for (data) |v| sum += v;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-4);
    // Largest input (4.0) should have largest probability
    try std.testing.expect(data[3] > data[2]);
    try std.testing.expect(data[2] > data[1]);
    try std.testing.expect(data[1] > data[0]);
}

test "MetalBackend.rope" {
    var be = try getTestBackend();
    defer be.deinit();
    // 2 heads, head_dim=4, rope_dim=4, pos=0 => no rotation (cos(0)=1, sin(0)=0)
    var x = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var expected: [8]f32 = undefined;
    @memcpy(&expected, &x);
    be.rope(&x, 0, 2, 4, 4, 10000.0);
    be.sync();
    // At pos=0, cos(0)=1 and sin(0)=0, so values unchanged
    for (0..8) |i| {
        try std.testing.expectApproxEqAbs(expected[i], x[i], 1e-4);
    }
}

test "MetalBackend.rope nonzero position" {
    var be = try getTestBackend();
    defer be.deinit();
    // Use larger buffer so Metal buffer wrapping succeeds reliably.
    // 4 heads, head_dim=32, rope_dim=32, pos=1 => rotation applied.
    const nh = 4;
    const hd = 32;
    var x: [nh * hd]f32 = undefined;
    for (0..x.len) |i| x[i] = 1.0;
    var orig: [nh * hd]f32 = undefined;
    @memcpy(&orig, &x);
    be.rope(&x, 1, nh, hd, hd, 10000.0);
    be.sync();
    // At pos=1, rotation is applied. Values should change from the original.
    var changed: usize = 0;
    for (0..x.len) |i| {
        if (@abs(x[i] - orig[i]) > 1e-6) changed += 1;
    }
    // Most elements should be rotated (all pairs where angle is non-zero)
    try std.testing.expect(changed > 0);
}

test "MetalBackend.l2Norm" {
    var be = try getTestBackend();
    defer be.deinit();
    var x = [_]f32{ 3.0, 4.0, 0.0, 0.0 };
    be.l2Norm(&x, 4, 1e-6);
    be.sync();
    // L2 norm of [3,4,0,0] = 5, so normalized = [0.6, 0.8, 0, 0]
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), x[0], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), x[1], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), x[2], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), x[3], 1e-3);
}

test "MetalBackend.addRmsNorm" {
    var be = try getTestBackend();
    defer be.deinit();
    var a = [_]f32{ 0.5, 1.0, 1.5, 2.0 };
    var b = [_]f32{ 0.5, 1.0, 1.5, 2.0 };
    var weight = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    var output: [4]f32 = undefined;
    // a[i] += b[i] => a = [1, 2, 3, 4], then rmsNorm(a, weight)
    be.addRmsNorm(&a, &b, &weight, &output, 4, 1e-6);
    be.sync();
    // After add: a = [1, 2, 3, 4]. RMS = sqrt(30/4) ~ 2.7386
    // output[i] = a[i] * weight[i] / RMS = a[i] / 2.7386
    try std.testing.expectApproxEqAbs(@as(f32, 0.3651), output[0], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 0.7303), output[1], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0954), output[2], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 1.4606), output[3], 0.01);
}

test "MetalBackend.rmsNormMulti" {
    var be = try getTestBackend();
    defer be.deinit();
    // 2 heads, head_dim=4. Apply rmsNorm per head in-place.
    var data = [_]f32{ 1.0, 2.0, 3.0, 4.0, 2.0, 2.0, 2.0, 2.0 };
    var weight = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    be.rmsNormMulti(&data, &weight, 2, 4, 1e-6);
    be.sync();
    // Head 0: [1,2,3,4], RMS=sqrt(30/4)~2.7386
    try std.testing.expectApproxEqAbs(@as(f32, 0.3651), data[0], 0.01);
    // Head 1: [2,2,2,2], RMS=2.0, normalized=[1,1,1,1]
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), data[4], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), data[5], 0.01);
}

test "MetalBackend.sigmoidMul" {
    var be = try getTestBackend();
    defer be.deinit();
    var data = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var gate = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    be.sigmoidMul(&data, &gate, 4);
    be.sync();
    // sigmoid(0) = 0.5, so data[i] *= 0.5
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), data[0], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), data[1], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), data[2], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), data[3], 0.01);
}

test "MetalBackend.deinterleave" {
    var be = try getTestBackend();
    defer be.deinit();
    // 2 pairs, stride=2: input = [a0, a1, b0, b1, a2, a3, b2, b3]
    var input = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var out_a: [4]f32 = undefined;
    var out_b: [4]f32 = undefined;
    be.deinterleave(&input, &out_a, &out_b, 2, 2);
    be.sync();
    // out_a = [1, 2, 5, 6], out_b = [3, 4, 7, 8]
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), out_a[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), out_a[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), out_a[2], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), out_a[3], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), out_b[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), out_b[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 7.0), out_b[2], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), out_b[3], 1e-4);
}

test "MetalBackend.splitQGate" {
    var be = try getTestBackend();
    defer be.deinit();
    // 2 heads, head_dim=2. Input: [Q0, Q1, G0, G1, Q2, Q3, G2, G3]
    var qg = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var q_out: [4]f32 = undefined;
    var g_out: [4]f32 = undefined;
    be.splitQGate(&qg, &q_out, &g_out, 2, 2);
    be.sync();
    // q_out = [1, 2, 5, 6], g_out = [3, 4, 7, 8]
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), q_out[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), q_out[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), q_out[2], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), q_out[3], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), g_out[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), g_out[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 7.0), g_out[2], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), g_out[3], 1e-4);
}

test "MetalBackend.gemv f32" {
    var be = try getTestBackend();
    defer be.deinit();
    // 2x4 matrix: W = [[1,0,0,0],[0,1,0,0]], x = [3,7,0,0]
    // y = W @ x = [3, 7]
    var w = [_]f32{ 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0 };
    var x = [_]f32{ 3.0, 7.0, 0.0, 0.0 };
    var y: [2]f32 = undefined;
    const td = TensorData{ .data = @ptrCast(&w), .dtype = .f32 };
    be.gemv(&x, td, &y, 2, 4);
    be.sync();
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), y[0], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 7.0), y[1], 1e-3);
}

test "MetalBackend.embLookup" {
    var be = try getTestBackend();
    defer be.deinit();
    // 3-token vocabulary, dim=4
    var table_data = [_]f32{
        1.0, 2.0, 3.0, 4.0, // token 0
        5.0, 6.0, 7.0, 8.0, // token 1
        9.0, 10.0, 11.0, 12.0, // token 2
    };
    const td = TensorData{ .data = @ptrCast(&table_data), .dtype = .f32 };
    var output: [4]f32 = undefined;
    be.embLookup(td, 1, &output, 4);
    // embLookup does CPU fallback (with sync), no extra sync needed
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), output[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), output[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 7.0), output[2], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), output[3], 1e-4);
}

test "MetalBackend.gemvT" {
    var be = try getTestBackend();
    defer be.deinit();
    // gemvT needs Q8_0 weights. Use compile-time signature check.
    comptime {
        const F = @TypeOf(MetalBackend.gemvT);
        const info = @typeInfo(F);
        // gemvT takes self + 5 params = 6 total
        try std.testing.expectEqual(6, info.@"fn".param_types.len);
    }
}

test "MetalBackend.beginBatch and endBatch" {
    var be = try getTestBackend();
    defer be.deinit();
    try std.testing.expect(!be.batch_mode);
    be.beginBatch();
    try std.testing.expect(be.batch_mode);
    // Dispatch something in batch mode
    var a = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var b = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    var out: [4]f32 = undefined;
    be.add(&a, &b, &out, 4);
    be.endBatch();
    try std.testing.expect(!be.batch_mode);
    be.sync();
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), out[0], 1e-4);
}

test "MetalBackend.sync" {
    var be = try getTestBackend();
    defer be.deinit();
    // sync() should be safe to call even with no pending work
    be.sync();
    be.sync(); // double sync
}

test "MetalBackend.resetCounters" {
    var be = try getTestBackend();
    defer be.deinit();
    be.resetCounters();
    try std.testing.expect(be.profile_counters);
    try std.testing.expectEqual(@as(u32, 0), be.dispatch_count);
    try std.testing.expectEqual(@as(u32, 0), be.barrier_count);
    try std.testing.expectEqual(@as(u32, 0), be.sync_count);
    // Do some work, counters should increment
    var a = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var out: [4]f32 = undefined;
    be.silu(&a, &out, 4);
    be.sync();
    try std.testing.expect(be.dispatch_count > 0);
    try std.testing.expect(be.sync_count > 0);
}

test "MetalBackend.rmsNormBatched" {
    var be = try getTestBackend();
    defer be.deinit();
    // 2 tokens, dim=4, same weight
    var input = [_]f32{ 1.0, 2.0, 3.0, 4.0, 2.0, 2.0, 2.0, 2.0 };
    var weight = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    var output: [8]f32 = undefined;
    be.rmsNormBatched(&input, &weight, &output, 2, 4, 1e-6);
    be.sync();
    // Token 0: [1,2,3,4], RMS=sqrt(30/4)~2.7386, output[0]=1/2.7386~0.3651
    try std.testing.expectApproxEqAbs(@as(f32, 0.3651), output[0], 0.01);
    // Token 1: [2,2,2,2], RMS=2.0, output[4]=2/2=1.0
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), output[4], 0.01);
}

test "MetalBackend.ropeBatched" {
    var be = try getTestBackend();
    defer be.deinit();
    // 2 tokens at positions 0,0 -> no rotation
    var x = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var positions = [_]u32{ 0, 0 };
    var expected: [8]f32 = undefined;
    @memcpy(&expected, &x);
    be.ropeBatched(&x, &positions, 2, 1, 4, 4, 10000.0);
    be.sync();
    // pos=0 means cos(0)=1 sin(0)=0, no change
    for (0..8) |i| {
        try std.testing.expectApproxEqAbs(expected[i], x[i], 1e-4);
    }
}

test "MetalBackend.gemm f32" {
    var be = try getTestBackend();
    defer be.deinit();
    // GEMM: Y[2x2] = X[2x4] @ W[2x4]^T
    // X = [[1,0,0,0],[0,1,0,0]], W = [[1,2,3,4],[5,6,7,8]]
    // Y = X @ W^T = [[1,5],[2,6]]
    var x = [_]f32{ 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0 };
    var w = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var y: [4]f32 = undefined;
    const td = TensorData{ .data = @ptrCast(&w), .dtype = .f32 };
    be.gemm(&x, td, &y, 2, 2, 4);
    be.sync();
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), y[0], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), y[1], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), y[2], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), y[3], 0.01);
}

test "MetalBackend.gemm single token falls back to gemv" {
    var be = try getTestBackend();
    defer be.deinit();
    // n_tok=1 => gemm falls through to gemv
    var x = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    var w = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    var y: [2]f32 = undefined;
    const td = TensorData{ .data = @ptrCast(&w), .dtype = .f32 };
    be.gemm(&x, td, &y, 1, 2, 4);
    be.sync();
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), y[0], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), y[1], 0.01);
}

test "MetalBackend.gemvMulti single op" {
    var be = try getTestBackend();
    defer be.deinit();
    var w = [_]f32{ 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0 };
    var x = [_]f32{ 3.0, 7.0, 0.0, 0.0 };
    var y: [2]f32 = undefined;
    const td = TensorData{ .data = @ptrCast(&w), .dtype = .f32 };
    var ops = [_]backend_mod.GemvOp{.{ .w = td, .y = &y, .n = 2 }};
    be.gemvMulti(&x, &ops, 4);
    be.sync();
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), y[0], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 7.0), y[1], 1e-3);
}

test "MetalBackend.gemvMulti empty ops" {
    var be = try getTestBackend();
    defer be.deinit();
    var x = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var ops: [0]backend_mod.GemvOp = .{};
    // Should be a no-op
    be.gemvMulti(&x, &ops, 4);
    be.sync();
}

test "MetalBackend.sdpa f32 basic" {
    var be = try getTestBackend();
    defer be.deinit();
    // 1 head, head_dim=4, seq_len=0 (will become 1 after append)
    const nh: usize = 1;
    const nkv: usize = 1;
    const hd: usize = 4;
    const kvd = nkv * hd;
    const seq_len: usize = 0;

    var q = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    var k_new = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    var v_new = [_]f32{ 0.0, 1.0, 0.0, 0.0 };
    var output: [4]f32 = undefined;

    // Allocate KV cache for 1 position
    var keys_mem: [kvd]f32 = @splat(0);
    var vals_mem: [kvd]f32 = @splat(0);
    const keys_bytes = std.mem.sliceAsBytes(&keys_mem);
    const vals_bytes = std.mem.sliceAsBytes(&vals_mem);

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    be.sdpa(&q, keys_bytes, vals_bytes, &k_new, &v_new, &output, nh, nkv, hd, seq_len, scale, .f32, .f32);
    be.sync();

    // Single KV entry => attention weight = 1.0 => output = v_new
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), output[0], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), output[1], 0.01);
}

test "MetalBackend.sdpaWithStats" {
    var be = try getTestBackend();
    defer be.deinit();
    const nh: usize = 1;
    const nkv: usize = 1;
    const hd: usize = 4;
    const kvd = nkv * hd;

    var q = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    var k_new = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    var v_new = [_]f32{ 0.5, 0.5, 0.0, 0.0 };
    var output: [4]f32 = undefined;
    var head_max: [1]f32 = undefined;
    var head_sum: [1]f32 = undefined;

    var keys_mem: [kvd]f32 = @splat(0);
    var vals_mem: [kvd]f32 = @splat(0);
    const keys_bytes = std.mem.sliceAsBytes(&keys_mem);
    const vals_bytes = std.mem.sliceAsBytes(&vals_mem);

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    be.sdpaWithStats(&q, keys_bytes, vals_bytes, &k_new, &v_new, &output, &head_max, &head_sum, nh, nkv, hd, 0, scale, .f32, .f32);
    be.sync();

    // Real softmax stats, not the identity this used to assert. One
    // position, q·k = 1 and scale = 1/sqrt(4), so the only score is 0.5 and
    // it is therefore the running max; the denominator is exp(0.5 - 0.5).
    //
    // The identity (max=0, sum=1) is not "no stats": `splitSdpaMerge`
    // weights each partial by them, so reporting it silently reweights the
    // merge. That is why split attention over mixed KV tiers used to skip
    // the merge entirely.
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), head_max[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), head_sum[0], 1e-6);
}

test "MetalBackend.gemvMxfp4St signature" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    comptime {
        const F = @TypeOf(MetalBackend.gemvMxfp4St);
        const info = @typeInfo(F);
        // self + x + weight + scale + y + n + k + gs + sf = 9 params
        try std.testing.expectEqual(9, info.@"fn".param_types.len);
    }
}

test "MetalBackend.gemvGptq signature" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    comptime {
        const F = @TypeOf(MetalBackend.gemvGptq);
        const info = @typeInfo(F);
        // self + x + qweight + scales + qzeros + y + n + k + group_size = 9 params
        try std.testing.expectEqual(9, info.@"fn".param_types.len);
    }
}

test "MetalBackend.gemvHqq signature" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    comptime {
        _ = &MetalBackend.gemvHqq;
        const F = @TypeOf(MetalBackend.gemvHqq);
        const info = @typeInfo(F);
        // self + x + w_q + scale + zero + y + n + k + group_size = 9 params
        try std.testing.expectEqual(9, info.@"fn".param_types.len);
    }
}

test "MetalBackend.gemvAwq signature" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    comptime {
        const F = @TypeOf(MetalBackend.gemvAwq);
        const info = @typeInfo(F);
        // self + x + qweight + scales + qzeros + y + n + k + group_size = 9 params
        try std.testing.expectEqual(9, info.@"fn".param_types.len);
    }
}

test "MetalBackend.fusedFfnGateUpSiluQ8 signature" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    comptime {
        const F = @TypeOf(MetalBackend.fusedFfnGateUpSiluQ8);
        const info = @typeInfo(F);
        // self + x + w_gate + w_up + ff_out + n_ff + n_embd = 7 params
        try std.testing.expectEqual(7, info.@"fn".param_types.len);
    }
}

test "MetalBackend.fusedFfnGateUpSiluQ4K signature" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    comptime {
        const F = @TypeOf(MetalBackend.fusedFfnGateUpSiluQ4K);
        const info = @typeInfo(F);
        try std.testing.expectEqual(7, info.@"fn".param_types.len);
    }
}

test "MetalBackend.fusedFfnGateUpSiluQ40 signature" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    comptime {
        const F = @TypeOf(MetalBackend.fusedFfnGateUpSiluQ40);
        const info = @typeInfo(F);
        try std.testing.expectEqual(7, info.@"fn".param_types.len);
    }
}

test "MetalBackend.fusedFfnGateUpGeluQ8 signature" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    comptime {
        const F = @TypeOf(MetalBackend.fusedFfnGateUpGeluQ8);
        const info = @typeInfo(F);
        try std.testing.expectEqual(7, info.@"fn".param_types.len);
    }
}

test "MetalBackend.fusedFfnGateUpGeluQ4K signature" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    comptime {
        const F = @TypeOf(MetalBackend.fusedFfnGateUpGeluQ4K);
        const info = @typeInfo(F);
        try std.testing.expectEqual(7, info.@"fn".param_types.len);
    }
}

test "MetalBackend.fusedFfnGateUpGeluQ40 signature" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    comptime {
        const F = @TypeOf(MetalBackend.fusedFfnGateUpGeluQ40);
        const info = @typeInfo(F);
        try std.testing.expectEqual(7, info.@"fn".param_types.len);
    }
}

test "MetalBackend.fusedFfnGateUpSiluQ6K signature" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    comptime {
        const F = @TypeOf(MetalBackend.fusedFfnGateUpSiluQ6K);
        const info = @typeInfo(F);
        try std.testing.expectEqual(7, info.@"fn".param_types.len);
    }
}

test "MetalBackend.fusedFfnGateUpGeluQ6K signature" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    comptime {
        const F = @TypeOf(MetalBackend.fusedFfnGateUpGeluQ6K);
        const info = @typeInfo(F);
        try std.testing.expectEqual(7, info.@"fn".param_types.len);
    }
}

test "MetalBackend.fusedFfnGateUpSiluQ5K signature" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    comptime {
        const F = @TypeOf(MetalBackend.fusedFfnGateUpSiluQ5K);
        const info = @typeInfo(F);
        try std.testing.expectEqual(7, info.@"fn".param_types.len);
    }
}

test "MetalBackend.fusedFfnGateUpGeluQ5K signature" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    comptime {
        const F = @TypeOf(MetalBackend.fusedFfnGateUpGeluQ5K);
        const info = @typeInfo(F);
        try std.testing.expectEqual(7, info.@"fn".param_types.len);
    }
}

test "MetalBackend.fusedFfnGateUpSiluMlxQ4 signature" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    comptime {
        const F = @TypeOf(MetalBackend.fusedFfnGateUpSiluMlxQ4);
        const info = @typeInfo(F);
        // self + x + gate_w/s/b + up_w/s/b + ff_out + n_ff + n_embd = 11 params
        try std.testing.expectEqual(11, info.@"fn".param_types.len);
    }
}

test "MetalBackend.dispatchMegakernelQwen35Q8 signature" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    comptime {
        const F = @TypeOf(MetalBackend.dispatchMegakernelQwen35Q8);
        const info = @typeInfo(F);
        // self + 8 buffer pairs (ptr+size) + params + params_size + n_tgs = 18 params
        try std.testing.expectEqual(18, info.@"fn".param_types.len);
    }
}

test "MetalBackend.dispatchMegakernelGemmaQ4K signature" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    comptime {
        const F = @TypeOf(MetalBackend.dispatchMegakernelGemmaQ4K);
        const info = @typeInfo(F);
        try std.testing.expectEqual(18, info.@"fn".param_types.len);
    }
}

test "MetalBackend.dispatchMegakernelQwen35Q4K signature" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    comptime {
        const F = @TypeOf(MetalBackend.dispatchMegakernelQwen35Q4K);
        const info = @typeInfo(F);
        try std.testing.expectEqual(18, info.@"fn".param_types.len);
    }
}

test "MetalBackend.dispatchMegakernelAuto signature" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    comptime {
        const F = @TypeOf(MetalBackend.dispatchMegakernelAuto);
        const info = @typeInfo(F);
        try std.testing.expectEqual(18, info.@"fn".param_types.len);
    }
}

test "MetalBackend.compileComposedMegakernel signature" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    comptime {
        const F = @TypeOf(MetalBackend.compileComposedMegakernel);
        const info = @typeInfo(F);
        // self + composed_msl = 2 params
        try std.testing.expectEqual(2, info.@"fn".param_types.len);
    }
}

test "MetalBackend.batch mode affects barrier counts" {
    var be = try getTestBackend();
    defer be.deinit();
    be.resetCounters();
    // Without batch: each op gets a barrier
    var a = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var b = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    var out1: [4]f32 = undefined;
    var out2: [4]f32 = undefined;
    be.add(&a, &b, &out1, 4);
    be.add(&a, &b, &out2, 4);
    be.sync();
    const barriers_no_batch = be.barrier_count;

    be.resetCounters();
    // With batch: barriers suppressed
    be.beginBatch();
    be.add(&a, &b, &out1, 4);
    be.add(&a, &b, &out2, 4);
    be.endBatch();
    be.sync();
    const barriers_with_batch = be.barrier_count;

    // batch mode should have fewer barriers (endBatch adds one explicit barrier)
    try std.testing.expect(barriers_with_batch < barriers_no_batch);
}

test "MetalBackend.profile counters track dispatches" {
    var be = try getTestBackend();
    defer be.deinit();
    be.resetCounters();
    var a = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var out: [4]f32 = undefined;
    be.silu(&a, &out, 4);
    be.mul(&a, &a, &out, 4);
    be.sync();
    // Should have at least 2 dispatches (silu + mul)
    try std.testing.expect(be.dispatch_count >= 2);
    try std.testing.expectEqual(@as(u32, 1), be.sync_count);
}

test "fuzz: all metal functions" {
    // Metal is a GPU backend, comptime verification that all pub functions
    // exist in MetalBackend. Uses @hasDecl to avoid forcing function body
    // resolution (some functions like compileComposedMegakernel use runtime
    // concatenation that cannot be evaluated at comptime).
    comptime {
        const decls = [_][]const u8{
            // Init / deinit
            "init",                       "deinit",
            // Info
            "deviceName",                 "backendInfo",
            "n_pipelines",
            // KV cache
                           "allocKvSlice",
            "freeKvSlice",
            // GEMV variants
                           "gemv",
            "gemvNvfp4St",                "gemvMlxQ",
            "gemvMxfp4St",                "gemvGptq",
            "gemvAwq",                    "gemvHqq",
            "gemvMulti",                  "gemvT",
            // Norms
            "rmsNorm",                    "addRmsNorm",
            "rmsNormMulti",               "rmsNormBatched",
            "l2Norm",
            // Activations
                                "silu",
            "gelu",                       "siluMul",
            "geluMul",                    "sigmoidMul",
            // Fused FFN (SiLU)
            "fusedFfnGateUpSiluQ8",       "fusedFfnGateUpSiluQ4K",
            "fusedFfnGateUpSiluQ40",      "fusedFfnGateUpSiluMlxQ4",
            "fusedFfnGateUpSiluQ6K",      "fusedFfnGateUpSiluQ5K",
            // Fused FFN (GELU)
            "fusedFfnGateUpGeluQ8",       "fusedFfnGateUpGeluQ4K",
            "fusedFfnGateUpGeluQ40",      "fusedFfnGateUpGeluQ6K",
            "fusedFfnGateUpGeluQ5K",
            // Megakernels
                 "dispatchMegakernelQwen35Q8",
            "dispatchMegakernelGemmaQ4K", "dispatchMegakernelQwen35Q4K",
            "compileComposedMegakernel",  "dispatchMegakernelAuto",
            // Elementwise
            "add",                        "mul",
            "addScaled",
            // Interleave / split
                             "deinterleave",
            "splitQGate",
            // Softmax
                            "softmax",
            // RoPE
            "rope",                       "ropeBatched",
            // Embedding
            "embLookup",
            // GEMM
                             "gemm",
            // SDPA
            "sdpa",                       "sdpaPaged",
            "sdpaWithStats",              "sdpaTree",
            "sdpaPrefill",
            // Batch / sync
                           "beginBatch",
            "endBatch",                   "sync",
            "resetCounters",
            // SSM
                         "deltaNet",
            "ds4SdpaTurboHd512",
        };
        for (decls) |name| {
            if (!@hasDecl(MetalBackend, name))
                @compileError("missing pub decl: " ++ name);
        }
    }

    // Runtime fuzz body, exercises GPU ops if Metal device is available
    try std.testing.fuzz(.{}, struct {
        fn f(_: @TypeOf(.{}), smith: *std.testing.Smith) !void {
            const allocator = std.testing.allocator;
            var be = MetalBackend.init(allocator) catch |err| {
                if (err == error.NoMetalDevice) return;
                return err;
            };
            defer be.deinit();

            // Random f32 buffers
            var a: [4]f32 = undefined;
            var b: [4]f32 = undefined;
            var out: [4]f32 = undefined;
            for (&a, 0..) |*v, i| v.* = smith.valueWithHash(f32, @truncate(i));
            for (&b, 0..) |*v, i| v.* = smith.valueWithHash(f32, @truncate(i +% 4));

            // silu
            be.silu(&a, &out, 4);
            be.sync();

            // gelu
            be.gelu(&a, &out, 4);
            be.sync();

            // add
            be.add(&a, &b, &out, 4);
            be.sync();

            // mul
            be.mul(&a, &b, &out, 4);
            be.sync();

            // siluMul
            be.siluMul(&a, &b, &out, 4);
            be.sync();

            // geluMul
            be.geluMul(&a, &b, &out, 4);
            be.sync();

            // addScaled
            const scale = smith.valueWithHash(f32, 99);
            be.addScaled(&a, &out, scale, 4);
            be.sync();

            // sigmoidMul
            be.sigmoidMul(&out, &a, 4);
            be.sync();

            // rmsNorm
            var weight = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
            be.rmsNorm(&a, &weight, &out, 4, 1e-6);
            be.sync();

            // addRmsNorm
            var a2 = a;
            be.addRmsNorm(&a2, &b, &weight, &out, 4, 1e-6);
            be.sync();

            // softmax
            var sm = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
            be.softmax(&sm, 4);
            be.sync();

            // l2Norm
            var l2 = [_]f32{ 3.0, 4.0, 0.0, 0.0 };
            be.l2Norm(&l2, 4, 1e-6);
            be.sync();

            // rope (head_dim=4, rope_dim=4, 1 head)
            var rope_buf = [_]f32{ 1.0, 0.0, 1.0, 0.0 };
            const pos = smith.valueWithHash(u8, 42);
            be.rope(&rope_buf, pos, 1, 4, 4, 10000.0);
            be.sync();

            // beginBatch / endBatch / sync / resetCounters
            be.resetCounters();
            be.beginBatch();
            be.add(&a, &b, &out, 4);
            be.endBatch();
            be.sync();

            // deinterleave (stride=2, n_pairs=1 -> input[4], out_a[2], out_b[2])
            var deint_in = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
            var deint_a: [2]f32 = undefined;
            var deint_b: [2]f32 = undefined;
            be.deinterleave(&deint_in, &deint_a, &deint_b, 2, 1);
            be.sync();

            // splitQGate (hd=2, nh=1 -> input[4], q[2], g[2])
            var qg_in = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
            var q_out: [2]f32 = undefined;
            var g_out: [2]f32 = undefined;
            be.splitQGate(&qg_in, &q_out, &g_out, 2, 1);
            be.sync();

            // embLookup (f32 table, dim=2, token=0)
            var emb_table = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
            var emb_out: [2]f32 = undefined;
            be.embLookup(.{ .data = @ptrCast(&emb_table), .dtype = .f32 }, 0, &emb_out, 2);

            // allocKvSlice / freeKvSlice
            const kv_slice = be.allocKvSlice(allocator, 4096) catch return;
            be.freeKvSlice(allocator, kv_slice);

            // rmsNormMulti (1 head, head_dim=4)
            var rm_data = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
            be.rmsNormMulti(&rm_data, &weight, 1, 4, 1e-6);
            be.sync();
        }
    }.f, .{});
}

test "Metal gemm with f16 weights matches CPU gemv per token" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    var metal = MetalBackend.init(std.testing.allocator) catch |err| {
        if (err == error.NoMetalDevice) return error.SkipZigTest;
        return err;
    };
    defer metal.deinit();

    // n_tok >= 4 takes the tiled GEMM path, not the per-token GEMV loop.
    const n_tok = 6;
    const n_out = 16;
    const n_in = 128;
    var w: [n_out * n_in]f16 = undefined;
    for (&w, 0..) |*v, i| v.* = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast(i % 23)) - 11)) * 0.0625);
    var x: [n_tok * n_in]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 17)) * 0.125 - 1.0;
    const td = TensorData{ .data = @ptrCast(&w), .dtype = .f16 };

    var y_metal: [n_tok * n_out]f32 = @splat(0);
    metal.gemm(&x, td, &y_metal, n_tok, n_out, n_in);
    metal.sync();

    var cpu = CpuBackend{};
    var y_cpu: [n_tok * n_out]f32 = undefined;
    for (0..n_tok) |t| cpu.gemv(x[t * n_in ..].ptr, td, y_cpu[t * n_out ..].ptr, n_out, n_in);

    for (y_cpu, y_metal) |c, m| try std.testing.expectApproxEqAbs(c, m, 1e-3);
}

test "Metal sdpa with q8_0 KV at head_dim 512 past the CPU threshold matches a reference" {
    if (comptime builtin.target.os.tag != .macos) return error.SkipZigTest;
    var metal = MetalBackend.init(std.testing.allocator) catch |err| {
        if (err == error.NoMetalDevice) return error.SkipZigTest;
        return err;
    };
    defer metal.deinit();

    // Above sdpa_fa2_max_head_dim and sdpa_gpu_threshold, so the GPU runs it.
    // sdpa_fa2_turbo sizes its threadgroup arrays for head_dim 256.
    const nh: usize = 2;
    const nkv: usize = 1;
    const hd: usize = 512;
    const kvd = nkv * hd;
    const seq_len: usize = MetalBackend.sdpa_gpu_threshold + 7;
    const sl = seq_len + 1;
    const kv: backend_mod.KvQuantType = .q8_0;
    const allocator = std.testing.allocator;

    const kv_bytes = kv_quant.kvSliceBytes(kv, sl * kvd);
    const keys = try allocator.alloc(u8, kv_bytes);
    defer allocator.free(keys);
    const values = try allocator.alloc(u8, kv_bytes);
    defer allocator.free(values);
    var row: [kvd]f32 = undefined;
    for (0..seq_len) |t| {
        for (0..kvd) |d| row[d] = @sin(@as(f32, @floatFromInt(t * 7 + d)) * 0.01);
        kv_quant.kvStore(keys.ptr + kv_quant.kvByteOffset(kv, t * kvd), &row, kvd, kv);
        for (0..kvd) |d| row[d] = @cos(@as(f32, @floatFromInt(t * 3 + d)) * 0.02);
        kv_quant.kvStore(values.ptr + kv_quant.kvByteOffset(kv, t * kvd), &row, kvd, kv);
    }
    var q: [nh * hd]f32 = undefined;
    for (&q, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.05);
    var k_new: [kvd]f32 = undefined;
    var v_new: [kvd]f32 = undefined;
    for (0..kvd) |d| {
        k_new[d] = @cos(@as(f32, @floatFromInt(d)) * 0.03);
        v_new[d] = @sin(@as(f32, @floatFromInt(d)) * 0.04);
    }
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    var got: [nh * hd]f32 = @splat(0);
    metal.sdpa(&q, keys, values, &k_new, &v_new, &got, nh, nkv, hd, seq_len, scale, kv, kv);
    metal.sync();

    // Reference over the cache the backend appended k_new/v_new to.
    const scores = try allocator.alloc(f32, sl);
    defer allocator.free(scores);
    for (0..nh) |h| {
        const qh = q[h * hd ..][0..hd];
        var max_s: f32 = -std.math.inf(f32);
        for (0..sl) |t| {
            scores[t] = kv_quant.kvDot(qh.ptr, keys.ptr + kv_quant.kvByteOffset(kv, t * kvd), hd, kv) * scale;
            max_s = @max(max_s, scores[t]);
        }
        var sum: f32 = 0;
        for (scores) |*s| {
            s.* = @exp(s.* - max_s);
            sum += s.*;
        }
        var want: [hd]f32 = @splat(0);
        for (0..sl) |t| kv_quant.kvMulAccum(&want, scores[t] / sum, values.ptr + kv_quant.kvByteOffset(kv, t * kvd), hd, kv);
        for (want, got[h * hd ..][0..hd]) |w, g| try std.testing.expectApproxEqAbs(w, g, 1e-3);
    }
}

test "f16 KV attention on Metal matches the CPU reference" {
    // --kv-type f16 is the default, and Metal used to reach its
    // unsupported-type panic with it: isTurbo() covers turbo2/3/4 and q8_0
    // only, so f16 fell past every branch. The FA2 kernel dequants it
    // in-kernel now (bits_k == 16), which halves the cache against f32.
    if (builtin.target.os.tag != .macos) return error.SkipZigTest;
    const nh: usize = 4;
    const nkv: usize = 2;
    const hd: usize = 64;
    const kvd: usize = nkv * hd;
    const seq_len: usize = 12;

    var q: [nh * hd]f32 = undefined;
    for (&q, 0..) |*v, i| v.* = 0.1 + @as(f32, @floatFromInt(i % 17)) * 0.03;
    var k_new: [kvd]f32 = undefined;
    var v_new: [kvd]f32 = undefined;
    for (0..kvd) |d| {
        k_new[d] = 0.4 + @as(f32, @floatFromInt(d % 11)) * 0.05;
        v_new[d] = 1.5 - @as(f32, @floatFromInt(d % 7)) * 0.1;
    }

    // f16 cache: two bytes per element, filled through kvStore so the
    // rounding matches what a real run would have written.
    const kv_bytes = kv_quant.kvSliceBytes(.f16, (seq_len + 1) * kvd);
    const keys_a = try std.testing.allocator.alloc(u8, kv_bytes);
    defer std.testing.allocator.free(keys_a);
    const vals_a = try std.testing.allocator.alloc(u8, kv_bytes);
    defer std.testing.allocator.free(vals_a);
    @memset(keys_a, 0);
    @memset(vals_a, 0);
    var row: [kvd]f32 = undefined;
    for (0..seq_len) |t| {
        for (0..kvd) |d| row[d] = @as(f32, @floatFromInt(t + 1)) * 0.07 + @as(f32, @floatFromInt(d % 13)) * 0.02;
        const off = kv_quant.kvByteOffset(.f16, t * kvd);
        kv_quant.kvStore(keys_a.ptr + off, &row, kvd, .f16);
        for (0..kvd) |d| row[d] = @as(f32, @floatFromInt(t + 2)) * 0.05 - @as(f32, @floatFromInt(d % 5)) * 0.03;
        kv_quant.kvStore(vals_a.ptr + off, &row, kvd, .f16);
    }
    const keys_b = try std.testing.allocator.dupe(u8, keys_a);
    defer std.testing.allocator.free(keys_b);
    const vals_b = try std.testing.allocator.dupe(u8, vals_a);
    defer std.testing.allocator.free(vals_b);

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    // Bare backends, no BackendState: standing up its thread pool beside a
    // Metal device aborts under the full suite, and the other tests here
    // drive MetalBackend directly for the same reason.
    var cpu = CpuBackend{};
    var expected: [nh * hd]f32 = @splat(0);
    cpu.sdpa(&q, keys_a, vals_a, &k_new, &v_new, &expected, nh, nkv, hd, seq_len, scale, .f16, .f16);

    var gpu = MetalBackend.init(std.testing.allocator) catch |err| {
        if (err == error.NoMetalDevice) return error.SkipZigTest;
        return err;
    };
    defer gpu.deinit();
    var got: [nh * hd]f32 = @splat(0);
    gpu.sdpa(&q, keys_b, vals_b, &k_new, &v_new, &got, nh, nkv, hd, seq_len, scale, .f16, .f16);
    gpu.sync();

    for (0..nh * hd) |i| {
        try std.testing.expectApproxEqAbs(expected[i], got[i], 1e-3);
    }
}
