//! Gemma 4 transformer model implementation, supports all variants:
//!   26B-A4B (MoE), E2B (dense, 35 layers), E4B (dense, 42 layers).
//!
//! Architecture highlights:
//! * Dual attention: sliding-window layers + global layers (per-layer pattern from metadata)
//! * Per-layer KV head counts (scalar or per-layer array)
//! * Per-head QK RMSNorm after Q/K projections
//! * Optional MoE: 26B-A4B has dual FFN (dense GELU-gated + MoE with 128 experts, top-8 softmax)
//!   Dense variants (E2B, E4B) have only the dense FFN path (no experts)
//! * Per-layer feed forward dimensions (scalar or per-layer array)
//! * PLE (Per-Layer Embeddings): Dense variants inject per-layer conditioning via
//!   token_identity + context_projection → gated residual in each layer
//! * Shared KV cache: trailing layers reuse KV from earlier same-type layers
//! * Logit softcapping: cap * tanh(logits / cap), cap=30.0
//! * Gemma-family embedding scaling: hidden *= sqrt(n_embd)

const std = @import("std");
const math = std.math;
const backend_mod = @import("../backend/backend.zig");
const format_mod = @import("../format/format.zig");
const model_mod = @import("model.zig");
const arch_mod = @import("../arch.zig");
const math_ops = @import("../ops/math.zig");
const attn_ops = @import("../ops/attention.zig");
const mlx_ops = @import("../ops/mlx.zig");
const quant = @import("../ops/quant.zig");
const perf = @import("../perf.zig");
const kv_quant = @import("../ops/kv_quant.zig");
const kv_evict = @import("../ops/kv_evict.zig");
const kv_window = @import("../kvcache/window.zig");
const prefix_header = @import("../kvcache/prefix_header.zig");
const kvcache = @import("../kvcache/manager.zig");
const block_alloc_mod = @import("../kvcache/block_allocator.zig");
const BlockAllocator = block_alloc_mod.BlockAllocator;
const TieredBlockAllocator = block_alloc_mod.TieredBlockAllocator;
const TieredKvCache = @import("../kvcache/tiered.zig").TieredKvCache;
const Backend = backend_mod.Backend;
const Format = format_mod.Format;
const TensorInfo = format_mod.TensorInfo;
const Model = model_mod.Model;
const Allocator = std.mem.Allocator;
const PagedKvCache = kvcache.PagedKvCache;
const SeqBlockTable = @import("../kvcache/view.zig").SeqBlockTable;

// ── Named constants ──────────────────────────────────────────────

/// Maximum number of transformer layers (compile-time array size).
const max_layers: usize = 64;
/// Layer count at or above which prefill runs sequentially (Gemma 4 12B).
const sequential_prefill_min_layers: usize = 48;
/// Maximum top-k experts for stack-allocated selection arrays.
const max_active_experts: usize = 16;
/// Load-time checks (`validateTensors`) cover these tensors; reaching one of
/// these panics means a path the check does not cover.
const mlx_companion_panic = "gemma4: MLX weight has no .scales/.biases companion";
const ple_tensor_panic = "gemma4: PLE tensor missing";
/// Maximum cached norm weight entries (norms/layer × layers + output norm).
const max_norm_entries: usize = 512;
/// MLX companion tensor cache size.
const mlx_companion_cache_size: usize = 512;
/// Default prefill chunk size (tokens per batch).
const default_chunk_size: u32 = 512;
// ── Architecture defaults (Gemma 4 26B-A4B) ──────────────────────
const default_n_layers: u32 = 30;
const default_n_embd: u32 = 2816;
const default_vocab_size: u32 = 262144;
const default_rms_eps: f32 = 1e-6;
const default_final_logit_softcap: f32 = 30.0;
/// Fallback maximum sequence length when metadata is missing.
const default_max_seq_len: usize = 4096;
/// Default MLX quantization bit width (4-bit). Canonical source: model.zig.
const default_mlx_bits = model_mod.default_mlx_bits;

// ── Sliding-window attention defaults ────────────────────────────
const default_sl_n_head: u32 = 16;
const default_sl_n_kv_head: u32 = 8;
const default_sl_head_dim: u32 = 256;
const default_sl_rope_theta: f32 = 10_000.0;
const default_sliding_window: u32 = 1024;

// ── Global attention defaults ────────────────────────────────────
const default_gl_head_dim: u32 = 512;
const default_gl_rope_theta: f32 = 1_000_000.0;
const default_gl_partial_rotary: f32 = 0.25;
const default_global_layer_interval: u32 = 6;

// ── MoE defaults ─────────────────────────────────────────────────
const default_n_experts: u32 = 128;
const default_top_k_experts: u32 = 8;
const default_moe_intermediate: u32 = 704;

// ── GPU SDPA limits ─────────────────────────────────────────────
/// Maximum head dimension supported by Metal/GPU SDPA kernels. Layers with
/// larger head_dim (e.g. global layers with hd=512) use CPU-side SDPA fallback.
const gpu_sdpa_max_head_dim: usize = 256;
/// Independent KV sequences a Gemma 4 model can hold. Each costs another
/// full set of per-layer caches, so they are allocated on first use and a
/// server that never interleaves requests pays for none of them.
const max_kv_slots: u32 = 8;

/// One KV sequence: its per-layer buffers and where it has got to.
const KvSlot = struct {
    keys: [][]f32,
    values: [][]f32,
    seq_len: usize,
    base: [max_layers]usize,
};

// ── Attention scale ─────────────────────────────────────────────
/// Gemma 4 uses QK norms instead of 1/sqrt(head_dim) scaling.
/// Attention scale is 1.0 (matching HuggingFace and llama.cpp).
const attn_scale: f32 = 1.0;

// ── Dense FFN defaults ───────────────────────────────────────────
const default_dense_ff_dim: u32 = 2816;

// ── KV eviction tuning ──────────────────────────────────────────
/// How often (in eviction cycles) to grow the budget.
const eviction_budget_grow_interval: u32 = 4;
/// Positions added to eviction budget each growth step.
const eviction_budget_increment: u32 = 64;

// ── PLE (Per-Layer Embeddings) defaults ─────────────────────────
/// Per-layer embedding dimension (0 = PLE disabled).
const default_ple_dim: u32 = 0;
/// PLE embedding scale: sqrt(ple_dim).
/// PLE model projection scale: 1/sqrt(n_embd).
/// PLE combination scale: 1/sqrt(2).
const ple_combination_scale: f32 = 1.0 / @sqrt(2.0);

const NormCacheEntry = model_mod.NormCacheEntry;

/// MLX companion tensor pointers (scales + biases).
const MlxCompanion = struct { scales: [*]const u8, biases: [*]const u8, group_size: u32 = 64 };

/// Gemma 4 model with dual attention, dual FFN (dense + MoE with top-8 softmax routing).
pub const Gemma4Model = struct {
    // ── Core configuration ───────────────────────────────────────
    n_layers: u32,
    n_embd: u32,
    vocab_size: u32,
    rms_eps: f32,
    final_logit_softcap: f32,
    embd_scale: f32,

    // ── Sliding-window attention config ──────────────────────────
    /// Number of query heads for sliding-window layers.
    sl_n_head: u32,
    /// Number of KV heads for sliding-window layers (default; may be overridden per-layer).
    sl_n_kv_head: u32,
    /// Per-head dimension for sliding-window layers.
    sl_head_dim: u32,
    /// RoPE frequency base for sliding-window layers.
    sl_rope_theta: f32,
    /// RoPE rotation dimension count for sliding-window layers.
    sl_rope_dim: u32,
    /// Sliding window size (tokens).
    sliding_window: u32,

    // ── Global attention config ──────────────────────────────────
    /// Number of query heads for global layers.
    gl_n_head: u32,
    /// Number of KV heads for global layers (default; may be overridden per-layer).
    gl_n_kv_head: u32,
    /// Per-head dimension for global layers.
    gl_head_dim: u32,
    /// RoPE frequency base for global layers.
    gl_rope_theta: f32,
    /// RoPE rotation dimension count for global layers.
    gl_rope_dim: u32,
    /// Fraction of head_dim to rotate for global layers (e.g., 0.25).
    gl_partial_rotary: f32,

    // ── MoE config ───────────────────────────────────────────────
    /// Total number of experts per MoE layer.
    n_experts: u32,
    /// Number of experts selected per token (top-k).
    top_k_experts: u32,
    /// FFN intermediate dimension per expert.
    moe_intermediate: u32,

    // ── Dense FFN config ─────────────────────────────────────────
    /// Dense FFN intermediate dimension (scalar default or max of per-layer array).
    dense_ff_dim: u32,
    /// Per-layer FFN intermediate dimensions (from metadata array, or all same).
    per_layer_ff_dim: [max_layers]u32 = @splat(0),

    // ── Layer map ────────────────────────────────────────────────
    /// Every global_layer_interval-th layer (1-indexed) is a global attention layer.
    global_layer_interval: u32,
    /// Per-layer flag: true = global attention, false = sliding-window.
    layer_is_global: [max_layers]bool = @splat(false),
    /// Per-layer KV head count (from metadata array, or defaults).
    per_layer_n_kv_head: [max_layers]u32 = @splat(0),

    // ── Shared KV ────────────────────────────────────────────────
    /// Number of trailing shared-KV layers.
    n_kv_shared_layers: u32 = 0,
    /// Per-layer KV source: kv_source[i] = layer that owns the KV cache for layer i.
    /// For non-shared layers, kv_source[i] == i.
    kv_source: [max_layers]u32 = @splat(0),

    // ── PLE (Per-Layer Embeddings) config ────────────────────────
    /// Per-layer embedding dimension (0 = PLE disabled).
    ple_dim: u32 = 0,
    /// PLE embedding scale: sqrt(ple_dim).
    ple_embd_scale: f32 = 0.0,
    /// PLE model projection scale: 1/sqrt(n_embd).
    ple_proj_scale: f32 = 0.0,
    /// Precomputed 1/sqrt(n_embd) for MoE router scaling.
    inv_sqrt_embd: f32 = 0.0,

    // ── Dependencies ─────────────────────────────────────────────
    fmt: Format,
    be: Backend,
    allocator: Allocator,

    // ── Norm weight + MLX companion caches ───────────────────────
    norm_add_one: bool,
    mlx_bits: u32 = 4,
    norm_cache: [max_norm_entries]NormCacheEntry = undefined,
    norm_cache_len: usize = 0,
    mlx_cc_keys: [mlx_companion_cache_size]usize = @splat(0),
    mlx_cc_vals: [mlx_companion_cache_size]MlxCompanion = undefined,

    // ── Working buffers (allocated once, reused every token) ─────
    hidden: []f32 = &.{},
    /// Pre-output-norm hidden state saved before the final rmsNorm.
    /// Used by EAGLE-3 speculative decoding which conditions on the
    /// un-normalized residual stream rather than the post-norm representation.
    hidden_pre_norm: []f32 = &.{},
    hidden2: []f32 = &.{},
    q_buf: []f32 = &.{},
    k_buf: []f32 = &.{},
    v_buf: []f32 = &.{},
    attn_out: []f32 = &.{},
    ff_buf: []f32 = &.{},
    ff_buf2: []f32 = &.{},
    /// Dense FFN gate buffer (sized to dense_ff_dim).
    dense_gate: []f32 = &.{},
    /// Dense FFN up buffer (sized to dense_ff_dim).
    dense_up: []f32 = &.{},
    /// Dense FFN output buffer (sized to n_embd).
    dense_out: []f32 = &.{},
    /// Router input buffer (sized to n_embd): holds rms-normed + scaled residual for MoE routing.
    router_input: []f32 = &.{},
    router_buf: []f32 = &.{},
    logits_buf: []f32 = &.{},
    scores: []f32 = &.{},
    /// PLE gate projection output (sized to ple_dim).
    ple_gate_buf: []f32 = &.{},
    /// PLE combined per-layer embeddings: [n_layers * ple_dim].
    /// Computed once per token from token_identity + context_projection.
    ple_combined: []f32 = &.{},
    /// Reusable buffer for image batch hidden states [n_tokens * n_embd].
    /// Lazily allocated on first forwardImageBatch call (init-phase, not hot path).
    /// Persists across images to avoid repeated allocation.
    image_hidden: []f32 = &.{},

    // ── Prefill buffers (sized to chunk_size × dim, allocated at init) ──
    /// Hidden states for batched prefill: [chunk_size * n_embd].
    pf_hidden: []f32 = &.{},
    /// Scratch buffer for batched prefill: [chunk_size * n_embd].
    pf_hidden2: []f32 = &.{},
    /// Q projections for batched prefill: [chunk_size * max_qkv_dim].
    pf_q: []f32 = &.{},
    /// K projections for batched prefill: [chunk_size * max_kv_dim].
    pf_k: []f32 = &.{},
    /// V projections for batched prefill: [chunk_size * max_kv_dim].
    pf_v: []f32 = &.{},
    /// Attention output for batched prefill: [chunk_size * max_qkv_dim].
    pf_attn_out: []f32 = &.{},
    /// Dense FFN gate buffer for batched prefill: [chunk_size * dense_ff_dim].
    pf_ff_gate: []f32 = &.{},
    /// Dense FFN up buffer for batched prefill: [chunk_size * dense_ff_dim].
    pf_ff_up: []f32 = &.{},
    /// Per-token positions for batched RoPE: [chunk_size].
    pf_positions: []u32 = &.{},
    /// Prefill chunk size (tokens per batch).
    chunk_size: u32 = default_chunk_size,

    // ── KV cache (raw per-layer allocation with per-layer kvd) ────
    /// Per-layer key cache: keys[layer][max_seq_len * layer_kvd].
    layer_keys: [][]f32 = &.{},
    /// Per-layer value cache: values[layer][max_seq_len * layer_kvd].
    layer_values: [][]f32 = &.{},
    /// Per-layer KV dimension (nkv * hd for that layer).
    layer_kvd: [max_layers]usize = @splat(0),
    /// Slots allocated per layer. A sliding-window layer holds two windows
    /// rather than the whole context; a global layer holds `max_seq_len`.
    layer_kv_cap: [max_layers]usize = @splat(0),
    /// Absolute position stored at slot 0 of each layer. Nonzero only on a
    /// sliding layer that has compacted at least once.
    layer_kv_base: [max_layers]usize = @splat(0),
    /// Extra KV sequences beyond slot 0, allocated on first selection.
    kv_slots: [max_kv_slots]?KvSlot = @splat(null),
    active_kv_slot: u32 = 0,
    /// One-shot guard so a skipped eviction logs once, not every interval.
    evict_window_warned: bool = false,

    // These fields are kept for Model vtable compatibility (ensureKvBlock, resetKvCache)
    paged_cache: PagedKvCache = undefined,
    seq_table: SeqBlockTable = undefined,
    block_allocator: BlockAllocator = undefined,
    tiered_cache: ?*TieredKvCache = null,
    tiered_block_allocator: ?TieredBlockAllocator = null,
    /// KV eviction budget: max positions to keep. 0 = disabled (no eviction).
    kv_eviction_budget: u32 = 0,
    /// Dynamic budget: tracks eviction count for adaptive budget adjustment.
    eviction_count: u32 = 0,
    /// TriAttention calibration data (loaded from .cal file via --kv-eviction tri).
    tri_calibrations: ?[]const kv_evict.TriCalibration = null,
    /// Scratch buffer for eviction scores [max_seq_len].
    eviction_scores: []f32 = &.{},
    /// Scratch buffer for eviction keep mask [max_seq_len].
    eviction_keep: []bool = &.{},
    /// Scratch buffer for per-head tri scores [n_head × max_seq_len].
    tri_scratch: []f32 = &.{},
    kv_seq_len: usize = 0,
    layer_skip_start: u32 = 0,
    layer_skip_end: u32 = 0,
    cancelled: std.atomic.Value(bool) = .init(false),
    max_seq_len: usize = 4096,
    perf: perf.PerfCounters = .{},
    /// Enable fused megakernel for single-dispatch forward pass.
    megakernel_enabled: bool = false,
    /// True when dualFfnLayer() deferred its FFN residual add (dense_out not yet added to hidden).
    /// The next attention() call will fuse the deferred add with pre-attention rmsNorm via addRmsNorm.
    pending_ffn_residual: bool = false,

    // ── Visual token embeddings (multimodal) ───────────────────
    /// Visual token embeddings from vision encoder, or null if text-only.
    image_embeddings: ?[]const f32 = null,
    /// Number of visual tokens.
    n_visual_tokens: u32 = 0,
    /// Image pad token ID, the placeholder token that gets replaced with
    /// visual embeddings during forward(). Set by setImageEmbeddings().
    image_pad_token_id: u32 = 0,
    /// Index into image_embeddings for the next visual token injection.
    /// Incremented each time a pad token is encountered during forward().
    visual_token_idx: u32 = 0,
    /// When true, attention uses non-causal (bidirectional) masking.
    /// Set during image token processing to match llama.cpp's behavior where
    /// image patches attend to ALL other patches, not just previous ones.
    non_causal_attn: bool = false,
    /// KV cache position where the current image batch ends (exclusive).
    /// Used during non-causal Pass 2 to define the full attention window:
    /// each image query attends to all positions [image_start..image_batch_end].
    image_batch_end: usize = 0,

    // ── Public fields required by Model vtable ───────────────────
    eos_token_id: u32 = arch_mod.gemma_fallback_eos,
    /// Exposed for Model vtable, uses sliding-window head count (dominant layer type).
    n_head: u32 = default_sl_n_head,
    /// Exposed for Model vtable, uses sliding-window KV head count.
    n_head_kv: u32 = default_sl_n_kv_head,

    /// Reject at load the tensors the PLE and MLX GEMV paths would otherwise
    /// find missing mid-forward: with `ple_dim > 0`, the PLE token table,
    /// context projection and every layer's gate and projection; for MLX
    /// weights, the `.scales`/`.biases` companions of every projection.
    fn validateTensors(f: Format, n_layers: u32, ple_dim: u32) error{MissingTensor}!void {
        if (ple_dim > 0) {
            for ([_][]const u8{ "per_layer_token_embd.weight", "per_layer_model_proj.weight" }) |s| {
                if (f.getTensor(s) == null) return error.MissingTensor;
            }
        }
        for ([_][]const u8{ "token_embd.weight", "output.weight", "per_layer_model_proj.weight" }) |s| {
            if (f.getTensor(s)) |t| try model_mod.requireMlxCompanions(f, t);
        }
        const proj_names = [_][]const u8{ "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "inp_gate.weight", "proj.weight" };
        for (0..n_layers) |l| {
            const li: u32 = @intCast(l);
            if (ple_dim > 0) {
                for ([_][]const u8{ "inp_gate.weight", "proj.weight" }) |s| {
                    if (f.layerTensor(li, s) == null) return error.MissingTensor;
                }
            }
            for (proj_names) |s| {
                if (f.layerTensor(li, s)) |t| try model_mod.requireMlxCompanions(f, t);
            }
        }
    }

    /// Initialize the Gemma 4 model from format metadata and allocate all buffers.
    pub fn init(allocator: Allocator, f: Format, be: Backend, ctx_size: u32, kv_type_k: kv_quant.KvQuantType, kv_type_v: kv_quant.KvQuantType, tiered_cache: ?*TieredKvCache) !Gemma4Model {
        model_mod.warnKvTypesIgnored("gemma4", kv_type_k, kv_type_v);
        const arch = f.getMetaStr("general.architecture") orelse "gemma4";

        // Some QAT/text-only 12B GUF files use "gemma4_text" as the architecture key
        // but store metadata under "gemma4.*" prefix (or vice versa). Try both.
        // getArchAny tries the given arch first, then falls back to "gemma4".
        const getArchAny = struct {
            fn u32_(fmt: Format, a: []const u8, suffix: []const u8) ?u32 {
                return fmt.getArchU32(a, suffix) orelse
                    if (!std.mem.eql(u8, a, "gemma4")) fmt.getArchU32("gemma4", suffix) else null;
            }
            fn f32_(fmt: Format, a: []const u8, suffix: []const u8) ?f32 {
                return fmt.getArchF32(a, suffix) orelse
                    if (!std.mem.eql(u8, a, "gemma4")) fmt.getArchF32("gemma4", suffix) else null;
            }
        };

        const n_layers = getArchAny.u32_(f, arch, "block_count") orelse
            f.getMetaU32("num_hidden_layers") orelse default_n_layers;
        // Every per-layer table is a [max_layers] array.
        if (n_layers == 0 or n_layers > max_layers) return error.InvalidModelConfig;
        const n_embd = getArchAny.u32_(f, arch, "embedding_length") orelse
            f.getMetaU32("hidden_size") orelse default_n_embd;
        const vocab_size: u32 = if (f.getVocab()) |v| @intCast(v.len) else getArchAny.u32_(f, arch, "vocab_size") orelse default_vocab_size;

        // Sliding-window attention params
        const sl_n_head = getArchAny.u32_(f, arch, "attention.head_count") orelse
            f.getMetaU32("num_attention_heads") orelse default_sl_n_head;
        // head_count_kv is typically for SWA layers. Some GGUF files (e.g. Gemma 4 12B)
        // only store the GLOBAL KV count (1) as head_count_kv; the SWA count must be
        // inferred from tensors. The raw metadata value is saved for global fallback.
        // head_count_kv may be a scalar or per-layer array (Gemma 4 12B uses array).
        // For scalar: read directly. For array: the MINIMUM value is the global count
        // (1 KV head for global layers), the MAXIMUM is the SWA count (8 KV heads).
        const meta_n_kv_head_raw = getArchAny.u32_(f, arch, "attention.head_count_kv") orelse
            f.getMetaU32("num_key_value_heads");
        // If the scalar metadata is unavailable (e.g. it's stored as an array), derive from array.
        // We take the minimum across layers as the global KV head count.
        const meta_n_kv_head: u32 = meta_n_kv_head_raw orelse blk: {
            var key_buf_kv: [format_mod.arch_key_buf_size]u8 = undefined;
            // Try arch prefix then "gemma4" base (handles "gemma4_text" → "gemma4" fallback).
            for ([_][]const u8{ arch, "gemma4" }) |pfx| {
                const kv_key_tmp = std.mem.print(&key_buf_kv, "{s}.attention.head_count_kv", .{pfx}) catch continue;
                if (f.getMetaU32Array(kv_key_tmp)) |arr| {
                    var mn: u32 = std.math.maxInt(u32);
                    for (arr) |v| if (v < mn) {
                        mn = v;
                    };
                    if (mn != std.math.maxInt(u32)) break :blk mn;
                }
                if (std.mem.eql(u8, pfx, arch) and std.mem.eql(u8, arch, "gemma4")) break; // no fallback needed
            }
            break :blk default_sl_n_kv_head;
        };
        var sl_n_kv_head = getArchAny.u32_(f, arch, "attention.head_count_kv_swa") orelse
            f.getMetaU32("num_key_value_heads_swa") orelse meta_n_kv_head;
        // key_length_swa is the sliding-window head dim; fall back to key_length
        var sl_head_dim = getArchAny.u32_(f, arch, "attention.key_length_swa") orelse
            getArchAny.u32_(f, arch, "attention.key_length") orelse
            f.getMetaU32("head_dim") orelse default_sl_head_dim;
        // Sliding-window uses freq_base_swa (10K); freq_base is the global theta (1M).
        const sl_rope_theta = getArchAny.f32_(f, arch, "rope.freq_base_swa") orelse
            getArchAny.f32_(f, arch, "rope.freq_base") orelse
            f.getMetaF32("rope_theta") orelse default_sl_rope_theta;
        const sliding_window = getArchAny.u32_(f, arch, "attention.sliding_window") orelse
            f.getMetaU32("sliding_window") orelse default_sliding_window;
        // RoPE dimension counts, separate for sliding and global
        const sl_rope_dim = getArchAny.u32_(f, arch, "rope.dimension_count_swa") orelse
            getArchAny.u32_(f, arch, "rope.dimension_count") orelse sl_head_dim;

        // Global attention params
        const gl_n_head = getArchAny.u32_(f, arch, "attention.head_count_global") orelse
            f.getMetaU32("global_num_attention_heads") orelse sl_n_head;
        // Global KV head count: try global-specific key, then fall back to the
        // raw metadata head_count_kv (which IS the global count for Gemma 4 12B).
        const gl_n_kv_head = getArchAny.u32_(f, arch, "attention.head_count_kv_global") orelse
            f.getMetaU32("global_num_key_value_heads") orelse meta_n_kv_head;
        // Global head dim: check global-specific key first, then fall back to the
        // generic key_length. For 12B, key_length=256 (SWA dim) but
        // key_length_global=512; checking generic first would give wrong value.
        var gl_head_dim = getArchAny.u32_(f, arch, "attention.key_length_global") orelse
            getArchAny.u32_(f, arch, "attention.key_length") orelse
            f.getMetaU32("global_head_dim") orelse default_gl_head_dim;
        // NOTE: metadata key_length may not match actual tensor dims in some GGUF
        // converters (e.g., E2B metadata says 512 but tensors use 256). Head dim
        // is validated and corrected after layer type detection below.
        // Global attention uses freq_base (1M); freq_base_global is a fallback alias.
        const gl_rope_theta = getArchAny.f32_(f, arch, "rope.freq_base") orelse
            getArchAny.f32_(f, arch, "rope.freq_base_global") orelse
            f.getMetaF32("global_rope_theta") orelse default_gl_rope_theta;
        const gl_partial_rotary = std.math.clamp(
            getArchAny.f32_(f, arch, "rope.partial_rotary_factor") orelse
                f.getMetaF32("partial_rotary_factor") orelse default_gl_partial_rotary,
            0.0,
            1.0,
        );
        const gl_rope_dim = getArchAny.u32_(f, arch, "rope.dimension_count") orelse gl_head_dim;

        // MoE params, detect dense variants by checking for expert tensors.
        // Dense models (e.g. Gemma 4 31B, E4B) have no expert_count metadata
        // and no expert weight tensors; default to 0 when both are absent.
        const has_expert_tensors = f.layerTensor(0, "ffn_gate_inp.weight") != null;
        const n_experts = getArchAny.u32_(f, arch, "expert_count") orelse
            f.getMetaU32("num_local_experts") orelse
            if (has_expert_tensors) default_n_experts else 0;
        const top_k_experts = if (n_experts == 0) @as(u32, 0) else getArchAny.u32_(f, arch, "expert_used_count") orelse
            f.getMetaU32("num_experts_per_tok") orelse default_top_k_experts;
        // moeFfn selects into [max_active_experts] arrays.
        if (n_experts > 0 and (top_k_experts == 0 or top_k_experts > max_active_experts or top_k_experts > n_experts))
            return error.InvalidModelConfig;
        const moe_intermediate = if (n_experts == 0) @as(u32, 0) else getArchAny.u32_(f, arch, "expert_feed_forward_length") orelse
            f.getMetaU32("expert_intermediate_size") orelse default_moe_intermediate;

        // Dense FFN intermediate dimension, can be scalar or per-layer array.
        // Read per-layer array first; if absent, try scalar; if absent, infer from tensor shape.
        var per_layer_ff_dim: [max_layers]u32 = @splat(0);
        var dense_ff_dim: u32 = 0;
        {
            const nli: usize = n_layers;
            var ff_key_buf: [format_mod.arch_key_buf_size]u8 = undefined;
            const ff_arr = blk: {
                for ([_][]const u8{ arch, "gemma4" }) |pfx| {
                    const ff_key = std.mem.print(&ff_key_buf, "{s}.feed_forward_length", .{pfx}) catch continue;
                    if (f.getMetaU32Array(ff_key)) |arr| break :blk arr;
                    if (std.mem.eql(u8, pfx, arch) and std.mem.eql(u8, arch, "gemma4")) break :blk null;
                }
                break :blk null;
            };
            if (ff_arr) |arr| {
                // Per-layer array: use each layer's value, dense_ff_dim = max.
                // If array is shorter than n_layers (e.g. scalar stored as 1-element
                // array in E2B/E4B), broadcast the last value to remaining layers.
                for (0..@min(nli, arr.len)) |i| {
                    per_layer_ff_dim[i] = arr[i];
                    if (arr[i] > dense_ff_dim) dense_ff_dim = arr[i];
                }
                if (arr.len < nli and arr.len > 0) {
                    const fill_val = arr[arr.len - 1];
                    for (arr.len..nli) |i| per_layer_ff_dim[i] = fill_val;
                    if (fill_val > dense_ff_dim) dense_ff_dim = fill_val;
                }
            } else {
                // Try scalar metadata
                dense_ff_dim = getArchAny.u32_(f, arch, "feed_forward_length") orelse blk: {
                    // Infer from ffn_gate.weight shape: [ff_dim × n_embd]
                    if (f.layerTensor(0, "ffn_gate.weight")) |t| {
                        if (t.n_dims >= 2) break :blk @as(u32, @intCast(t.dims[1]));
                    }
                    break :blk default_dense_ff_dim;
                };
                // Fill all layers with the scalar value
                for (0..nli) |i| per_layer_ff_dim[i] = dense_ff_dim;
            }
        }

        // Layer structure
        const global_layer_interval = getArchAny.u32_(f, arch, "attention.global_layer_interval") orelse
            f.getMetaU32("global_layer_interval") orelse default_global_layer_interval;

        // Shared KV layers
        const n_kv_shared_layers = getArchAny.u32_(f, arch, "attention.shared_kv_layers") orelse
            getArchAny.u32_(f, arch, "attention.kv_shared_layer_count") orelse
            f.getMetaU32("num_kv_shared_layers") orelse 0;

        // PLE (Per-Layer Embeddings)
        const ple_dim = getArchAny.u32_(f, arch, "embedding_length_per_layer_input") orelse
            f.getMetaU32("hidden_size_per_layer_input") orelse default_ple_dim;
        try validateTensors(f, n_layers, ple_dim);

        // Softcap
        const final_logit_softcap = getArchAny.f32_(f, arch, "final_logit_softcapping") orelse
            f.getMetaF32("final_logit_softcapping") orelse default_final_logit_softcap;

        const rms_eps = getArchAny.f32_(f, arch, "attention.layer_norm_rms_epsilon") orelse
            f.getMetaF32("rms_norm_eps") orelse default_rms_eps;

        const eos_token_id = f.getMetaU32("tokenizer.ggml.eos_token_id") orelse arch_mod.gemma_fallback_eos;

        var max_sl: usize = default_max_seq_len;
        if (getArchAny.u32_(f, arch, "context_length")) |cl| max_sl = cl;
        if (f.getMetaU32("max_position_embeddings")) |cl| max_sl = cl;
        if (ctx_size > 0) max_sl = ctx_size;

        const nl: usize = n_layers;

        // Build layer type map, use per-layer sliding_window_pattern array if available
        var layer_is_global: [max_layers]bool = @splat(false);
        {
            // Try to read per-layer sliding_window_pattern array from GGUF metadata.
            // Format: arch_key e.g. "gemma4.attention.sliding_window_pattern"
            // Array values: 0 = global (no window), >0 = sliding (window size).
            var key_buf: [format_mod.arch_key_buf_size]u8 = undefined;
            const sw_pattern_arr = blk: {
                for ([_][]const u8{ arch, "gemma4" }) |pfx| {
                    const sw_key = std.mem.print(&key_buf, "{s}.attention.sliding_window_pattern", .{pfx}) catch continue;
                    if (f.getMetaU32Array(sw_key)) |arr| break :blk arr;
                    if (std.mem.eql(u8, pfx, arch) and std.mem.eql(u8, arch, "gemma4")) break :blk null;
                }
                break :blk null;
            };
            if (sw_pattern_arr) |arr| {
                if (arr.len >= nl) {
                    // Full per-layer array, use directly
                    for (0..nl) |i| layer_is_global[i] = (arr[i] == 0);
                }
                // 1-element arrays are unreliable, fall through to tensor detection
            }
            // Tensor-based fallback: infer layer types from Q weight dimensions.
            // Global layers have larger Q dim (n_heads * gl_head_dim) than sliding.
            // This handles both GGUF converters with correct metadata and broken ones.
            const pattern_set = sw_pattern_arr != null and sw_pattern_arr.?.len >= nl;
            if (!pattern_set and sl_head_dim != gl_head_dim) {
                // GGUF weight dims: [K=input=n_embd, N=output=n_head*head_dim] (column-major).
                // Use dims[1] (output) for head dim detection.
                const gl_qd = @as(u64, gl_n_head) * gl_head_dim;
                var any_global = false;
                for (0..nl) |i| {
                    if (f.layerTensor(@intCast(i), "attn_q.weight")) |qt| {
                        if (qt.n_dims >= 2 and qt.dims[0] == gl_qd) {
                            layer_is_global[i] = true;
                            any_global = true;
                        }
                    }
                }
                // If no layers matched gl_head_dim, metadata is wrong, all layers
                // use sl_head_dim (E4B: metadata says 512 but actual is 256).
                if (!any_global) {
                    gl_head_dim = sl_head_dim;
                    for (0..nl) |i| layer_is_global[i] = true;
                    std.log.info("gemma4: no global layers found, setting gl_head_dim={d} (all global)", .{gl_head_dim});
                }
            } else if (!pattern_set and sl_head_dim == gl_head_dim) {
                // Head dims are equal: either E2B/E4B (truly all-global dense models)
                // or 12B with metadata that doesn't distinguish sl/gl head dims.
                // If global_layer_interval is set, use it; otherwise all are global.
                if (global_layer_interval > 0) {
                    for (0..nl) |i| {
                        layer_is_global[i] = ((i + 1) % global_layer_interval == 0);
                    }
                    std.log.info("gemma4: equal head dims, using interval={d} for global detection", .{global_layer_interval});
                } else {
                    for (0..nl) |i| layer_is_global[i] = true;
                }
            } else if (!pattern_set and global_layer_interval > 0) {
                // Fallback: every global_layer_interval-th layer (1-indexed) is global.
                // For interval=6: layers 5,11,17,23,29 (0-indexed) are global.
                for (0..nl) |i| {
                    layer_is_global[i] = ((i + 1) % global_layer_interval == 0);
                }
            }
        }

        // Validate head dims against actual tensor shapes (after layer types known).
        // Scan all layers to find both a SWA and a global representative.
        // This corrects wrong metadata and ensures gl_head_dim != sl_head_dim when
        // the model actually uses different head dims per layer type (e.g., 12B).
        {
            var found_sl = false;
            var found_gl = false;
            for (0..nl) |i| {
                if (found_sl and found_gl) break;
                if (f.layerTensor(@intCast(i), "attn_q.weight")) |qt| {
                    if (qt.n_dims >= 2 and sl_n_head > 0) {
                        // dims[0] = output dim = n_head * head_dim (GGUF reader reverses dims)
                        const tensor_hd: u32 = @intCast(qt.dims[0] / sl_n_head);
                        if (tensor_hd > 0) {
                            if (layer_is_global[i] and !found_gl) {
                                found_gl = true;
                                if (tensor_hd != gl_head_dim) {
                                    std.log.info("gemma4: overriding gl_head_dim {d} -> {d} from attn_q[{d}]", .{ gl_head_dim, tensor_hd, i });
                                    gl_head_dim = tensor_hd;
                                }
                            } else if (!layer_is_global[i] and !found_sl) {
                                found_sl = true;
                                if (tensor_hd != sl_head_dim) {
                                    std.log.info("gemma4: overriding sl_head_dim {d} -> {d} from attn_q[{d}]", .{ sl_head_dim, tensor_hd, i });
                                    sl_head_dim = tensor_hd;
                                }
                            }
                        }
                    }
                }
            }
        }

        // If sl_n_kv_head wasn't set from a SWA-specific key, try to infer it from
        // the K weight tensor at the first SWA layer. This handles Gemma 4 12B where
        // attention.head_count_kv=1 is for global layers only; SWA layers use more heads.
        if (sl_n_kv_head <= gl_n_kv_head) {
            for (0..nl) |i| {
                if (!layer_is_global[i]) {
                    if (f.layerTensor(@intCast(i), "attn_k.weight")) |kt| {
                        // dims[0] = output dim = n_kv_head * head_dim (GGUF reader reverses dims)
                        if (kt.n_dims >= 2 and kt.dims[0] > 0 and sl_head_dim > 0) {
                            const inferred_nkv: u32 = @intCast(kt.dims[0] / sl_head_dim);
                            if (inferred_nkv > 0 and inferred_nkv != sl_n_kv_head) {
                                sl_n_kv_head = inferred_nkv;
                            }
                        }
                    }
                    break;
                }
            }
        }

        // Build per-layer KV head count map
        var per_layer_n_kv_head: [max_layers]u32 = @splat(0);
        {
            var key_buf: [format_mod.arch_key_buf_size]u8 = undefined;
            // Try arch prefix then "gemma4" base (handles "gemma4_text" QAT variants).
            const kv_arr = blk: {
                for ([_][]const u8{ arch, "gemma4" }) |pfx| {
                    const kv_key = std.mem.print(&key_buf, "{s}.attention.head_count_kv", .{pfx}) catch continue;
                    if (f.getMetaU32Array(kv_key)) |arr| break :blk arr;
                    if (std.mem.eql(u8, pfx, arch) and std.mem.eql(u8, arch, "gemma4")) break :blk null;
                }
                break :blk null;
            };
            if (kv_arr) |arr| {
                for (0..@min(nl, arr.len)) |i| {
                    per_layer_n_kv_head[i] = arr[i];
                }
                // Broadcast last value if array is shorter than n_layers
                if (arr.len < nl and arr.len > 0) {
                    const fill_val = arr[arr.len - 1];
                    for (arr.len..nl) |i| per_layer_n_kv_head[i] = fill_val;
                }
            } else {
                // Fill from defaults based on layer type
                for (0..nl) |i| {
                    per_layer_n_kv_head[i] = if (layer_is_global[i]) gl_n_kv_head else sl_n_kv_head;
                }
            }
        }

        // Build KV source mapping: shared layers point to the last non-shared
        // layer of the same type (global or sliding).
        var kv_source: [max_layers]u32 = undefined;
        for (0..nl) |i| kv_source[i] = @intCast(i); // default: self
        if (n_kv_shared_layers > 0 and nl > n_kv_shared_layers) {
            const first_shared = nl - n_kv_shared_layers;
            for (first_shared..nl) |i| {
                // Walk backwards to find the closest non-shared layer of matching type
                const is_gl = layer_is_global[i];
                var src: usize = i;
                var j: usize = i;
                while (j > 0) {
                    j -= 1;
                    if (j < first_shared and layer_is_global[j] == is_gl) {
                        src = j;
                        break;
                    }
                }
                kv_source[i] = @intCast(src);
            }
        }

        // KV head counts come straight from metadata. A zero collapses every
        // KV buffer to length 0 and divides by zero in the tri eviction scorer.
        if (sl_n_kv_head == 0 or gl_n_kv_head == 0 or sl_n_head == 0 or gl_n_head == 0) {
            std.log.err("gemma4: attention head counts must be non-zero (n_head={d}, n_head_kv={d}, n_head_global={d}, n_head_kv_global={d})", .{
                sl_n_head, sl_n_kv_head, gl_n_head, gl_n_kv_head,
            });
            return error.InvalidModelConfig;
        }

        // Compute max buffer sizes across both layer types
        const sl_qkv_dim: usize = @as(usize, sl_n_head) * sl_head_dim;
        const sl_kv_dim: usize = @as(usize, sl_n_kv_head) * sl_head_dim;
        const gl_qkv_dim: usize = @as(usize, gl_n_head) * gl_head_dim;
        const gl_kv_dim: usize = @as(usize, gl_n_kv_head) * gl_head_dim;
        // attn_out also serves as PLE context projection temp buffer (total_ple_dim)
        const total_ple_dim: usize = nl * ple_dim;
        const max_qkv_dim = @max(@max(sl_qkv_dim, gl_qkv_dim), total_ple_dim);
        const max_kv_dim = @max(sl_kv_dim, gl_kv_dim);

        // KV cache kv_dim is the maximum across layer types
        const kv_dim_for_cache = max_kv_dim;

        var self = Gemma4Model{
            .n_layers = n_layers,
            .n_embd = n_embd,
            .vocab_size = vocab_size,
            .rms_eps = rms_eps,
            .final_logit_softcap = final_logit_softcap,
            .embd_scale = @sqrt(@as(f32, @floatFromInt(n_embd))),
            .sl_n_head = sl_n_head,
            .sl_n_kv_head = sl_n_kv_head,
            .sl_head_dim = sl_head_dim,
            .sl_rope_theta = sl_rope_theta,
            .sl_rope_dim = sl_rope_dim,
            .sliding_window = sliding_window,
            .gl_n_head = gl_n_head,
            .gl_n_kv_head = gl_n_kv_head,
            .gl_head_dim = gl_head_dim,
            .gl_rope_theta = gl_rope_theta,
            .gl_rope_dim = gl_rope_dim,
            .gl_partial_rotary = gl_partial_rotary,
            .n_experts = n_experts,
            .top_k_experts = top_k_experts,
            .moe_intermediate = moe_intermediate,
            .dense_ff_dim = dense_ff_dim,
            .per_layer_ff_dim = per_layer_ff_dim,
            .global_layer_interval = global_layer_interval,
            .layer_is_global = layer_is_global,
            .per_layer_n_kv_head = per_layer_n_kv_head,
            .n_kv_shared_layers = n_kv_shared_layers,
            .kv_source = kv_source,
            .ple_dim = ple_dim,
            .ple_embd_scale = if (ple_dim > 0) @sqrt(@as(f32, @floatFromInt(ple_dim))) else 0.0,
            .ple_proj_scale = if (ple_dim > 0) 1.0 / @sqrt(@as(f32, @floatFromInt(n_embd))) else 0.0,
            .inv_sqrt_embd = 1.0 / @sqrt(@as(f32, @floatFromInt(n_embd))),
            .fmt = f,
            .be = be,
            .allocator = allocator,
            .eos_token_id = eos_token_id,
            .n_head = sl_n_head,
            .n_head_kv = sl_n_kv_head,
            .max_seq_len = max_sl,
            .tiered_cache = tiered_cache,
            .mlx_bits = f.getMetaU32("bits") orelse default_mlx_bits,
            // Gemma4 always uses norm_add_one=false: both GGUF and SafeTensors store
            // raw norm weights.
            .norm_add_one = false,
        };

        // ── Per-layer KV cache allocation ──────────────────────────
        // Gemma 4 has per-layer varying kvd (sliding and global layers use different nkv*hd).
        // Allocate raw KV buffers per layer with the correct dimensions.
        // Shared layers point to their source layer's buffers.
        // The errdefer must cover mid-loop OOM: if iteration i
        // fails, iterations 0..i-1 have already allocated per-layer buffers
        // that would otherwise leak (for-body errdefers are scoped per iteration).
        self.layer_keys = try allocator.alloc([]f32, nl);
        self.layer_values = try allocator.alloc([]f32, nl);
        @memset(self.layer_keys, &.{});
        @memset(self.layer_values, &.{});
        errdefer {
            for (0..nl) |i| {
                if (self.kv_source[i] == i) {
                    if (self.layer_keys[i].len > 0) allocator.free(self.layer_keys[i]);
                    if (self.layer_values[i].len > 0) allocator.free(self.layer_values[i]);
                }
            }
            allocator.free(self.layer_keys);
            allocator.free(self.layer_values);
        }

        for (0..nl) |i| {
            const is_gl = layer_is_global[i];
            const lnkv: usize = per_layer_n_kv_head[i];
            const lhd: usize = if (is_gl) gl_head_dim else sl_head_dim;
            self.layer_kvd[i] = lnkv * lhd;

            if (kv_source[i] != i) {
                // Shared layer, will be redirected to source in getLayerKvView
                self.layer_keys[i] = &.{};
                self.layer_values[i] = &.{};
            } else {
                // A sliding-window layer can never read past its window, so
                // it holds two windows rather than the whole context and
                // compacts when it reaches the end (src/kvcache/window.zig).
                // At a 32k context with a 1024 window that is 16x less per
                // sliding layer, and most of Gemma 4's layers are sliding.
                const slots = if (!is_gl and sliding_window > 0)
                    kv_window.capacityFor(sliding_window, default_chunk_size, max_sl)
                else
                    max_sl;
                self.layer_kv_cap[i] = slots;
                const slot_size = slots * self.layer_kvd[i];
                self.layer_keys[i] = try allocator.alloc(f32, slot_size);
                self.layer_values[i] = try allocator.alloc(f32, slot_size);
            }
        }

        // PagedKvCache still needed for Model vtable (ensureKvBlock, resetKvCache)
        // but actual KV data goes through layer_keys/layer_values.
        if (tiered_cache) |tc| {
            var ta = TieredBlockAllocator.init(tc, allocator);
            self.seq_table = try ta.allocateSeqTable(nl);
            errdefer ta.freeSeqTable(&self.seq_table);
            try ta.appendBlock(&self.seq_table);
            self.tiered_block_allocator = ta;
        } else {
            const paged_block_size: u16 = 256;
            const blocks_per_layer = @divCeil(max_sl, paged_block_size);
            const num_blocks = nl * blocks_per_layer;
            const block_size = paged_block_size;
            self.paged_cache = try PagedKvCache.init(allocator, nl, kv_dim_for_cache, num_blocks, block_size);
            errdefer self.paged_cache.deinit();
            self.block_allocator = BlockAllocator.init(&self.paged_cache, allocator);
            self.seq_table = try self.block_allocator.allocateSeqTable(nl);
            errdefer self.block_allocator.freeSeqTable(&self.seq_table);
            try model_mod.reservePagedKvBlocks(&self.block_allocator, &self.seq_table, self.max_seq_len);
        }
        errdefer {
            if (self.tiered_block_allocator) |*ta| {
                ta.freeSeqTable(&self.seq_table);
            } else {
                self.block_allocator.freeSeqTable(&self.seq_table);
                self.paged_cache.deinit();
            }
        }

        // ── Working buffer allocation ────────────────────────────
        self.hidden = try allocator.alloc(f32, n_embd);
        errdefer allocator.free(self.hidden);
        self.hidden_pre_norm = try allocator.alloc(f32, n_embd);
        errdefer allocator.free(self.hidden_pre_norm);
        self.hidden2 = try allocator.alloc(f32, n_embd);
        errdefer allocator.free(self.hidden2);
        self.q_buf = try allocator.alloc(f32, max_qkv_dim);
        errdefer allocator.free(self.q_buf);
        self.k_buf = try allocator.alloc(f32, max_kv_dim);
        errdefer allocator.free(self.k_buf);
        self.v_buf = try allocator.alloc(f32, max_kv_dim);
        errdefer allocator.free(self.v_buf);
        self.attn_out = try allocator.alloc(f32, max_qkv_dim);
        errdefer allocator.free(self.attn_out);
        // MoE expert buffers: ff_buf sized to moe_intermediate (0 for dense-only models),
        // ff_buf2 sized to max(moe_intermediate, n_embd), reused for up-proj and down-proj
        const moe_buf_size = @max(moe_intermediate, 1); // Avoid zero-length alloc
        self.ff_buf = try allocator.alloc(f32, moe_buf_size);
        errdefer allocator.free(self.ff_buf);
        self.ff_buf2 = try allocator.alloc(f32, @max(moe_buf_size, n_embd));
        errdefer allocator.free(self.ff_buf2);
        // Dense FFN buffers, sized to the max per-layer FFN dimension
        self.dense_gate = try allocator.alloc(f32, dense_ff_dim);
        errdefer allocator.free(self.dense_gate);
        self.dense_up = try allocator.alloc(f32, dense_ff_dim);
        errdefer allocator.free(self.dense_up);
        self.dense_out = try allocator.alloc(f32, n_embd);
        errdefer allocator.free(self.dense_out);
        self.router_input = try allocator.alloc(f32, n_embd);
        errdefer allocator.free(self.router_input);
        const router_buf_size = @max(n_experts, 1); // Avoid zero-length alloc
        self.router_buf = try allocator.alloc(f32, router_buf_size);
        errdefer allocator.free(self.router_buf);
        self.logits_buf = try allocator.alloc(f32, vocab_size);
        errdefer allocator.free(self.logits_buf);
        self.scores = try allocator.alloc(f32, max_sl);
        errdefer allocator.free(self.scores);

        // PLE buffers, only allocated when PLE is active
        if (ple_dim > 0) {
            self.ple_gate_buf = try allocator.alloc(f32, ple_dim);
            errdefer allocator.free(self.ple_gate_buf);
            self.ple_combined = try allocator.alloc(f32, nl * ple_dim);
            errdefer allocator.free(self.ple_combined);
        }
        errdefer if (self.ple_dim > 0) {
            allocator.free(self.ple_gate_buf);
            allocator.free(self.ple_combined);
        };

        // Prefill buffers use page allocator for GPU compatibility (Metal's
        // newBufferWithBytesNoCopy requires page-aligned pointers).
        const pa = std.heap.page_allocator;
        const cs: usize = default_chunk_size;
        self.pf_hidden = try pa.alloc(f32, cs * n_embd);
        errdefer pa.free(self.pf_hidden);
        self.pf_hidden2 = try pa.alloc(f32, cs * n_embd);
        errdefer pa.free(self.pf_hidden2);
        self.pf_q = try pa.alloc(f32, cs * max_qkv_dim);
        errdefer pa.free(self.pf_q);
        self.pf_k = try pa.alloc(f32, cs * max_kv_dim);
        errdefer pa.free(self.pf_k);
        self.pf_v = try pa.alloc(f32, cs * max_kv_dim);
        errdefer pa.free(self.pf_v);
        self.pf_attn_out = try pa.alloc(f32, cs * max_qkv_dim);
        errdefer pa.free(self.pf_attn_out);
        self.pf_ff_gate = try pa.alloc(f32, cs * dense_ff_dim);
        errdefer pa.free(self.pf_ff_gate);
        self.pf_ff_up = try pa.alloc(f32, cs * dense_ff_dim);
        errdefer pa.free(self.pf_ff_up);
        self.pf_positions = try pa.alloc(u32, cs);
        errdefer pa.free(self.pf_positions);

        // Pre-populate norm cache
        self.warmNormCache();

        return self;
    }

    /// Release all heap allocations owned by this model.
    pub fn deinit(self: *Gemma4Model) void {
        self.be.sync();
        // Extra KV sequences first, and put slot 0 back in place so the
        // per-layer free below releases the buffers init allocated rather
        // than whichever slot happened to be active.
        if (self.active_kv_slot != 0) {
            self.kv_slots[self.active_kv_slot] = self.liveKvSlot();
            if (self.kv_slots[0]) |zero| {
                self.installKvSlot(zero);
                self.kv_slots[0] = null;
            }
            self.active_kv_slot = 0;
        }
        for (&self.kv_slots) |*maybe| {
            if (maybe.*) |s| {
                self.freeKvSlot(s);
                maybe.* = null;
            }
        }
        // Free per-layer KV cache
        for (0..self.n_layers) |i| {
            if (self.kv_source[i] == i) {
                if (self.layer_keys[i].len > 0) self.allocator.free(self.layer_keys[i]);
                if (self.layer_values[i].len > 0) self.allocator.free(self.layer_values[i]);
            }
        }
        if (self.layer_keys.len > 0) self.allocator.free(self.layer_keys);
        if (self.layer_values.len > 0) self.allocator.free(self.layer_values);
        // Free PagedKvCache (still used by vtable)
        if (self.tiered_block_allocator) |*ta| {
            ta.freeSeqTable(&self.seq_table);
        } else {
            self.block_allocator.freeSeqTable(&self.seq_table);
            self.paged_cache.deinit();
        }
        // Free cached norm weight conversions
        for (self.norm_cache[0..self.norm_cache_len]) |entry| self.allocator.free(entry.data);
        // Free PLE buffers
        if (self.ple_gate_buf.len > 0) self.allocator.free(self.ple_gate_buf);
        if (self.ple_combined.len > 0) self.allocator.free(self.ple_combined);
        // Free image batch buffer
        if (self.image_hidden.len > 0) self.allocator.free(self.image_hidden);
        // Free eviction scratch buffers
        if (self.eviction_scores.len > 0) self.allocator.free(self.eviction_scores);
        if (self.eviction_keep.len > 0) self.allocator.free(self.eviction_keep);
        if (self.tri_scratch.len > 0) self.allocator.free(self.tri_scratch);
        // Free prefill buffers (page allocator)
        const pa = std.heap.page_allocator;
        const pf_bufs = .{
            &self.pf_hidden, &self.pf_hidden2,  &self.pf_q,       &self.pf_k,
            &self.pf_v,      &self.pf_attn_out, &self.pf_ff_gate, &self.pf_ff_up,
        };
        inline for (pf_bufs) |buf| if (buf.len > 0) pa.free(buf.*);
        if (self.pf_positions.len > 0) pa.free(self.pf_positions);
        // Free working buffers
        const bufs = .{
            &self.hidden,       &self.hidden_pre_norm, &self.hidden2,
            &self.q_buf,        &self.k_buf,           &self.v_buf,
            &self.attn_out,     &self.ff_buf,          &self.ff_buf2,
            &self.dense_gate,   &self.dense_up,        &self.dense_out,
            &self.router_input, &self.router_buf,      &self.logits_buf,
            &self.scores,
        };
        inline for (bufs) |buf| self.allocator.free(buf.*);
    }

    /// Wrap this model in the generic `Model` interface.
    pub fn model(self: *Gemma4Model) Model {
        return Model.from(Gemma4Model, self);
    }

    // ── Forward pass ──────────────────────────────────────────────

    /// Run one decode step, returning the argmax next-token ID.
    /// Processes token through embedding, all layers (attention + FFN/MoE),
    /// final norm, LM head, softcapping, and argmax.
    pub fn forward(self: *Gemma4Model, token_id: u32) !u32 {
        if (self.kv_seq_len >= self.max_seq_len) {
            if (self.kv_eviction_budget > 0) {
                try self.evictKvCache();
            } else {
                return error.KVCacheFull;
            }
        } else if (self.kv_eviction_budget > 0 and
            self.kv_seq_len > self.kv_eviction_budget and
            self.kv_seq_len % kv_evict.compression_interval == 0)
        {
            // Periodic compression: evict before cache is full (every 128 tokens).
            // This maintains the budget continuously rather than waiting for overflow.
            try self.evictKvCache();
        }

        try model_mod.ensureKvBlock(self);

        // Ensure deferred FFN residual state is clean at start of each forward pass.
        self.pending_ffn_residual = false;

        // Check if this is an image token, if so, skip embedding lookup
        // entirely and use the pre-computed visual embedding directly.
        // This matches llama.cpp's ubatch.token=false path where embedding
        // lookup and sqrt(n_embd) scaling are both skipped for vision inputs.
        var t = self.perf.start();
        var is_image_token = false;
        if (self.image_embeddings) |vis_embd| {
            if (self.image_pad_token_id != 0 and token_id == self.image_pad_token_id) {
                const idx = self.visual_token_idx;
                if (idx < self.n_visual_tokens) {
                    const offset = @as(usize, idx) * self.n_embd;
                    const end = offset + self.n_embd;
                    if (end <= vis_embd.len) {
                        @memcpy(self.hidden, vis_embd[offset..end]);
                        is_image_token = true;
                    }
                    self.visual_token_idx = idx + 1;
                }
            }
        }
        if (!is_image_token) {
            self.embLookup(token_id);
        }
        self.perf.end(.emb_lookup, t);

        // PLE: compute per-layer embeddings from token + context projection.
        // For image tokens, use padding token (ID=0), matching llama.cpp
        // which uses tok_embd_per_layer[0] as fallback for non-token inputs.
        if (self.ple_dim > 0) {
            t = self.perf.start();
            const ple_token = if (is_image_token) @as(u32, 0) else token_id;
            self.computePleEmbeddings(ple_token);
            self.perf.end(.emb_lookup, t);
        }

        for (0..self.n_layers) |li| {
            if (self.cancelled.load(.monotonic)) return error.Cancelled;
            const l: u32 = @intCast(li);
            if (l >= self.layer_skip_start and l < self.layer_skip_end) continue;
            self.fmt.prefetchLayer(@intCast(li + 1));
            try self.attention(l);
            try self.dualFfnLayer(l);
        }

        // Flush any deferred FFN residual from the last layer before output norm.
        if (self.pending_ffn_residual) {
            self.be.add(self.hidden.ptr, self.dense_out.ptr, self.hidden.ptr, self.n_embd);
            self.pending_ffn_residual = false;
        }

        // Save pre-output-norm hidden state for EAGLE-3 speculative decoding.
        // The residual stream before the final rmsNorm carries magnitude information
        // that post-norm suppresses, providing richer conditioning for draft models.
        self.be.sync();
        @memcpy(self.hidden_pre_norm, self.hidden);

        // Final RMSNorm → LM head → softcap → argmax
        t = self.perf.start();
        const norm_w = self.fmt.getTensor("output_norm.weight") orelse return error.MissingTensor;
        self.be.rmsNorm(self.hidden.ptr, self.normAsF32(norm_w, self.n_embd), self.hidden.ptr, self.hidden.len, self.rms_eps);
        self.perf.end(.rms_norm, t);

        t = self.perf.start();
        const out_w = self.fmt.getTensor("output.weight") orelse
            self.fmt.getTensor("token_embd.weight") orelse return error.MissingTensor;
        self.doGemv(self.hidden.ptr, out_w, self.logits_buf.ptr, self.vocab_size, self.n_embd);
        self.perf.end(.gemv_ffn, t);

        self.be.sync();
        if (self.final_logit_softcap > 0.0) self.applySoftcap();

        self.kv_seq_len += 1;
        self.perf.addToken();
        return math_ops.argmax(self.logits_buf);
    }

    /// Prefill: process all prompt tokens and return argmax of the last
    /// token's logits.
    ///
    /// When image embeddings are set, detects contiguous runs of image pad
    /// tokens and routes them through forwardImageBatch() for non-causal
    /// (bidirectional) attention. Text tokens use batched or sequential
    /// forward depending on chunk_size and model variant.
    ///
    /// Batched prefill uses GEMM for projection layers (Q/K/V/O, FFN gate/up/down),
    /// giving N x speedup over sequential GEMV. SDPA remains sequential (each token
    /// attends to all previous). MoE layers fall back to per-token routing.
    pub fn prefill(self: *Gemma4Model, token_ids: []const u32) !u32 {
        if (token_ids.len == 0) return error.MissingTensor;
        if (self.kv_seq_len + token_ids.len > self.max_seq_len) return error.KVCacheFull;

        const pad_id = self.image_pad_token_id;
        const has_image = self.image_embeddings != null and pad_id != 0 and self.n_visual_tokens > 0;

        // Check if GEMM is available for this model's weight dtype.
        // MLX-quantized weights fall back to sequential GEMV (no GEMM kernel).
        const emb_dtype = (self.fmt.getTensor("token_embd.weight") orelse return error.MissingTensor).dtype;
        const has_gemm = switch (emb_dtype) {
            .f32, .bf16, .f16, .q8_0, .q4_0, .q4_k, .q5_k, .q6_k => true,
            else => false,
        };
        // chunk_size is set after init (ModelStorage.setChunkSize); the pf_*
        // buffers and the sliding-layer KV headroom hold default_chunk_size.
        const cs: usize = if (has_gemm) @min(self.chunk_size, default_chunk_size) else 1;

        // Fall back to sequential for: MoE, PLE, no GEMM, or single token.
        // Gemma 4 12B (sequential_prefill_min_layers layers) prefills
        // sequentially: batched prefill shows the same convergence issue.
        // Image-containing sequences use the interleaved chunked path below when has_gemm.
        if (self.n_experts > 0 or self.ple_dim > 0 or cs <= 1 or token_ids.len == 1 or self.n_layers >= sequential_prefill_min_layers) {
            var last: u32 = 0;
            var i: usize = 0;
            while (i < token_ids.len) {
                if (has_image and token_ids[i] == pad_id) {
                    var run_end = i + 1;
                    while (run_end < token_ids.len and token_ids[run_end] == pad_id) : (run_end += 1) {}
                    const n_img: u32 = @intCast(run_end - i);
                    try self.forwardImageBatch(n_img);
                    last = 0;
                    i = run_end;
                } else {
                    last = try self.forward(token_ids[i]);
                    i += 1;
                }
            }
            return last;
        }

        // Batched prefill for dense models (E2B, E4B).
        // For vision sequences (has_image), interleave text chunks with image batches:
        //   text span → prefillChunk (GEMM) → image span → forwardImageBatch → repeat.
        // This extends chunked prefill to VLMs (TGI v3.3.0 approach).
        const e: usize = self.n_embd;
        // Final hidden state of the last token processed: the last row of the
        // last text chunk, or of the last image batch when the prompt ends in
        // image pads. Each later chunk or batch replaces it.
        var last_hidden: []const f32 = &.{};
        var offset: usize = 0;
        while (offset < token_ids.len) {
            if (has_image and token_ids[offset] == pad_id) {
                // Image token run: find its extent and process with forwardImageBatch
                var run_end = offset + 1;
                while (run_end < token_ids.len and token_ids[run_end] == pad_id) : (run_end += 1) {}
                const n_img: u32 = @intCast(run_end - offset);
                try self.forwardImageBatch(n_img);
                last_hidden = self.image_hidden[(n_img - 1) * e ..][0..e];
                offset = run_end;
            } else {
                // Text span: find how many non-image tokens, then chunk-process
                var span_end = offset + 1;
                while (span_end < token_ids.len and !(has_image and token_ids[span_end] == pad_id)) : (span_end += 1) {}
                const span = token_ids[offset..span_end];
                var span_off: usize = 0;
                while (span_off < span.len) {
                    const chunk_len = @min(cs, span.len - span_off);
                    try self.prefillChunk(span[span_off..][0..chunk_len], @intCast(self.kv_seq_len));
                    last_hidden = self.pf_hidden[(chunk_len - 1) * e ..][0..e];
                    span_off += chunk_len;
                }
                offset = span_end;
            }
        }

        // Final: rmsNorm + logits on the LAST token only
        @memcpy(self.hidden, last_hidden);
        self.be.sync();
        @memcpy(self.hidden_pre_norm, self.hidden);

        const norm_w = self.fmt.getTensor("output_norm.weight") orelse return error.MissingTensor;
        self.be.rmsNorm(self.hidden.ptr, self.normAsF32(norm_w, e), self.hidden.ptr, e, self.rms_eps);

        const out_w = self.fmt.getTensor("output.weight") orelse
            self.fmt.getTensor("token_embd.weight") orelse return error.MissingTensor;
        self.doGemv(self.hidden.ptr, out_w, self.logits_buf.ptr, self.vocab_size, e);

        self.be.sync();
        if (self.final_logit_softcap > 0.0) self.applySoftcap();

        // prefillChunk and forwardImageBatch already advanced kv_seq_len.
        self.perf.addToken();
        return math_ops.argmax(self.logits_buf);
    }

    // ── Batched prefill (dense models only) ─────────────────────────

    /// Process a chunk of tokens through all layers using batched GEMM.
    /// Embedding + per-layer (attention + dense FFN) with GEMM for projections.
    /// SDPA and PLE remain sequential per token.
    fn prefillChunk(self: *Gemma4Model, token_ids: []const u32, base_pos: u32) !void {
        const n_tok = token_ids.len;
        const e: usize = self.n_embd;

        // Ensure KV blocks allocated for all new positions
        for (0..n_tok) |t| {
            self.kv_seq_len = base_pos + t;
            try model_mod.ensureKvBlock(self);
        }

        // Embedding lookup for all tokens + Gemma scaling
        for (token_ids, 0..) |tid, t| {
            self.embLookup(tid);
            @memcpy(self.pf_hidden[t * e ..][0..e], self.hidden);
        }

        // Build position array
        for (0..n_tok) |t| {
            self.pf_positions[t] = base_pos + @as(u32, @intCast(t));
        }

        // PLE: compute ple_combined once per token from initial embeddings.
        // Must happen BEFORE layers since computePleEmbeddings uses hidden for context proj.
        // For batched prefill, we process last token's PLE (only its output matters for decode).
        // All prefill tokens except the last are discarded anyway, only KV cache persists.
        if (self.ple_dim > 0 and n_tok > 0) {
            @memcpy(self.hidden, self.pf_hidden[(n_tok - 1) * e ..][0..e]);
            self.computePleEmbeddings(token_ids[n_tok - 1]);
        }

        for (0..self.n_layers) |li| {
            if (self.cancelled.load(.monotonic)) return error.Cancelled;
            self.fmt.prefetchLayer(@intCast(li + 1));
            try self.prefillAttention(@intCast(li), n_tok);
            try self.prefillDenseFfn(@intCast(li), n_tok);

            // PLE: apply per-token (gate depends on per-token hidden state)
            if (self.ple_dim > 0) {
                for (0..n_tok) |t| {
                    @memcpy(self.hidden, self.pf_hidden[t * e ..][0..e]);
                    try self.applyPle(@intCast(li));
                    @memcpy(self.pf_hidden[t * e ..][0..e], self.hidden);
                }
            }

            // Layer output scale (per-token)
            if (self.fmt.layerTensor(@intCast(li), "layer_output_scale.weight")) |scale_t| {
                self.be.sync();
                const scale_val: f32 = blk: {
                    if (scale_t.dtype == .bf16) {
                        const ptr: *const u16 = @ptrCast(@alignCast(scale_t.data_ptr));
                        break :blk quant.bf16ToF32(ptr.*);
                    } else {
                        const ptr: *const f32 = @ptrCast(@alignCast(scale_t.data_ptr));
                        break :blk ptr.*;
                    }
                };
                for (0..n_tok) |t| {
                    math_ops.simdScaleF32(self.pf_hidden.ptr + t * e, scale_val, e);
                }
            }
        }

        self.kv_seq_len = base_pos + n_tok;
    }

    /// Batched attention: rmsNorm → Q/K/V GEMM → per-head QK norm → RoPE →
    /// sequential SDPA → output GEMM → post-norm → residual.
    fn prefillAttention(self: *Gemma4Model, li: u32, n_tok: usize) !void {
        const e: usize = self.n_embd;
        const is_global = self.layer_is_global[li];
        const has_own_kv = (self.kv_source[li] == li);

        // Select attention dimensions based on layer type
        const src_layer = self.kv_source[li];
        const src_is_global = self.layer_is_global[src_layer];
        const nh: usize = if (is_global) self.gl_n_head else self.sl_n_head;
        const nkv: usize = self.per_layer_n_kv_head[src_layer];
        const hd: usize = if (src_is_global) self.gl_head_dim else self.sl_head_dim;
        const qkv_dim = nh * hd;
        const kv_dim = nkv * hd;

        // 1. Batched pre-attention RMSNorm
        const norm_w = self.fmt.layerTensor(li, "attn_norm.weight") orelse return error.MissingTensor;
        self.be.rmsNormBatched(self.pf_hidden.ptr, self.normAsF32(norm_w, e), self.pf_hidden2.ptr, n_tok, e, self.rms_eps);

        // 2. Q projection: GEMM [n_tok, e] @ W^T → [n_tok, qkv_dim]
        const qw = self.fmt.layerTensor(li, "attn_q.weight") orelse return error.MissingTensor;
        self.doGemm(self.pf_hidden2.ptr, qw, self.pf_q.ptr, n_tok, qkv_dim, e);

        // 3. K/V projections (only for layers that own their KV cache)
        if (has_own_kv) {
            const kw = self.fmt.layerTensor(li, "attn_k.weight") orelse return error.MissingTensor;
            const vw = self.fmt.layerTensor(li, "attn_v.weight");
            self.doGemm(self.pf_hidden2.ptr, kw, self.pf_k.ptr, n_tok, kv_dim, e);
            if (vw) |vw_t| {
                self.doGemm(self.pf_hidden2.ptr, vw_t, self.pf_v.ptr, n_tok, kv_dim, e);
            }

            // Per-head QK RMSNorm: treat n_tok*n_heads as total heads.
            // For tied K=V: copy K to V AFTER K norm so V = k_norm(K_proj(x)).
            if (self.fmt.layerTensor(li, "attn_q_norm.weight")) |qn| {
                self.be.rmsNormMulti(self.pf_q.ptr, self.normAsF32(qn, hd), n_tok * nh, hd, self.rms_eps);
            }
            if (self.fmt.layerTensor(li, "attn_k_norm.weight")) |kn| {
                self.be.rmsNormMulti(self.pf_k.ptr, self.normAsF32(kn, hd), n_tok * nkv, hd, self.rms_eps);
            }
            if (vw == null) {
                // Tied K=V: copy K (after k_norm) then apply plain RMSNorm to V.
                self.be.sync();
                @memcpy(self.pf_v[0 .. n_tok * kv_dim], self.pf_k[0 .. n_tok * kv_dim]);
                rmsNormPlainMulti(self.pf_v.ptr, n_tok * nkv, hd, self.rms_eps);
            }

            // Batched RoPE for Q and K
            if (is_global) {
                const rd: usize = @intFromFloat(@floor(@as(f32, @floatFromInt(self.gl_head_dim)) * self.gl_partial_rotary));
                const rd_even = rd & ~@as(usize, 1);
                if (rd_even > 0) {
                    self.be.ropeBatched(self.pf_q.ptr, self.pf_positions.ptr, n_tok, nh, hd, rd_even, self.gl_rope_theta);
                    self.be.ropeBatched(self.pf_k.ptr, self.pf_positions.ptr, n_tok, nkv, hd, rd_even, self.gl_rope_theta);
                }
            } else {
                const rd: usize = self.sl_rope_dim;
                self.be.ropeBatched(self.pf_q.ptr, self.pf_positions.ptr, n_tok, nh, hd, rd, self.sl_rope_theta);
                self.be.ropeBatched(self.pf_k.ptr, self.pf_positions.ptr, n_tok, nkv, hd, rd, self.sl_rope_theta);
            }

            // Write K/V to cache for all tokens. Reserve the whole batch
            // first so a sliding layer's base is fixed for every write below
            // and for the attention loop that reads them back.
            self.be.sync();
            if (n_tok > 0) _ = self.prepareKvBatch(li, self.pf_positions[0], n_tok);
            const kv_base = self.kvBase(li);
            const kv_view = self.getLayerKvView(li);
            for (0..n_tok) |t| {
                const pos = @as(usize, self.pf_positions[t]) - kv_base;
                const k_off = pos * kv_dim;
                const v_off = pos * kv_dim;
                @memcpy(kv_view.keys[k_off..][0..kv_dim], self.pf_k[t * kv_dim ..][0..kv_dim]);
                @memcpy(kv_view.values[v_off..][0..kv_dim], self.pf_v[t * kv_dim ..][0..kv_dim]);
            }
        } else {
            // Shared layer: Q norm + RoPE only (no K/V computed)
            if (self.fmt.layerTensor(li, "attn_q_norm.weight")) |qn| {
                self.be.rmsNormMulti(self.pf_q.ptr, self.normAsF32(qn, hd), n_tok * nh, hd, self.rms_eps);
            }
            if (is_global) {
                const rd: usize = @intFromFloat(@floor(@as(f32, @floatFromInt(self.gl_head_dim)) * self.gl_partial_rotary));
                const rd_even = rd & ~@as(usize, 1);
                if (rd_even > 0) {
                    self.be.ropeBatched(self.pf_q.ptr, self.pf_positions.ptr, n_tok, nh, hd, rd_even, self.gl_rope_theta);
                }
            } else {
                const rd: usize = self.sl_rope_dim;
                self.be.ropeBatched(self.pf_q.ptr, self.pf_positions.ptr, n_tok, nh, hd, rd, self.sl_rope_theta);
            }
        }

        // 5. Sequential SDPA (each token attends to all previous + itself)
        // Sync to ensure GEMM/RoPE results are on CPU before reading pf_q/pf_k/pf_v.
        self.be.sync();
        const kv_view = self.getLayerKvView(li);
        const kv_keys_bytes: []u8 = std.mem.sliceAsBytes(kv_view.keys);
        const kv_values_bytes: []u8 = std.mem.sliceAsBytes(kv_view.values);
        const scale: f32 = attn_scale;

        // Local coordinates: the write loop above fixed this layer's base
        // for the whole batch, so every index here is relative to it.
        const attn_base = self.kvBase(li);
        for (0..n_tok) |t| {
            const pos = @as(usize, self.pf_positions[t]) - attn_base;
            const sl = pos + 1;

            // For shared layers, re-read source K/V at current position
            if (!has_own_kv) {
                const k_off = pos * kv_dim;
                const v_off = pos * kv_dim;
                @memcpy(self.k_buf[0..kv_dim], kv_view.keys[k_off..][0..kv_dim]);
                @memcpy(self.v_buf[0..kv_dim], kv_view.values[v_off..][0..kv_dim]);
            } else {
                // Copy this token's K/V from pf buffers (already written to cache, but SDPA
                // also needs the "new" K/V for the append path)
                @memcpy(self.k_buf[0..kv_dim], self.pf_k[t * kv_dim ..][0..kv_dim]);
                @memcpy(self.v_buf[0..kv_dim], self.pf_v[t * kv_dim ..][0..kv_dim]);
            }

            // Copy this token's Q from pf_q
            @memcpy(self.q_buf[0..qkv_dim], self.pf_q[t * qkv_dim ..][0..qkv_dim]);

            // Every sliding-window layer takes the window now, whatever the
            // head dim. `scaledDotProductAttention` turns a window that ends
            // at the current position into a shifted cache base and keeps
            // the backend's fused kernel, so there is no longer a reason to
            // skip the window for small heads and attend to the whole
            // sequence instead.
            if (!is_global and self.sliding_window > 0) {
                const win: usize = @min(sl, self.sliding_window);
                const start: usize = if (sl > self.sliding_window) sl - self.sliding_window else 0;
                attn_ops.scaledDotProductAttentionWindowed(
                    self.q_buf.ptr,
                    kv_keys_bytes,
                    kv_values_bytes,
                    self.k_buf[0..kv_dim],
                    self.v_buf[0..kv_dim],
                    self.attn_out.ptr,
                    self.scores.ptr,
                    nh,
                    nkv,
                    hd,
                    pos,
                    scale,
                    self.be,
                    .{ .start = start, .len = win },
                    .f32,
                    .f32,
                );
            } else if (hd > gpu_sdpa_max_head_dim) {
                attn_ops.scaledDotProductAttentionWindowed(
                    self.q_buf.ptr,
                    kv_keys_bytes,
                    kv_values_bytes,
                    self.k_buf[0..kv_dim],
                    self.v_buf[0..kv_dim],
                    self.attn_out.ptr,
                    self.scores.ptr,
                    nh,
                    nkv,
                    hd,
                    pos,
                    scale,
                    self.be,
                    .{ .start = 0, .len = sl },
                    .f32,
                    .f32,
                );
            } else {
                attn_ops.scaledDotProductAttentionWindowed(
                    self.q_buf.ptr,
                    kv_keys_bytes,
                    kv_values_bytes,
                    self.k_buf[0..kv_dim],
                    self.v_buf[0..kv_dim],
                    self.attn_out.ptr,
                    self.scores.ptr,
                    nh,
                    nkv,
                    hd,
                    pos,
                    scale,
                    self.be,
                    null,
                    .f32,
                    .f32,
                );
            }

            // Copy attention output to pf_attn_out
            self.be.sync();
            @memcpy(self.pf_attn_out[t * qkv_dim ..][0..qkv_dim], self.attn_out[0..qkv_dim]);
        }

        // 6. Output projection: GEMM [n_tok, qkv_dim] @ W^T → [n_tok, e]
        const ow = self.fmt.layerTensor(li, "attn_output.weight") orelse return error.MissingTensor;
        self.doGemm(self.pf_attn_out.ptr, ow, self.pf_hidden2.ptr, n_tok, e, qkv_dim);

        // 7. Post-attention norm + residual (batched)
        if (self.fmt.layerTensor(li, "post_attention_norm.weight")) |post_norm| {
            self.be.rmsNormBatched(self.pf_hidden2.ptr, self.normAsF32(post_norm, e), self.pf_hidden2.ptr, n_tok, e, self.rms_eps);
        }
        self.be.add(self.pf_hidden.ptr, self.pf_hidden2.ptr, self.pf_hidden.ptr, n_tok * e);
    }

    /// Batched dense FFN: pre-norm → gate/up GEMM → GELU*mul → down GEMM →
    /// post-norms → residual. MoE layers are not supported in batched mode.
    fn prefillDenseFfn(self: *Gemma4Model, li: u32, n_tok: usize) !void {
        const e: usize = self.n_embd;
        const ff: usize = self.per_layer_ff_dim[li];

        // Pre-FFN RMSNorm (batched)
        const norm_w = self.fmt.layerTensor(li, "ffn_norm.weight") orelse return error.MissingTensor;
        self.be.rmsNormBatched(self.pf_hidden.ptr, self.normAsF32(norm_w, e), self.pf_hidden2.ptr, n_tok, e, self.rms_eps);

        // Gate + Up projections: GEMM [n_tok, e] → [n_tok, ff]
        const gw = self.fmt.layerTensor(li, "ffn_gate.weight") orelse return error.MissingTensor;
        const uw = self.fmt.layerTensor(li, "ffn_up.weight") orelse return error.MissingTensor;
        self.doGemm(self.pf_hidden2.ptr, gw, self.pf_ff_gate.ptr, n_tok, ff, e);
        self.doGemm(self.pf_hidden2.ptr, uw, self.pf_ff_up.ptr, n_tok, ff, e);

        // GELU activation + element-wise multiply (batched: n_tok * ff elements)
        self.be.geluMul(self.pf_ff_gate.ptr, self.pf_ff_up.ptr, self.pf_ff_gate.ptr, n_tok * ff);

        // Down projection: GEMM [n_tok, ff] → [n_tok, e]
        const dw = self.fmt.layerTensor(li, "ffn_down.weight") orelse return error.MissingTensor;
        self.doGemm(self.pf_ff_gate.ptr, dw, self.pf_hidden2.ptr, n_tok, e, ff);

        // Post-norm for dense path (post_ffw_norm_1)
        if (self.fmt.layerTensor(li, "post_ffw_norm_1.weight")) |post_norm| {
            self.be.rmsNormBatched(self.pf_hidden2.ptr, self.normAsF32(post_norm, e), self.pf_hidden2.ptr, n_tok, e, self.rms_eps);
        }

        // Post-FFW norm (combined or dense-only path)
        if (self.fmt.layerTensor(li, "post_ffw_norm.weight")) |post_norm| {
            self.be.rmsNormBatched(self.pf_hidden2.ptr, self.normAsF32(post_norm, e), self.pf_hidden2.ptr, n_tok, e, self.rms_eps);
        }

        // Residual add (batched: n_tok * e elements)
        self.be.add(self.pf_hidden.ptr, self.pf_hidden2.ptr, self.pf_hidden.ptr, n_tok * e);
    }

    /// GEMM dispatch: Y[n_tok, n_out] = X[n_tok, n_in] @ W[n_out, n_in]^T.
    /// Falls back to sequential GEMV for MLX-quantized weights.
    fn doGemm(self: *Gemma4Model, x: [*]const f32, t: TensorInfo, y: [*]f32, n_tok: usize, n_out: usize, n_in: usize) void {
        switch (t.dtype) {
            .f32, .bf16, .f16, .q8_0, .q4_0, .q4_k, .q5_k, .q6_k => {
                self.be.gemm(x, .{ .data = t.data_ptr, .dtype = t.dtype }, y, n_tok, n_out, n_in);
            },
            else => {
                for (0..n_tok) |i| {
                    self.doGemv(x + i * n_in, t, y + i * n_out, n_out, n_in);
                }
            },
        }
    }

    /// Process a batch of image embeddings through the model with non-causal
    /// (bidirectional) attention, layer by layer.
    ///
    /// For each transformer layer:
    ///   Phase 1: Compute K/V for ALL image tokens and write to KV cache
    ///   Phase 2: For each token, compute Q, run full attention against ALL
    ///            image K/V (non-causal), then output proj + FFN + residual
    ///
    /// This matches llama.cpp's batched `llama_decode` with `causal_attn=false`.
    /// Does NOT compute final logits (image tokens don't predict next tokens).
    fn forwardImageBatch(self: *Gemma4Model, n_tokens: u32) !void {
        const np: usize = n_tokens;
        const ed: usize = self.n_embd;
        const vis_embd = self.image_embeddings orelse unreachable; // prefill calls this only when has_image

        if (self.kv_seq_len + np > self.max_seq_len) return error.KVCacheFull;

        // Ensure KV cache space
        const saved_seq_len = self.kv_seq_len;
        for (0..np) |_| {
            try model_mod.ensureKvBlock(self);
            self.kv_seq_len += 1;
        }
        self.kv_seq_len = saved_seq_len;

        // Reuse (or grow) the persistent image hidden state buffer: [np, ed]
        const needed = np * ed;
        if (self.image_hidden.len < needed) {
            const grown = try self.allocator.alloc(f32, needed);
            if (self.image_hidden.len > 0) self.allocator.free(self.image_hidden);
            self.image_hidden = grown;
        }
        const all_hidden = self.image_hidden[0..needed];

        // Initialize hidden states from visual embeddings
        const vis_start_idx = self.visual_token_idx;
        for (0..np) |i| {
            const idx = vis_start_idx + @as(u32, @intCast(i));
            if (idx >= self.n_visual_tokens) break;
            const src_off = @as(usize, idx) * ed;
            @memcpy(all_hidden[i * ed ..][0..ed], vis_embd[src_off..][0..ed]);
        }
        self.visual_token_idx = vis_start_idx + @as(u32, @intCast(np));

        // PLE: compute once using padding token
        if (self.ple_dim > 0) self.computePleEmbeddings(0);

        const image_start = self.kv_seq_len;
        const image_end = image_start + np;

        // Process layer by layer
        for (0..self.n_layers) |li| {
            if (self.cancelled.load(.monotonic)) return error.Cancelled;
            self.fmt.prefetchLayer(@intCast(li + 1));

            const layer_idx: u32 = @intCast(li);
            const is_global = self.layer_is_global[li];
            const has_own_kv = (self.kv_source[li] == li);
            const src_layer = self.kv_source[li];
            const src_is_global = self.layer_is_global[src_layer];
            const nkv: usize = self.per_layer_n_kv_head[src_layer];
            const hd: usize = if (src_is_global) self.gl_head_dim else self.sl_head_dim;
            const kv_dim = nkv * hd;

            // Phase 1: Write ALL K/V to cache for this layer
            if (has_own_kv) {
                // Reserve the whole image before the first write, as
                // prefillAttention does: a sliding layer holds a window, not
                // the context, so slots are local to its base.
                const local0 = self.prepareKvBatch(li, image_start, np);
                const kv_view = self.getLayerKvView(li);
                if ((local0 + np) * kv_dim > kv_view.keys.len) return error.KVCacheFull;
                const kw = self.fmt.layerTensor(layer_idx, "attn_k.weight") orelse return error.MissingTensor;
                const vw = self.fmt.layerTensor(layer_idx, "attn_v.weight");
                const norm_w = self.fmt.layerTensor(layer_idx, "attn_norm.weight") orelse return error.MissingTensor;

                for (0..np) |ti| {
                    // Norm
                    const h = all_hidden[ti * ed ..][0..ed];
                    self.be.rmsNorm(h.ptr, self.normAsF32(norm_w, ed), self.hidden2.ptr, ed, self.rms_eps);

                    // K/V projection
                    self.doGemv(self.hidden2.ptr, kw, self.k_buf.ptr, kv_dim, ed);
                    if (vw) |vw_t| {
                        self.doGemv(self.hidden2.ptr, vw_t, self.v_buf.ptr, kv_dim, ed);
                    } else {
                        self.be.sync();
                        @memcpy(self.v_buf[0..kv_dim], self.k_buf[0..kv_dim]);
                    }

                    // QK norm for K
                    if (self.fmt.layerTensor(layer_idx, "attn_k_norm.weight")) |kn| {
                        self.be.rmsNormMulti(self.k_buf.ptr, self.normAsF32(kn, hd), nkv, hd, self.rms_eps);
                    }
                    if (vw == null) {
                        self.be.sync();
                        rmsNormPlainMulti(self.v_buf.ptr, nkv, hd, self.rms_eps);
                    }

                    // RoPE for K
                    const pos = image_start + ti;
                    if (is_global) {
                        const rd: usize = @intFromFloat(@floor(@as(f32, @floatFromInt(self.gl_head_dim)) * self.gl_partial_rotary));
                        const rd_even = rd & ~@as(usize, 1);
                        if (rd_even > 0) self.be.rope(self.k_buf.ptr, pos, nkv, hd, rd_even, self.gl_rope_theta);
                    } else {
                        self.be.rope(self.k_buf.ptr, pos, nkv, hd, self.sl_rope_dim, self.sl_rope_theta);
                    }

                    // Write K/V to cache
                    self.be.sync();
                    const k_off = (local0 + ti) * kv_dim;
                    const v_off = k_off;
                    @memcpy(kv_view.keys[k_off..][0..kv_dim], self.k_buf[0..kv_dim]);
                    @memcpy(kv_view.values[v_off..][0..kv_dim], self.v_buf[0..kv_dim]);
                }
            }

            // Phase 2: For each token, compute Q, run full attention, FFN
            for (0..np) |ti| {
                @memcpy(self.hidden, all_hidden[ti * ed ..][0..ed]);

                self.kv_seq_len = image_start + ti;
                self.non_causal_attn = true;
                self.image_batch_end = image_end;

                try self.attention(layer_idx);
                try self.dualFfnLayer(layer_idx);

                // Flush deferred FFN residual before saving hidden state.
                if (self.pending_ffn_residual) {
                    self.be.add(self.hidden.ptr, self.dense_out.ptr, self.hidden.ptr, ed);
                    self.pending_ffn_residual = false;
                }

                @memcpy(all_hidden[ti * ed ..][0..ed], self.hidden);
            }
        }

        self.kv_seq_len = image_end;
        self.non_causal_attn = false;
        self.image_batch_end = 0;
    }

    /// Reset the KV cache position for a new conversation.
    pub fn resetCache(self: *Gemma4Model) void {
        model_mod.resetKvCache(self);
        // A stale base would place the next sequence's first token deep into
        // the cache, or trip the assert in `place`.
        self.layer_kv_base = @splat(0);
    }

    /// Signal an in-progress forward pass to abort. Thread-safe.
    pub fn cancel(self: *Gemma4Model) void {
        model_mod.signalCancel(&self.cancelled);
    }

    /// Describe this model's cache for the prefix header, so an import can
    /// tell whether a blob belongs to it.
    fn prefixHeader(self: *const Gemma4Model, n_tokens: usize) prefix_header.Header {
        return .{
            .n_layers = self.n_layers,
            .n_tokens = @intCast(n_tokens),
            .head_dim = @intCast(self.layer_kvd[0]),
            .shape_hash = prefix_header.shapeHash(self.layer_kvd[0..self.n_layers]),
            .rope_theta_a = self.sl_rope_theta,
            .rope_theta_b = self.gl_rope_theta,
        };
    }

    /// Export KV cache for positions [0, n_tokens) into a flat byte buffer.
    /// Layout: a `prefix_header.Header` then
    /// [layer_0_keys | layer_0_values | layer_1_keys | ...] as f32. Per-layer
    /// width is `layer_kvd[i]`, so dual-attention layers may differ in byte
    /// size, which is why the header carries a shape hash rather than one
    /// width. Returns bytes written (0 if dst too small or n_tokens >
    /// kv_seq_len).
    pub fn exportKvPrefix(self: *Gemma4Model, dst: []u8, n_tokens: usize) usize {
        if (n_tokens > self.kv_seq_len or n_tokens > self.max_seq_len) return 0;
        // The blob is positions [0, n_tokens) read from slot 0 onward. Once
        // a sliding layer has compacted, slot 0 is not position 0 and the
        // older part of the prefix is gone, so there is no such blob to
        // hand out.
        if (self.anyLayerCompacted()) return 0;
        if (!prefix_header.write(dst, self.prefixHeader(n_tokens))) return 0;
        var offset: usize = prefix_header.Header.size;
        for (self.layer_keys, self.layer_values, 0..) |keys, vals, i| {
            const kvd = self.layer_kvd[i];
            const k_floats = n_tokens * kvd;
            if (k_floats > keys.len or k_floats > vals.len) return 0;
            const k_bytes = k_floats * @sizeOf(f32);
            const v_bytes = k_bytes;
            if (offset + k_bytes + v_bytes > dst.len) return 0;
            @memcpy(dst[offset..][0..k_bytes], std.mem.sliceAsBytes(keys[0..k_floats]));
            offset += k_bytes;
            @memcpy(dst[offset..][0..v_bytes], std.mem.sliceAsBytes(vals[0..k_floats]));
            offset += v_bytes;
        }
        return offset;
    }

    /// Import KV cache from a buffer (previously exported by exportKvPrefix).
    /// Sets kv_seq_len = n_tokens. Returns false on size mismatch.
    /// `n_tokens` may come from untrusted input (server query string,
    /// checkpoint file) and must never exceed the per-layer cache capacity:
    /// an oversized value would slice past `keys`/`vals` or overflow the
    /// byte-size math below.
    pub fn importKvPrefix(self: *Gemma4Model, src: []const u8, n_tokens: usize) bool {
        if (n_tokens > self.max_seq_len) return false;
        // An import writes positions [0, n_tokens) from slot 0, so it only
        // means anything on a cache whose slot 0 is still position 0. The
        // bases are reset here because a successful import defines a fresh
        // sequence; a windowed layer too small for the blob is caught by
        // the per-layer length check below.
        self.layer_kv_base = @splat(0);
        // The body arrives over POST /v1/kv_cache, so it is untrusted. A
        // length check alone lets a blob from another architecture, another
        // cache geometry or another RoPE base restore cleanly and then decode
        // nonsense; the header is what makes those a refusal.
        const incoming = prefix_header.read(src) orelse return false;
        if (!incoming.compatible(self.prefixHeader(n_tokens))) return false;
        if (incoming.n_tokens != n_tokens) return false;
        var offset: usize = prefix_header.Header.size;
        for (self.layer_keys, self.layer_values, 0..) |keys, vals, i| {
            const kvd = self.layer_kvd[i];
            const k_floats = n_tokens * kvd;
            if (k_floats > keys.len or k_floats > vals.len) return false;
            const k_bytes = k_floats * @sizeOf(f32);
            const v_bytes = k_bytes;
            if (offset + k_bytes + v_bytes > src.len) return false;
            @memcpy(std.mem.sliceAsBytes(keys[0..k_floats]), src[offset..][0..k_bytes]);
            offset += k_bytes;
            @memcpy(std.mem.sliceAsBytes(vals[0..k_floats]), src[offset..][0..v_bytes]);
            offset += v_bytes;
        }
        self.kv_seq_len = n_tokens;
        // Host KV is now the source of truth. Discrete GPU backends cache a
        // device mirror keyed by host address and would otherwise keep the
        // previous contents on the next SDPA.
        self.be.invalidateDeviceKv();
        return true;
    }

    /// Return physical block IDs from layer 0 of the current sequence table.
    pub fn getBlockTable(self: *Gemma4Model) []const u32 {
        return self.seq_table.block_table[0];
    }

    // ── Layer implementations ─────────────────────────────────────

    /// Enable KV eviction with a `budget` of kept positions (0 disables it)
    /// and allocate its scratch, so `evictKvCache` never allocates mid-decode.
    /// One-time init: `ModelStorage.initFromArch` calls it right after `init`.
    pub fn setEvictionBudget(self: *Gemma4Model, budget: u32) error{OutOfMemory}!void {
        self.kv_eviction_budget = budget;
        if (budget == 0 or self.eviction_scores.len > 0) return;
        self.eviction_scores = try self.allocator.alloc(f32, self.max_seq_len);
        errdefer {
            self.allocator.free(self.eviction_scores);
            self.eviction_scores = &.{};
        }
        self.eviction_keep = try self.allocator.alloc(bool, self.max_seq_len);
        errdefer {
            self.allocator.free(self.eviction_keep);
            self.eviction_keep = &.{};
        }
        // TriAttention scoring scratch: calibrations arrive after init.
        self.tri_scratch = try self.allocator.alloc(f32, self.n_head * self.max_seq_len);
    }

    /// Evict low-value positions from the KV cache when it is full.
    ///
    /// Scores all cached positions by their layer-0 K-vector L2 norm, then
    /// selects which positions to keep (always preserving attention sinks and
    /// recent context), and compacts every per-layer K and V cache in place.
    /// Updates `kv_seq_len` to reflect the new (shorter) sequence length.
    ///
    /// Scratch buffers come from `setEvictionBudget`, so eviction itself
    /// allocates nothing on the decode path.
    fn evictKvCache(self: *Gemma4Model) !void {
        const seq_len = self.kv_seq_len;
        if (seq_len == 0) return;

        // Eviction scores and rewrites positions by absolute index. Once a
        // sliding layer has compacted, slot 0 is no longer position 0, so
        // those indices name the wrong tokens. The two do not compose yet;
        // skipping is the safe half, since the window has already dropped
        // what eviction would have been choosing between on those layers.
        if (self.anyLayerCompacted()) {
            if (!self.evict_window_warned) {
                self.evict_window_warned = true;
                std.log.warn("kv eviction skipped: a sliding-window layer has compacted its cache, and eviction indexes by absolute position", .{});
            }
            return;
        }

        std.debug.assert(self.eviction_scores.len == self.max_seq_len); // setEvictionBudget

        // Score positions using layer 0's K cache.
        const layer0_kv = self.getLayerKvView(0);
        const kvd0 = self.layer_kvd[self.kv_source[0]];

        if (self.tri_calibrations) |cals| {
            // TriAttention: frequency-domain scoring with calibration data
            const hd = kvd0 / self.n_head_kv;
            kv_evict.scorePositionsTri(
                layer0_kv.keys.ptr,
                self.eviction_scores.ptr,
                seq_len,
                hd,
                self.n_head_kv,
                self.n_head,
                self.kv_seq_len,
                cals,
                self.tri_scratch,
            );
        } else {
            // Norm-based scoring (Phase 1 fallback)
            kv_evict.scorePositions(layer0_kv.keys.ptr, self.eviction_scores.ptr, seq_len, kvd0);
        }

        // Select which positions to keep.
        const budget: usize = self.kv_eviction_budget;
        const new_len = kv_evict.selectVictims(
            self.eviction_scores.ptr,
            self.eviction_keep.ptr,
            seq_len,
            budget,
            kv_evict.default_sink_size,
            kv_evict.default_recent_window,
        );

        // Compact ALL per-layer K and V caches.
        for (0..self.n_layers) |li| {
            // Only compact layers that own their KV (shared layers are aliases).
            if (self.kv_source[li] != @as(u32, @intCast(li))) continue;

            const kvd = self.layer_kvd[li];
            _ = kv_evict.compactCache(self.layer_keys[li].ptr, self.eviction_keep.ptr, seq_len, kvd);
            _ = kv_evict.compactCache(self.layer_values[li].ptr, self.eviction_keep.ptr, seq_len, kvd);
        }

        // Dynamic budget: after multiple evictions, slightly increase budget
        // to reduce eviction frequency. Caps at max_seq_len.
        self.eviction_count += 1;
        if (self.eviction_count % eviction_budget_grow_interval == 0 and self.kv_eviction_budget + eviction_budget_increment < self.max_seq_len) {
            self.kv_eviction_budget += eviction_budget_increment;
        }

        std.log.debug("gemma4: KV eviction {d} -> {d} positions (budget={d}, evictions={d})", .{ seq_len, new_len, self.kv_eviction_budget, self.eviction_count });
        self.kv_seq_len = new_len;
    }

    /// Get flat f32 view of KV cache for a layer (resolves shared KV mapping).
    /// Returns the per-layer KV buffers with correct per-layer kvd stride.
    /// Local slot for absolute position `pos` in `layer`'s cache, compacting
    /// the live window down to slot 0 first when `pos` would land past the
    /// end.
    ///
    /// A global layer keeps base 0 and returns `pos` unchanged, so only a
    /// sliding layer that has run past two windows ever moves anything.
    /// Must be called before any index into that layer's cache for this
    /// position, and exactly once per position: it is what advances the base.
    fn prepareKvSlot(self: *Gemma4Model, layer: usize, pos: usize) usize {
        return self.prepareKvBatch(layer, pos, 1);
    }

    /// Local slot for the first of `n` consecutive positions starting at
    /// `first`, compacting once beforehand if the batch would not fit.
    ///
    /// Reserving the whole batch up front is what keeps the base fixed from
    /// a token's write until the attention that reads it: prefill writes a
    /// batch and then attends to it, and a base that moved in between would
    /// leave the earlier tokens' indices pointing at the wrong slots.
    fn prepareKvBatch(self: *Gemma4Model, layer: usize, first: usize, n: usize) usize {
        const src = self.kv_source[layer];
        const cap = self.layer_kv_cap[src];
        const is_windowed = cap > 0 and cap < self.max_seq_len;
        if (!is_windowed) return first;

        const base = self.layer_kv_base[src];
        const p = kv_window.placeBatch(self.sliding_window, cap, base, first, n);
        if (p.move_from) |from| {
            const kvd = self.layer_kvd[src];
            const keys = self.layer_keys[src];
            const vals = self.layer_values[src];
            const moved = p.keep * kvd;
            @memmove(keys[0..moved], keys[from * kvd ..][0..moved]);
            @memmove(vals[0..moved], vals[from * kvd ..][0..moved]);
            self.layer_kv_base[src] = p.base;
        }
        return p.local;
    }

    /// Absolute position held at slot 0 of this layer's cache.
    fn kvBase(self: *const Gemma4Model, layer: usize) usize {
        return self.layer_kv_base[self.kv_source[layer]];
    }

    /// Independent KV sequences this model can hold. Slot 0 is the one
    /// allocated at init; the rest are allocated the first time they are
    /// selected, so a single-request server pays nothing for them.
    pub fn kvSlotCount(_: *const Gemma4Model) u32 {
        return max_kv_slots;
    }

    /// Make `slot` the active KV sequence.
    ///
    /// A pointer swap, not a copy: each slot owns its own per-layer buffers
    /// and its own sequence length and window bases, and switching exchanges
    /// which set the forward path sees. That is what lets the server
    /// interleave requests at token granularity instead of running one to
    /// completion before starting the next.
    ///
    /// Returns false when the slot index is out of range or its buffers
    /// could not be allocated, leaving the active slot unchanged.
    pub fn selectKvSlot(self: *Gemma4Model, slot: u32) bool {
        if (slot >= max_kv_slots) return false;
        if (slot == self.active_kv_slot) return true;

        // Allocate on first use, before touching any live state, so a
        // failure leaves the current slot intact.
        if (self.kv_slots[slot] == null) {
            self.kv_slots[slot] = self.allocKvSlot() catch return false;
        }
        self.kv_slots[self.active_kv_slot] = self.liveKvSlot();
        self.installKvSlot(self.kv_slots[slot].?);
        self.active_kv_slot = slot;
        return true;
    }

    /// The live cache as a slot record.
    fn liveKvSlot(self: *const Gemma4Model) KvSlot {
        return .{
            .keys = self.layer_keys,
            .values = self.layer_values,
            .seq_len = self.kv_seq_len,
            .base = self.layer_kv_base,
        };
    }

    fn installKvSlot(self: *Gemma4Model, s: KvSlot) void {
        self.layer_keys = s.keys;
        self.layer_values = s.values;
        self.kv_seq_len = s.seq_len;
        self.layer_kv_base = s.base;
    }

    /// Buffers for one additional sequence, laid out exactly like slot 0's
    /// so every index and capacity already computed stays valid.
    fn allocKvSlot(self: *Gemma4Model) !KvSlot {
        const a = self.allocator;
        const nl = self.n_layers;
        const keys = try a.alloc([]f32, nl);
        errdefer a.free(keys);
        const values = try a.alloc([]f32, nl);
        errdefer a.free(values);
        @memset(keys, &.{});
        @memset(values, &.{});
        errdefer for (keys) |s| if (s.len > 0) a.free(s);
        errdefer for (values) |s| if (s.len > 0) a.free(s);
        for (0..nl) |i| {
            // A shared layer has no storage of its own in slot 0 either;
            // getLayerKvView redirects it to its source.
            if (self.kv_source[i] != i) continue;
            const n = self.layer_kv_cap[i] * self.layer_kvd[i];
            keys[i] = try a.alloc(f32, n);
            values[i] = try a.alloc(f32, n);
            // A new sequence starts like a reset cache. Attention only
            // reads below seq_len so this is not load bearing, but it costs
            // one pass per slot and makes a slot indistinguishable from a
            // freshly reset one.
            @memset(keys[i], 0);
            @memset(values[i], 0);
        }
        return .{ .keys = keys, .values = values, .seq_len = 0, .base = @splat(0) };
    }

    fn freeKvSlot(self: *Gemma4Model, s: KvSlot) void {
        const a = self.allocator;
        for (s.keys) |buf| if (buf.len > 0) a.free(buf);
        for (s.values) |buf| if (buf.len > 0) a.free(buf);
        a.free(s.keys);
        a.free(s.values);
    }

    /// Whether any layer's slot 0 has moved off absolute position 0.
    /// Anything that indexes the cache by absolute position has to check
    /// this first.
    fn anyLayerCompacted(self: *const Gemma4Model) bool {
        for (self.layer_kv_base[0..self.n_layers]) |b| {
            if (b != 0) return true;
        }
        return false;
    }

    fn getLayerKvView(self: *Gemma4Model, layer: usize) kvcache.KvF32View {
        const src_layer = self.kv_source[layer];
        return .{
            .keys = self.layer_keys[src_layer],
            .values = self.layer_values[src_layer],
        };
    }

    /// One attention layer: pre-norm → QKV → QK norm → V norm (tied K=V) → RoPE →
    /// KV append + SDPA → output proj → post-attention norm → residual.
    /// Dispatches to sliding-window or global attention based on layer type.
    /// Shared-KV layers skip K/V projection and read from the source layer's cache.
    fn attention(self: *Gemma4Model, li: u32) !void {
        const e: usize = self.n_embd;
        const is_global = self.layer_is_global[li];
        const has_own_kv = (self.kv_source[li] == li);

        // Select attention dimensions based on layer type.
        // Query heads (nh) use the CURRENT layer's type; KV dimensions (nkv, hd)
        // use the SOURCE layer's type because we attend against its cache.
        const src_layer = self.kv_source[li];
        const src_is_global = self.layer_is_global[src_layer];
        const nh: usize = if (is_global) self.gl_n_head else self.sl_n_head;
        const nkv: usize = self.per_layer_n_kv_head[src_layer];
        const hd: usize = if (src_is_global) self.gl_head_dim else self.sl_head_dim;
        const qkv_dim = nh * hd;
        const kv_dim = nkv * hd;

        // 1. Pre-attention RMSNorm, fuse with deferred FFN residual add if pending.
        var t = self.perf.start();
        const norm_w = self.fmt.layerTensor(li, "attn_norm.weight") orelse return error.MissingTensor;
        if (self.pending_ffn_residual) {
            // Fused: hidden += dense_out (deferred FFN residual), hidden2 = rmsNorm(hidden, attn_norm)
            self.be.addRmsNorm(self.hidden.ptr, self.dense_out.ptr, self.normAsF32(norm_w, e), self.hidden2.ptr, e, self.rms_eps);
            self.pending_ffn_residual = false;
        } else {
            self.be.rmsNorm(self.hidden.ptr, self.normAsF32(norm_w, e), self.hidden2.ptr, e, self.rms_eps);
        }
        self.perf.end(.rms_norm, t);

        // 2. Q projection, always computed regardless of KV sharing.
        // 3. K/V projections, only for layers that own their KV cache.
        t = self.perf.start();
        const qw = self.fmt.layerTensor(li, "attn_q.weight") orelse return error.MissingTensor;
        self.doGemv(self.hidden2.ptr, qw, self.q_buf.ptr, qkv_dim, e);
        if (has_own_kv) {
            const kw = self.fmt.layerTensor(li, "attn_k.weight") orelse return error.MissingTensor;
            const vw = self.fmt.layerTensor(li, "attn_v.weight");
            self.be.beginBatch();
            self.doGemv(self.hidden2.ptr, kw, self.k_buf.ptr, kv_dim, e);
            if (vw) |vw_t| {
                self.doGemv(self.hidden2.ptr, vw_t, self.v_buf.ptr, kv_dim, e);
                self.be.endBatch();
            } else {
                // Tied K=V: endBatch first, then K norm runs before V copy
                self.be.endBatch();
            }
            self.perf.end(.gemv_qkv, t);

            // Per-head QK RMSNorm (with learned weights).
            // For tied K=V: copy K to V AFTER K norm so V = k_norm(K_proj(x)).
            t = self.perf.start();
            const qn_t = self.fmt.layerTensor(li, "attn_q_norm.weight");
            const kn_t = self.fmt.layerTensor(li, "attn_k_norm.weight");
            if (qn_t != null and kn_t != null) self.be.beginBatch();
            if (qn_t) |qn| self.be.rmsNormMulti(self.q_buf.ptr, self.normAsF32(qn, hd), nh, hd, self.rms_eps);
            if (kn_t) |kn| self.be.rmsNormMulti(self.k_buf.ptr, self.normAsF32(kn, hd), nkv, hd, self.rms_eps);
            if (qn_t != null and kn_t != null) self.be.endBatch();
            if (vw == null) {
                // Tied K=V: copy K (after k_norm) to V, then apply plain RMSNorm to V.
                self.be.sync();
                @memcpy(self.v_buf[0..kv_dim], self.k_buf[0..kv_dim]);
                rmsNormPlainMulti(self.v_buf.ptr, nkv, hd, self.rms_eps);
            }
            self.perf.end(.rms_norm, t);

            t = self.perf.start();
            if (is_global) {
                const rd: usize = @intFromFloat(@floor(@as(f32, @floatFromInt(self.gl_head_dim)) * self.gl_partial_rotary));
                const rd_even = rd & ~@as(usize, 1);
                if (rd_even > 0) {
                    self.be.beginBatch();
                    self.be.rope(self.q_buf.ptr, self.kv_seq_len, nh, hd, rd_even, self.gl_rope_theta);
                    self.be.rope(self.k_buf.ptr, self.kv_seq_len, nkv, hd, rd_even, self.gl_rope_theta);
                    self.be.endBatch();
                }
            } else {
                const rd: usize = self.sl_rope_dim;
                self.be.beginBatch();
                self.be.rope(self.q_buf.ptr, self.kv_seq_len, nh, hd, rd, self.sl_rope_theta);
                self.be.rope(self.k_buf.ptr, self.kv_seq_len, nkv, hd, rd, self.sl_rope_theta);
                self.be.endBatch();
            }
            self.perf.end(.rope, t);
        } else {
            // Shared layer: Q norm + RoPE only (no K/V computed)
            t = self.perf.start();
            if (self.fmt.layerTensor(li, "attn_q_norm.weight")) |qn| {
                self.be.rmsNormMulti(self.q_buf.ptr, self.normAsF32(qn, hd), nh, hd, self.rms_eps);
            }
            self.perf.end(.rms_norm, t);

            t = self.perf.start();
            if (is_global) {
                const rd: usize = @intFromFloat(@floor(@as(f32, @floatFromInt(self.gl_head_dim)) * self.gl_partial_rotary));
                const rd_even = rd & ~@as(usize, 1);
                if (rd_even > 0) {
                    self.be.rope(self.q_buf.ptr, self.kv_seq_len, nh, hd, rd_even, self.gl_rope_theta);
                }
            } else {
                const rd: usize = self.sl_rope_dim;
                self.be.rope(self.q_buf.ptr, self.kv_seq_len, nh, hd, rd, self.sl_rope_theta);
            }
            self.perf.end(.rope, t);
        }

        // 5. KV cache SDPA
        // For has_own_kv: append new K/V and attend. For shared: attend to source's existing cache.
        t = self.perf.start();

        // Slot this position occupies in the layer's cache. Equal to
        // kv_seq_len on a global layer; on a sliding layer the cache holds
        // two windows and this compacts when it fills, so every index below
        // is local to the cache rather than absolute in the sequence. The
        // source layer of a shared pair already advanced the base, so this
        // only reads it back.
        const kv_pos = if (has_own_kv)
            self.prepareKvSlot(li, self.kv_seq_len)
        else
            self.kv_seq_len - self.kvBase(li);

        const kv_view = self.getLayerKvView(li);
        const src_kvd = self.layer_kvd[src_layer];
        const kv_keys_bytes: []u8 = std.mem.sliceAsBytes(kv_view.keys);
        const kv_values_bytes: []u8 = std.mem.sliceAsBytes(kv_view.values);
        const scale: f32 = attn_scale;

        // For shared layers, we use the full seq_len+1 because the source layer
        // already wrote its K/V at position kv_seq_len earlier in this forward pass.
        const sl = kv_pos + 1;

        // For shared layers, re-read the source's K/V from cache at current position
        // so the SDPA "append" is a harmless no-op (writes same data back).
        if (!has_own_kv) {
            const k_off = kv_pos * src_kvd;
            const v_off = kv_pos * src_kvd;
            @memcpy(self.k_buf[0..src_kvd], kv_view.keys[k_off..][0..src_kvd]);
            @memcpy(self.v_buf[0..src_kvd], kv_view.values[v_off..][0..src_kvd]);
        }

        // Non-causal attention (Pass 2 of image batch): use a window covering
        // the full image region so each query attends to ALL image positions
        // bidirectionally. The KV cache already has all entries from Pass 1.
        // We force the windowed path which does NOT apply a causal mask.
        // The image region is absolute, the cache is local: on a sliding
        // layer that has compacted, the part of the image older than the
        // window is gone, which is what a sliding layer can see anyway.
        const image_local_end = self.image_batch_end -| self.kvBase(li);
        if (self.non_causal_attn and image_local_end > 0) {
            attn_ops.scaledDotProductAttentionWindowed(
                self.q_buf.ptr,
                kv_keys_bytes,
                kv_values_bytes,
                self.k_buf[0..kv_dim],
                self.v_buf[0..kv_dim],
                self.attn_out.ptr,
                self.scores.ptr,
                nh,
                nkv,
                hd,
                kv_pos,
                scale,
                self.be,
                .{ .start = 0, .len = image_local_end },
                .f32,
                .f32,
            );
        } else if (!is_global and self.sliding_window > 0) {
            // Every sliding-window layer takes the window now, whatever the
            // head dim. Small heads used to fall through to an unwindowed
            // backend SDPA, so the layer attended to the whole sequence once
            // it grew past the window; the CPU windowed loop was avoided
            // because it is wrong for 12B GQA (nkv=8).
            // `scaledDotProductAttention` now serves a window that ends at
            // the current position from the backend's fused kernel on a
            // shifted cache base, so neither workaround is needed.
            const win: usize = @min(sl, self.sliding_window);
            const start: usize = if (sl > self.sliding_window) sl - self.sliding_window else 0;
            attn_ops.scaledDotProductAttentionWindowed(
                self.q_buf.ptr,
                kv_keys_bytes,
                kv_values_bytes,
                self.k_buf[0..kv_dim],
                self.v_buf[0..kv_dim],
                self.attn_out.ptr,
                self.scores.ptr,
                nh,
                nkv,
                hd,
                kv_pos,
                scale,
                self.be,
                .{ .start = start, .len = win },
                .f32,
                .f32,
            );
        } else if (hd > gpu_sdpa_max_head_dim) {
            attn_ops.scaledDotProductAttentionWindowed(
                self.q_buf.ptr,
                kv_keys_bytes,
                kv_values_bytes,
                self.k_buf[0..kv_dim],
                self.v_buf[0..kv_dim],
                self.attn_out.ptr,
                self.scores.ptr,
                nh,
                nkv,
                hd,
                kv_pos,
                scale,
                self.be,
                .{ .start = 0, .len = sl },
                .f32,
                .f32,
            );
        } else {
            // KV lives in layer_keys/layer_values, never in the paged blocks
            // (those only back the vtable's block bookkeeping).
            attn_ops.scaledDotProductAttentionWindowed(
                self.q_buf.ptr,
                kv_keys_bytes,
                kv_values_bytes,
                self.k_buf[0..kv_dim],
                self.v_buf[0..kv_dim],
                self.attn_out.ptr,
                self.scores.ptr,
                nh,
                nkv,
                hd,
                kv_pos,
                scale,
                self.be,
                null,
                .f32,
                .f32,
            );
        }
        self.perf.end(.sdpa, t);

        // 6. Output projection + post-attention norm + residual
        t = self.perf.start();
        const ow = self.fmt.layerTensor(li, "attn_output.weight") orelse return error.MissingTensor;
        self.doGemv(self.attn_out.ptr, ow, self.hidden2.ptr, e, qkv_dim);
        self.perf.end(.gemv_out, t);

        t = self.perf.start();
        if (self.fmt.layerTensor(li, "post_attention_norm.weight")) |post_norm| {
            self.be.rmsNorm(self.hidden2.ptr, self.normAsF32(post_norm, e), self.hidden2.ptr, e, self.rms_eps);
        }
        // Residual add deferred: denseFfn() fuses add(hidden, hidden2) + rmsNorm via addRmsNorm,
        // saving one dispatch per layer. hidden2 holds attn output until denseFfn() consumes it.
        self.perf.end(.add, t);
    }

    /// Dual FFN layer: dense GELU-gated FFN + MoE GELU, with correct norm ordering.
    ///
    /// Architecture (from llama.cpp / HuggingFace reference):
    ///   1. Dense FFN: rmsNorm(hidden, ffn_norm) → gelu(gate)*up → down → rmsNorm(post_ffw_norm_1)
    ///   2. MoE FFN: router(hidden) → rmsNorm(hidden, pre_ffw_norm_2) → experts → rmsNorm(post_ffw_norm_2)
    ///   3. Combine: sum = dense_normed + moe_normed
    ///   4. Final norm: rmsNorm(sum, post_ffw_norm)
    ///   5. Residual: hidden += normed_sum
    ///   6. Layer scale: hidden *= layer_output_scale
    fn dualFfnLayer(self: *Gemma4Model, li: u32) !void {
        const e: usize = self.n_embd;
        const has_moe = self.n_experts > 0 and self.fmt.layerTensor(li, "ffn_gate_inp.weight") != null;

        // ── Dense FFN path ──────────────────────────────────────
        // dense_out = post_ffw_norm_1(dense_ffn(rmsNorm(hidden, ffn_norm)))
        try self.denseFfn(li);

        if (has_moe) {
            // ── MoE FFN path ────────────────────────────────────────
            // moe_out = post_ffw_norm_2(experts(rmsNorm(hidden, pre_ffw_norm_2)))
            // Router operates on hidden (the residual), with its own norm + scale.
            try self.moeFfn(li);

            // ── Combine: sum dense + MoE, then post_ffw_norm, then residual ──
            const t_combine = self.perf.start();

            // dense_out already has post_ffw_norm_1, attn_out[0..e] has post_ffw_norm_2
            // Sum dense + MoE into dense_out
            const moe_out = self.attn_out[0..e];
            self.be.add(self.dense_out.ptr, moe_out.ptr, self.dense_out.ptr, e);

            // Fuse post_ffw_norm + residual add.
            if (self.fmt.layerTensor(li, "post_ffw_norm.weight")) |post_norm| {
                self.be.rmsNormAdd(self.dense_out.ptr, self.normAsF32(post_norm, e), self.hidden.ptr, e, self.rms_eps);
            } else {
                self.be.add(self.hidden.ptr, self.dense_out.ptr, self.hidden.ptr, e);
            }
            self.perf.end(.add, t_combine);
        } else {
            // ── Dense-only path (no MoE experts) ────────────────────
            // Fuse post_ffw_norm + residual add into rmsNormAdd (saves 1 dispatch when norm exists).
            // When no post_ffw_norm AND no PLE AND no layer_output_scale: defer the add to the
            // next attention() which will fuse it with the pre-attention rmsNorm via addRmsNorm.
            const t_dense = self.perf.start();
            if (self.fmt.layerTensor(li, "post_ffw_norm.weight")) |post_norm| {
                self.be.rmsNormAdd(self.dense_out.ptr, self.normAsF32(post_norm, e), self.hidden.ptr, e, self.rms_eps);
            } else if (self.ple_dim == 0 and self.fmt.layerTensor(li, "layer_output_scale.weight") == null) {
                // Defer: dense_out holds FFN output; attention() will consume it via addRmsNorm.
                self.pending_ffn_residual = true;
            } else {
                self.be.add(self.hidden.ptr, self.dense_out.ptr, self.hidden.ptr, e);
            }
            self.perf.end(.add, t_dense);
        }

        // ── PLE: per-layer embedding residual (after FFN, BEFORE layer scale) ─
        // Pipeline: gate = GELU(inp_gate @ hidden) * ple_input → proj → post_norm → residual
        if (self.ple_dim > 0) {
            try self.applyPle(li);
        }

        // ── Layer output scale (applied AFTER PLE residual) ─
        if (self.fmt.layerTensor(li, "layer_output_scale.weight")) |scale_t| {
            const t_scale = self.perf.start();
            self.be.sync();
            const scale_val: f32 = blk: {
                if (scale_t.dtype == .bf16) {
                    const ptr: *const u16 = @ptrCast(@alignCast(scale_t.data_ptr));
                    break :blk quant.bf16ToF32(ptr.*);
                } else {
                    const ptr: *const f32 = @ptrCast(@alignCast(scale_t.data_ptr));
                    break :blk ptr.*;
                }
            };
            math_ops.simdScaleF32(self.hidden.ptr, scale_val, e);
            self.perf.end(.add, t_scale);
        }
    }

    /// Dense FFN: fused (residual-add + pre-norm) → gate/up projections → GELU-gated multiply
    /// → down projection → post_ffw_norm_1. Output stored in self.dense_out.
    /// Uses per-layer FFN dimension (may vary across layers for E2B).
    fn denseFfn(self: *Gemma4Model, li: u32) !void {
        const e: usize = self.n_embd;
        const ff: usize = self.per_layer_ff_dim[li];

        // Fused residual add + pre-FFN RMSNorm.
        // hidden2 holds the attention output from attention() (residual add deferred to here).
        // addRmsNorm: hidden += hidden2 (residual), hidden2 = rmsNorm(hidden, ffn_norm).
        var t = self.perf.start();
        const norm_w = self.fmt.layerTensor(li, "ffn_norm.weight") orelse return error.MissingTensor;
        self.be.addRmsNorm(self.hidden.ptr, self.hidden2.ptr, self.normAsF32(norm_w, e), self.hidden2.ptr, e, self.rms_eps);
        self.perf.end(.rms_norm, t);

        // Gate + Up projections + GELU*mul
        t = self.perf.start();
        const gw = self.fmt.layerTensor(li, "ffn_gate.weight") orelse return error.MissingTensor;
        const uw = self.fmt.layerTensor(li, "ffn_up.weight") orelse return error.MissingTensor;
        // Backends lack fused kernels for some dtypes (CUDA has no Q4_0
        // variant), so fall through to the standard path unless a dispatch
        // actually ran; otherwise dense_gate keeps stale values and the down
        // projection below emits garbage.
        var fused_ffn = false;
        if (self.megakernel_enabled and (gw.dtype == .q8_0 or gw.dtype == .q4_k or gw.dtype == .q4_0 or gw.dtype == .q5_k or gw.dtype == .q6_k)) {
            // Fused: gate GEMV + up GEMV + GELU*mul in a single dispatch (3→1)
            switch (self.be) {
                inline else => |be| {
                    if (comptime @hasDecl(@TypeOf(be.*), "fusedFfnGateUpGeluQ8")) {
                        switch (gw.dtype) {
                            .q8_0 => {
                                be.fusedFfnGateUpGeluQ8(self.hidden2.ptr, gw.data_ptr, uw.data_ptr, self.dense_gate.ptr, ff, e);
                                fused_ffn = true;
                            },
                            .q4_k => if (comptime @hasDecl(@TypeOf(be.*), "fusedFfnGateUpGeluQ4K")) {
                                be.fusedFfnGateUpGeluQ4K(self.hidden2.ptr, gw.data_ptr, uw.data_ptr, self.dense_gate.ptr, ff, e);
                                fused_ffn = true;
                            },
                            .q5_k => if (comptime @hasDecl(@TypeOf(be.*), "fusedFfnGateUpGeluQ5K")) {
                                be.fusedFfnGateUpGeluQ5K(self.hidden2.ptr, gw.data_ptr, uw.data_ptr, self.dense_gate.ptr, ff, e);
                                fused_ffn = true;
                            },
                            .q6_k => if (comptime @hasDecl(@TypeOf(be.*), "fusedFfnGateUpGeluQ6K")) {
                                be.fusedFfnGateUpGeluQ6K(self.hidden2.ptr, gw.data_ptr, uw.data_ptr, self.dense_gate.ptr, ff, e);
                                fused_ffn = true;
                            },
                            .q4_0 => if (comptime @hasDecl(@TypeOf(be.*), "fusedFfnGateUpGeluQ40")) {
                                be.fusedFfnGateUpGeluQ40(self.hidden2.ptr, gw.data_ptr, uw.data_ptr, self.dense_gate.ptr, ff, e);
                                fused_ffn = true;
                            },
                            else => {},
                        }
                    }
                },
            }
        }
        if (!fused_ffn) {
            self.doGemv(self.hidden2.ptr, gw, self.dense_gate.ptr, ff, e);
            self.doGemv(self.hidden2.ptr, uw, self.dense_up.ptr, ff, e);
            self.perf.end(.gemv_ffn, t);
            t = self.perf.start();
            self.be.geluMul(self.dense_gate.ptr, self.dense_up.ptr, self.dense_gate.ptr, ff);
        }
        self.perf.end(.gemv_ffn, t);

        // Down projection
        t = self.perf.start();
        const dw = self.fmt.layerTensor(li, "ffn_down.weight") orelse return error.MissingTensor;
        self.doGemv(self.dense_gate.ptr, dw, self.dense_out.ptr, e, ff);
        self.perf.end(.gemv_ffn, t);

        // Post-norm for dense path (post_ffw_norm_1)
        t = self.perf.start();
        if (self.fmt.layerTensor(li, "post_ffw_norm_1.weight")) |post_norm| {
            self.be.rmsNorm(self.dense_out.ptr, self.normAsF32(post_norm, e), self.dense_out.ptr, e, self.rms_eps);
        }
        self.perf.end(.rms_norm, t);
    }

    /// MoE FFN: router (with own norm+scale, softmax top-k) → pre_ffw_norm_2 on residual →
    /// per-expert fused gate+up GELU FFN → weighted accumulation → post_ffw_norm_2.
    /// Output stored in self.attn_out[0..n_embd] (reused as MoE accumulator).
    ///
    /// Router operates on self.hidden (the residual after attention), not the pre-normed
    /// input. The router has its own RMS norm + scale pipeline:
    ///   tmp = rmsNorm(hidden) * (1/sqrt(n_embd)) * ffn_gate_inp.scale
    ///   logits = ffn_gate_inp.weight @ tmp
    ///   probs = softmax(logits)
    ///   top_k_weights = normalize(topk(probs, k))
    fn moeFfn(self: *Gemma4Model, li: u32) !void {
        const e: usize = self.n_embd;
        const ff: usize = self.moe_intermediate;
        const n_exp: usize = self.n_experts;
        const n_active: usize = self.top_k_experts;

        // ── Pre-MoE norm on residual for expert input ───────────
        const t0 = self.perf.start();
        if (self.fmt.layerTensor(li, "pre_ffw_norm_2.weight")) |norm_w| {
            self.be.rmsNorm(self.hidden.ptr, self.normAsF32(norm_w, e), self.hidden2.ptr, e, self.rms_eps);
        }
        self.perf.end(.rms_norm, t0);

        // ── Router: operates on hidden (residual), with its own norm+scale ──
        // Step 1: RMS-norm the residual (plain, no learned weights)
        var t = self.perf.start();
        self.be.sync(); // Need to read hidden on CPU for router norm
        rmsNormPlain(self.router_input.ptr, self.hidden.ptr, e, self.rms_eps);

        // Step 2: Scale by 1/sqrt(n_embd).
        // Note: ffn_gate_inp.scale in GGUF may be a quantization companion tensor,
        // not the architectural router scale. Only apply if it's the right shape
        // (n_embd elements = architectural scale, not quantization block scales).
        const inv_sqrt_embd = self.inv_sqrt_embd;
        const gate_inp_scale = self.fmt.layerTensor(li, "ffn_gate_inp.scale");
        const has_arch_scale = gate_inp_scale != null and
            gate_inp_scale.?.dtype == .f32 and
            @as(usize, @intCast(gate_inp_scale.?.dims[0])) == e;
        if (has_arch_scale) {
            const V8 = @Vector(8, f32);
            const scale_ptr: [*]const f32 = @ptrCast(@alignCast(gate_inp_scale.?.data_ptr));
            const inv_v: V8 = @splat(inv_sqrt_embd);
            var si: usize = 0;
            while (si + 8 <= e) : (si += 8) {
                self.router_input.ptr[si..][0..8].* = @as(V8, self.router_input.ptr[si..][0..8].*) * inv_v * @as(V8, scale_ptr[si..][0..8].*);
            }
            while (si < e) : (si += 1) self.router_input[si] *= inv_sqrt_embd * scale_ptr[si];
        } else {
            math_ops.simdScaleF32(self.router_input.ptr, inv_sqrt_embd, e);
        }

        // Step 3: Project to expert logits
        const rw = self.fmt.layerTensor(li, "ffn_gate_inp.weight") orelse return error.MissingTensor;
        self.doGemv(self.router_input.ptr, rw, self.router_buf.ptr, n_exp, e);
        self.be.sync();
        self.perf.end(.gemv_ffn, t);

        // Step 4: Softmax + top-k selection (stack-allocated, no heap)
        softmaxInPlace(self.router_buf[0..n_exp]);

        var top_experts: [max_active_experts]usize = undefined;
        var top_scores: [max_active_experts]f32 = undefined;
        std.debug.assert(n_active <= max_active_experts); // checked in init
        math_ops.topKExperts(self.router_buf[0..n_exp], n_active, top_experts[0..n_active], top_scores[0..n_active]);

        // Normalize selected expert weights to sum to 1.
        var sum_scores: f32 = 0.0;
        for (0..n_active) |i| sum_scores += top_scores[i];
        if (sum_scores > 0.0) {
            const inv_sum = 1.0 / sum_scores;
            for (0..n_active) |i| top_scores[i] *= inv_sum;
        }

        // Apply per-expert scale (ffn_exp_probs_b, explicit routing bias) if present.
        // Note: ffn_down_exps.scale is a QUANTIZATION companion tensor (per-block scales),
        // NOT a routing scale, do NOT multiply it into expert weights.
        if (self.fmt.layerTensor(li, "ffn_exp_probs_b")) |exp_scale_t| {
            const exp_scale: [*]const f32 = @ptrCast(@alignCast(exp_scale_t.data_ptr));
            for (0..n_active) |i| top_scores[i] *= exp_scale[top_experts[i]];
        }

        // ── Expert computation ──────────────────────────────────
        const fused_gate_up = self.fmt.layerTensor(li, "ffn_gate_up_exps.weight");
        const gate_exps = self.fmt.layerTensor(li, "ffn_gate_exps.weight");
        const up_exps = self.fmt.layerTensor(li, "ffn_up_exps.weight");
        const down_exps = self.fmt.layerTensor(li, "ffn_down_exps.weight");

        const has_fused = fused_gate_up != null and down_exps != null;
        const has_separate = gate_exps != null and up_exps != null and down_exps != null;

        if (!has_fused and !has_separate) {
            std.log.err("MoE missing: layer={d} fused={} gate={} up={} down={}", .{ li, fused_gate_up != null, gate_exps != null, up_exps != null, down_exps != null });
            return error.MissingTensor;
        }

        var fused_stride: usize = 0;
        var gate_stride: usize = 0;
        var up_stride: usize = 0;
        var down_stride: usize = 0;
        if (has_fused) {
            fused_stride = expertStride(fused_gate_up.?);
            down_stride = expertStride(down_exps.?);
        } else if (has_separate) {
            gate_stride = expertStride(gate_exps.?);
            up_stride = expertStride(up_exps.?);
            down_stride = expertStride(down_exps.?);
        }

        // Accumulate weighted expert outputs into attn_out[0..e] (MoE accumulator)
        const moe_out = self.attn_out[0..e];
        @memset(moe_out, 0);

        for (0..n_active) |ti| {
            const ei = top_experts[ti];
            const mix_weight = top_scores[ti];

            // Expert input is hidden2 (pre-normed with pre_ffw_norm_2)
            var used_fused_kernel = false;
            if (has_fused) {
                const fused_t = fused_gate_up.?;
                const data = fused_t.data_ptr + ei * fused_stride;
                const row_bytes = expertRowBytes(fused_t, 2 * ff, self.n_embd);
                const gate_data = data;
                const up_data = data + ff * row_bytes;

                if (self.megakernel_enabled and (fused_t.dtype == .q4_k or fused_t.dtype == .q5_k or fused_t.dtype == .q6_k or fused_t.dtype == .q4_0 or fused_t.dtype == .q8_0)) {
                    switch (self.be) {
                        inline else => |be| {
                            if (comptime @hasDecl(@TypeOf(be.*), "fusedFfnGateUpGeluQ8")) {
                                switch (fused_t.dtype) {
                                    .q8_0 => {
                                        be.fusedFfnGateUpGeluQ8(self.hidden2.ptr, gate_data, up_data, self.ff_buf.ptr, ff, e);
                                        used_fused_kernel = true;
                                    },
                                    .q4_k => if (comptime @hasDecl(@TypeOf(be.*), "fusedFfnGateUpGeluQ4K")) {
                                        be.fusedFfnGateUpGeluQ4K(self.hidden2.ptr, gate_data, up_data, self.ff_buf.ptr, ff, e);
                                        used_fused_kernel = true;
                                    },
                                    .q5_k => if (comptime @hasDecl(@TypeOf(be.*), "fusedFfnGateUpGeluQ5K")) {
                                        be.fusedFfnGateUpGeluQ5K(self.hidden2.ptr, gate_data, up_data, self.ff_buf.ptr, ff, e);
                                        used_fused_kernel = true;
                                    },
                                    .q6_k => if (comptime @hasDecl(@TypeOf(be.*), "fusedFfnGateUpGeluQ6K")) {
                                        be.fusedFfnGateUpGeluQ6K(self.hidden2.ptr, gate_data, up_data, self.ff_buf.ptr, ff, e);
                                        used_fused_kernel = true;
                                    },
                                    .q4_0 => if (comptime @hasDecl(@TypeOf(be.*), "fusedFfnGateUpGeluQ40")) {
                                        be.fusedFfnGateUpGeluQ40(self.hidden2.ptr, gate_data, up_data, self.ff_buf.ptr, ff, e);
                                        used_fused_kernel = true;
                                    },
                                    else => {},
                                }
                            }
                        },
                    }
                }
                if (!used_fused_kernel) {
                    // Batch gate+up into single thread pool dispatch
                    const ops = [_]backend_mod.GemvOp{
                        .{ .w = .{ .data = gate_data, .dtype = fused_t.dtype }, .y = self.ff_buf.ptr, .n = ff },
                        .{ .w = .{ .data = up_data, .dtype = fused_t.dtype }, .y = self.ff_buf2.ptr, .n = ff },
                    };
                    self.be.gemvMulti(self.hidden2.ptr, &ops, e);
                }
            } else {
                // Separate gate/up expert tensors (GGUF path)
                const gate_data = gate_exps.?.data_ptr + ei * gate_stride;
                const up_data = up_exps.?.data_ptr + ei * up_stride;
                const dtype = gate_exps.?.dtype;

                if (self.megakernel_enabled and (dtype == .q4_k or dtype == .q5_k or dtype == .q6_k or dtype == .q4_0 or dtype == .q8_0)) {
                    switch (self.be) {
                        inline else => |be| {
                            if (comptime @hasDecl(@TypeOf(be.*), "fusedFfnGateUpGeluQ8")) {
                                switch (dtype) {
                                    .q8_0 => {
                                        be.fusedFfnGateUpGeluQ8(self.hidden2.ptr, gate_data, up_data, self.ff_buf.ptr, ff, e);
                                        used_fused_kernel = true;
                                    },
                                    .q4_k => if (comptime @hasDecl(@TypeOf(be.*), "fusedFfnGateUpGeluQ4K")) {
                                        be.fusedFfnGateUpGeluQ4K(self.hidden2.ptr, gate_data, up_data, self.ff_buf.ptr, ff, e);
                                        used_fused_kernel = true;
                                    },
                                    .q5_k => if (comptime @hasDecl(@TypeOf(be.*), "fusedFfnGateUpGeluQ5K")) {
                                        be.fusedFfnGateUpGeluQ5K(self.hidden2.ptr, gate_data, up_data, self.ff_buf.ptr, ff, e);
                                        used_fused_kernel = true;
                                    },
                                    .q6_k => if (comptime @hasDecl(@TypeOf(be.*), "fusedFfnGateUpGeluQ6K")) {
                                        be.fusedFfnGateUpGeluQ6K(self.hidden2.ptr, gate_data, up_data, self.ff_buf.ptr, ff, e);
                                        used_fused_kernel = true;
                                    },
                                    .q4_0 => if (comptime @hasDecl(@TypeOf(be.*), "fusedFfnGateUpGeluQ40")) {
                                        be.fusedFfnGateUpGeluQ40(self.hidden2.ptr, gate_data, up_data, self.ff_buf.ptr, ff, e);
                                        used_fused_kernel = true;
                                    },
                                    else => {},
                                }
                            }
                        },
                    }
                }
                if (!used_fused_kernel) {
                    // Batch gate+up into single thread pool dispatch
                    const gate_d = gate_exps.?.data_ptr + ei * gate_stride;
                    const up_d = up_exps.?.data_ptr + ei * up_stride;
                    const ops = [_]backend_mod.GemvOp{
                        .{ .w = .{ .data = gate_d, .dtype = dtype }, .y = self.ff_buf.ptr, .n = ff },
                        .{ .w = .{ .data = up_d, .dtype = dtype }, .y = self.ff_buf2.ptr, .n = ff },
                    };
                    self.be.gemvMulti(self.hidden2.ptr, &ops, e);
                }
            }
            // GELU activation on gate, then element-wise multiply with up
            // (skip when fused kernel already includes geluMul)
            if (!used_fused_kernel) {
                self.be.geluMul(self.ff_buf.ptr, self.ff_buf2.ptr, self.ff_buf.ptr, ff);
            }

            // Down projection
            self.doGemvExpert(self.ff_buf.ptr, down_exps.?, ei, down_stride, self.ff_buf2.ptr, e, ff);
            self.be.sync();

            // Weighted accumulation (SIMD via backend addScaled).
            self.be.addScaled(self.ff_buf2.ptr, moe_out.ptr, mix_weight, e);
        }

        // Post-MoE norm (post_ffw_norm_2 for the MoE path)
        t = self.perf.start();
        if (self.fmt.layerTensor(li, "post_ffw_norm_2.weight")) |post_norm| {
            self.be.rmsNorm(moe_out.ptr, self.normAsF32(post_norm, e), moe_out.ptr, e, self.rms_eps);
        }
        self.perf.end(.rms_norm, t);
    }

    // ── Helpers ───────────────────────────────────────────────────

    const expertStride = model_mod.expertStride;

    /// Compute per-row byte size for a given dtype and input dimension k.
    /// For standard types, returns k * element_size.
    /// For quantized types, returns the block-quantized row size.
    fn expertRowBytes(t: TensorInfo, n_rows: usize, k: usize) usize {
        const be = backend_mod;
        return switch (t.dtype) {
            .f32 => k * be.f32_elem_bytes,
            .f16 => k * be.f16_elem_bytes,
            .bf16 => k * be.f16_elem_bytes,
            .q4_0 => (k / be.quant_block_elems) * be.q4_0_block_bytes,
            .q4_k => (k / be.quant_super_block_elems) * be.q4_k_block_bytes,
            .q6_k => (k / be.quant_super_block_elems) * be.q6_k_block_bytes,
            .q8_0 => (k / be.quant_block_elems) * be.q8_0_block_bytes,
            else => blk: {
                // Fallback: compute from total expert stride divided by row count.
                const stride = model_mod.expertWeightStride(t);
                break :blk if (n_rows > 0) stride / n_rows else k * be.f32_elem_bytes;
            },
        };
    }

    /// GEMV dispatch that handles both regular and MLX-quantized weights.
    fn doGemv(self: *Gemma4Model, x: [*]const f32, t: TensorInfo, y: [*]f32, n: usize, k: usize) void {
        if (t.dtype != .mlx_q) {
            self.be.gemv(x, .{ .data = t.data_ptr, .dtype = t.dtype }, y, n, k);
            return;
        }
        // Look up companion scale/bias pointers from cache
        const key = @intFromPtr(t.data_ptr);
        const slot = key % mlx_companion_cache_size;
        var companion: MlxCompanion = undefined;
        if (self.mlx_cc_keys[slot] == key) {
            companion = self.mlx_cc_vals[slot];
        } else {
            // Cache miss, resolve via name lookup (once per unique tensor)
            const base_name = t.name;
            const prefix_len = if (std.mem.endsWith(u8, base_name, ".weight"))
                base_name.len - ".weight".len
            else
                base_name.len;
            var sbuf: [model_mod.tensor_name_buf_size]u8 = undefined;
            var bbuf: [model_mod.tensor_name_buf_size]u8 = undefined;
            const s_name = std.mem.print(&sbuf, "{s}.scales", .{base_name[0..prefix_len]}) catch @panic(mlx_companion_panic);
            const b_name = std.mem.print(&bbuf, "{s}.biases", .{base_name[0..prefix_len]}) catch @panic(mlx_companion_panic);
            const st = self.fmt.getTensor(s_name) orelse @panic(mlx_companion_panic);
            const bt = self.fmt.getTensor(b_name) orelse @panic(mlx_companion_panic);
            companion = .{ .scales = st.data_ptr, .biases = bt.data_ptr, .group_size = model_mod.inferMlxGroupSize(st, k) };
            self.mlx_cc_keys[slot] = key;
            self.mlx_cc_vals[slot] = companion;
        }
        self.be.gemvMlxQ(
            x,
            t.data_ptr,
            companion.scales,
            companion.biases,
            y,
            n,
            k,
            self.mlx_bits,
            companion.group_size,
        );
    }

    /// Dispatch GEMV for a single expert slice from a packed expert tensor.
    fn doGemvExpert(self: *Gemma4Model, x: [*]const f32, exp_t: TensorInfo, ei: usize, stride: usize, y: [*]f32, n: usize, k: usize) void {
        const data = exp_t.data_ptr + ei * stride;
        if (exp_t.dtype != .mlx_q) {
            self.be.gemv(x, .{ .data = data, .dtype = exp_t.dtype }, y, n, k);
            return;
        }
        // MLX expert: find companion tensors and compute per-expert offsets
        if (model_mod.mlxGemv(self.be, self.fmt, x, exp_t, y, n, k)) return;
        // Fallback: raw GEMV (should not reach here for mlx_q)
        self.be.gemv(x, .{ .data = data, .dtype = exp_t.dtype }, y, n, k);
    }

    /// Pre-populate the norm weight cache during init so no allocations occur
    /// in the hot path.
    fn warmNormCache(self: *Gemma4Model) void {
        const e: usize = self.n_embd;
        const pd: usize = self.ple_dim;
        if (self.fmt.getTensor("output_norm.weight")) |t| _ = self.normAsF32(t, e);
        // PLE projection norm
        if (pd > 0) {
            if (self.fmt.getTensor("per_layer_proj_norm.weight")) |t| _ = self.normAsF32(t, pd);
        }
        for (0..self.n_layers) |i| {
            const li: u32 = @intCast(i);
            const hd: usize = if (self.layer_is_global[i]) self.gl_head_dim else self.sl_head_dim;
            if (self.fmt.layerTensor(li, "attn_norm.weight")) |t| _ = self.normAsF32(t, e);
            if (self.fmt.layerTensor(li, "attn_q_norm.weight")) |t| _ = self.normAsF32(t, hd);
            if (self.fmt.layerTensor(li, "attn_k_norm.weight")) |t| _ = self.normAsF32(t, hd);
            if (self.fmt.layerTensor(li, "post_attention_norm.weight")) |t| _ = self.normAsF32(t, e);
            if (self.fmt.layerTensor(li, "ffn_norm.weight")) |t| _ = self.normAsF32(t, e);
            if (self.fmt.layerTensor(li, "post_ffw_norm.weight")) |t| _ = self.normAsF32(t, e);
            if (self.fmt.layerTensor(li, "pre_ffw_norm_2.weight")) |t| _ = self.normAsF32(t, e);
            if (self.fmt.layerTensor(li, "post_ffw_norm_1.weight")) |t| _ = self.normAsF32(t, e);
            if (self.fmt.layerTensor(li, "post_ffw_norm_2.weight")) |t| _ = self.normAsF32(t, e);
            // PLE post-norm
            if (pd > 0) {
                if (self.fmt.layerTensor(li, "post_norm.weight")) |t| _ = self.normAsF32(t, e);
            }
        }
    }

    /// Get norm weights as f32 pointer. Caches converted weights on first access
    /// so subsequent tokens return a stable pointer with zero work and no GPU syncs.
    fn normAsF32(self: *Gemma4Model, t: TensorInfo, n: usize) [*]const f32 {
        const needs_convert = t.dtype == .bf16 or self.norm_add_one;
        if (!needs_convert) return @ptrCast(@alignCast(t.data_ptr));

        const key = @intFromPtr(t.data_ptr);
        for (self.norm_cache[0..self.norm_cache_len]) |entry| {
            if (entry.key == key) return entry.data.ptr;
        }

        // Cache miss: allocate, convert, and store permanently.
        // Guard capacity before allocating to avoid leaking uncached buffers.
        if (self.norm_cache_len >= max_norm_entries)
            @panic("normAsF32: norm cache overflow, increase max_norm_entries");
        const buf = self.allocator.alloc(f32, n) catch @panic("normAsF32: out of memory converting norm weights");
        const offset: f32 = if (self.norm_add_one) 1.0 else 0.0;
        if (t.dtype == .bf16) {
            const src: [*]const u16 = @ptrCast(@alignCast(t.data_ptr));
            for (0..n) |i| buf[i] = quant.bf16ToF32(src[i]) + offset;
        } else {
            const src: [*]const f32 = @ptrCast(@alignCast(t.data_ptr));
            for (0..n) |i| buf[i] = src[i] + offset;
        }
        self.norm_cache[self.norm_cache_len] = .{ .key = key, .data = buf };
        self.norm_cache_len += 1;
        return buf.ptr;
    }

    fn embLookup(self: *Gemma4Model, tok: u32) void {
        const t = self.fmt.getTensor("token_embd.weight") orelse {
            @memset(self.hidden, 0);
            return;
        };
        if (t.dtype == .mlx_q) {
            const st = self.fmt.getTensor("token_embd.scales") orelse @panic(mlx_companion_panic);
            const bt = self.fmt.getTensor("token_embd.biases") orelse @panic(mlx_companion_panic);
            mlx_ops.mlxEmbLookupGrouped(
                self.hidden.ptr,
                @ptrCast(@alignCast(t.data_ptr)),
                @ptrCast(@alignCast(st.data_ptr)),
                @ptrCast(@alignCast(bt.data_ptr)),
                tok,
                self.n_embd,
                self.mlx_bits,
                model_mod.inferMlxGroupSize(st, self.n_embd),
            );
        } else {
            self.be.embLookup(.{ .data = t.data_ptr, .dtype = t.dtype }, tok, self.hidden.ptr, self.n_embd);
            self.be.sync();
        }
        // Gemma scaling: hidden *= sqrt(n_embd)
        const V8 = @Vector(8, f32);
        const scale_v: V8 = @splat(self.embd_scale);
        const n: usize = self.n_embd;
        var i: usize = 0;
        while (i + 8 <= n) : (i += 8) {
            self.hidden[i..][0..8].* = @as(V8, self.hidden[i..][0..8].*) * scale_v;
        }
        while (i < n) : (i += 1) self.hidden[i] *= self.embd_scale;
    }

    /// Compute combined PLE embeddings for one token.
    /// Pipeline:
    ///   1. Token identity: per_layer_token_embd[tok] → scale by sqrt(ple_dim) → reshape [n_layers, ple_dim]
    ///   2. Context projection: per_layer_model_proj @ hidden → scale by 1/sqrt(n_embd)
    ///      → reshape [n_layers, ple_dim] → RMSNorm per layer
    ///   3. Combine: (context_projection + token_identity) * 1/sqrt(2)
    /// Result stored in self.ple_combined[n_layers * ple_dim].
    fn computePleEmbeddings(self: *Gemma4Model, tok: u32) void {
        const pd: usize = self.ple_dim;
        const nl: usize = self.n_layers;
        const total_ple_dim: usize = nl * pd;
        const e: usize = self.n_embd;

        // Step 1: Token identity lookup, per_layer_token_embd.weight [total_ple_dim, vocab]
        const ple_embd_t = self.fmt.getTensor("per_layer_token_embd.weight") orelse @panic(ple_tensor_panic);
        // Embedding lookup: extract row `tok` of size total_ple_dim
        self.be.embLookup(.{ .data = ple_embd_t.data_ptr, .dtype = ple_embd_t.dtype }, tok, self.ple_combined.ptr, total_ple_dim);
        self.be.sync();

        // Scale by sqrt(ple_dim)
        const emb_scale = self.ple_embd_scale;
        for (self.ple_combined[0..total_ple_dim]) |*v| v.* *= emb_scale;

        // Step 2: Context projection, per_layer_model_proj @ hidden
        const proj_t = self.fmt.getTensor("per_layer_model_proj.weight") orelse @panic(ple_tensor_panic);
        // Use attn_out as temp (max_qkv_dim >= total_ple_dim for these models).
        const ctx_proj = self.attn_out[0..total_ple_dim];
        self.doGemv(self.hidden.ptr, proj_t, ctx_proj.ptr, total_ple_dim, e);
        self.be.sync();

        // Scale by 1/sqrt(n_embd)
        const proj_scale = self.ple_proj_scale;
        for (ctx_proj) |*v| v.* *= proj_scale;

        // RMSNorm per layer on context projection
        const proj_norm_t = self.fmt.getTensor("per_layer_proj_norm.weight");
        if (proj_norm_t) |pn| {
            const norm_w = self.normAsF32(pn, pd);
            for (0..nl) |li| {
                const base = li * pd;
                var sum_sq: f32 = 0.0;
                for (0..pd) |j| sum_sq += ctx_proj[base + j] * ctx_proj[base + j];
                const rms = @sqrt(sum_sq / @as(f32, @floatFromInt(pd)) + self.rms_eps);
                const inv_rms = 1.0 / rms;
                for (0..pd) |j| ctx_proj[base + j] = ctx_proj[base + j] * inv_rms * norm_w[j];
            }
        }

        // Step 3: Combine (context_projection + token_identity) * 1/sqrt(2)
        for (0..total_ple_dim) |i| {
            self.ple_combined[i] = (self.ple_combined[i] + ctx_proj[i]) * ple_combination_scale;
        }
    }

    /// Apply PLE gated residual for one layer.
    /// Pipeline: gate = GELU(inp_gate @ hidden) * ple_input[layer] → proj → post_norm → residual
    fn applyPle(self: *Gemma4Model, li: u32) !void {
        const e: usize = self.n_embd;
        const pd: usize = self.ple_dim;

        // Gate projection: [ple_dim, n_embd] @ hidden → [ple_dim]
        const gate_w = self.fmt.layerTensor(li, "inp_gate.weight") orelse return error.MissingTensor;
        self.doGemv(self.hidden.ptr, gate_w, self.ple_gate_buf.ptr, pd, e);
        self.be.sync();

        // GELU activation
        math_ops.applyGelu(self.ple_gate_buf[0..pd]);

        // Element-wise multiply with per-layer PLE input
        const ple_offset: usize = @as(usize, li) * pd;
        const ple_input = self.ple_combined[ple_offset..][0..pd];
        for (0..pd) |i| self.ple_gate_buf[i] *= ple_input[i];

        // Projection back to hidden dim: [n_embd, ple_dim] @ gated → [n_embd]
        const proj_w = self.fmt.layerTensor(li, "proj.weight") orelse return error.MissingTensor;
        self.doGemv(self.ple_gate_buf.ptr, proj_w, self.dense_out.ptr, e, pd);

        // Post-PLE RMSNorm
        if (self.fmt.layerTensor(li, "post_norm.weight")) |post_norm_w| {
            self.be.rmsNorm(self.dense_out.ptr, self.normAsF32(post_norm_w, e), self.dense_out.ptr, e, self.rms_eps);
        }

        // Residual add
        self.be.add(self.hidden.ptr, self.dense_out.ptr, self.hidden.ptr, e);
    }

    /// Apply logit softcapping: logits = cap * tanh(logits / cap).
    /// SIMD-vectorized over 8-wide f32 lanes for the full vocabulary.
    fn applySoftcap(self: *Gemma4Model) void {
        const V8 = @Vector(8, f32);
        const inv_v: V8 = @splat(1.0 / self.final_logit_softcap);
        const cap_v: V8 = @splat(self.final_logit_softcap);
        const one: V8 = @splat(1.0);
        const two: V8 = @splat(2.0);
        const n = self.logits_buf.len;
        var i: usize = 0;
        while (i + 8 <= n) : (i += 8) {
            const x: V8 = self.logits_buf[i..][0..8].*;
            const t = x * inv_v;
            const e2t = @exp(two * t);
            self.logits_buf[i..][0..8].* = cap_v * (e2t - one) / (e2t + one);
        }
        const inv = 1.0 / self.final_logit_softcap;
        const cap = self.final_logit_softcap;
        while (i < n) : (i += 1) {
            self.logits_buf[i] = cap * @as(f32, math.tanh(self.logits_buf[i] * inv));
        }
    }
};

// ── Module-level helper functions (not bound to Gemma4Model) ─────

/// Plain RMS normalization without learned weights.
/// Computes: output[i] = input[i] / rms(input), where rms = sqrt(mean(x^2) + eps).
/// Used for tied K=V value normalization and router input normalization.
fn rmsNormPlain(output: [*]f32, input: [*]const f32, n: usize, eps: f32) void {
    const V8 = @Vector(8, f32);
    var ss_acc: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const v: V8 = input[i..][0..8].*;
        ss_acc = @mulAdd(V8, v, v, ss_acc);
    }
    var sum_sq: f32 = @reduce(.Add, ss_acc);
    while (i < n) : (i += 1) sum_sq += input[i] * input[i];
    const inv_rms = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(n)) + eps);
    const inv_v: V8 = @splat(inv_rms);
    i = 0;
    while (i + 8 <= n) : (i += 8) {
        output[i..][0..8].* = @as(V8, input[i..][0..8].*) * inv_v;
    }
    while (i < n) : (i += 1) output[i] = input[i] * inv_rms;
}

/// Plain RMS normalization for multiple heads without learned weights.
/// Normalizes each contiguous head of `hd` elements independently.
/// Used for tied K=V value normalization across KV heads.
fn rmsNormPlainMulti(x: [*]f32, n_heads: usize, hd: usize, eps: f32) void {
    const V8 = @Vector(8, f32);
    for (0..n_heads) |h| {
        const base = h * hd;
        var ss_acc: V8 = @splat(0.0);
        var i: usize = 0;
        while (i + 8 <= hd) : (i += 8) {
            const v: V8 = x[base + i ..][0..8].*;
            ss_acc = @mulAdd(V8, v, v, ss_acc);
        }
        var sum_sq: f32 = @reduce(.Add, ss_acc);
        while (i < hd) : (i += 1) sum_sq += x[base + i] * x[base + i];
        const inv_rms = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(hd)) + eps);
        const inv_v: V8 = @splat(inv_rms);
        i = 0;
        while (i + 8 <= hd) : (i += 8) {
            x[base + i ..][0..8].* = @as(V8, x[base + i ..][0..8].*) * inv_v;
        }
        while (i < hd) : (i += 1) x[base + i] *= inv_rms;
    }
}

/// In-place softmax over a float slice.
/// Numerically stable: subtracts max before exp to prevent overflow.
fn softmaxInPlace(x: []f32) void {
    var max_val: f32 = -math.inf(f32);
    for (x) |v| if (v > max_val) {
        max_val = v;
    };
    var sum: f32 = 0.0;
    for (x) |*v| {
        v.* = @exp(v.* - max_val);
        sum += v.*;
    }
    if (sum > 0.0) {
        const inv_sum = 1.0 / sum;
        for (x) |*v| v.* *= inv_sum;
    }
}

// ── Tests ─────────────────────────────────────────────────────────

test "Gemma4 layer type detection" {
    // With interval=6 (default): layers 5,11,17,23,29 (0-indexed) are global.
    const interval: u32 = 6;
    const n_layers: usize = 30;
    var layer_is_global: [max_layers]bool = @splat(false);
    for (0..n_layers) |i| {
        layer_is_global[i] = ((i + 1) % interval == 0);
    }
    // Global layers at indices 5, 11, 17, 23, 29
    try std.testing.expect(layer_is_global[5]);
    try std.testing.expect(layer_is_global[11]);
    try std.testing.expect(layer_is_global[17]);
    try std.testing.expect(layer_is_global[23]);
    try std.testing.expect(layer_is_global[29]);
    // Non-global
    try std.testing.expect(!layer_is_global[0]);
    try std.testing.expect(!layer_is_global[4]);
    try std.testing.expect(!layer_is_global[6]);
    try std.testing.expect(!layer_is_global[28]);

    // Count: should be exactly 5 global layers in 30 layers
    var global_count: usize = 0;
    for (0..n_layers) |i| {
        if (layer_is_global[i]) global_count += 1;
    }
    try std.testing.expectEqual(@as(usize, 5), global_count);
}

test "Gemma4 shared KV mapping" {
    // Test with 30 layers, 4 shared layers (layers 26-29 share from earlier layers)
    const n_layers: usize = 30;
    const n_kv_shared: usize = 4;
    const interval: u32 = 6;

    var layer_is_global: [max_layers]bool = @splat(false);
    for (0..n_layers) |i| {
        layer_is_global[i] = ((i + 1) % interval == 0);
    }

    var kv_source: [max_layers]u32 = undefined;
    for (0..n_layers) |i| kv_source[i] = @intCast(i);

    const first_shared = n_layers - n_kv_shared;
    for (first_shared..n_layers) |i| {
        const is_gl = layer_is_global[i];
        var src: usize = i;
        var j: usize = i;
        while (j > 0) {
            j -= 1;
            if (j < first_shared and layer_is_global[j] == is_gl) {
                src = j;
                break;
            }
        }
        kv_source[i] = @intCast(src);
    }

    // Layer 26 (sliding) should point to a sliding layer < 26
    try std.testing.expect(!layer_is_global[26]);
    try std.testing.expect(kv_source[26] < first_shared);
    try std.testing.expect(!layer_is_global[kv_source[26]]);

    // Layer 29 (global, since (29+1)%6==0) should point to a global layer < 26
    try std.testing.expect(layer_is_global[29]);
    try std.testing.expect(kv_source[29] < first_shared);
    try std.testing.expect(layer_is_global[kv_source[29]]);

    // Non-shared layers should point to themselves
    for (0..first_shared) |i| {
        try std.testing.expectEqual(@as(u32, @intCast(i)), kv_source[i]);
    }
}

test "Gemma4 per-layer KV head count defaults" {
    // When no metadata array, per_layer_n_kv_head should match layer type defaults
    const n_layers: usize = 30;
    const interval: u32 = 6;
    const sl_kv: u32 = 8;
    const gl_kv: u32 = 2;

    var layer_is_global: [max_layers]bool = @splat(false);
    var per_layer_n_kv_head: [max_layers]u32 = @splat(0);

    for (0..n_layers) |i| {
        layer_is_global[i] = ((i + 1) % interval == 0);
        per_layer_n_kv_head[i] = if (layer_is_global[i]) gl_kv else sl_kv;
    }

    // Sliding layers should have 8 KV heads
    try std.testing.expectEqual(sl_kv, per_layer_n_kv_head[0]);
    try std.testing.expectEqual(sl_kv, per_layer_n_kv_head[4]);
    // Global layers should have 2 KV heads
    try std.testing.expectEqual(gl_kv, per_layer_n_kv_head[5]);
    try std.testing.expectEqual(gl_kv, per_layer_n_kv_head[29]);
}

test "Gemma4 dense variant detection" {
    // Verify that the MoE → dense derivation logic matches what init() computes.
    // n_experts=0 signals a dense variant (E2B, E4B) vs MoE (26B-A4B).
    const cases = [_]struct { n_experts: u32, exp_top_k: u32, exp_moe_dim: u32 }{
        .{ .n_experts = 0, .exp_top_k = 0, .exp_moe_dim = 0 }, // dense
        .{ .n_experts = default_n_experts, .exp_top_k = default_top_k_experts, .exp_moe_dim = default_moe_intermediate }, // MoE
    };
    for (cases) |c| {
        const top_k: u32 = if (c.n_experts == 0) 0 else default_top_k_experts;
        const moe_dim: u32 = if (c.n_experts == 0) 0 else default_moe_intermediate;
        try std.testing.expectEqual(c.exp_top_k, top_k);
        try std.testing.expectEqual(c.exp_moe_dim, moe_dim);
    }
}

test "Gemma4 rmsNormPlain" {
    // Plain RMS norm (no learned weights): output = input / rms(input)
    var input = [_]f32{ 3.0, 4.0 };
    var output = [_]f32{ 0.0, 0.0 };
    rmsNormPlain(&output, &input, 2, 0.0);
    // rms = sqrt((9+16)/2) = sqrt(12.5) = 3.5355
    // output[0] = 3/3.5355 = 0.8485, output[1] = 4/3.5355 = 1.1314
    const rms = @sqrt((9.0 + 16.0) / 2.0);
    try std.testing.expectApproxEqAbs(3.0 / rms, output[0], 1e-5);
    try std.testing.expectApproxEqAbs(4.0 / rms, output[1], 1e-5);
}

test "Gemma4 rmsNormPlainMulti" {
    // Two heads of dimension 2
    var x = [_]f32{ 3.0, 4.0, 1.0, 0.0 };
    rmsNormPlainMulti(&x, 2, 2, 1e-6);
    // Head 0: rms = sqrt((9+16)/2)
    const rms0 = @sqrt((9.0 + 16.0) / 2.0 + 1e-6);
    try std.testing.expectApproxEqAbs(3.0 / rms0, x[0], 1e-4);
    try std.testing.expectApproxEqAbs(4.0 / rms0, x[1], 1e-4);
    // Head 1: rms = sqrt((1+0)/2)
    const rms1 = @sqrt(1.0 / 2.0 + 1e-6);
    try std.testing.expectApproxEqAbs(1.0 / rms1, x[2], 1e-4);
    try std.testing.expectApproxEqAbs(0.0 / rms1, x[3], 1e-4);
}

test "Gemma4 softmaxInPlace" {
    // softmax([0, 0, 0]) = [1/3, 1/3, 1/3]
    var x = [_]f32{ 0.0, 0.0, 0.0 };
    softmaxInPlace(&x);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0 / 3.0), x[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0 / 3.0), x[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0 / 3.0), x[2], 1e-5);

    // softmax with large values, must sum to 1.0
    var y = [_]f32{ 10.0, 20.0, 30.0 };
    softmaxInPlace(&y);
    const sum = y[0] + y[1] + y[2];
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-5);
    // Largest input should have largest probability
    try std.testing.expect(y[2] > y[1]);
    try std.testing.expect(y[1] > y[0]);
}

test "Gemma4 ple_combination_scale" {
    // 1/sqrt(2) ~ 0.7071
    try std.testing.expectApproxEqAbs(@as(f32, 0.7071), ple_combination_scale, 0.001);
}

test "Gemma4 expertRowBytes f32" {
    const t = TensorInfo{
        .name = "test",
        .data_ptr = @ptrFromInt(0x1000),
        .dtype = .f32,
        .n_dims = 3,
        .dims = .{ 128, 704, 1408, 0 },
    };
    // f32: 2816 elements * 4 bytes = 11264
    try std.testing.expectEqual(@as(usize, 11264), Gemma4Model.expertRowBytes(t, 704, 2816));
}

test "Gemma4 expertRowBytes q8_0" {
    const t = TensorInfo{
        .name = "test",
        .data_ptr = @ptrFromInt(0x1000),
        .dtype = .q8_0,
        .n_dims = 3,
        .dims = .{ 128, 704, 2816, 0 },
    };
    // q8_0: 2816/32 blocks * 34 bytes = 88 * 34 = 2992
    const expected = (2816 / backend_mod.quant_block_elems) * backend_mod.q8_0_block_bytes;
    try std.testing.expectEqual(expected, Gemma4Model.expertRowBytes(t, 704, 2816));
}

/// Minimal KV-only model for export/import tests: capacity 4 tokens,
/// one layer with kvd=2. Only fields touched by exportKvPrefix/importKvPrefix
/// are initialized; deinit is never called (buffers freed by the caller).
/// `layer_tables` and `cpu_be` must outlive every use of the returned model.
fn kvOnlyModel(keys: []f32, vals: []f32, layer_tables: *[2][1][]f32, cpu_be: *backend_mod.CpuBackend) Gemma4Model {
    var m: Gemma4Model = .{
        .n_layers = 1,
        .n_embd = 0,
        .vocab_size = 0,
        .rms_eps = 0,
        .final_logit_softcap = 0,
        .embd_scale = 1,
        .sl_n_head = 0,
        .sl_n_kv_head = 0,
        .sl_head_dim = 0,
        .sl_rope_theta = 0,
        .sl_rope_dim = 0,
        .sliding_window = 0,
        .gl_n_head = 0,
        .gl_n_kv_head = 0,
        .gl_head_dim = 0,
        .gl_rope_theta = 0,
        .gl_rope_dim = 0,
        .gl_partial_rotary = 0,
        .n_experts = 0,
        .top_k_experts = 0,
        .moe_intermediate = 0,
        .dense_ff_dim = 0,
        .global_layer_interval = 0,
        .fmt = undefined,
        .be = .{ .cpu = cpu_be },
        .allocator = std.testing.allocator,
        .norm_add_one = false,
    };
    m.max_seq_len = 4;
    m.layer_kvd[0] = 2;
    layer_tables[0] = .{keys};
    layer_tables[1] = .{vals};
    m.layer_keys = &layer_tables[0];
    m.layer_values = &layer_tables[1];
    return m;
}

test "Gemma4 importKvPrefix round-trips an exported prefix" {
    const allocator = std.testing.allocator;
    const cap: usize = 4;
    const kvd: usize = 2;
    const keys = try allocator.alloc(f32, cap * kvd);
    defer allocator.free(keys);
    const vals = try allocator.alloc(f32, cap * kvd);
    defer allocator.free(vals);
    for (keys, 0..) |*k, i| k.* = @floatFromInt(i);
    for (vals, 0..) |*v, i| v.* = @floatFromInt(100 + i);
    var layer_tables: [2][1][]f32 = undefined;
    var cpu_be: backend_mod.CpuBackend = .{};
    var m = kvOnlyModel(keys, vals, &layer_tables, &cpu_be);

    var blob: [prefix_header.Header.size + cap * kvd * @sizeOf(f32) * 2]u8 = undefined;
    m.kv_seq_len = 3;
    const n = m.exportKvPrefix(&blob, 3);
    try std.testing.expectEqual(@as(usize, prefix_header.Header.size + 3 * kvd * @sizeOf(f32) * 2), n);

    // Import into a fresh cache restores the same floats.
    const keys2 = try allocator.alloc(f32, cap * kvd);
    defer allocator.free(keys2);
    const vals2 = try allocator.alloc(f32, cap * kvd);
    defer allocator.free(vals2);
    @memset(keys2, 0);
    @memset(vals2, 0);
    var layer_tables2: [2][1][]f32 = undefined;
    var cpu_be2: backend_mod.CpuBackend = .{};
    var m2 = kvOnlyModel(keys2, vals2, &layer_tables2, &cpu_be2);

    try std.testing.expect(m2.importKvPrefix(blob[0..n], 3));
    try std.testing.expectEqual(@as(usize, 3), m2.kv_seq_len);
    try std.testing.expectEqualSlices(f32, keys[0 .. 3 * kvd], keys2[0 .. 3 * kvd]);
    try std.testing.expectEqualSlices(f32, vals[0 .. 3 * kvd], vals2[0 .. 3 * kvd]);
}

test "Gemma4 importKvPrefix rejects oversized or short inputs" {
    const allocator = std.testing.allocator;
    const cap: usize = 4;
    const kvd: usize = 2;
    const keys = try allocator.alloc(f32, cap * kvd);
    defer allocator.free(keys);
    const vals = try allocator.alloc(f32, cap * kvd);
    defer allocator.free(vals);
    @memset(keys, 0);
    @memset(vals, 0);
    var layer_tables: [2][1][]f32 = undefined;
    var cpu_be: backend_mod.CpuBackend = .{};
    var m = kvOnlyModel(keys, vals, &layer_tables, &cpu_be);

    const full_bytes = cap * kvd * @sizeOf(f32) * 2;

    // n_tokens beyond max_seq_len must be rejected even with a huge body:
    // unbounded values previously sliced past the layer buffers (CWE-787).
    {
        const big_body = try allocator.alloc(u8, full_bytes * 4);
        defer allocator.free(big_body);
        @memset(big_body, 0xAA);
        try std.testing.expect(!m.importKvPrefix(big_body, cap + 1));
        try std.testing.expectEqual(@as(usize, 0), m.kv_seq_len);
        // Multiplication-overflow probe: byte count wraps to 0 without the bound.
        try std.testing.expect(!m.importKvPrefix(big_body, std.math.maxInt(usize)));
    }

    // Body shorter than n_tokens requires is rejected.
    {
        const small_body = try allocator.alloc(u8, full_bytes - 1);
        defer allocator.free(small_body);
        @memset(small_body, 0xBB);
        try std.testing.expect(!m.importKvPrefix(small_body, cap));
        try std.testing.expectEqual(@as(usize, 0), m.kv_seq_len);
    }

    // A correctly sized body with no header is refused: that is exactly the
    // pre-header blob shape, and accepting it would restore foreign keys.
    {
        const body = try allocator.alloc(u8, prefix_header.Header.size + full_bytes);
        defer allocator.free(body);
        @memset(body, 0);
        try std.testing.expect(!m.importKvPrefix(body, cap));
        try std.testing.expectEqual(@as(usize, 0), m.kv_seq_len);
    }

    // A header describing a different cache geometry is refused even though
    // the payload is the right length.
    {
        const body = try allocator.alloc(u8, prefix_header.Header.size + full_bytes);
        defer allocator.free(body);
        @memset(body, 0);
        var foreign = m.prefixHeader(cap);
        foreign.shape_hash ^= 1;
        try std.testing.expect(prefix_header.write(body, foreign));
        try std.testing.expect(!m.importKvPrefix(body, cap));
        try std.testing.expectEqual(@as(usize, 0), m.kv_seq_len);
    }

    // A header from a model with a different RoPE base is refused: the keys
    // carry a rotation this model cannot interpret at these positions.
    {
        const body = try allocator.alloc(u8, prefix_header.Header.size + full_bytes);
        defer allocator.free(body);
        @memset(body, 0);
        var retuned = m.prefixHeader(cap);
        retuned.rope_theta_a += 1.0;
        try std.testing.expect(prefix_header.write(body, retuned));
        try std.testing.expect(!m.importKvPrefix(body, cap));
        try std.testing.expectEqual(@as(usize, 0), m.kv_seq_len);
    }

    // Exact-size import at capacity, with this model's own header, succeeds.
    {
        const body = try allocator.alloc(u8, prefix_header.Header.size + full_bytes);
        defer allocator.free(body);
        @memset(body, 0);
        try std.testing.expect(prefix_header.write(body, m.prefixHeader(cap)));
        try std.testing.expect(m.importKvPrefix(body, cap));
        try std.testing.expectEqual(@as(usize, cap), m.kv_seq_len);
    }
}

test "Gemma4 exportKvPrefix rejects positions beyond capacity" {
    const allocator = std.testing.allocator;
    const cap: usize = 4;
    const kvd: usize = 2;
    const keys = try allocator.alloc(f32, cap * kvd);
    defer allocator.free(keys);
    const vals = try allocator.alloc(f32, cap * kvd);
    defer allocator.free(vals);
    @memset(keys, 0);
    @memset(vals, 0);
    var layer_tables: [2][1][]f32 = undefined;
    var cpu_be: backend_mod.CpuBackend = .{};
    var m = kvOnlyModel(keys, vals, &layer_tables, &cpu_be);
    m.kv_seq_len = cap;

    var dst: [prefix_header.Header.size + cap * kvd * @sizeOf(f32) * 2]u8 = undefined;
    try std.testing.expectEqual(@as(usize, 0), m.exportKvPrefix(&dst, cap + 1));
    try std.testing.expectEqual(@as(usize, 0), m.exportKvPrefix(dst[0 .. dst.len - 1], cap));
    // A buffer with room for the header but not the payload also writes
    // nothing, rather than a header describing data that is not there.
    try std.testing.expectEqual(@as(usize, 0), m.exportKvPrefix(dst[0 .. prefix_header.Header.size + 1], cap));
    try std.testing.expectEqual(dst.len, m.exportKvPrefix(&dst, cap));
}

test "fuzz: importKvPrefix over hostile KV blobs" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const allocator = std.testing.allocator;
            const cap: usize = 4;
            const kvd: usize = 2;
            const keys = try allocator.alloc(f32, cap * kvd);
            defer allocator.free(keys);
            const vals = try allocator.alloc(f32, cap * kvd);
            defer allocator.free(vals);
            @memset(keys, 0);
            @memset(vals, 0);
            var layer_tables: [2][1][]f32 = undefined;
            var cpu_be: backend_mod.CpuBackend = .{};
            var m = kvOnlyModel(keys, vals, &layer_tables, &cpu_be);
            m.kv_seq_len = 0;
            var blob: [prefix_header.Header.size + cap * kvd * @sizeOf(f32) * 2]u8 = undefined;
            @memset(&blob, 0);
            if (smith.valueWithHash(u8, 0) & 1 == 0) {
                _ = prefix_header.write(&blob, m.prefixHeader(cap));
                smith.bytesWithHash(blob[prefix_header.Header.size..], 1);
            } else {
                smith.bytesWithHash(&blob, 2);
            }
            const blob_len = smith.indexWithHash(blob.len + 1, 3);
            const n_tokens = smith.indexWithHash(cap + 3, 4);
            const before_kv = m.kv_seq_len;
            const ok = m.importKvPrefix(blob[0..blob_len], n_tokens);
            if (ok) {
                try std.testing.expectEqual(n_tokens, m.kv_seq_len);
                try std.testing.expect(n_tokens <= cap);
            } else {
                try std.testing.expectEqual(before_kv, m.kv_seq_len);
            }
        }
    }.f, .{});
}

test "fuzz: all gemma4 functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            // -- Comptime verification of all pub functions requiring full model init --
            comptime {
                _ = &Gemma4Model.init;
                _ = &Gemma4Model.deinit;
                _ = &Gemma4Model.model;
                _ = &Gemma4Model.forward;
                _ = &Gemma4Model.prefill;
                _ = &Gemma4Model.resetCache;
                _ = &Gemma4Model.cancel;
                _ = &Gemma4Model.getBlockTable;
            }

            // -- cancel: exercises the pub fn on a partially-initialized struct --
            {
                var m: Gemma4Model = undefined;
                m.cancelled = std.atomic.Value(bool).init(false);
                m.cancel();
                try std.testing.expect(m.cancelled.load(.monotonic));
            }

            // -- applySoftcap: fuzz with random logits --
            {
                var logits: [16]f32 = undefined;
                smith.bytesWithHash(std.mem.asBytes(&logits), 0);
                for (&logits) |*v| {
                    if (!math.isFinite(v.*)) v.* = 0.0;
                    v.* = @max(-1000.0, @min(1000.0, v.*));
                }
                var raw: [1]u8 = undefined;
                smith.bytesWithHash(&raw, 1);
                const cap: f32 = @as(f32, @floatFromInt((raw[0] % 100) + 1));
                var m: Gemma4Model = undefined;
                m.final_logit_softcap = cap;
                m.logits_buf = &logits;
                m.applySoftcap();
                for (logits) |v| {
                    try std.testing.expect(math.isFinite(v));
                    try std.testing.expect(v >= -cap and v <= cap);
                }
            }

            // -- rmsNormPlain: fuzz with random input --
            {
                var input: [16]f32 = undefined;
                var output: [16]f32 = undefined;
                smith.bytesWithHash(std.mem.asBytes(&input), 3);
                for (&input) |*v| {
                    if (!math.isFinite(v.*)) v.* = 1.0;
                    v.* = @max(-100.0, @min(100.0, v.*));
                }
                rmsNormPlain(&output, &input, 16, 1e-6);
                for (0..16) |i| try std.testing.expect(math.isFinite(output[i]));
            }

            // -- rmsNormPlainMulti: fuzz with random multi-head input --
            {
                var x: [16]f32 = undefined;
                smith.bytesWithHash(std.mem.asBytes(&x), 4);
                for (&x) |*v| {
                    if (!math.isFinite(v.*)) v.* = 1.0;
                    v.* = @max(-100.0, @min(100.0, v.*));
                }
                var raw: [1]u8 = undefined;
                smith.bytesWithHash(&raw, 5);
                const n_heads: usize = (raw[0] % 4) + 1; // 1..4
                const hd: usize = 16 / n_heads;
                if (hd >= 8) {
                    rmsNormPlainMulti(&x, n_heads, hd, 1e-6);
                    for (0..n_heads * hd) |i| try std.testing.expect(math.isFinite(x[i]));
                }
            }

            // -- softmaxInPlace: fuzz with random values --
            {
                var vals: [8]f32 = undefined;
                smith.bytesWithHash(std.mem.asBytes(&vals), 6);
                for (&vals) |*v| {
                    if (!math.isFinite(v.*)) v.* = 0.0;
                    v.* = @max(-500.0, @min(500.0, v.*));
                }
                softmaxInPlace(&vals);
                var sum: f32 = 0.0;
                for (vals) |v| {
                    try std.testing.expect(math.isFinite(v));
                    try std.testing.expect(v >= 0.0 and v <= 1.0);
                    sum += v;
                }
                try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-4);
            }

            // -- expertRowBytes: fuzz with random dtypes and dimensions --
            {
                var raw: [3]u8 = undefined;
                smith.bytesWithHash(&raw, 7);
                const dtype_idx = raw[0] % 5;
                const dtype: format_mod.DType = switch (dtype_idx) {
                    0 => .f32,
                    1 => .f16,
                    2 => .bf16,
                    3 => .q8_0,
                    4 => .q4_0,
                    else => .f32,
                };
                // Use multiples of 32 for quantized types
                const k: usize = (@as(usize, raw[1] % 4) + 1) * 256; // 256..1024
                const n_rows: usize = @as(usize, raw[2] % 8) + 1;
                const t = TensorInfo{
                    .name = "fuzz",
                    .data_ptr = @ptrFromInt(0x1000),
                    .dtype = dtype,
                    .n_dims = 3,
                    .dims = .{ n_rows, k, 0, 0 },
                };
                const result = Gemma4Model.expertRowBytes(t, n_rows, k);
                try std.testing.expect(result > 0);
            }
        }
    }.f, .{});
}

test "KV slots are independent sequences and switching is a swap" {
    // The scheduler interleaves requests by switching slots between
    // forwards, so a slot must keep its own contents and its own sequence
    // length, and switching must not copy or clobber either.
    const allocator = std.testing.allocator;
    const cap: usize = 4;
    const kvd: usize = 2;
    const keys = try allocator.alloc(f32, cap * kvd);
    defer allocator.free(keys);
    const vals = try allocator.alloc(f32, cap * kvd);
    defer allocator.free(vals);
    @memset(keys, 0);
    @memset(vals, 0);
    var layer_tables: [2][1][]f32 = undefined;
    var cpu_be: backend_mod.CpuBackend = .{};
    var m = kvOnlyModel(keys, vals, &layer_tables, &cpu_be);
    m.allocator = allocator;
    m.layer_kv_cap[0] = cap;
    m.max_seq_len = cap;
    defer {
        // Only the lazily allocated slots: slot 0's buffers are the
        // caller's `keys` / `vals` above.
        if (m.active_kv_slot != 0) {
            m.kv_slots[m.active_kv_slot] = m.liveKvSlot();
            if (m.kv_slots[0]) |z| {
                m.installKvSlot(z);
                m.kv_slots[0] = null;
            }
            m.active_kv_slot = 0;
        }
        for (&m.kv_slots) |*s| {
            if (s.*) |slot| {
                m.freeKvSlot(slot);
                s.* = null;
            }
        }
    }

    try std.testing.expect(m.kvSlotCount() > 1);

    // Write a marker into slot 0 and advance its sequence.
    m.layer_keys[0][0] = 11.0;
    m.kv_seq_len = 3;

    try std.testing.expect(m.selectKvSlot(1));
    // A fresh slot starts empty and at position 0, not sharing slot 0's.
    try std.testing.expectEqual(@as(usize, 0), m.kv_seq_len);
    try std.testing.expectEqual(@as(f32, 0.0), m.layer_keys[0][0]);
    m.layer_keys[0][0] = 22.0;
    m.kv_seq_len = 1;

    // Back to slot 0: its marker and position survived untouched.
    try std.testing.expect(m.selectKvSlot(0));
    try std.testing.expectEqual(@as(usize, 3), m.kv_seq_len);
    try std.testing.expectEqual(@as(f32, 11.0), m.layer_keys[0][0]);

    // And slot 1 kept its own.
    try std.testing.expect(m.selectKvSlot(1));
    try std.testing.expectEqual(@as(usize, 1), m.kv_seq_len);
    try std.testing.expectEqual(@as(f32, 22.0), m.layer_keys[0][0]);

    // Selecting the active slot is a no-op, and an out-of-range slot is
    // refused without disturbing what is live.
    try std.testing.expect(m.selectKvSlot(1));
    try std.testing.expect(!m.selectKvSlot(max_kv_slots));
    try std.testing.expectEqual(@as(usize, 1), m.kv_seq_len);
    try std.testing.expectEqual(@as(f32, 22.0), m.layer_keys[0][0]);
}

// ── Synthetic-model tests ─────────────────────────────────────────
//
// A two-layer dense Gemma 4 with f32 weights on the CPU backend, run long
// enough to cross the 256-position paged KV block boundary.

const Synth = model_mod.SyntheticDense;
const test_ctx: u32 = 1024;

/// Synthetic model plus everything it points into. Pinned: initialize in place.
const TestGemma4 = struct {
    synth: Synth,
    meta_u32: [10]model_mod.MockFormat.MetaU32,
    cpu_be: backend_mod.CpuBackend,
    m: Gemma4Model,

    fn init(self: *TestGemma4) !void {
        self.setMeta();
        try self.load();
    }

    /// Default metadata; tests overwrite entries before `load`.
    fn setMeta(self: *TestGemma4) void {
        self.meta_u32 = .{
            .{ .key = "gemma4.block_count", .value = Synth.n_layers },
            .{ .key = "gemma4.embedding_length", .value = Synth.embd },
            .{ .key = "gemma4.attention.head_count", .value = Synth.n_head },
            .{ .key = "gemma4.attention.head_count_kv", .value = Synth.n_head_kv },
            .{ .key = "gemma4.attention.key_length", .value = Synth.head_dim },
            .{ .key = "gemma4.feed_forward_length", .value = Synth.n_ff },
            .{ .key = "gemma4.context_length", .value = test_ctx },
            // Layer 1 is global: it takes the full-attention path.
            .{ .key = "gemma4.attention.global_layer_interval", .value = 2 },
            // Dense: no experts.
            .{ .key = "gemma4.expert_count", .value = 0 },
            .{ .key = "gemma4.expert_used_count", .value = 0 },
        };
    }

    fn load(self: *TestGemma4) !void {
        self.synth.init(&self.meta_u32);
        self.cpu_be = .{};
        self.m = try Gemma4Model.init(std.testing.allocator, self.synth.format(), .{ .cpu = &self.cpu_be }, test_ctx, .f32, .f32, null);
        self.m.block_allocator.setCachePtr(&self.m.paged_cache);
    }

    fn deinit(self: *TestGemma4) void {
        self.m.deinit();
    }
};

fn expectGemma4PrefillMatchesForward(splits: []const usize) !void {
    const toks = Synth.tokens(300);
    const batched = try std.testing.allocator.create(TestGemma4);
    defer std.testing.allocator.destroy(batched);
    try batched.init();
    defer batched.deinit();
    const seq = try std.testing.allocator.create(TestGemma4);
    defer std.testing.allocator.destroy(seq);
    try seq.init();
    defer seq.deinit();

    var start: usize = 0;
    for (splits) |end| {
        _ = try batched.m.prefill(toks[start..end]);
        start = end;
    }
    for (toks[0..start]) |t| _ = try seq.m.forward(t);

    try std.testing.expectEqual(start, batched.m.kv_seq_len);
    try Synth.expectLogitsClose(seq.m.logits_buf, batched.m.logits_buf);
}

test "Gemma4 prefill across KV blocks matches sequential forward" {
    try expectGemma4PrefillMatchesForward(&.{300});
}

test "Gemma4 prefill continues from the current KV length" {
    try expectGemma4PrefillMatchesForward(&.{ 100, 150 });
}

fn expectGemma4InitRejects(key: []const u8, value: u32) !void {
    const t = try std.testing.allocator.create(TestGemma4);
    defer std.testing.allocator.destroy(t);
    t.setMeta();
    for (&t.meta_u32) |*e| {
        if (std.mem.eql(u8, e.key, key)) e.value = value;
    }
    // expert_used_count is read only when the model has experts.
    if (std.mem.eql(u8, key, "gemma4.expert_used_count")) t.meta_u32[8].value = 4;
    try std.testing.expectError(error.InvalidModelConfig, t.load());
}

test "Gemma4 KV eviction allocates nothing during decode" {
    const t = try std.testing.allocator.create(TestGemma4);
    defer std.testing.allocator.destroy(t);
    t.setMeta();
    t.synth.init(&t.meta_u32);
    t.cpu_be = .{};
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    t.m = try Gemma4Model.init(failing.allocator(), t.synth.format(), .{ .cpu = &t.cpu_be }, test_ctx, .f32, .f32, null);
    defer t.m.deinit();
    t.m.block_allocator.setCachePtr(&t.m.paged_cache);
    try t.m.setEvictionBudget(64);

    // Any allocation from here on fails; periodic eviction runs at 128.
    failing.fail_index = failing.alloc_index;
    for (Synth.tokens(140)) |tok| _ = try t.m.forward(tok);
    try std.testing.expect(t.m.eviction_count > 0);
}

test "Gemma4 load requires the PLE tensors when PLE is configured" {
    // computePleEmbeddings used to zero the embeddings and applyPle to skip
    // the layer when these were missing.
    const t = try std.testing.allocator.create(TestGemma4);
    defer std.testing.allocator.destroy(t);
    t.setMeta();
    t.synth.init(&t.meta_u32);
    try Gemma4Model.validateTensors(t.synth.format(), Synth.n_layers, 0);
    try std.testing.expectError(error.MissingTensor, Gemma4Model.validateTensors(t.synth.format(), Synth.n_layers, 4));
}

test "Gemma4 init rejects a layer count above max_layers" {
    try expectGemma4InitRejects("gemma4.block_count", max_layers + 1);
}

test "Gemma4 init rejects more active experts than it can select" {
    try expectGemma4InitRejects("gemma4.expert_used_count", max_active_experts + 1);
    try expectGemma4InitRejects("gemma4.expert_used_count", 5);
}
