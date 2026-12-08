//! Llama 4 transformer model implementation.
//!
//! Supports the Llama 4 architecture with:
//! * iRoPE: alternating RoPE (local) and NoPE (global) attention layers
//! * Chunked attention: RoPE layers attend within fixed-size non-overlapping chunks
//! * Temperature scaling on NoPE (global) layers
//! * MoE routing with top-1 expert + optional shared expert
//! * Dense FFN fallback for layers without a router tensor
//! * Per-head QK RMSNorm applied AFTER RoPE (only on RoPE layers)
//! * SiLU+SwiGLU activation (NOT GELU)
//! * PagedKvCache with optional KV quantization

const std = @import("std");
const backend_mod = @import("../backend/backend.zig");
const format_mod = @import("../format/format.zig");
const model_mod = @import("model.zig");
const arch_mod = @import("../arch.zig");
const math_ops = @import("../ops/math.zig");
const attn_ops = @import("../ops/attention.zig");
const quant = @import("../ops/quant.zig");
const perf = @import("../perf.zig");
const kv_quant = @import("../ops/kv_quant.zig");
const kvcache = @import("../kvcache/manager.zig");
const paged_prefill = @import("../ops/paged_prefill.zig");
const block_alloc_mod = @import("../kvcache/block_allocator.zig");
const BlockAllocator = block_alloc_mod.BlockAllocator;
const TieredBlockAllocator = block_alloc_mod.TieredBlockAllocator;
const TieredKvCache = @import("../kvcache/tiered.zig").TieredKvCache;
const TieredRestoreError = @import("../kvcache/tiered.zig").RestoreError;
const Backend = backend_mod.Backend;
const Format = format_mod.Format;
const TensorInfo = format_mod.TensorInfo;
const Model = model_mod.Model;
const Allocator = std.mem.Allocator;
const PagedKvCache = kvcache.PagedKvCache;
const SeqBlockTable = @import("../kvcache/view.zig").SeqBlockTable;

// ── Named constants ─────────────────────────────────────────────

/// Default number of transformer layers.
const default_n_layers: u32 = 48;
/// Default embedding dimension.
const default_n_embd: u32 = 5120;
/// Default attention head count.
const default_n_head: u32 = 40;
/// Default KV head count (GQA).
const default_n_head_kv: u32 = 8;
/// Default head dimension.
const default_head_dim: u32 = 128;
/// Default feed-forward intermediate dimension.
const default_n_ff: u32 = 14336;
/// Default vocabulary size.
const default_vocab_size: u32 = 202048;
/// Default RoPE frequency base.
const default_rope_theta: f32 = 500_000.0;
/// Default RMS layer-norm epsilon.
const default_rms_eps: f32 = 1e-5;
/// Default NoPE interval: every Nth layer is global (NoPE). Value 4 means
/// layers 3, 7, 11, ... are NoPE (3 RoPE then 1 NoPE repeating).
const default_nope_interval: u32 = 4;
/// Default chunk size for local (RoPE) chunked attention. A metadata value
/// must be 0 (off) or a multiple of the KV block size, so every attention
/// chunk starts on a block boundary.
const default_chunk_size: u32 = 8192;
/// Positions per paged KV block.
const paged_block_size: u16 = 256;
/// Default prefill chunk size (tokens per batched GEMM).
const default_pf_chunk_size: u32 = 256;
comptime {
    std.debug.assert(default_chunk_size % paged_block_size == 0);
}
/// Default fallback maximum sequence length.
const default_max_seq_len: usize = 131072;
/// Floor scale for NoPE temperature computation.
const default_floor_scale: f32 = 8192.0;
/// Maximum cached norm weight entries.
const max_norm_entries: usize = 512;
/// Maximum top-k experts for stack-allocated selection arrays.
const max_active_experts: usize = 16;

/// Llama 4 transformer model with iRoPE (interleaved RoPE/NoPE), chunked
/// attention, temperature-scaled NoPE global attention, and MoE routing.
///
/// The iRoPE pattern alternates between local (RoPE + chunked attention) layers
/// and global (NoPE + temperature scaling) layers. A layer is NoPE when
/// `(layer_id + 1) % nope_interval == 0`.
///
/// MoE layers use top-1 expert routing with an optional shared expert. Some
/// layers may be dense (no router tensor present).
pub const Llama4Model = struct {
    const NormCacheEntry = model_mod.NormCacheEntry;

    // ── Configuration ───────────────────────────────────────────
    n_layers: u32,
    n_embd: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    n_ff: u32,
    vocab_size: u32,
    rope_theta: f32,
    rms_eps: f32,
    eos_token_id: u32,
    /// NoPE interval: every Nth layer uses global NoPE attention.
    nope_interval: u32,
    /// Chunk size for local (RoPE) chunked attention.
    attn_chunk_size: u32,
    /// Number of experts (0 = all layers dense).
    n_experts: u32,
    /// Number of active experts per token (top-k, always 1 for Llama 4).
    n_experts_active: u32,
    /// Attention temperature floor scale for NoPE layers.
    attn_floor_scale: f32,
    /// Attention temperature scale factor for NoPE layers (from metadata).
    attn_temp_scale: f32,
    max_seq_len: usize,

    // ── Dependencies ────────────────────────────────────────────
    fmt: Format,
    be: Backend,
    allocator: Allocator,

    // ── Working buffers ─────────────────────────────────────────
    hidden: []f32 = &.{},
    hidden_pre_norm: []f32 = &.{},
    hidden2: []f32 = &.{},
    q_buf: []f32 = &.{},
    k_buf: []f32 = &.{},
    v_buf: []f32 = &.{},
    attn_out: []f32 = &.{},
    ff_gate: []f32 = &.{},
    ff_up: []f32 = &.{},
    logits_buf: []f32 = &.{},
    scores: []f32 = &.{},
    /// Router logits buffer (allocated only when n_experts > 0).
    router_logits: []f32 = &.{},
    /// MoE weighted output accumulator (allocated only when n_experts > 0).
    moe_out: []f32 = &.{},

    // ── Prefill buffers (sized to pf_chunk_size * dim, page-aligned for GPU) ──
    pf_hidden: []f32 = &.{},
    pf_hidden2: []f32 = &.{},
    pf_q: []f32 = &.{},
    pf_k: []f32 = &.{},
    pf_v: []f32 = &.{},
    pf_attn_out: []f32 = &.{},
    pf_ff_gate: []f32 = &.{},
    pf_ff_up: []f32 = &.{},
    pf_positions: []u32 = &.{},
    /// Prefill chunk size (tokens per batched GEMM, separate from attention chunk_size).
    pf_chunk_size: u32 = default_pf_chunk_size,

    /// Cached pre-computed f32 norm weights (lazily populated on first token).
    norm_cache: [max_norm_entries]NormCacheEntry = undefined,
    norm_cache_len: usize = 0,

    // ── KV cache ────────────────────────────────────────────────
    paged_cache: PagedKvCache = undefined,
    seq_table: SeqBlockTable = undefined,
    block_allocator: BlockAllocator = undefined,
    tiered_cache: ?*TieredKvCache = null,
    tiered_block_allocator: ?TieredBlockAllocator = null,
    kv_seq_len: usize = 0,
    layer_skip_start: u32 = 0,
    layer_skip_end: u32 = 0,
    cancelled: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    perf: perf.PerfCounters = .{},
    /// Enable fused megakernel for single-dispatch forward pass.
    megakernel_enabled: bool = false,

    // ── Initialization ──────────────────────────────────────────

    /// Reject at load what the FFN paths would otherwise hit mid-forward. A
    /// layer with a router is MoE: it needs the packed expert tensors, an
    /// expert count the router logits cover, a top-k that fits the
    /// `max_active_experts` selection arrays, and a shared expert that is
    /// either absent or complete. Every other layer needs dense gate, up and down.
    fn validateFfnTensors(f: Format, n_layers: u32, n_experts: u32, n_active: u32) error{ MissingTensor, InvalidModelConfig }!void {
        const moe_names = [_][]const u8{ "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight" };
        const shared_names = [_][]const u8{ "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight" };
        const dense_names = [_][]const u8{ "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight" };
        for (0..n_layers) |l| {
            const li: u32 = @intCast(l);
            if (f.layerTensor(li, "ffn_gate_inp.weight") == null) {
                for (dense_names) |s| if (f.layerTensor(li, s) == null) return error.MissingTensor;
                continue;
            }
            if (n_active == 0 or n_active > max_active_experts or n_active > n_experts) return error.InvalidModelConfig;
            for (moe_names) |s| if (f.layerTensor(li, s) == null) return error.MissingTensor;
            var n_shared: usize = 0;
            for (shared_names) |s| {
                if (f.layerTensor(li, s) != null) n_shared += 1;
            }
            if (n_shared != 0 and n_shared != shared_names.len) return error.MissingTensor;
        }
    }

    /// Initialize the model from format metadata and allocate all working buffers.
    /// When `tiered_cache` is provided, the model uses tiered block allocation
    /// instead of creating its own PagedKvCache (the tiered cache is owned externally).
    pub fn init(allocator: Allocator, f: Format, be: Backend, ctx_size: u32, kv_type_k: kv_quant.KvQuantType, kv_type_v: kv_quant.KvQuantType, tiered_cache: ?*TieredKvCache) !Llama4Model {
        model_mod.warnKvTypesIgnored("llama4", kv_type_k, kv_type_v);
        const arch = f.getMetaStr("general.architecture") orelse "llama4";
        const n_layers = f.getArchU32(arch, "block_count") orelse default_n_layers;
        const n_embd = f.getArchU32(arch, "embedding_length") orelse default_n_embd;
        const n_head = f.getArchU32(arch, "attention.head_count") orelse default_n_head;
        const n_head_kv = f.getArchU32(arch, "attention.head_count_kv") orelse default_n_head_kv;
        const head_dim = f.getArchU32(arch, "attention.key_length") orelse default_head_dim;
        const n_ff = f.getArchU32(arch, "feed_forward_length") orelse default_n_ff;
        const vocab_size: u32 = if (f.getVocab()) |v| @intCast(v.len) else default_vocab_size;

        const qkv_dim = n_head * head_dim;
        const kv_dim = n_head_kv * head_dim;
        const nl: usize = n_layers;

        var max_sl: usize = default_max_seq_len;
        if (f.getArchU32(arch, "context_length")) |cl| max_sl = cl;
        if (ctx_size > 0) max_sl = ctx_size;

        // Expert count: 0 means all layers are dense.
        const n_experts = f.getArchU32(arch, "expert_count") orelse 0;
        const n_experts_active = f.getArchU32(arch, "expert_used_count") orelse 1;

        // Determine the maximum FFN buffer size needed, fits both dense and expert paths.
        const expert_ff = f.getArchU32(arch, "expert_feed_forward_length") orelse n_ff;
        const max_ff: usize = @max(n_ff, expert_ff);

        const attn_chunk_size = f.getArchU32(arch, "attention.sliding_window") orelse default_chunk_size;
        if (attn_chunk_size % paged_block_size != 0) return error.InvalidModelConfig;
        try validateFfnTensors(f, n_layers, n_experts, n_experts_active);

        var self = Llama4Model{
            .n_layers = n_layers,
            .n_embd = n_embd,
            .n_head = n_head,
            .n_head_kv = n_head_kv,
            .head_dim = head_dim,
            .n_ff = n_ff,
            .vocab_size = vocab_size,
            .rope_theta = f.getArchF32(arch, "rope.freq_base") orelse default_rope_theta,
            .rms_eps = f.getArchF32(arch, "attention.layer_norm_rms_epsilon") orelse default_rms_eps,
            .eos_token_id = f.getMetaU32("tokenizer.ggml.eos_token_id") orelse arch_mod.llama4_fallback_eos,
            .nope_interval = f.getArchU32(arch, "attention.sliding_window_pattern") orelse default_nope_interval,
            .attn_chunk_size = attn_chunk_size,
            .n_experts = n_experts,
            .n_experts_active = n_experts_active,
            .attn_floor_scale = default_floor_scale,
            .attn_temp_scale = f.getArchF32(arch, "attention.temperature_scale") orelse
                f.getMetaF32("attn_temperature_scale") orelse 0.1,
            .max_seq_len = max_sl,
            .fmt = f,
            .be = be,
            .allocator = allocator,
            .tiered_cache = tiered_cache,
        };

        // KV cache: use TieredKvCache if provided, otherwise flat PagedKvCache.
        if (tiered_cache) |tc| {
            var ta = TieredBlockAllocator.init(tc, allocator);
            self.seq_table = try ta.allocateSeqTable(nl);
            errdefer ta.freeSeqTable(&self.seq_table);
            try ta.appendBlock(&self.seq_table);
            self.tiered_block_allocator = ta;
        } else {
            const blocks_per_layer = @divCeil(max_sl, paged_block_size);
            const num_blocks = nl * blocks_per_layer;
            self.paged_cache = try PagedKvCache.init(allocator, nl, kv_dim, num_blocks, paged_block_size);
            errdefer self.paged_cache.deinit();
            self.block_allocator = BlockAllocator.init(&self.paged_cache, allocator);
            self.seq_table = try self.block_allocator.allocateSeqTable(nl);
            errdefer self.block_allocator.freeSeqTable(&self.seq_table);
            try model_mod.reservePagedKvBlocks(&self.block_allocator, &self.seq_table, self.max_seq_len);
        }
        // The errdefers inside the branches above end with their blocks.
        errdefer if (self.tiered_block_allocator) |*ta| {
            ta.freeSeqTable(&self.seq_table);
        } else {
            self.block_allocator.freeSeqTable(&self.seq_table);
            self.paged_cache.deinit();
        };

        self.hidden = try allocator.alloc(f32, n_embd);
        errdefer allocator.free(self.hidden);
        self.hidden_pre_norm = try allocator.alloc(f32, n_embd);
        errdefer allocator.free(self.hidden_pre_norm);
        self.hidden2 = try allocator.alloc(f32, n_embd);
        errdefer allocator.free(self.hidden2);
        self.q_buf = try allocator.alloc(f32, qkv_dim);
        errdefer allocator.free(self.q_buf);
        self.k_buf = try allocator.alloc(f32, kv_dim);
        errdefer allocator.free(self.k_buf);
        self.v_buf = try allocator.alloc(f32, kv_dim);
        errdefer allocator.free(self.v_buf);
        self.attn_out = try allocator.alloc(f32, qkv_dim);
        errdefer allocator.free(self.attn_out);
        self.ff_gate = try allocator.alloc(f32, max_ff);
        errdefer allocator.free(self.ff_gate);
        self.ff_up = try allocator.alloc(f32, max_ff);
        errdefer allocator.free(self.ff_up);
        self.logits_buf = try allocator.alloc(f32, vocab_size);
        errdefer allocator.free(self.logits_buf);
        self.scores = try allocator.alloc(f32, max_sl);
        errdefer allocator.free(self.scores);

        // MoE-specific buffers
        if (n_experts > 0) {
            self.router_logits = try allocator.alloc(f32, n_experts);
            errdefer allocator.free(self.router_logits);
            self.moe_out = try allocator.alloc(f32, n_embd);
            errdefer allocator.free(self.moe_out);
        }
        // Block-scoped errdefers above expire when the if-block ends normally.
        // Re-register at function scope so later allocation failures still free these.
        errdefer if (self.n_experts > 0) allocator.free(self.router_logits);
        errdefer if (self.n_experts > 0) allocator.free(self.moe_out);

        // Prefill buffers use page allocator for GPU compatibility (Metal's
        // newBufferWithBytesNoCopy requires page-aligned pointers).
        const pa = std.heap.page_allocator;
        const pcs: usize = default_pf_chunk_size;
        self.pf_hidden = try pa.alloc(f32, pcs * n_embd);
        errdefer pa.free(self.pf_hidden);
        self.pf_hidden2 = try pa.alloc(f32, pcs * n_embd);
        errdefer pa.free(self.pf_hidden2);
        self.pf_q = try pa.alloc(f32, pcs * qkv_dim);
        errdefer pa.free(self.pf_q);
        self.pf_k = try pa.alloc(f32, pcs * kv_dim);
        errdefer pa.free(self.pf_k);
        self.pf_v = try pa.alloc(f32, pcs * kv_dim);
        errdefer pa.free(self.pf_v);
        self.pf_attn_out = try pa.alloc(f32, pcs * qkv_dim);
        errdefer pa.free(self.pf_attn_out);
        self.pf_ff_gate = try pa.alloc(f32, pcs * max_ff);
        errdefer pa.free(self.pf_ff_gate);
        self.pf_ff_up = try pa.alloc(f32, pcs * max_ff);
        errdefer pa.free(self.pf_ff_up);
        self.pf_positions = try pa.alloc(u32, pcs);
        errdefer pa.free(self.pf_positions);

        // Pre-populate norm cache so no allocations happen during inference.
        errdefer for (self.norm_cache[0..self.norm_cache_len]) |entry| allocator.free(entry.data);
        try self.warmNormCache();

        return self;
    }

    /// Release all heap allocations owned by this model.
    pub fn deinit(self: *Llama4Model) void {
        self.be.sync();
        self.allocator.free(self.hidden);
        self.allocator.free(self.hidden_pre_norm);
        self.allocator.free(self.hidden2);
        self.allocator.free(self.q_buf);
        self.allocator.free(self.k_buf);
        self.allocator.free(self.v_buf);
        self.allocator.free(self.attn_out);
        self.allocator.free(self.ff_gate);
        self.allocator.free(self.ff_up);
        self.allocator.free(self.logits_buf);
        self.allocator.free(self.scores);
        if (self.n_experts > 0) {
            self.allocator.free(self.router_logits);
            self.allocator.free(self.moe_out);
        }
        const pa = std.heap.page_allocator;
        const pf_bufs = .{
            &self.pf_hidden, &self.pf_hidden2,  &self.pf_q,       &self.pf_k,
            &self.pf_v,      &self.pf_attn_out, &self.pf_ff_gate, &self.pf_ff_up,
        };
        inline for (pf_bufs) |buf| if (buf.len > 0) pa.free(buf.*);
        if (self.pf_positions.len > 0) pa.free(self.pf_positions);
        for (self.norm_cache[0..self.norm_cache_len]) |entry| self.allocator.free(entry.data);
        if (self.tiered_block_allocator) |*ta| {
            ta.freeSeqTable(&self.seq_table);
        } else {
            self.block_allocator.freeSeqTable(&self.seq_table);
            self.paged_cache.deinit();
        }
    }

    /// Wrap this model in the generic `Model` interface.
    pub fn model(self: *Llama4Model) Model {
        return Model.from(Llama4Model, self);
    }

    // ── Forward pass ────────────────────────────────────────────

    /// Run one decode step: process `token_id` through all layers and return
    /// the argmax next-token ID.
    ///
    /// Each layer applies:
    ///   1. Pre-attention RMSNorm
    ///   2. QKV projections
    ///   3. iRoPE: RoPE on local layers, skip on NoPE global layers
    ///   4. QK RMSNorm (local layers only, applied after RoPE)
    ///   5. Temperature scaling (NoPE layers only)
    ///   6. SDPA (chunked for local, full for global)
    ///   7. Output projection + residual
    ///   8. FFN (dense SwiGLU or MoE top-1 + shared expert)
    pub fn forward(self: *Llama4Model, token_id: u32) model_mod.ForwardError!u32 {
        if (self.kv_seq_len >= self.max_seq_len) return error.KVCacheFull;

        try model_mod.ensureKvBlock(self);

        // Embedding lookup
        var t = self.perf.start();
        self.embLookup(token_id);
        self.perf.end(.emb_lookup, t);

        for (0..self.n_layers) |li| {
            if (self.cancelled.load(.monotonic)) return error.Cancelled;
            const l: u32 = @intCast(li);
            if (l >= self.layer_skip_start and l < self.layer_skip_end) continue;
            self.fmt.prefetchLayer(@intCast(li + 1));
            try self.attention(l);
            try self.feedForward(l);
        }

        // Final norm -> logits -> argmax
        t = self.perf.start();
        const norm_w = self.fmt.getTensor("output_norm.weight") orelse return error.MissingTensor;
        self.be.sync();
        @memcpy(self.hidden_pre_norm, self.hidden);
        self.be.rmsNorm(self.hidden.ptr, self.normAsF32(norm_w), self.hidden.ptr, self.hidden.len, self.rms_eps);
        self.perf.end(.rms_norm, t);

        t = self.perf.start();
        const out_w = self.fmt.getTensor("output.weight") orelse
            self.fmt.getTensor("token_embd.weight") orelse return error.MissingTensor;
        self.doGemv(self.hidden.ptr, out_w, self.logits_buf.ptr, self.vocab_size, self.n_embd);
        self.perf.end(.gemv_ffn, t);

        self.be.sync();

        self.kv_seq_len += 1;
        self.perf.addToken();
        return math_ops.argmax(self.logits_buf);
    }

    /// Prefill: append token_ids after the current `kv_seq_len` and return the
    /// argmax of the last token's logits. Runs as batched GEMM in chunks of
    /// `pf_chunk_size` tokens, attending through the KV block table.
    pub fn prefill(self: *Llama4Model, token_ids: []const u32) model_mod.ForwardError!u32 {
        if (token_ids.len == 0) return error.MissingTensor;
        if (self.kv_seq_len + token_ids.len > self.max_seq_len) return error.KVCacheFull;

        // MLX models: sequential per-token processing (no batched MLX GEMM kernel).
        const is_mlx = (self.fmt.getTensor("token_embd.weight") orelse return error.MissingTensor).dtype == .mlx_q;
        const cs: usize = if (is_mlx) 1 else self.pf_chunk_size;
        if (cs <= 1 or token_ids.len == 1) {
            var last: u32 = 0;
            for (token_ids) |tid| last = try self.forward(tid);
            return last;
        }

        var offset: usize = 0;
        while (offset < token_ids.len) {
            const chunk_len = @min(cs, token_ids.len - offset);
            try self.prefillChunk(token_ids[offset..][0..chunk_len], @intCast(self.kv_seq_len));
            offset += chunk_len;
        }

        // Final: rmsNorm + logits on the LAST token only
        const last_in_chunk = (token_ids.len - 1) % cs;
        const e: usize = self.n_embd;
        @memcpy(self.hidden, self.pf_hidden[last_in_chunk * e ..][0..e]);
        self.be.sync();
        @memcpy(self.hidden_pre_norm, self.hidden);

        const norm_w = self.fmt.getTensor("output_norm.weight") orelse return error.MissingTensor;
        self.be.rmsNorm(self.hidden.ptr, self.normAsF32(norm_w), self.hidden.ptr, e, self.rms_eps);

        const out_w = self.fmt.getTensor("output.weight") orelse
            self.fmt.getTensor("token_embd.weight") orelse return error.MissingTensor;
        self.doGemv(self.hidden.ptr, out_w, self.logits_buf.ptr, self.vocab_size, e);

        self.be.sync();

        // prefillChunk already advanced kv_seq_len.
        self.perf.addToken();
        return math_ops.argmax(self.logits_buf);
    }

    /// Process one chunk of tokens through all layers during prefill.
    fn prefillChunk(self: *Llama4Model, token_ids: []const u32, base_pos: u32) !void {
        const n_tok = token_ids.len;
        const e: usize = self.n_embd;

        try model_mod.ensureKvBlocksFor(self, base_pos + n_tok);

        // Embedding lookup for all tokens
        for (token_ids, 0..) |tid, t| {
            self.embLookup(tid);
            @memcpy(self.pf_hidden[t * e ..][0..e], self.hidden);
        }

        // Build position array
        for (0..n_tok) |t| {
            self.pf_positions[t] = base_pos + @as(u32, @intCast(t));
        }

        for (0..self.n_layers) |li| {
            if (self.cancelled.load(.monotonic)) return error.Cancelled;
            const l: u32 = @intCast(li);
            if (l >= self.layer_skip_start and l < self.layer_skip_end) continue;
            self.fmt.prefetchLayer(@intCast(li + 1));
            try self.prefillAttention(l, n_tok);
            try self.prefillFeedForward(l, n_tok);
        }

        self.kv_seq_len = base_pos + n_tok;
    }

    /// Batched attention for prefill: pre-norm, QKV GEMM, iRoPE, QK norm,
    /// temperature scaling, SDPA, output projection, residual.
    fn prefillAttention(self: *Llama4Model, li: u32, n_tok: usize) !void {
        const e: usize = self.n_embd;
        const nh: usize = self.n_head;
        const nkv: usize = self.n_head_kv;
        const hd: usize = self.head_dim;
        const is_nope = self.isNopeLayer(li);

        // Pre-attention norm (batched)
        const norm_w = self.fmt.layerTensor(li, "attn_norm.weight") orelse return error.MissingTensor;
        self.be.rmsNormBatched(self.pf_hidden.ptr, self.normAsF32(norm_w), self.pf_hidden2.ptr, n_tok, e, self.rms_eps);

        // QKV projections (batched GEMM)
        const qw = self.fmt.layerTensor(li, "attn_q.weight") orelse return error.MissingTensor;
        const kw = self.fmt.layerTensor(li, "attn_k.weight") orelse return error.MissingTensor;
        const vw = self.fmt.layerTensor(li, "attn_v.weight") orelse return error.MissingTensor;
        self.doGemm(self.pf_hidden2.ptr, qw, self.pf_q.ptr, n_tok, nh * hd, e);
        self.doGemm(self.pf_hidden2.ptr, kw, self.pf_k.ptr, n_tok, nkv * hd, e);
        self.doGemm(self.pf_hidden2.ptr, vw, self.pf_v.ptr, n_tok, nkv * hd, e);

        // iRoPE: apply RoPE only on local (non-NoPE) layers
        if (!is_nope) {
            self.be.ropeBatched(self.pf_q.ptr, self.pf_positions.ptr, n_tok, nh, hd, hd, self.rope_theta);
            self.be.ropeBatched(self.pf_k.ptr, self.pf_positions.ptr, n_tok, nkv, hd, hd, self.rope_theta);

            // QK RMSNorm, applied AFTER RoPE on local layers only
            if (self.fmt.layerTensor(li, "attn_q_norm.weight")) |qn| {
                const kn = self.fmt.layerTensor(li, "attn_k_norm.weight") orelse return error.MissingTensor;
                self.be.rmsNormMulti(self.pf_q.ptr, self.normAsF32(qn), n_tok * nh, hd, self.rms_eps);
                self.be.rmsNormMulti(self.pf_k.ptr, self.normAsF32(kn), n_tok * nkv, hd, self.rms_eps);
            }
        }

        // Temperature scaling for NoPE layers: scale Q per-position
        if (is_nope) {
            self.be.sync();
            const qkv_dim = nh * hd;
            for (0..n_tok) |t| {
                const pos_f: f32 = @floatFromInt(self.pf_positions[t] + 1);
                const temp = @log(@floor(pos_f / self.attn_floor_scale) + 1.0) * self.attn_temp_scale + 1.0;
                if (temp != 1.0) {
                    math_ops.simdScaleF32(self.pf_q.ptr + t * qkv_dim, temp, qkv_dim);
                }
            }
        }

        // SDPA. A span inside the first paged block runs the backend's fused
        // kernel (init requires the chunk window to be a multiple of the block
        // size, so it cannot bind inside one block). Past it, or on a tiered
        // cache, attention routes to the CPU through the block table: no
        // backend has a paged prefill kernel.
        const attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const prev_len: usize = self.pf_positions[0];
        if (self.tiered_cache == null and prev_len + n_tok <= model_mod.kvBlockSize(self)) {
            const kv_view = self.getLayerKvView(li);
            self.be.sdpaPrefill(self.pf_q.ptr, self.pf_k.ptr, self.pf_v.ptr, std.mem.sliceAsBytes(kv_view.keys), std.mem.sliceAsBytes(kv_view.values), self.pf_attn_out.ptr, nh, nkv, hd, prev_len, n_tok, attn_scale, .f32, .f32);
        } else {
            self.be.sync();
            const mask: paged_prefill.Mask = if (!is_nope and self.attn_chunk_size > 0) .{ .chunked = self.attn_chunk_size } else .causal;
            paged_prefill.sdpaPrefillPaged(self.be.cpuPool(), self.pf_q.ptr, self.pf_k.ptr, self.pf_v.ptr, try self.getPagedKvView(li, 0, prev_len), self.pf_attn_out.ptr, nh, nkv, hd, n_tok, attn_scale, mask);
        }

        // Output projection (batched GEMM)
        const ow = self.fmt.layerTensor(li, "attn_output.weight") orelse return error.MissingTensor;
        self.doGemm(self.pf_attn_out.ptr, ow, self.pf_hidden2.ptr, n_tok, e, nh * hd);

        // Residual: hidden += attn_output
        self.be.add(self.pf_hidden.ptr, self.pf_hidden2.ptr, self.pf_hidden.ptr, n_tok * e);
    }

    /// Batched feed-forward for prefill. Dense layers use batched GEMM;
    /// MoE layers fall back to per-token sequential routing since each token
    /// may route to different experts.
    fn prefillFeedForward(self: *Llama4Model, li: u32, n_tok: usize) !void {
        const e: usize = self.n_embd;

        // Pre-FFN norm (batched)
        const norm_w = self.fmt.layerTensor(li, "ffn_norm.weight") orelse
            self.fmt.layerTensor(li, "post_attention_layernorm.weight") orelse return error.MissingTensor;
        self.be.rmsNormBatched(self.pf_hidden.ptr, self.normAsF32(norm_w), self.pf_hidden2.ptr, n_tok, e, self.rms_eps);

        if (self.fmt.layerTensor(li, "ffn_gate_inp.weight")) |_| {
            // MoE layer: process tokens sequentially (different expert routing per token)
            try self.prefillMoeLayer(li, n_tok);
        } else {
            // Dense FFN: fully batched
            try self.prefillDenseFFN(li, n_tok);
        }
    }

    /// Dense SwiGLU FFN during prefill: batched gate+up GEMM, siluMul, down GEMM, residual.
    fn prefillDenseFFN(self: *Llama4Model, li: u32, n_tok: usize) !void {
        const e: usize = self.n_embd;
        const ff: usize = self.n_ff;

        const gw = self.fmt.layerTensor(li, "ffn_gate.weight") orelse return error.MissingTensor;
        const uw = self.fmt.layerTensor(li, "ffn_up.weight") orelse return error.MissingTensor;
        const dw = self.fmt.layerTensor(li, "ffn_down.weight") orelse return error.MissingTensor;
        self.doGemm(self.pf_hidden2.ptr, gw, self.pf_ff_gate.ptr, n_tok, ff, e);
        self.doGemm(self.pf_hidden2.ptr, uw, self.pf_ff_up.ptr, n_tok, ff, e);

        self.be.siluMul(self.pf_ff_gate.ptr, self.pf_ff_up.ptr, self.pf_ff_gate.ptr, n_tok * ff);

        self.doGemm(self.pf_ff_gate.ptr, dw, self.pf_hidden2.ptr, n_tok, e, ff);

        // Residual: hidden += ffn_output
        self.be.add(self.pf_hidden.ptr, self.pf_hidden2.ptr, self.pf_hidden.ptr, n_tok * e);
    }

    /// MoE FFN during prefill: each token is routed independently through top-K
    /// experts plus optional shared expert. Uses per-token sequential processing
    /// because each token routes to different experts.
    fn prefillMoeLayer(self: *Llama4Model, li: u32, n_tok: usize) !void {
        const e: usize = self.n_embd;
        const n_exp: usize = self.n_experts;
        const n_active: usize = self.n_experts_active;

        // Fetch packed expert tensor metadata
        const gate_exps = self.fmt.layerTensor(li, "ffn_gate_exps.weight") orelse return error.MissingTensor;
        const up_exps = self.fmt.layerTensor(li, "ffn_up_exps.weight") orelse return error.MissingTensor;
        const down_exps = self.fmt.layerTensor(li, "ffn_down_exps.weight") orelse return error.MissingTensor;
        const gate_stride = model_mod.expertWeightStride(gate_exps);
        const up_stride = model_mod.expertWeightStride(up_exps);
        const down_stride = model_mod.expertWeightStride(down_exps);
        const expert_ff: usize = @intCast(gate_exps.dims[0]);

        // Router weight tensor
        const rw = self.fmt.layerTensor(li, "ffn_gate_inp.weight") orelse return error.MissingTensor;

        // Shared expert tensors (optional, fetched once)
        const shared_gate = self.fmt.layerTensor(li, "ffn_gate_shexp.weight");
        const shared_up = self.fmt.layerTensor(li, "ffn_up_shexp.weight");
        const shared_down = self.fmt.layerTensor(li, "ffn_down_shexp.weight");

        for (0..n_tok) |t| {
            const hidden2_ptr: [*]f32 = self.pf_hidden2.ptr + t * e;

            // Router: logits = router_weight @ hidden2[t]
            self.doGemv(hidden2_ptr, rw, self.router_logits.ptr, n_exp, e);
            self.be.sync();

            // Softmax over router logits
            {
                const max_logit = std.mem.max(f32, self.router_logits[0..n_exp]);
                var sum_e: f32 = 0.0;
                for (0..n_exp) |i| {
                    self.router_logits[i] = @exp(self.router_logits[i] - max_logit);
                    sum_e += self.router_logits[i];
                }
                const inv = if (sum_e > 0.0) 1.0 / sum_e else 0.0;
                for (0..n_exp) |i| self.router_logits[i] *= inv;
            }

            var top_experts: [max_active_experts]usize = undefined;
            var top_scores: [max_active_experts]f32 = undefined;
            math_ops.topKExperts(self.router_logits[0..n_exp], n_active, top_experts[0..n_active], top_scores[0..n_active]);

            // Renormalize selected weights
            {
                var sel_sum: f32 = 0.0;
                for (0..n_active) |i| sel_sum += top_scores[i];
                const inv = if (sel_sum > 0.0) 1.0 / sel_sum else 0.0;
                for (0..n_active) |i| top_scores[i] *= inv;
            }

            // Accumulate weighted expert outputs into moe_out
            @memset(self.moe_out[0..e], 0);

            for (0..n_active) |ti| {
                const ei = top_experts[ti];
                const mix_weight = top_scores[ti];

                const gate_data = gate_exps.data_ptr + ei * gate_stride;
                const up_data = up_exps.data_ptr + ei * up_stride;
                const GemvOp = backend_mod.GemvOp;
                const exp_ops = [_]GemvOp{
                    .{ .w = .{ .data = gate_data, .dtype = gate_exps.dtype }, .y = self.ff_gate.ptr, .n = expert_ff },
                    .{ .w = .{ .data = up_data, .dtype = up_exps.dtype }, .y = self.ff_up.ptr, .n = expert_ff },
                };
                self.be.gemvMulti(hidden2_ptr, &exp_ops, e);

                self.be.siluMul(self.ff_gate.ptr, self.ff_up.ptr, self.ff_gate.ptr, expert_ff);

                const down_data = down_exps.data_ptr + ei * down_stride;
                self.be.gemv(self.ff_gate.ptr, .{ .data = down_data, .dtype = down_exps.dtype }, self.attn_out.ptr, e, expert_ff);

                // GPU-side accumulation, no sync needed (same command queue).
                self.be.addScaled(self.attn_out.ptr, self.moe_out.ptr, mix_weight, e);
            }

            // Shared expert (optional)
            if (shared_gate) |sg| {
                const su = shared_up orelse return error.MissingTensor;
                const sd = shared_down orelse return error.MissingTensor;
                const shared_ff: usize = @intCast(sg.dims[0]);

                self.be.beginBatch();
                self.doGemv(hidden2_ptr, sg, self.ff_gate.ptr, shared_ff, e);
                self.doGemv(hidden2_ptr, su, self.ff_up.ptr, shared_ff, e);
                self.be.endBatch();
                self.be.siluMul(self.ff_gate.ptr, self.ff_up.ptr, self.ff_gate.ptr, shared_ff);
                self.doGemv(self.ff_gate.ptr, sd, self.attn_out.ptr, e, shared_ff);

                // GPU-side accumulation, no sync needed (same command queue).
                self.be.addScaled(self.attn_out.ptr, self.moe_out.ptr, 1.0, e);
            }

            // Residual: pf_hidden[t] += moe_out
            const hidden_ptr: [*]f32 = self.pf_hidden.ptr + t * e;
            self.be.add(hidden_ptr, self.moe_out.ptr, hidden_ptr, e);
        }
    }

    /// Reset the KV cache position for a new conversation.
    pub fn resetCache(self: *Llama4Model) void {
        model_mod.resetKvCache(self);
    }

    /// Signal an in-progress forward pass to abort. Thread-safe.
    pub fn cancel(self: *Llama4Model) void {
        model_mod.signalCancel(&self.cancelled);
    }

    /// Return physical block IDs from layer 0 of the current sequence table.
    pub fn getBlockTable(self: *Llama4Model) []const u32 {
        return self.seq_table.block_table[0];
    }

    // ── Layer implementations ───────────────────────────────────

    /// Returns true when the given layer is a NoPE (global attention) layer.
    /// NoPE layers skip RoPE and use temperature scaling + full context attention.
    inline fn isNopeLayer(self: *const Llama4Model, layer: u32) bool {
        if (self.nope_interval == 0) return false;
        return ((layer + 1) % self.nope_interval) == 0;
    }

    /// Attention layer: pre-norm, QKV projection, iRoPE, QK norm, temperature
    /// scaling, SDPA, output projection, residual.
    fn attention(self: *Llama4Model, li: u32) !void {
        const e: usize = self.n_embd;
        const nh: usize = self.n_head;
        const nkv: usize = self.n_head_kv;
        const hd: usize = self.head_dim;
        const is_nope = self.isNopeLayer(li);

        // Pre-attention norm
        var t = self.perf.start();
        const norm_w = self.fmt.layerTensor(li, "attn_norm.weight") orelse return error.MissingTensor;
        self.be.rmsNorm(self.hidden.ptr, self.normAsF32(norm_w), self.hidden2.ptr, self.hidden.len, self.rms_eps);
        self.perf.end(.rms_norm, t);

        // QKV projections
        t = self.perf.start();
        const qw = self.fmt.layerTensor(li, "attn_q.weight") orelse return error.MissingTensor;
        const kw = self.fmt.layerTensor(li, "attn_k.weight") orelse return error.MissingTensor;
        const vw = self.fmt.layerTensor(li, "attn_v.weight") orelse return error.MissingTensor;
        self.be.beginBatch();
        self.doGemv(self.hidden2.ptr, qw, self.q_buf.ptr, nh * hd, e);
        self.doGemv(self.hidden2.ptr, kw, self.k_buf.ptr, nkv * hd, e);
        self.doGemv(self.hidden2.ptr, vw, self.v_buf.ptr, nkv * hd, e);
        self.be.endBatch();
        self.perf.end(.gemv_qkv, t);

        // iRoPE: apply RoPE only on local (non-NoPE) layers
        if (!is_nope) {
            t = self.perf.start();
            self.be.beginBatch();
            self.be.rope(self.q_buf.ptr, self.kv_seq_len, nh, hd, hd, self.rope_theta);
            self.be.rope(self.k_buf.ptr, self.kv_seq_len, nkv, hd, hd, self.rope_theta);
            self.be.endBatch();
            self.perf.end(.rope, t);

            // QK RMSNorm, applied AFTER RoPE on local layers only
            if (self.fmt.layerTensor(li, "attn_q_norm.weight")) |qn| {
                t = self.perf.start();
                const kn = self.fmt.layerTensor(li, "attn_k_norm.weight") orelse return error.MissingTensor;
                self.be.beginBatch();
                self.be.rmsNormMulti(self.q_buf.ptr, self.normAsF32(qn), nh, hd, self.rms_eps);
                self.be.rmsNormMulti(self.k_buf.ptr, self.normAsF32(kn), nkv, hd, self.rms_eps);
                self.be.endBatch();
                self.perf.end(.rms_norm, t);
            }
        }

        // Temperature scaling for NoPE layers:
        // scale = log(floor((pos+1) / floor_scale) + 1) * attn_scale + 1.0
        // Applied to all Q values (per-position, same scale for all heads/dims)
        if (is_nope) {
            self.be.sync();
            const pos_f: f32 = @floatFromInt(self.kv_seq_len + 1);
            const temp = @log(@floor(pos_f / self.attn_floor_scale) + 1.0) * self.attn_temp_scale + 1.0;
            if (temp != 1.0) {
                const qkv_dim = nh * hd;
                math_ops.simdScaleF32(self.q_buf.ptr, temp, qkv_dim);
            }
        }

        // SDPA: chunked for local (RoPE) layers, full for global (NoPE) layers.
        // For local layers, pass window config to restrict attention to current chunk.
        t = self.perf.start();
        const kv_view = self.getLayerKvView(li);
        const kv_keys_bytes: []u8 = std.mem.sliceAsBytes(kv_view.keys);
        const kv_values_bytes: []u8 = std.mem.sliceAsBytes(kv_view.values);
        const attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

        if (!is_nope and self.attn_chunk_size > 0 and model_mod.spansKvBlocks(self)) {
            // Chunked attention over paged KV. attn_chunk_size is a multiple of
            // the block size (checked at init), so the window is whole blocks.
            const cs: usize = self.attn_chunk_size;
            const win_start = (self.kv_seq_len / cs) * cs;
            self.be.sdpaPaged(
                self.q_buf.ptr,
                try self.getPagedKvView(li, win_start, self.kv_seq_len),
                self.k_buf.ptr,
                self.v_buf.ptr,
                self.attn_out.ptr,
                nh,
                nkv,
                hd,
                attn_scale,
                .f32,
                .f32,
            );
        } else if (!is_nope and self.attn_chunk_size > 0) {
            // Chunked attention: attend within non-overlapping chunks of attn_chunk_size.
            // Window start = floor(pos / attn_chunk_size) * attn_chunk_size
            const cs: usize = self.attn_chunk_size;
            const win_start = (self.kv_seq_len / cs) * cs;
            const win_len = self.kv_seq_len + 1 - win_start;
            attn_ops.scaledDotProductAttentionWindowed(
                self.q_buf.ptr,
                kv_keys_bytes,
                kv_values_bytes,
                self.k_buf,
                self.v_buf,
                self.attn_out.ptr,
                self.scores.ptr,
                nh,
                nkv,
                hd,
                self.kv_seq_len,
                attn_scale,
                self.be,
                .{ .start = win_start, .len = win_len },
                .f32,
                .f32,
            );
        } else if (model_mod.spansKvBlocks(self)) {
            // Full attention with paged KV cache
            self.be.sdpaPaged(
                self.q_buf.ptr,
                try self.getPagedKvView(li, 0, self.kv_seq_len),
                self.k_buf.ptr,
                self.v_buf.ptr,
                self.attn_out.ptr,
                nh,
                nkv,
                hd,
                attn_scale,
                .f32,
                .f32,
            );
        } else {
            // Full attention with single-block fast path
            attn_ops.scaledDotProductAttentionWindowed(
                self.q_buf.ptr,
                kv_keys_bytes,
                kv_values_bytes,
                self.k_buf,
                self.v_buf,
                self.attn_out.ptr,
                self.scores.ptr,
                nh,
                nkv,
                hd,
                self.kv_seq_len,
                attn_scale,
                self.be,
                null,
                .f32,
                .f32,
            );
        }
        self.perf.end(.sdpa, t);

        // Output projection + residual
        t = self.perf.start();
        const ow = self.fmt.layerTensor(li, "attn_output.weight") orelse return error.MissingTensor;
        self.doGemv(self.attn_out.ptr, ow, self.hidden2.ptr, e, nh * hd);
        self.perf.end(.gemv_out, t);

        // Residual add deferred: feedForward/denseFFN fuses add(hidden, hidden2) + rmsNorm.
    }

    /// Feed-forward layer: pre-FFN norm, then either dense SwiGLU or MoE routing.
    /// Detects per-layer whether the layer is MoE (has ffn_gate_inp) or dense.
    fn feedForward(self: *Llama4Model, li: u32) !void {
        // Check for MoE router tensor to determine layer type
        if (self.fmt.layerTensor(li, "ffn_gate_inp.weight")) |_| {
            try self.moeLayer(li);
        } else {
            try self.denseFFN(li);
        }
    }

    /// Dense SwiGLU FFN: fused (residual-add + pre-norm), gate+up projections, SiLU*mul,
    /// down projection, residual. hidden2 holds the deferred attention output on entry.
    fn denseFFN(self: *Llama4Model, li: u32) !void {
        const e: usize = self.n_embd;
        const ff: usize = self.n_ff;

        // Fused residual add + pre-FFN norm (hidden2 = deferred attention output).
        var t = self.perf.start();
        const norm_w = self.fmt.layerTensor(li, "ffn_norm.weight") orelse
            self.fmt.layerTensor(li, "post_attention_layernorm.weight") orelse return error.MissingTensor;
        self.be.addRmsNorm(self.hidden.ptr, self.hidden2.ptr, self.normAsF32(norm_w), self.hidden2.ptr, self.hidden.len, self.rms_eps);
        self.perf.end(.rms_norm, t);

        t = self.perf.start();
        const gw = self.fmt.layerTensor(li, "ffn_gate.weight") orelse return error.MissingTensor;
        const uw = self.fmt.layerTensor(li, "ffn_up.weight") orelse return error.MissingTensor;
        const dw = self.fmt.layerTensor(li, "ffn_down.weight") orelse return error.MissingTensor;
        self.be.beginBatch();
        self.doGemv(self.hidden2.ptr, gw, self.ff_gate.ptr, ff, e);
        self.doGemv(self.hidden2.ptr, uw, self.ff_up.ptr, ff, e);
        self.be.endBatch();
        self.perf.end(.gemv_ffn, t);

        t = self.perf.start();
        self.be.siluMul(self.ff_gate.ptr, self.ff_up.ptr, self.ff_gate.ptr, ff);
        self.perf.end(.gemv_ffn, t);

        t = self.perf.start();
        self.doGemv(self.ff_gate.ptr, dw, self.hidden2.ptr, e, ff);
        self.perf.end(.gemv_ffn, t);

        t = self.perf.start();
        self.be.add(self.hidden.ptr, self.hidden2.ptr, self.hidden.ptr, e);
        self.perf.end(.add, t);
    }

    /// MoE FFN layer: router + top-1 expert + optional shared expert + residual.
    fn moeLayer(self: *Llama4Model, li: u32) !void {
        const e: usize = self.n_embd;
        const n_exp: usize = self.n_experts;
        const n_active: usize = self.n_experts_active;

        // Fused residual add + pre-FFN norm (hidden2 = deferred attention output).
        var t = self.perf.start();
        const norm_w = self.fmt.layerTensor(li, "ffn_norm.weight") orelse
            self.fmt.layerTensor(li, "post_attention_layernorm.weight") orelse return error.MissingTensor;
        self.be.addRmsNorm(self.hidden.ptr, self.hidden2.ptr, self.normAsF32(norm_w), self.hidden2.ptr, self.hidden.len, self.rms_eps);
        self.perf.end(.rms_norm, t);

        // Router: logits = router_weight @ hidden2
        t = self.perf.start();
        const rw = self.fmt.layerTensor(li, "ffn_gate_inp.weight") orelse return error.MissingTensor;
        self.doGemv(self.hidden2.ptr, rw, self.router_logits.ptr, n_exp, e);
        self.be.sync();
        self.perf.end(.gemv_ffn, t);

        // Softmax over router logits, then top-K selection
        {
            const max_logit = std.mem.max(f32, self.router_logits[0..n_exp]);
            var sum_e: f32 = 0.0;
            for (0..n_exp) |i| {
                self.router_logits[i] = @exp(self.router_logits[i] - max_logit);
                sum_e += self.router_logits[i];
            }
            const inv = if (sum_e > 0.0) 1.0 / sum_e else 0.0;
            for (0..n_exp) |i| self.router_logits[i] *= inv;
        }

        var top_experts: [max_active_experts]usize = undefined;
        var top_scores: [max_active_experts]f32 = undefined;
        math_ops.topKExperts(self.router_logits[0..n_exp], n_active, top_experts[0..n_active], top_scores[0..n_active]);

        // Renormalize selected weights to sum to 1.0
        {
            var sel_sum: f32 = 0.0;
            for (0..n_active) |i| sel_sum += top_scores[i];
            const inv = if (sel_sum > 0.0) 1.0 / sel_sum else 0.0;
            for (0..n_active) |i| top_scores[i] *= inv;
        }

        // Fetch packed expert tensor metadata
        const gate_exps = self.fmt.layerTensor(li, "ffn_gate_exps.weight") orelse return error.MissingTensor;
        const up_exps = self.fmt.layerTensor(li, "ffn_up_exps.weight") orelse return error.MissingTensor;
        const down_exps = self.fmt.layerTensor(li, "ffn_down_exps.weight") orelse return error.MissingTensor;
        const gate_stride = model_mod.expertWeightStride(gate_exps);
        const up_stride = model_mod.expertWeightStride(up_exps);
        const down_stride = model_mod.expertWeightStride(down_exps);

        // Infer expert FFN dim from the gate tensor shape
        // GGUF 3D: dims = [cols, rows, n_experts], expert output = dims[0]
        const expert_ff: usize = @intCast(gate_exps.dims[0]);

        // Accumulate weighted expert outputs
        @memset(self.moe_out[0..e], 0);

        for (0..n_active) |ti| {
            const ei = top_experts[ti];
            const mix_weight = top_scores[ti];

            t = self.perf.start();
            const gate_data = gate_exps.data_ptr + ei * gate_stride;
            const up_data = up_exps.data_ptr + ei * up_stride;
            const GemvOp = backend_mod.GemvOp;
            const exp_ops = [_]GemvOp{
                .{ .w = .{ .data = gate_data, .dtype = gate_exps.dtype }, .y = self.ff_gate.ptr, .n = expert_ff },
                .{ .w = .{ .data = up_data, .dtype = up_exps.dtype }, .y = self.ff_up.ptr, .n = expert_ff },
            };
            self.be.gemvMulti(self.hidden2.ptr, &exp_ops, e);
            self.perf.end(.gemv_ffn, t);

            // SwiGLU: silu(gate) * up
            t = self.perf.start();
            self.be.siluMul(self.ff_gate.ptr, self.ff_up.ptr, self.ff_gate.ptr, expert_ff);

            // Down projection -> attn_out (reused as scratch, >= n_embd)
            const down_data = down_exps.data_ptr + ei * down_stride;
            self.be.gemv(self.ff_gate.ptr, .{ .data = down_data, .dtype = down_exps.dtype }, self.attn_out.ptr, e, expert_ff);
            self.perf.end(.gemv_ffn, t);

            // Weighted accumulation, GPU-side, no sync needed between gemv and
            // addScaled (same command queue guarantees ordering).
            self.be.addScaled(self.attn_out.ptr, self.moe_out.ptr, mix_weight, e);
        }

        // Shared expert (optional)
        if (self.fmt.layerTensor(li, "ffn_gate_shexp.weight")) |sg| {
            t = self.perf.start();
            const su = self.fmt.layerTensor(li, "ffn_up_shexp.weight") orelse return error.MissingTensor;
            const sd = self.fmt.layerTensor(li, "ffn_down_shexp.weight") orelse return error.MissingTensor;

            // Infer shared expert FFN dim from gate tensor
            const shared_ff: usize = @intCast(sg.dims[0]);

            self.be.beginBatch();
            self.doGemv(self.hidden2.ptr, sg, self.ff_gate.ptr, shared_ff, e);
            self.doGemv(self.hidden2.ptr, su, self.ff_up.ptr, shared_ff, e);
            self.be.endBatch();
            self.be.siluMul(self.ff_gate.ptr, self.ff_up.ptr, self.ff_gate.ptr, shared_ff);
            self.doGemv(self.ff_gate.ptr, sd, self.attn_out.ptr, e, shared_ff);
            self.be.sync();
            self.perf.end(.gemv_ffn, t);

            // Add shared expert output to MoE accumulator
            self.be.addScaled(self.attn_out.ptr, self.moe_out.ptr, 1.0, e);
        }

        // Residual: hidden += moe_out
        t = self.perf.start();
        self.be.add(self.hidden.ptr, self.moe_out.ptr, self.hidden.ptr, e);
        self.perf.end(.add, t);
    }

    // ── Helpers ──────────────────────────────────────────────────

    /// Get flat f32 view of KV cache for a layer from paged/tiered blocks.
    fn getLayerKvView(self: *Llama4Model, layer: usize) kvcache.KvF32View {
        const num_blocks = self.seq_table.block_table[layer].len;
        if (num_blocks == 0) return .{ .keys = &[_]f32{}, .values = &[_]f32{} };

        const block_id = self.seq_table.block_table[layer][0];
        if (self.tiered_cache) |tc| {
            const kv = tc.keysValues(block_id);
            return .{ .keys = kv.keys, .values = kv.values };
        }
        return .{
            .keys = self.paged_cache.blocks[block_id].keys,
            .values = self.paged_cache.blocks[block_id].values,
        };
    }

    const PagedKvView = kvcache.PagedKvView;

    /// Paged view of `layer`'s KV from position `first_pos` (a multiple of the
    /// block size) to `seq_len`, from the paged or the tiered cache.
    /// Errors: a tiered block could not be restored from SSD.
    fn getPagedKvView(self: *Llama4Model, layer: usize, first_pos: usize, seq_len: usize) TieredRestoreError!PagedKvView {
        const bs = model_mod.kvBlockSize(self);
        std.debug.assert(first_pos % bs == 0 and first_pos <= seq_len);
        const table = self.seq_table.block_table[layer][first_pos / bs ..];
        const blocks: []const kvcache.CacheBlock, const kv_dim = if (self.tiered_cache) |tc|
            .{ try tc.residentBlocks(table), tc.kv_dim }
        else
            .{ self.paged_cache.blocks, self.paged_cache.kv_dim };
        return PagedKvView.initView(table, blocks, @intCast(bs), kv_dim, seq_len - first_pos);
    }

    /// Embedding lookup: fetch token embedding from weight table.
    fn embLookup(self: *Llama4Model, tok: u32) void {
        const t = self.fmt.getTensor("token_embd.weight") orelse {
            @memset(self.hidden, 0);
            return;
        };
        self.be.embLookup(.{ .data = t.data_ptr, .dtype = t.dtype }, tok, self.hidden.ptr, self.n_embd);
        self.be.sync();
    }

    /// GEMV dispatch: routes through model_mod.dispatchGemv for MLX/NVFP4/GPTQ
    /// support in addition to standard quantized formats.
    fn doGemv(self: *Llama4Model, x: [*]const f32, t: TensorInfo, y: [*]f32, n: usize, k: usize) void {
        model_mod.dispatchGemv(self.be, self.fmt, x, t, y, n, k);
    }

    /// Batched GEMM dispatch: for MLX quantized formats, falls back to
    /// per-token GEMV since no batched MLX GEMM kernel exists.
    fn doGemm(self: *Llama4Model, x: [*]const f32, t: TensorInfo, y: [*]f32, n_tok: usize, n_out: usize, n_in: usize) void {
        if (t.dtype == .mlx_q) {
            for (0..n_tok) |i| {
                self.doGemv(x + i * n_in, t, y + i * n_out, n_out, n_in);
            }
            return;
        }
        self.be.gemm(x, .{ .data = t.data_ptr, .dtype = t.dtype }, y, n_tok, n_out, n_in);
    }

    /// Convert every non-f32 norm weight the forward pass reads, so the hot
    /// path never allocates.
    fn warmNormCache(self: *Llama4Model) error{ OutOfMemory, InvalidModelConfig }!void {
        const e: usize = self.n_embd;
        const hd: usize = self.head_dim;
        if (self.fmt.getTensor("output_norm.weight")) |t| try self.cacheNorm(t, e);
        for (0..self.n_layers) |i| {
            const li: u32 = @intCast(i);
            if (self.fmt.layerTensor(li, "attn_norm.weight")) |t| try self.cacheNorm(t, e);
            if (self.fmt.layerTensor(li, "attn_q_norm.weight")) |t| try self.cacheNorm(t, hd);
            if (self.fmt.layerTensor(li, "attn_k_norm.weight")) |t| try self.cacheNorm(t, hd);
            if (self.fmt.layerTensor(li, "ffn_norm.weight")) |t| try self.cacheNorm(t, e);
            if (self.fmt.layerTensor(li, "post_attention_layernorm.weight")) |t| try self.cacheNorm(t, e);
        }
    }

    /// Convert one non-f32 norm weight into the cache. Init only.
    fn cacheNorm(self: *Llama4Model, t: TensorInfo, n: usize) error{ OutOfMemory, InvalidModelConfig }!void {
        if (t.dtype == .f32) return;
        const key = @intFromPtr(t.data_ptr);
        for (self.norm_cache[0..self.norm_cache_len]) |entry| {
            if (entry.key == key) return;
        }
        if (self.norm_cache_len >= max_norm_entries) return error.InvalidModelConfig;
        const buf = try self.allocator.alloc(f32, n);
        quant.dequantToF32(buf, t.data_ptr, t.dtype, n);
        self.norm_cache[self.norm_cache_len] = .{ .key = key, .data = buf };
        self.norm_cache_len += 1;
    }

    /// Stable f32 pointer to a norm weight: the tensor itself when f32, else
    /// its conversion from `warmNormCache`.
    fn normAsF32(self: *Llama4Model, t: TensorInfo) [*]const f32 {
        if (t.dtype == .f32) return @ptrCast(@alignCast(t.data_ptr));
        const key = @intFromPtr(t.data_ptr);
        for (self.norm_cache[0..self.norm_cache_len]) |entry| {
            if (entry.key == key) return entry.data.ptr;
        }
        @panic("llama4: norm weight was not converted at init (warmNormCache)");
    }
};

// ── Tests ─────────────────────────────────────────────────────────

test "Llama4 isNopeLayer with interval 4" {
    var m: Llama4Model = undefined;
    m.nope_interval = 4;
    // NoPE when (layer+1) % 4 == 0 → layers 3, 7, 11, ...
    try std.testing.expect(!m.isNopeLayer(0)); // 1 % 4 != 0
    try std.testing.expect(!m.isNopeLayer(1)); // 2 % 4 != 0
    try std.testing.expect(!m.isNopeLayer(2)); // 3 % 4 != 0
    try std.testing.expect(m.isNopeLayer(3)); // 4 % 4 == 0
    try std.testing.expect(!m.isNopeLayer(4)); // 5 % 4 != 0
    try std.testing.expect(m.isNopeLayer(7)); // 8 % 4 == 0
    try std.testing.expect(m.isNopeLayer(11)); // 12 % 4 == 0
}

test "Llama4 isNopeLayer with interval 0, no NoPE layers" {
    var m: Llama4Model = undefined;
    m.nope_interval = 0;
    try std.testing.expect(!m.isNopeLayer(0));
    try std.testing.expect(!m.isNopeLayer(3));
    try std.testing.expect(!m.isNopeLayer(47));
}

test "Llama4 NoPE temperature scaling formula" {
    // temp = log(floor((pos+1) / floor_scale) + 1) * attn_temp_scale + 1.0
    const floor_scale: f32 = 8192.0;
    const attn_temp_scale: f32 = 0.1;

    // Position 0: log(floor(1/8192) + 1) * 0.1 + 1 = log(0+1)*0.1 + 1 = 0 + 1 = 1.0
    const pos0: f32 = @floatFromInt(@as(u32, 0) + 1);
    const temp0 = @log(@floor(pos0 / floor_scale) + 1.0) * attn_temp_scale + 1.0;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), temp0, 1e-5);

    // Position 8190 (last in first chunk): floor(8191/8192) = 0 → same as pos 0
    const pos8190: f32 = @floatFromInt(@as(u32, 8190) + 1);
    const temp8191 = @log(@floor(pos8190 / floor_scale) + 1.0) * attn_temp_scale + 1.0;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), temp8191, 1e-5);

    // Position 8192: log(floor(8193/8192) + 1) * 0.1 + 1 = log(2)*0.1 + 1
    const pos8192: f32 = @floatFromInt(@as(u32, 8192) + 1);
    const temp8192 = @log(@floor(pos8192 / floor_scale) + 1.0) * attn_temp_scale + 1.0;
    const expected = @log(@as(f32, 2.0)) * 0.1 + 1.0;
    try std.testing.expectApproxEqAbs(expected, temp8192, 1e-5);
}

test "Llama4 chunked attention window" {
    // Window start = floor(pos / chunk_size) * chunk_size
    // Window length = pos + 1 - window_start
    const chunk_size: usize = 8192;

    // Position 100: window [0, 101)
    const pos0: usize = 100;
    const win_start0 = (pos0 / chunk_size) * chunk_size;
    const win_len0 = pos0 + 1 - win_start0;
    try std.testing.expectEqual(@as(usize, 0), win_start0);
    try std.testing.expectEqual(@as(usize, 101), win_len0);

    // Position 8192: new chunk starts, window [8192, 8193)
    const pos1: usize = 8192;
    const win_start1 = (pos1 / chunk_size) * chunk_size;
    const win_len1 = pos1 + 1 - win_start1;
    try std.testing.expectEqual(@as(usize, 8192), win_start1);
    try std.testing.expectEqual(@as(usize, 1), win_len1);

    // Position 8300: window [8192, 8301)
    const pos2: usize = 8300;
    const win_start2 = (pos2 / chunk_size) * chunk_size;
    const win_len2 = pos2 + 1 - win_start2;
    try std.testing.expectEqual(@as(usize, 8192), win_start2);
    try std.testing.expectEqual(@as(usize, 109), win_len2);
}

test "Llama4 isNopeLayer with interval 1, all NoPE" {
    var m: Llama4Model = undefined;
    m.nope_interval = 1;
    // (layer+1) % 1 == 0 is always true
    try std.testing.expect(m.isNopeLayer(0));
    try std.testing.expect(m.isNopeLayer(1));
    try std.testing.expect(m.isNopeLayer(47));
}

test "Llama4 isNopeLayer with interval 2, alternating" {
    var m: Llama4Model = undefined;
    m.nope_interval = 2;
    // NoPE when (layer+1) % 2 == 0 -> layers 1, 3, 5, ...
    try std.testing.expect(!m.isNopeLayer(0)); // 1 % 2 = 1
    try std.testing.expect(m.isNopeLayer(1)); // 2 % 2 = 0
    try std.testing.expect(!m.isNopeLayer(2)); // 3 % 2 = 1
    try std.testing.expect(m.isNopeLayer(3)); // 4 % 2 = 0
}

test "Llama4 default constants are consistent" {
    // Verify head_dim * n_head = QKV dimension (embedding dim for standard Llama 4)
    try std.testing.expectEqual(@as(u32, 5120), default_n_head * default_head_dim);
    // KV dimension should be n_head_kv * head_dim
    try std.testing.expectEqual(@as(u32, 1024), default_n_head_kv * default_head_dim);
    // chunk_size should be a power of two
    try std.testing.expect(default_chunk_size > 0);
    try std.testing.expectEqual(@as(u32, 0), default_chunk_size & (default_chunk_size - 1));
    // nope_interval should divide evenly into typical layer counts
    try std.testing.expectEqual(@as(u32, 0), default_n_layers % default_nope_interval);
}

test "Llama4 chunked attention window, chunk boundary edge cases" {
    const chunk_size: usize = 8192;

    // Position 0: first token
    const pos0: usize = 0;
    const win_start0 = (pos0 / chunk_size) * chunk_size;
    const win_len0 = pos0 + 1 - win_start0;
    try std.testing.expectEqual(@as(usize, 0), win_start0);
    try std.testing.expectEqual(@as(usize, 1), win_len0);

    // Last position in first chunk (8191): window covers full chunk
    const pos_last: usize = 8191;
    const win_start_last = (pos_last / chunk_size) * chunk_size;
    const win_len_last = pos_last + 1 - win_start_last;
    try std.testing.expectEqual(@as(usize, 0), win_start_last);
    try std.testing.expectEqual(@as(usize, 8192), win_len_last);

    // Third chunk: position 16384
    const pos3: usize = 16384;
    const win_start3 = (pos3 / chunk_size) * chunk_size;
    const win_len3 = pos3 + 1 - win_start3;
    try std.testing.expectEqual(@as(usize, 16384), win_start3);
    try std.testing.expectEqual(@as(usize, 1), win_len3);
}

test "Llama4 NoPE temperature scaling, large position" {
    const floor_scale: f32 = 8192.0;
    const attn_temp_scale: f32 = 0.1;

    // Position 131071 (max default - 1): floor(131072/8192) = 16
    // temp = log(16 + 1) * 0.1 + 1 = log(17)*0.1 + 1
    const pos: f32 = @floatFromInt(@as(u32, 131071) + 1);
    const temp = @log(@floor(pos / floor_scale) + 1.0) * attn_temp_scale + 1.0;
    const expected = @log(@as(f32, 17.0)) * 0.1 + 1.0;
    try std.testing.expectApproxEqAbs(expected, temp, 1e-5);
    // Temperature should be > 1.0 for long contexts
    try std.testing.expect(temp > 1.0);
}

test "Llama4 function signatures type check" {
    // Verify key method signatures exist and have expected types at comptime
    comptime {
        _ = @TypeOf(Llama4Model.init);
        _ = @TypeOf(Llama4Model.deinit);
        _ = @TypeOf(Llama4Model.forward);
        _ = @TypeOf(Llama4Model.prefill);
        _ = @TypeOf(Llama4Model.resetCache);
        _ = @TypeOf(Llama4Model.cancel);
        _ = @TypeOf(Llama4Model.model);
        _ = @TypeOf(Llama4Model.getBlockTable);
    }
}

test "fuzz: all llama4 pub functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            // ── comptime: verify every pub function is reachable ────
            comptime {
                _ = &Llama4Model.init;
                _ = &Llama4Model.deinit;
                _ = &Llama4Model.model;
                _ = &Llama4Model.forward;
                _ = &Llama4Model.prefill;
                _ = &Llama4Model.resetCache;
                _ = &Llama4Model.cancel;
                _ = &Llama4Model.getBlockTable;
            }

            // ── runtime: cancel is the only pub fn callable without
            //    a full Format+Backend init ──────────────────────────
            var m: Llama4Model = undefined;
            m.cancelled = std.atomic.Value(bool).init(false);

            // Fuzz isNopeLayer via cancel-gate pattern
            var raw: [8]u8 = undefined;
            smith.bytesWithHash(&raw, 0);
            const fuzz_interval: u32 = @as(u32, raw[0]) +| 1;
            const fuzz_layer: u32 = @as(u32, raw[1]);
            m.nope_interval = fuzz_interval;

            // isNopeLayer invariant: result matches modular arithmetic
            const expected_nope = ((fuzz_layer +% 1) % fuzz_interval) == 0;
            try std.testing.expectEqual(expected_nope, m.isNopeLayer(fuzz_layer));

            // cancel: sets the atomic flag
            try std.testing.expect(!m.cancelled.load(.monotonic));
            m.cancel();
            try std.testing.expect(m.cancelled.load(.monotonic));

            // cancel is idempotent
            m.cancel();
            try std.testing.expect(m.cancelled.load(.monotonic));
        }
    }.f, .{});
}

// ── Synthetic-model tests ─────────────────────────────────────────
//
// A two-layer dense Llama 4 with f32 weights, small enough for the CPU
// backend, run long enough to cross the 256-position KV block boundary.

const Synth = model_mod.SyntheticDense;
const test_ctx: u32 = 1024;
const testTokens = Synth.tokens;
const expectLogitsClose = Synth.expectLogitsClose;

/// Synthetic model plus everything it points into. Pinned: initialize in place.
const TestLlama4 = struct {
    synth: Synth,
    meta_u32: [9]model_mod.MockFormat.MetaU32,
    cpu_be: backend_mod.CpuBackend,
    m: Llama4Model,

    fn init(self: *TestLlama4, attn_chunk: u32, nope_interval: u32) !void {
        return self.initTiered(attn_chunk, nope_interval, null);
    }

    fn initTiered(self: *TestLlama4, attn_chunk: u32, nope_interval: u32, tiered: ?*TieredKvCache) !void {
        self.meta_u32 = .{
            .{ .key = "llama4.block_count", .value = Synth.n_layers },
            .{ .key = "llama4.embedding_length", .value = Synth.embd },
            .{ .key = "llama4.attention.head_count", .value = Synth.n_head },
            .{ .key = "llama4.attention.head_count_kv", .value = Synth.n_head_kv },
            .{ .key = "llama4.attention.key_length", .value = Synth.head_dim },
            .{ .key = "llama4.feed_forward_length", .value = Synth.n_ff },
            .{ .key = "llama4.context_length", .value = test_ctx },
            .{ .key = "llama4.attention.sliding_window", .value = attn_chunk },
            .{ .key = "llama4.attention.sliding_window_pattern", .value = nope_interval },
        };
        self.synth.init(&self.meta_u32);
        self.cpu_be = .{};
        self.m = try Llama4Model.init(std.testing.allocator, self.synth.format(), .{ .cpu = &self.cpu_be }, test_ctx, .f32, .f32, tiered);
        if (tiered == null) self.m.block_allocator.setCachePtr(&self.m.paged_cache);
    }

    fn deinit(self: *TestLlama4) void {
        self.m.deinit();
    }
};

test "Llama4 prefill across KV blocks matches sequential forward" {
    const toks = testTokens(300);
    const batched = try std.testing.allocator.create(TestLlama4);
    defer std.testing.allocator.destroy(batched);
    try batched.init(512, 2);
    defer batched.deinit();
    const seq = try std.testing.allocator.create(TestLlama4);
    defer std.testing.allocator.destroy(seq);
    try seq.init(512, 2);
    defer seq.deinit();

    _ = try batched.m.prefill(&toks);
    for (toks) |t| _ = try seq.m.forward(t);

    try std.testing.expectEqual(toks.len, batched.m.kv_seq_len);
    try expectLogitsClose(seq.m.logits_buf, batched.m.logits_buf);
}

test "Llama4 prefill continues from the current KV length" {
    const toks = testTokens(150);
    const batched = try std.testing.allocator.create(TestLlama4);
    defer std.testing.allocator.destroy(batched);
    try batched.init(512, 2);
    defer batched.deinit();
    const seq = try std.testing.allocator.create(TestLlama4);
    defer std.testing.allocator.destroy(seq);
    try seq.init(512, 2);
    defer seq.deinit();

    _ = try batched.m.prefill(toks[0..100]);
    _ = try batched.m.prefill(toks[100..]);
    for (toks) |t| _ = try seq.m.forward(t);

    try std.testing.expectEqual(toks.len, batched.m.kv_seq_len);
    try expectLogitsClose(seq.m.logits_buf, batched.m.logits_buf);
}

test "Llama4 decode past a KV block boundary leaves the block table alone" {
    // appendBlock reallocates every layer's table; decode must not reach it.
    const t = try std.testing.allocator.create(TestLlama4);
    defer std.testing.allocator.destroy(t);
    try t.init(512, 2);
    defer t.deinit();

    const reserved = test_ctx / paged_block_size;
    const table = t.m.seq_table.block_table[0];
    try std.testing.expectEqual(reserved, table.len);
    for (testTokens(300)) |tok| _ = try t.m.forward(tok);
    try std.testing.expectEqual(table.ptr, t.m.seq_table.block_table[0].ptr);
    try std.testing.expectEqual(table.len, t.m.seq_table.block_table[0].len);

    t.m.resetCache();
    try std.testing.expectEqual(reserved, t.m.seq_table.block_table[0].len);
}

test "Llama4 chunked attention reads every KV block in its window" {
    // A 512-position window over 300 positions is full attention, so the
    // chunked path must match a model with chunking off.
    const toks = testTokens(300);
    const chunked = try std.testing.allocator.create(TestLlama4);
    defer std.testing.allocator.destroy(chunked);
    try chunked.init(512, 0);
    defer chunked.deinit();
    const full = try std.testing.allocator.create(TestLlama4);
    defer std.testing.allocator.destroy(full);
    try full.init(0, 0);
    defer full.deinit();

    for (toks) |t| {
        _ = try chunked.m.forward(t);
        _ = try full.m.forward(t);
    }
    try expectLogitsClose(full.m.logits_buf, chunked.m.logits_buf);
}

test "Llama4 chunked attention restarts at a chunk boundary in a later KV block" {
    // With a 256-position window, positions 256.. attend only to themselves.
    // RoPE scores depend on relative position, so a fresh model fed only the
    // tail tokens must produce the same logits.
    const toks = testTokens(300);
    const window: u32 = paged_block_size;
    const long = try std.testing.allocator.create(TestLlama4);
    defer std.testing.allocator.destroy(long);
    try long.init(window, 0);
    defer long.deinit();
    const tail = try std.testing.allocator.create(TestLlama4);
    defer std.testing.allocator.destroy(tail);
    try tail.init(window, 0);
    defer tail.deinit();

    for (toks) |t| _ = try long.m.forward(t);
    for (toks[window..]) |t| _ = try tail.m.forward(t);
    try expectLogitsClose(tail.m.logits_buf, long.m.logits_buf);
}

test "Llama4 batched prefill restarts chunked attention in a later KV block" {
    // Same check as above through prefill, whose batches span the chunk
    // boundary at 256.
    const toks = testTokens(300);
    const window: u32 = paged_block_size;
    const long = try std.testing.allocator.create(TestLlama4);
    defer std.testing.allocator.destroy(long);
    try long.init(window, 0);
    defer long.deinit();
    const tail = try std.testing.allocator.create(TestLlama4);
    defer std.testing.allocator.destroy(tail);
    try tail.init(window, 0);
    defer tail.deinit();

    _ = try long.m.prefill(toks[0..100]);
    _ = try long.m.prefill(toks[100..]);
    for (toks[window..]) |t| _ = try tail.m.forward(t);
    try expectLogitsClose(tail.m.logits_buf, long.m.logits_buf);
}

test "Llama4 tiered KV attends across blocks like the paged cache" {
    const toks = testTokens(300);
    const kv_dim = Synth.n_head_kv * Synth.head_dim;
    const n_blocks = Synth.n_layers * @divCeil(toks.len + 1, paged_block_size);
    var tc = try TieredKvCache.initIo(std.testing.allocator, std.testing.io, Synth.n_layers, kv_dim, n_blocks, 0, 0, paged_block_size, null);
    defer tc.deinit();
    const tiered = try std.testing.allocator.create(TestLlama4);
    defer std.testing.allocator.destroy(tiered);
    try tiered.initTiered(0, 2, &tc);
    defer tiered.deinit();
    const paged = try std.testing.allocator.create(TestLlama4);
    defer std.testing.allocator.destroy(paged);
    try paged.init(0, 2);
    defer paged.deinit();

    _ = try tiered.m.prefill(toks[0..200]);
    for (toks[200..]) |t| _ = try tiered.m.forward(t);
    for (toks) |t| _ = try paged.m.forward(t);
    try std.testing.expectEqual(toks.len, tiered.m.kv_seq_len);
    try expectLogitsClose(paged.m.logits_buf, tiered.m.logits_buf);
}

/// Layer-0 tensors named by `names`, all pointing at one dummy byte.
fn ffnMock(comptime names: []const []const u8) [names.len]model_mod.MockFormat.NamedTensor {
    const dummy = struct {
        var byte: u8 = 0;
    };
    var out: [names.len]model_mod.MockFormat.NamedTensor = undefined;
    inline for (names, 0..) |n, i| out[i] = .{ .name = "blk.0." ++ n, .info = .{
        .name = "blk.0." ++ n,
        .n_dims = 1,
        .dims = .{ 1, 0, 0, 0 },
        .dtype = .f32,
        .data_ptr = @ptrCast(&dummy.byte),
    } };
    return out;
}

test "Llama4 load rejects a dense layer missing an FFN tensor" {
    var tensors = ffnMock(&.{ "ffn_gate.weight", "ffn_up.weight" });
    var mock = model_mod.MockFormat{ .tensors = &tensors };
    try std.testing.expectError(error.MissingTensor, Llama4Model.validateFfnTensors(mock.format(), 1, 0, 1));
}

test "Llama4 load rejects an expert config the router cannot select from" {
    var tensors = ffnMock(&.{ "ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight" });
    var mock = model_mod.MockFormat{ .tensors = &tensors };
    const f = mock.format();
    try Llama4Model.validateFfnTensors(f, 1, 16, 1);
    // MoE detected from tensors while expert_count defaulted to 0.
    try std.testing.expectError(error.InvalidModelConfig, Llama4Model.validateFfnTensors(f, 1, 0, 1));
    try std.testing.expectError(error.InvalidModelConfig, Llama4Model.validateFfnTensors(f, 1, 128, max_active_experts + 1));
    try std.testing.expectError(error.InvalidModelConfig, Llama4Model.validateFfnTensors(f, 1, 4, 5));
}

test "Llama4 load rejects a partial shared expert" {
    var tensors = ffnMock(&.{ "ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_shexp.weight" });
    var mock = model_mod.MockFormat{ .tensors = &tensors };
    try std.testing.expectError(error.MissingTensor, Llama4Model.validateFfnTensors(mock.format(), 1, 16, 1));
}

test "Llama4 init rejects an attention chunk that is not a whole number of KV blocks" {
    const tm = try std.testing.allocator.create(TestLlama4);
    defer std.testing.allocator.destroy(tm);
    try std.testing.expectError(error.InvalidModelConfig, tm.init(paged_block_size + 1, 0));
}

fn initDeinitLlama4(allocator: Allocator, synth: *Synth, cpu_be: *backend_mod.CpuBackend) !void {
    var m = try Llama4Model.init(allocator, synth.format(), .{ .cpu = cpu_be }, test_ctx, .f32, .f32, null);
    m.block_allocator.setCachePtr(&m.paged_cache);
    m.deinit();
}

test "Llama4 init frees everything when an allocation fails" {
    const tm = try std.testing.allocator.create(TestLlama4);
    defer std.testing.allocator.destroy(tm);
    try tm.init(paged_block_size, 2);
    defer tm.deinit();
    try std.testing.checkAllAllocationFailures(std.testing.allocator, initDeinitLlama4, .{ &tm.synth, &tm.cpu_be });
}
