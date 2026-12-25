//! Model interface for LLM inference.
//! Provides a type-erased interface via comptime vtable generation, allowing
//! the engine to work with any model architecture through a uniform API.
//!
//! Implementations: gemma4.zig, deepseek4.zig, diffusion_gemma.zig,
//! qwen35.zig, qwen4exp.zig, llama4.zig, dflash2.zig, vision.zig

const std = @import("std");
const build_options = @import("build_options");
const backend_mod = @import("../backend/backend.zig");
const format_mod = @import("../format/format.zig");
const Arch = @import("../arch.zig").Arch;
const ThreadPool = @import("../thread_pool.zig").ThreadPool;
const mlx_ops = @import("../ops/mlx.zig");
const quant_ops = @import("../ops/quant.zig");
const math_ops = @import("../ops/math.zig");
const attn_ops = @import("../ops/attention.zig");
const kv_quant = @import("../ops/kv_quant.zig");
const kv_evict_ops = @import("../ops/kv_evict.zig");
const TriCalibration = kv_evict_ops.TriCalibration;
const KvQuantType = kv_quant.KvQuantType;
const TieredKvCache = @import("../kvcache/tiered.zig").TieredKvCache;
const TieredRestoreError = @import("../kvcache/tiered.zig").RestoreError;
const Transport = @import("../parallel/transport.zig").Transport;
const PagedKvCache = @import("../kvcache/manager.zig").PagedKvCache;
const SeqBlockTable = @import("../kvcache/view.zig").SeqBlockTable;
const CacheBlock = @import("../kvcache/view.zig").CacheBlock;
const PagedKvView = @import("../kvcache/view.zig").PagedKvView;
const KvF32View = @import("../kvcache/view.zig").KvF32View;
const BlockAllocator = @import("../kvcache/block_allocator.zig").BlockAllocator;
const TieredBlockAllocator = @import("../kvcache/block_allocator.zig").TieredBlockAllocator;
const TieredAppendError = @import("../kvcache/block_allocator.zig").TieredAppendError;

/// Vision encoder for multimodal models (SigLIP-2, CLIP-like image embedding).
pub const VisionEncoder = @import("vision.zig").VisionEncoder;

/// DFlash2 block-diffusion drafter. Spec/CLI bind this through `ModelStorage`;
/// import the type from this dispatcher, not `dflash2.zig`. `void` when
/// `-Denable-dflash2=false` so wasm/tiny builds do not compile the drafter.
pub const DFlash2Model = if (build_options.enable_dflash2) @import("dflash2.zig").DFlash2Model else void;

/// DeepSeek V4 MTP heads loaded from a separate safetensors file.
/// Import from this dispatcher, not `ds4_mtp.zig`.
pub const MtpWeights = @import("ds4_mtp.zig").MtpWeights;
/// One MTP tensor entry. Import from this dispatcher, not `ds4_mtp.zig`.
pub const MtpTensor = @import("ds4_mtp.zig").MtpTensor;

/// Buffer size for constructing companion tensor names (e.g., ".scales", ".biases").
pub const tensor_name_buf_size: usize = 256;
/// Bits per u32 word, used to compute per-tensor bit width from packed weight dimensions.
const bits_per_u32_word: u64 = 32;
/// Default MLX quantization bit width (4-bit).
pub const default_mlx_bits: u32 = 4;
/// GPTQ/AWQ group size when metadata has none (or 0).
const default_gptq_group_size: u32 = 128;
/// HQQ group size when neither the scale shape nor metadata gives one.
const default_hqq_group_size: u32 = 64;
/// Cached pointer-keyed entry for converted norm weights.
/// Used by all model implementations to cache bf16→f32 norm conversions.
pub const NormCacheEntry = struct { key: usize, data: []f32 };

/// Errors that can occur during model forward pass.
pub const ForwardError = error{
    /// A required weight tensor was not found in the model file.
    MissingTensor,
    /// The KV cache has reached its maximum capacity.
    KVCacheFull,
    /// The forward pass was cancelled by another thread.
    Cancelled,
    /// Memory allocation failed.
    OutOfMemory,
    /// No physical blocks available in PagedKvCache.
    OutOfBlocks,
    /// A distributed-transport operation failed mid-forward: the peer did not
    /// accept, send, or deliver data within bounds, or NCCL reported failure.
    /// Results would be silently wrong if generation continued.
    TransportFailed,
    SendFailed,
    RecvFailed,
    NotConnected,
    ShmNotConnected,
    ShmSendTimeout,
    ShmRecvTimeout,
    CudaNotAvailable,
    StagingAllocFailed,
    NcclNotAvailable,
    NcclSendFailed,
    NcclRecvFailed,
    NcclAllReduceFailed,
    BufferTooLarge,
    PeerAuthFailed,
    InvalidFormat,
    /// A tiered KV block on SSD could not be restored to RAM: no SSD tier
    /// configured, the block was never spilled, the read failed or came back
    /// short, or its offset overflowed (`tiered.RestoreError`).
    SsdNotConfigured,
    SsdBlockNotSpilled,
    ReadError,
    Overflow,
};

/// Model interface, all models implement this via comptime vtable generation.
///
/// Usage: implement `forward`, `prefill`, `resetCache`, `cancel` methods and fields
/// `eos_token_id`, `vocab_size`, `n_layers`, `n_embd`, `n_head`, `n_head_kv`,
/// then call `Model.from(MyModel, &my_instance)`.
///
/// Required for every architecture: forward, prefill, reset_cache, cancel, dims
/// getters, get_logits, KV seq accessors. Optional features (batched and
/// tree verify, MTP, EAGLE hidden state, SSM snapshot, image embeddings,
/// KV export, block-diffusion canvas) get soft no-op / empty-slice stubs
/// from `genVTable` when the concrete type omits them.
/// Prefer stubs over forcing every model to stub optional APIs by hand.
pub const Model = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    /// Function pointer table for polymorphic model dispatch.
    pub const VTable = struct {
        forward: *const fn (self: *anyopaque, token_id: u32) ForwardError!u32,
        prefill: *const fn (self: *anyopaque, token_ids: []const u32) ForwardError!u32,
        forward_batch: *const fn (self: *anyopaque, token_ids: []const u32, out: []u32) ForwardError!bool,
        keep_batch_prefix: *const fn (self: *anyopaque, keep: usize) bool,
        forward_tree: *const fn (self: *anyopaque, token_ids: []const u32, position_ids: []const u32, ancestor_masks: [*]const [8]u64, n_nodes: u32) ForwardError!void,
        tree_logits: *const fn (self: *anyopaque, node_i: u32) u32,
        reset_cache: *const fn (self: *anyopaque) void,
        cancel: *const fn (self: *anyopaque) void,
        get_eos_id: *const fn (self: *anyopaque) u32,
        get_vocab_size: *const fn (self: *anyopaque) u32,
        get_n_layers: *const fn (self: *anyopaque) u32,
        get_n_embd: *const fn (self: *anyopaque) u32,
        get_n_head: *const fn (self: *anyopaque) u32,
        get_n_head_kv: *const fn (self: *anyopaque) u32,
        get_logits: *const fn (self: *anyopaque) []f32,
        get_block_table: *const fn (self: *anyopaque) []const u32,
        get_kv_seq_len: *const fn (self: *anyopaque) usize,
        set_kv_seq_len: *const fn (self: *anyopaque, len: usize) void,
        prefetch_all_layers: *const fn (self: *anyopaque) void,
        set_expert_budget: *const fn (self: *anyopaque, budget: u32) void,
        set_layer_skip: *const fn (self: *anyopaque, start: u32, end: u32) void,
        set_image_embeddings: *const fn (self: *anyopaque, embeddings: ?[]const f32, n_tokens: u32, pad_token_id: u32) void,
        set_thread_context: *const fn (self: *anyopaque) void,
        kv_slot_count: *const fn (self: *anyopaque) u32,
        select_kv_slot: *const fn (self: *anyopaque, slot: u32) bool,
        ssm_state_bytes: *const fn (self: *anyopaque) usize,
        save_ssm_state: *const fn (self: *anyopaque, buf: []u8) usize,
        restore_ssm_state: *const fn (self: *anyopaque, snapshot: []const u8) void,
        mtp_forward: *const fn (self: *anyopaque, token_id: u32, depth: u32) ForwardError!u32,
        get_mtp_depth: *const fn (self: *anyopaque) u32,
        get_mtp_logits: *const fn (self: *anyopaque) []f32,
        reset_mtp_cache: *const fn (self: *anyopaque) void,
        /// Return the last residual hidden state (n_embd floats).
        /// Required by EAGLE speculative decoding: the draft model is conditioned on
        /// the target model's hidden state at each step.
        /// Returns an empty slice if the model doesn't expose hidden states.
        get_hidden_state: *const fn (self: *anyopaque) []const f32,
        /// Return the pre-output-norm hidden state (n_embd floats).
        /// EAGLE-3: conditions on the un-normalized residual stream after all layers
        /// but before the final output_norm. Carries magnitude info post-norm loses.
        /// Falls back to get_hidden_state() if model doesn't save pre-norm state.
        get_pre_norm_hidden_state: *const fn (self: *anyopaque) []const f32,
        /// EAGLE-conditioned forward: run one draft step using the target's hidden state
        /// as additional context. The hidden state is concatenated / added to the token
        /// embedding before the first attention layer (EAGLE-1 approach).
        /// Returns draft token. Falls back to standard forward() if not implemented.
        eagle_forward: *const fn (self: *anyopaque, token_id: u32, context_hidden: []const f32) ForwardError!u32,
        /// Export KV cache for positions [0, kv_seq_len) into a caller-allocated buffer.
        /// Returns the number of bytes written, or 0 if export is unsupported.
        /// Used for cross-instance KV cache sharing (LMCache-style prefix offload).
        /// Soft stub returns 0 when the concrete model omits `exportKvPrefix`
        /// (only Gemma4 implements today). Wire layout is a prefix_header
        /// header (magic, version, shape hash) followed by per-layer f32
        /// K then V rows; see src/kvcache/prefix_header.zig.
        export_kv_prefix: *const fn (self: *anyopaque, dst: []u8, n_tokens: usize) usize,
        /// Import KV cache from a buffer (previously exported by export_kv_prefix).
        /// Sets kv_seq_len to n_tokens on success. Returns false if unsupported.
        /// Soft stub returns false when the concrete model omits `importKvPrefix`.
        import_kv_prefix: *const fn (self: *anyopaque, src: []const u8, n_tokens: usize) bool,
        /// Block-diffusion canvas pass (DiffusionGemma). Soft stub returns
        /// `error.MissingTensor` when the concrete model omits `forwardCanvas`.
        forward_canvas: *const fn (self: *anyopaque, canvas: []const u32, logits_out: []f32) ForwardError!void,
    };

    /// Create a polymorphic Model from a concrete model type.
    /// Required methods: forward, prefill, resetCache, cancel, getBlockTable.
    /// Required fields: eos_token_id, vocab_size, n_layers, n_embd, n_head, n_head_kv, kv_seq_len, logits_buf, be.
    /// Optional methods (via @hasDecl): forwardTree, treeLogits, ssmStateBytes, saveSsmState, restoreSsmState, mtpForward, resetMtpCache, forwardCanvas.
    /// Optional fields (via @hasField): layer_skip_start, image_embeddings, image_pad_token_id, visual_token_idx, n_mtp_layers, mtp_logits_buf.
    pub fn from(comptime T: type, ptr: *T) Model {
        const vtable = comptime genVTable(T);
        return .{ .ptr = ptr, .vtable = vtable };
    }

    fn genVTable(comptime T: type) *const VTable {
        return &comptime .{
            .forward = @ptrCast(&struct {
                fn call(self: *T, token_id: u32) ForwardError!u32 {
                    return self.forward(token_id);
                }
            }.call),
            .prefill = @ptrCast(&struct {
                fn call(self: *T, token_ids: []const u32) ForwardError!u32 {
                    return self.prefill(token_ids);
                }
            }.call),
            .forward_batch = @ptrCast(&struct {
                fn call(self: *T, token_ids: []const u32, out: []u32) ForwardError!bool {
                    if (comptime @hasDecl(T, "forwardBatch")) {
                        try self.forwardBatch(token_ids, out);
                        return true;
                    }
                    return false;
                }
            }.call),
            .keep_batch_prefix = @ptrCast(&struct {
                fn call(self: *T, keep: usize) bool {
                    if (comptime @hasDecl(T, "keepBatchPrefix")) return self.keepBatchPrefix(keep);
                    return false;
                }
            }.call),
            .forward_tree = @ptrCast(&struct {
                fn call(self: *T, token_ids: []const u32, position_ids: []const u32, ancestor_masks: [*]const [8]u64, n_nodes: u32) ForwardError!void {
                    if (comptime @hasDecl(T, "forwardTree"))
                        return self.forwardTree(token_ids, position_ids, ancestor_masks, n_nodes);
                    return error.MissingTensor;
                }
            }.call),
            .tree_logits = @ptrCast(&struct {
                fn call(self: *T, node_i: u32) u32 {
                    if (comptime @hasDecl(T, "treeLogits"))
                        return self.treeLogits(node_i);
                    return 0;
                }
            }.call),
            .reset_cache = @ptrCast(&struct {
                fn call(self: *T) void {
                    self.resetCache();
                }
            }.call),
            .cancel = @ptrCast(&struct {
                fn call(self: *T) void {
                    self.cancel();
                }
            }.call),
            .get_eos_id = @ptrCast(&struct {
                fn call(self: *T) u32 {
                    return self.eos_token_id;
                }
            }.call),
            .get_vocab_size = @ptrCast(&struct {
                fn call(self: *T) u32 {
                    return self.vocab_size;
                }
            }.call),
            .get_n_layers = @ptrCast(&struct {
                fn call(self: *T) u32 {
                    return self.n_layers;
                }
            }.call),
            .get_n_embd = @ptrCast(&struct {
                fn call(self: *T) u32 {
                    return self.n_embd;
                }
            }.call),
            .get_n_head = @ptrCast(&struct {
                fn call(self: *T) u32 {
                    return self.n_head;
                }
            }.call),
            .get_n_head_kv = @ptrCast(&struct {
                fn call(self: *T) u32 {
                    return self.n_head_kv;
                }
            }.call),
            .get_logits = @ptrCast(&struct {
                fn call(self: *T) []f32 {
                    return self.logits_buf;
                }
            }.call),
            .get_block_table = @ptrCast(&struct {
                fn call(self: *T) []const u32 {
                    return self.getBlockTable();
                }
            }.call),
            .get_kv_seq_len = @ptrCast(&struct {
                fn call(self: *T) usize {
                    return self.kv_seq_len;
                }
            }.call),
            .set_kv_seq_len = @ptrCast(&struct {
                fn call(self: *T, len: usize) void {
                    self.kv_seq_len = len;
                }
            }.call),
            .prefetch_all_layers = @ptrCast(&struct {
                fn call(self: *T) void {
                    if (comptime @hasDecl(T, "prefetchAllLayers"))
                        self.prefetchAllLayers();
                }
            }.call),
            .set_expert_budget = @ptrCast(&struct {
                fn call(self: *T, budget: u32) void {
                    if (comptime @hasField(T, "expert_budget"))
                        self.expert_budget = budget;
                }
            }.call),
            .set_layer_skip = @ptrCast(&struct {
                fn call(self: *T, start: u32, end: u32) void {
                    if (comptime @hasField(T, "layer_skip_start")) {
                        self.layer_skip_start = start;
                        self.layer_skip_end = end;
                    }
                }
            }.call),
            .set_image_embeddings = @ptrCast(&struct {
                fn call(self: *T, embeddings: ?[]const f32, n_tokens: u32, pad_token_id: u32) void {
                    if (comptime @hasField(T, "image_embeddings")) {
                        self.image_embeddings = embeddings;
                        self.n_visual_tokens = n_tokens;
                        if (comptime @hasField(T, "image_pad_token_id")) {
                            self.image_pad_token_id = pad_token_id;
                        }
                        // Reset visual token injection counter for new image
                        if (comptime @hasField(T, "visual_token_idx")) {
                            self.visual_token_idx = 0;
                        }
                        if (comptime @hasField(T, "image_seq_start")) {
                            self.image_seq_start = null;
                        }
                        if (comptime @hasField(T, "vision_grid_w")) {
                            var side: u32 = 0;
                            if (n_tokens > 0) {
                                side = 1;
                                while (side * side < n_tokens) : (side += 1) {}
                            }
                            self.vision_grid_w = side;
                            if (comptime @hasField(T, "vision_grid_h")) {
                                self.vision_grid_h = side;
                            }
                        }
                    }
                }
            }.call),
            .set_thread_context = @ptrCast(&struct {
                fn call(self: *T) void {
                    self.be.setThreadContext();
                }
            }.call),
            .kv_slot_count = @ptrCast(&struct {
                fn call(self: *T) u32 {
                    if (comptime @hasDecl(T, "kvSlotCount"))
                        return self.kvSlotCount();
                    return 1;
                }
            }.call),
            .select_kv_slot = @ptrCast(&struct {
                fn call(self: *T, slot: u32) bool {
                    if (comptime @hasDecl(T, "selectKvSlot"))
                        return self.selectKvSlot(slot);
                    return slot == 0;
                }
            }.call),
            .ssm_state_bytes = @ptrCast(&struct {
                fn call(self: *T) usize {
                    if (comptime @hasDecl(T, "ssmStateBytes"))
                        return self.ssmStateBytes();
                    return 0;
                }
            }.call),
            .save_ssm_state = @ptrCast(&struct {
                fn call(self: *T, buf: []u8) usize {
                    if (comptime @hasDecl(T, "saveSsmState"))
                        return self.saveSsmState(buf);
                    return 0;
                }
            }.call),
            .restore_ssm_state = @ptrCast(&struct {
                fn call(self: *T, snapshot: []const u8) void {
                    if (comptime @hasDecl(T, "restoreSsmState"))
                        self.restoreSsmState(snapshot);
                }
            }.call),
            .mtp_forward = @ptrCast(&struct {
                fn call(self: *T, token_id: u32, depth: u32) ForwardError!u32 {
                    if (comptime @hasDecl(T, "mtpForward"))
                        return self.mtpForward(token_id, depth);
                    return error.MissingTensor;
                }
            }.call),
            .get_mtp_depth = @ptrCast(&struct {
                fn call(self: *T) u32 {
                    if (comptime @hasField(T, "n_mtp_layers"))
                        return self.n_mtp_layers;
                    return 0;
                }
            }.call),
            .get_mtp_logits = @ptrCast(&struct {
                fn call(self: *T) []f32 {
                    if (comptime @hasField(T, "mtp_logits_buf"))
                        return self.mtp_logits_buf;
                    // Ds4 mtpForward writes the shared logits_buf; expose it
                    // here, mirroring Qwen35's dedicated mtp_logits_buf.
                    if (comptime @hasField(T, "logits_buf"))
                        return self.logits_buf;
                    return &.{};
                }
            }.call),
            .reset_mtp_cache = @ptrCast(&struct {
                fn call(self: *T) void {
                    if (comptime @hasDecl(T, "resetMtpCache"))
                        self.resetMtpCache();
                }
            }.call),
            .get_hidden_state = @ptrCast(&struct {
                fn call(self: *T) []const f32 {
                    // Models expose hidden state via .hidden field ([]f32, n_embd elements).
                    if (comptime @hasField(T, "hidden")) return self.hidden;
                    return &.{};
                }
            }.call),
            .get_pre_norm_hidden_state = @ptrCast(&struct {
                fn call(self: *T) []const f32 {
                    // Return pre-output-norm hidden if available (EAGLE-3).
                    // Falls back to post-norm .hidden for models that don't save it.
                    if (comptime @hasField(T, "hidden_pre_norm")) {
                        if (self.hidden_pre_norm.len > 0) return self.hidden_pre_norm;
                    }
                    if (comptime @hasField(T, "hidden")) return self.hidden;
                    return &.{};
                }
            }.call),
            .eagle_forward = @ptrCast(&struct {
                fn call(self: *T, token_id: u32, context_hidden: []const f32) ForwardError!u32 {
                    if (comptime @hasDecl(T, "eagleForward"))
                        return self.eagleForward(token_id, context_hidden);
                    return self.forward(token_id);
                }
            }.call),
            .export_kv_prefix = @ptrCast(&struct {
                fn call(self: *T, dst: []u8, n_tokens: usize) usize {
                    if (comptime @hasDecl(T, "exportKvPrefix"))
                        return self.exportKvPrefix(dst, n_tokens);
                    return 0;
                }
            }.call),
            .import_kv_prefix = @ptrCast(&struct {
                fn call(self: *T, src: []const u8, n_tokens: usize) bool {
                    if (comptime @hasDecl(T, "importKvPrefix"))
                        return self.importKvPrefix(src, n_tokens);
                    return false;
                }
            }.call),
            .forward_canvas = @ptrCast(&struct {
                fn call(self: *T, canvas: []const u32, logits_out: []f32) ForwardError!void {
                    if (comptime @hasDecl(T, "forwardCanvas"))
                        return self.forwardCanvas(canvas, logits_out);
                    return error.MissingTensor;
                }
            }.call),
        };
    }

    /// Run one decode step: process `token_id` through all layers,
    /// returning the predicted next-token ID (argmax of logits).
    ///
    /// Parameters:
    ///   - token_id: Input token to process.
    ///
    /// Returns: The predicted next token ID.
    /// Errors: MissingTensor, KVCacheFull, Cancelled, OutOfMemory.
    pub fn forward(self: Model, token_id: u32) ForwardError!u32 {
        return self.vtable.forward(self.ptr, token_id);
    }

    /// Run batched prefill: process all token_ids through all layers,
    /// populating the KV cache. Returns the predicted next-token ID.
    pub fn prefill(self: Model, token_ids: []const u32) ForwardError!u32 {
        return self.vtable.prefill(self.ptr, token_ids);
    }

    /// Run `token_ids` at the next KV positions, as `forward` on each in turn
    /// would, and write the argmax after each token to `out` (same length).
    /// `getLogits` then holds the last token's logits. Returns false, with
    /// nothing run, when the model has no multi-token forward.
    pub fn forwardBatch(self: Model, token_ids: []const u32, out: []u32) ForwardError!bool {
        std.debug.assert(out.len == token_ids.len);
        return self.vtable.forward_batch(self.ptr, token_ids, out);
    }

    /// After `forwardBatch(toks, ...)`, keep only `toks[0..keep]` in the
    /// caches and recurrent state without recomputing. False, with nothing
    /// changed, when the model kept no checkpoint for it; rewind and replay.
    pub fn keepBatchPrefix(self: Model, keep: usize) bool {
        return self.vtable.keep_batch_prefix(self.ptr, keep);
    }

    /// Batch tree forward: process B tree nodes through all layers using batched
    /// GEMM and tree-masked SDPA. Does NOT modify the main KV cache.
    /// After this call, use `treeLogits(node_i)` to compute logits per node.
    pub fn forwardTree(self: Model, token_ids: []const u32, position_ids: []const u32, ancestor_masks: [*]const [8]u64, n_nodes: u32) ForwardError!void {
        return self.vtable.forward_tree(self.ptr, token_ids, position_ids, ancestor_masks, n_nodes);
    }

    /// Compute logits for a specific tree node (after forwardTree). Returns argmax.
    pub fn treeLogits(self: Model, node_i: u32) u32 {
        return self.vtable.tree_logits(self.ptr, node_i);
    }

    /// Return the raw logits buffer from the last forward() call.
    /// Used for temperature-based sampling instead of greedy argmax.
    pub fn getLogits(self: Model) []f32 {
        return self.vtable.get_logits(self.ptr);
    }

    /// Reset the KV cache position to zero, allowing a fresh conversation.
    pub fn resetCache(self: Model) void {
        self.vtable.reset_cache(self.ptr);
    }

    /// Make GPU context current on calling thread. Required when forward()
    /// runs on a different thread than the one that initialized the backend.
    pub fn setThreadContext(self: Model) void {
        self.vtable.set_thread_context(self.ptr);
    }

    /// Independent KV sequences this model can hold. 1 means the model has
    /// one cache, so the server must finish a request before starting the
    /// next; more means requests can interleave at token granularity, each
    /// keeping its own cache.
    pub fn kvSlotCount(self: Model) u32 {
        return self.vtable.kv_slot_count(self.ptr);
    }

    /// Make `slot` the cache every later forward reads and writes. Returns
    /// false when the slot does not exist or its buffers could not be
    /// allocated, in which case the active slot is unchanged.
    ///
    /// Switching is a pointer swap, not a copy: the caller may do it
    /// between any two forwards.
    pub fn selectKvSlot(self: Model, slot: u32) bool {
        return self.vtable.select_kv_slot(self.ptr, slot);
    }

    /// Bytes a full SSM snapshot needs. 0 on attention-only models, whose
    /// whole decode state is the KV cache and rewinds with `setKvSeqLen`.
    pub fn ssmStateBytes(self: Model) usize {
        return self.vtable.ssm_state_bytes(self.ptr);
    }

    /// Copy conv + recurrence state into `buf`, returning the bytes written
    /// (0 if the model has no SSM layers or `buf` is too small). Allocation
    /// free so speculative rounds can snapshot on the hot path.
    pub fn saveSsmState(self: Model, buf: []u8) usize {
        return self.vtable.save_ssm_state(self.ptr, buf);
    }

    /// Restore conv + recurrence state from a `saveSsmState` snapshot.
    pub fn restoreSsmState(self: Model, snapshot: []const u8) void {
        self.vtable.restore_ssm_state(self.ptr, snapshot);
    }

    /// Run one MTP head forward pass at the given depth.
    pub fn mtpForward(self: Model, token_id: u32, depth: u32) ForwardError!u32 {
        return self.vtable.mtp_forward(self.ptr, token_id, depth);
    }

    /// Number of MTP prediction depths (0 = no MTP support).
    pub fn getMtpDepth(self: Model) u32 {
        return self.vtable.get_mtp_depth(self.ptr);
    }

    /// Get MTP head logits buffer (valid after mtpForward).
    pub fn getMtpLogits(self: Model) []f32 {
        return self.vtable.get_mtp_logits(self.ptr);
    }

    /// Reset MTP KV cache (on speculation rejection).
    pub fn resetMtpCache(self: Model) void {
        self.vtable.reset_mtp_cache(self.ptr);
    }

    /// Return the last residual hidden state (n_embd floats).
    /// Valid after forward() or prefill(). Empty slice if unsupported.
    pub fn getHiddenState(self: Model) []const f32 {
        return self.vtable.get_hidden_state(self.ptr);
    }

    /// Return the pre-output-norm hidden state (n_embd floats) for EAGLE-3.
    /// Valid after forward(). Falls back to post-norm hidden if not saved.
    pub fn getPreNormHiddenState(self: Model) []const f32 {
        return self.vtable.get_pre_norm_hidden_state(self.ptr);
    }

    /// EAGLE-conditioned draft forward: runs a draft step using the target model's
    /// hidden state as context (concatenated with token embedding, EAGLE-1 style).
    pub fn eagleForward(self: Model, token_id: u32, context_hidden: []const f32) ForwardError!u32 {
        return self.vtable.eagle_forward(self.ptr, token_id, context_hidden);
    }

    /// Export KV cache prefix (positions 0..n_tokens) into dst buffer.
    /// Returns bytes written; 0 if unsupported. Buffer must be large enough.
    /// For cross-instance prefix cache sharing (LMCache-style).
    pub fn exportKvPrefix(self: Model, dst: []u8, n_tokens: usize) usize {
        return self.vtable.export_kv_prefix(self.ptr, dst, n_tokens);
    }

    /// Import KV cache prefix from src buffer; sets kv_seq_len = n_tokens.
    /// Returns true on success. Enables warm-start generation from shared prefix.
    pub fn importKvPrefix(self: Model, src: []const u8, n_tokens: usize) bool {
        return self.vtable.import_kv_prefix(self.ptr, src, n_tokens);
    }

    /// Block-diffusion canvas denoising pass. Writes per-position logits into
    /// `logits_out` (shape [canvas.len, vocab_size]). Soft stub returns
    /// `error.MissingTensor` on architectures that are not block-diffusion.
    pub fn forwardCanvas(self: Model, canvas: []const u32, logits_out: []f32) ForwardError!void {
        return self.vtable.forward_canvas(self.ptr, canvas, logits_out);
    }

    /// Signal the model to cancel the current forward pass.
    /// Checked between layers; the next forward() call returns error.Cancelled.
    pub fn cancel(self: Model) void {
        self.vtable.cancel(self.ptr);
    }

    /// Return the end-of-sequence token ID for this model.
    pub fn eosId(self: Model) u32 {
        return self.vtable.get_eos_id(self.ptr);
    }

    /// Return the vocabulary size.
    pub fn vocabSize(self: Model) u32 {
        return self.vtable.get_vocab_size(self.ptr);
    }

    /// Return the number of transformer layers.
    pub fn nLayers(self: Model) u32 {
        return self.vtable.get_n_layers(self.ptr);
    }

    /// Return the embedding dimension.
    pub fn nEmbd(self: Model) u32 {
        return self.vtable.get_n_embd(self.ptr);
    }

    /// Return the number of query attention heads.
    pub fn nHead(self: Model) u32 {
        return self.vtable.get_n_head(self.ptr);
    }

    /// Return the number of key/value attention heads (for GQA).
    pub fn nHeadKv(self: Model) u32 {
        return self.vtable.get_n_head_kv(self.ptr);
    }

    /// Return the physical block IDs from layer 0 of the current sequence's block table.
    /// Used by the scheduler to populate RadixTree on request completion.
    /// Returns empty slice if no blocks allocated.
    pub fn getBlockTable(self: Model) []const u32 {
        return self.vtable.get_block_table(self.ptr);
    }

    /// Return the current KV cache sequence length (number of tokens processed).
    pub fn kvSeqLen(self: Model) usize {
        return self.vtable.get_kv_seq_len(self.ptr);
    }

    /// Set expert budget for MoE-Spec verification mode (arXiv 2602.16052).
    /// budget > 0: fewer experts per token during forward (reduces SSD reads).
    /// budget = 0: normal mode (full n_expert_used).
    pub fn setExpertBudget(self: Model, budget: u32) void {
        self.vtable.set_expert_budget(self.ptr, budget);
    }

    /// Pre-madvise expert weights for ALL layers before speculative verification.
    pub fn prefetchAllLayers(self: Model) void {
        self.vtable.prefetch_all_layers(self.ptr);
    }

    /// Roll back KV cache position for speculative decoding rejection.
    /// Safe because paged blocks stay allocated and are overwritten on next forward().
    pub fn setKvSeqLen(self: Model, len: usize) void {
        self.vtable.set_kv_seq_len(self.ptr, len);
    }

    /// Enable layer skipping for self-speculative draft mode.
    /// Layers in [start, end) are skipped during forward().
    /// Call with (0, 0) to disable.
    pub fn setLayerSkip(self: Model, start: u32, end: u32) void {
        self.vtable.set_layer_skip(self.ptr, start, end);
    }

    /// Set visual token embeddings for multimodal inference.
    /// The embeddings slice must contain n_tokens * n_embd f32 values
    /// (already projected to the model's hidden dimension).
    /// `pad_token_id` is the token ID used as placeholder in the input sequence
    /// (the model replaces these with visual embeddings during forward()).
    /// Pass null embeddings to clear (return to text-only mode).
    pub fn setImageEmbeddings(self: Model, embeddings: ?[]const f32, n_tokens: u32, pad_token_id: u32) void {
        self.vtable.set_image_embeddings(self.ptr, embeddings, n_tokens, pad_token_id);
    }
};

// ── Shared helpers for model implementations ─────────────────────

/// Reset common inference state (KV cache position + cancellation flag).
/// Models with additional state (e.g. SSM conv/recurrence) should clear
/// that first, then call this.
pub inline fn resetInferenceState(kv_seq_len: *usize, cancelled: *std.atomic.Value(bool)) void {
    kv_seq_len.* = 0;
    cancelled.store(false, .release);
}

/// Compute the byte stride between consecutive experts in a packed weight tensor.
/// GGUF dims are reversed during parsing to [n_experts, rows, cols] (outermost-first).
/// Per-expert stride = weightBytes(rows * cols) = dims[1] * dims[2].
pub fn expertWeightStride(t: format_mod.TensorInfo) usize {
    if (t.n_dims < 3) @panic("expertWeightStride: expected >= 3D tensor for expert weights");
    // Compressed-tensors NVFP4: dims = [rows, cols_packed, n_experts] where
    // cols_packed = in_dim/2 (raw U8 bytes). Stride = rows × cols_packed bytes.
    // Unlike GGUF NVFP4 (interleaved blocks), weight and scale are separate arrays.
    if (t.dtype == .nvfp4) {
        return @as(usize, @intCast(t.dims[0])) * @as(usize, @intCast(t.dims[1]));
    }
    // GGUF 3D expert tensors: dims stored as [n_experts, rows, cols].
    // Per-expert weight size = dims[1] × dims[2] (rows × cols).
    // dims[0] is the expert count.
    const elems: usize = @as(usize, @intCast(t.dims[1])) * @as(usize, @intCast(t.dims[2]));
    return backend_mod.weightBytes(t.dtype, 1, elems);
}

/// Compute the byte stride between consecutive experts, handling both MLX (U32
/// packed) and GGUF/standard weight formats.
pub fn expertStride(t: format_mod.TensorInfo) usize {
    if (t.dtype == .mlx_q) {
        // SafeTensors MLX dims (not reversed): [n_experts, rows, words_per_row] U32
        if (t.n_dims < 3) @panic("expertStride: expected >= 3D tensor for MLX expert weights");
        return @as(usize, @intCast(t.dims[1])) * @as(usize, @intCast(t.dims[2])) * @sizeOf(u32);
    }
    return expertWeightStride(t);
}

/// Dispatch GEMV for an mlx_q tensor through the backend's gemvMlxQ path.
/// Looks up companion .scales/.biases tensors and determines bit width.
/// Call this instead of be.gemv() when the tensor may be mlx_q.
/// Returns true if handled, false if the tensor is not mlx_q (caller should use be.gemv).
pub fn mlxGemv(be: backend_mod.Backend, fmt: format_mod.Format, x: [*]const f32, t: format_mod.TensorInfo, y: [*]f32, n: usize, k: usize) bool {
    if (t.dtype != .mlx_q) return false;
    const wi = std.mem.findLast(u8, t.name, ".weight") orelse return false;
    var sbuf: [tensor_name_buf_size]u8 = undefined;
    var bbuf: [tensor_name_buf_size]u8 = undefined;
    const prefix = t.name[0..wi];
    const s_name = std.mem.print(&sbuf, "{s}.scales", .{prefix}) catch return false;
    const st = fmt.getTensor(s_name) orelse return false;

    if (st.dtype == .unknown) {
        // MXFP4: U8 scales, no bias (E4M3 or E8M0 from group size)
        const mxfp4_gs: usize = inferMxfp4GroupSize(st, k);
        const sf = mlx_ops.mxfp4ScaleFormat(fmt.is_safetensors, mxfp4_gs);
        be.gemvMxfp4St(x, t.data_ptr, st.data_ptr, y, n, k, mxfp4_gs, sf);
    } else {
        // MLX affine: BF16 scales + biases
        const b_name = std.mem.print(&bbuf, "{s}.biases", .{prefix}) catch return false;
        const bt = fmt.getTensor(b_name) orelse return false;
        // Detect bits per-tensor from weight dimensions: bits = words_per_row * 32 / k.
        // This handles mixed-quant models where default config bits differs from per-layer overrides.
        const bits: u32 = if (t.n_dims >= 2 and k > 0)
            @intCast(@as(u64, t.dims[t.n_dims - 1]) * bits_per_u32_word / @as(u64, @intCast(k)))
        else
            fmt.getMetaU32("bits") orelse default_mlx_bits;
        const group_size = inferMlxGroupSize(st, k);
        be.gemvMlxQ(x, t.data_ptr, st.data_ptr, bt.data_ptr, y, n, k, bits, group_size);
    }
    return true;
}

/// MLX companion tensor lookup result.
pub const MlxCompanion = struct { scales: [*]const u8, biases: [*]const u8, bits: u32, group_size: u32 };

/// Infer MLX group size from the scales tensor shape.
/// Returns k / scales_last_dim, or default 64 if dims are unavailable.
pub fn inferMlxGroupSize(st: format_mod.TensorInfo, k: usize) u32 {
    if (st.n_dims >= 2 and k > 0) {
        const n_groups: usize = @intCast(st.dims[st.n_dims - 1]);
        // n_groups > k yields 0, and every MLX GEMV divides by the result.
        if (n_groups > 0 and n_groups <= k) return @intCast(k / n_groups);
    }
    return @intCast(mlx_ops.mlx_group_size);
}

/// Infer MXFP4 group size from a U8 scale tensor's last dimension.
/// Standard MXFP4 uses group_size=16; MLX community expert weights use group_size=32.
/// Returns k / scales_last_dim, or default 16 if dims are unavailable.
pub fn inferMxfp4GroupSize(st: format_mod.TensorInfo, k: usize) usize {
    // For 3D expert tensors [n_experts, rows, groups_per_row], use the last dim
    const dim_idx: usize = if (st.n_dims >= 3) 2 else if (st.n_dims >= 2) @as(usize, @intCast(st.n_dims - 1)) else return mlx_ops.mxfp4_group_size;
    const n_groups: usize = @intCast(st.dims[dim_idx]);
    // n_groups > k yields 0, and the MXFP4 GEMV divides by the result.
    if (n_groups > 0 and k > 0 and n_groups <= k) return k / n_groups;
    return mlx_ops.mxfp4_group_size;
}

/// Find MLX companion tensors (scales + biases) for an MLX-quantized weight.
/// Returns null for non-MLX tensors, MXFP4 tensors, or when companions are missing.
pub fn findMlxCompanion(fmt: format_mod.Format, t: format_mod.TensorInfo, k: usize) ?MlxCompanion {
    if (t.dtype != .mlx_q) return null;
    const wi = std.mem.findLast(u8, t.name, ".weight") orelse return null;
    var sbuf: [tensor_name_buf_size]u8 = undefined;
    var bbuf: [tensor_name_buf_size]u8 = undefined;
    const prefix = t.name[0..wi];
    const s_name = std.mem.print(&sbuf, "{s}.scales", .{prefix}) catch return null;
    const st = fmt.getTensor(s_name) orelse return null;
    if (st.dtype == .unknown) return null; // MXFP4, not affine MLX
    const b_name = std.mem.print(&bbuf, "{s}.biases", .{prefix}) catch return null;
    const bt = fmt.getTensor(b_name) orelse return null;
    const bits: u32 = if (t.n_dims >= 2 and k > 0)
        @intCast(@as(u64, t.dims[t.n_dims - 1]) * bits_per_u32_word / @as(u64, @intCast(k)))
    else
        fmt.getMetaU32("bits") orelse default_mlx_bits;
    const group_size = inferMlxGroupSize(st, k);
    return .{ .scales = st.data_ptr, .biases = bt.data_ptr, .bits = bits, .group_size = group_size };
}

/// `error.MissingTensor` when `t` is an MLX weight whose companions are
/// missing: `.scales` always, `.biases` unless the scales are MXFP4 (dtype
/// `.unknown`). For load-time checks, so the GEMV paths never meet a weight
/// they cannot dequantize.
pub fn requireMlxCompanions(fmt: format_mod.Format, t: format_mod.TensorInfo) error{MissingTensor}!void {
    if (t.dtype != .mlx_q) return;
    const prefix = if (std.mem.endsWith(u8, t.name, ".weight")) t.name[0 .. t.name.len - ".weight".len] else t.name;
    var buf: [tensor_name_buf_size]u8 = undefined;
    const st = fmt.getTensor(std.mem.print(&buf, "{s}.scales", .{prefix}) catch return error.MissingTensor) orelse return error.MissingTensor;
    if (st.dtype == .unknown) return;
    _ = fmt.getTensor(std.mem.print(&buf, "{s}.biases", .{prefix}) catch return error.MissingTensor) orelse return error.MissingTensor;
}

/// Build a batched-GEMV op for `t`, populating MLX companion pointers when
/// the tensor is MLX-quantized. `k` is forwarded to `findMlxCompanion`.
pub fn makeGemvOp(fmt: format_mod.Format, t: format_mod.TensorInfo, y: [*]f32, n: usize, k: usize) backend_mod.GemvOp {
    var op = backend_mod.GemvOp{ .w = .{ .data = t.data_ptr, .dtype = t.dtype }, .y = y, .n = n };
    if (findMlxCompanion(fmt, t, k)) |c| {
        op.mlx_scales = c.scales;
        op.mlx_biases = c.biases;
        op.mlx_bits = c.bits;
        op.mlx_group_size = c.group_size;
    }
    return op;
}

/// Dispatch GEMV, tries MLX path first, falls back to standard backend gemv.
/// Use this in models that support both GGUF and SafeTensors MLX weights.
pub fn dispatchGemv(be: backend_mod.Backend, fmt: format_mod.Format, x: [*]const f32, t: format_mod.TensorInfo, y: [*]f32, n: usize, k: usize) void {
    if (mlxGemv(be, fmt, x, t, y, n, k)) return;
    if (t.dtype == .nvfp4) {
        // Compressed-tensors NVFP4: separate weight + scale tensors.
        // Build companion scale tensor name: replace ".weight" with ".scales"
        var name_buf: [tensor_name_buf_size]u8 = undefined;
        const dot_pos = std.mem.findScalarLast(u8, t.name, '.') orelse {
            be.gemv(x, .{ .data = t.data_ptr, .dtype = t.dtype }, y, n, k);
            return;
        };
        const s_name = std.mem.print(&name_buf, "{s}.scales", .{t.name[0..dot_pos]}) catch {
            be.gemv(x, .{ .data = t.data_ptr, .dtype = t.dtype }, y, n, k);
            return;
        };
        if (fmt.getTensor(s_name)) |scales| {
            be.gemvNvfp4St(x, t.data_ptr, scales.data_ptr, y, n, k);
            be.sync();
            // NVFP4: GEMV output = sum(e2m1 * fp8_scale * x), divide by weight_global_scale
            const gs_name = std.mem.print(&name_buf, "{s}.global_scale", .{t.name[0..dot_pos]}) catch "";
            if (gs_name.len > 0) {
                if (fmt.getTensor(gs_name)) |gs_t| {
                    const gs = @as(*const f32, @ptrCast(@alignCast(gs_t.data_ptr))).*;
                    if (gs != 1.0 and gs != 0.0) {
                        const inv = 1.0 / gs;
                        for (y[0..n]) |*v| v.* *= inv;
                    }
                }
            }
        } else {
            be.gemv(x, .{ .data = t.data_ptr, .dtype = t.dtype }, y, n, k);
        }
        return;
    }
    if (t.dtype == .gptq or t.dtype == .awq) {
        // GPTQ/AWQ: INT4 packed weights + FP16 scales + INT4 packed zeros
        const base_name = blk: {
            if (std.mem.endsWith(u8, t.name, ".qweight")) {
                break :blk t.name[0 .. t.name.len - ".qweight".len];
            }
            break :blk t.name[0..(std.mem.findScalarLast(u8, t.name, '.') orelse t.name.len)];
        };
        var s_buf: [tensor_name_buf_size]u8 = undefined;
        var z_buf: [tensor_name_buf_size]u8 = undefined;
        const s_name = std.mem.print(&s_buf, "{s}.scales", .{base_name}) catch "";
        const z_name = std.mem.print(&z_buf, "{s}.qzeros", .{base_name}) catch "";
        const scales_t = if (s_name.len > 0) fmt.getTensor(s_name) else null;
        const zeros_t = if (z_name.len > 0) fmt.getTensor(z_name) else null;
        if (scales_t) |st| {
            // A present-but-zero group_size reaches the GEMV's integer division
            // as a divisor; fall back to the default instead of trapping.
            const group_size = blk: {
                const g = fmt.getMetaU32("group_size") orelse break :blk default_gptq_group_size;
                break :blk if (g > 0) g else default_gptq_group_size;
            };
            const zeros_ptr: [*]const u32 = if (zeros_t) |zt|
                @ptrCast(@alignCast(zt.data_ptr))
            else
                @ptrCast(@alignCast(st.data_ptr));
            if (t.dtype == .awq) {
                be.gemvAwq(x, @ptrCast(@alignCast(t.data_ptr)), @ptrCast(@alignCast(st.data_ptr)), zeros_ptr, y, n, k, group_size);
            } else {
                // GPTQ: row-major packing (8 input elements per INT32 word)
                be.gemvGptq(x, @ptrCast(@alignCast(t.data_ptr)), @ptrCast(@alignCast(st.data_ptr)), zeros_ptr, y, n, k, group_size);
            }
            return;
        }
    }
    if (t.dtype == .hqq) {
        // HQQ: uint8 packed nibbles + bf16 companion scale/zero from meta.* tensors.
        const base_name = if (std.mem.endsWith(u8, t.name, ".W_q"))
            t.name[0 .. t.name.len - ".W_q".len]
        else
            t.name[0..(std.mem.findScalarLast(u8, t.name, '.') orelse t.name.len)];
        var s_buf: [tensor_name_buf_size]u8 = undefined;
        var z_buf: [tensor_name_buf_size]u8 = undefined;
        const s_name = std.mem.print(&s_buf, "{s}.meta.scale", .{base_name}) catch "";
        const z_name = std.mem.print(&z_buf, "{s}.meta.zero", .{base_name}) catch "";
        const scales_t = if (s_name.len > 0) fmt.getTensor(s_name) else null;
        const zeros_t = if (z_name.len > 0) fmt.getTensor(z_name) else null;
        if (scales_t != null and zeros_t != null) {
            // Derive group_size from scale tensor shape: scale[n_out, k/group_size]
            // dims[1] = k / group_size → group_size = k / dims[1]
            const group_size: u32 = blk: {
                const st = scales_t.?;
                if (st.n_dims >= 2 and st.dims[1] > 0 and k > 0) {
                    const gs = k / @as(usize, st.dims[1]);
                    if (gs > 0) break :blk @intCast(gs);
                }
                // Same rule as GPTQ: a present-but-zero value is a divisor.
                const g = fmt.getMetaU32("group_size") orelse break :blk default_hqq_group_size;
                break :blk if (g > 0) g else default_hqq_group_size;
            };
            be.gemvHqq(x, t.data_ptr, scales_t.?.data_ptr, zeros_t.?.data_ptr, y, n, k, group_size);
            return;
        }
    }
    be.gemv(x, .{ .data = t.data_ptr, .dtype = t.dtype }, y, n, k);
}

/// Signal cancellation of a forward pass (thread-safe).
pub inline fn signalCancel(cancelled: *std.atomic.Value(bool)) void {
    cancelled.store(true, .release);
}

/// Positions per KV block in the model's tiered or paged cache.
/// The model struct must have fields: tiered_cache, paged_cache.
pub fn kvBlockSize(self: anytype) usize {
    return if (self.tiered_cache) |tc| tc.block_size else self.paged_cache.block_size;
}

/// Warn at init when `--kv-type` asks for anything but f32 from a model whose
/// KV is f32 paged blocks: the CPU `sdpaPaged` reads and writes f32 whatever
/// type it is passed, so block 0 must be f32 too or the first paged step
/// reads it in the wrong layout.
pub fn warnKvTypesIgnored(comptime model_name: []const u8, kv_type_k: KvQuantType, kv_type_v: KvQuantType) void {
    if (kv_type_k == .f32 and kv_type_v == .f32) return;
    std.log.warn(model_name ++ ": KV cache stays f32, requested K {s} / V {s} is not supported", .{ kv_type_k.name(), kv_type_v.name() });
}

/// True when the next position falls outside KV block 0, so attention must
/// read through the block table (`PagedKvView`) instead of block 0 alone.
/// The model struct must have fields: tiered_cache, paged_cache, kv_seq_len.
pub fn spansKvBlocks(self: anytype) bool {
    return self.kv_seq_len >= kvBlockSize(self);
}

/// Dispatch F32 KV attention through `sdpaPaged` when `paged_view` is non-null,
/// otherwise through flat `scaledDotProductAttentionWindowed`. Callers pass
/// `paged_view` explicitly (via `getPagedKvView` on the paged branch) so
/// per-model view contracts (`nkv * hd` vs `kv_seq_len` vs
/// `(li, win_start, kv_seq_len)`) stay at the call site.
pub inline fn sdpaPagedOrFlat(
    be: backend_mod.Backend,
    q: [*]const f32,
    paged_view: ?PagedKvView,
    kv_keys: []u8,
    kv_values: []u8,
    k_buf: []const f32,
    v_buf: []const f32,
    attn_out: [*]f32,
    scores: [*]f32,
    nh: usize,
    nkv: usize,
    hd: usize,
    seq_len: usize,
    scale: f32,
    window: ?attn_ops.Window,
) void {
    if (paged_view) |pv| {
        be.sdpaPaged(q, pv, k_buf.ptr, v_buf.ptr, attn_out, nh, nkv, hd, scale, .f32, .f32);
    } else {
        attn_ops.scaledDotProductAttentionWindowed(
            q,
            kv_keys,
            kv_values,
            k_buf,
            v_buf,
            attn_out,
            scores,
            nh,
            nkv,
            hd,
            seq_len,
            scale,
            be,
            window,
            .f32,
            .f32,
        );
    }
}

/// Run `prefill_chunk_fn` across `token_ids` in `chunk_size` slices, then
/// run final RMSNorm, output projection, and argmax on the last token only.
pub fn runChunkedPrefill(
    self: anytype,
    token_ids: []const u32,
    chunk_size: usize,
    comptime prefill_chunk_fn: anytype,
    comptime norm_fn: anytype,
    comptime gemv_fn: anytype,
) ForwardError!u32 {
    var offset: usize = 0;
    while (offset < token_ids.len) {
        const chunk_len = @min(chunk_size, token_ids.len - offset);
        try prefill_chunk_fn(self, token_ids[offset..][0..chunk_len], @intCast(self.kv_seq_len));
        offset += chunk_len;
    }

    // Final: rmsNorm + logits on the last token only.
    const last_in_chunk = (token_ids.len - 1) % chunk_size;
    const e: usize = self.n_embd;
    @memcpy(self.hidden, self.pf.hidden[last_in_chunk * e ..][0..e]);
    self.be.sync();
    @memcpy(self.hidden_pre_norm, self.hidden[0..e]);

    const norm_w = self.fmt.getTensor("output_norm.weight") orelse return error.MissingTensor;
    const norm_ptr = if (comptime @typeInfo(@TypeOf(norm_fn)).@"fn".param_types.len == 3)
        norm_fn(self, norm_w, e)
    else
        norm_fn(self, norm_w);
    self.be.rmsNorm(self.hidden.ptr, norm_ptr, self.hidden.ptr, e, self.rms_eps);

    const out_w = self.fmt.getTensor("output.weight") orelse
        self.fmt.getTensor("token_embd.weight") orelse return error.MissingTensor;
    gemv_fn(self, self.hidden.ptr, out_w, self.logits_buf.ptr, self.vocab_size, e);

    self.be.sync();
    // prefillChunk already advanced kv_seq_len.
    self.perf.addToken();
    return math_ops.argmax(self.logits_buf);
}

/// Append paged KV blocks until `seq_table` covers `max_seq_len` positions.
/// Called from init and `resetKvCache`, never per token: `appendBlock`
/// reallocates every layer's block table, which the decode path must not do.
/// The paged cache allocates all its blocks up front, so this only claims them.
pub fn reservePagedKvBlocks(block_allocator: *BlockAllocator, seq_table: *SeqBlockTable, max_seq_len: usize) error{ OutOfBlocks, OutOfMemory }!void {
    const needed = @max(1, @divCeil(max_seq_len, block_allocator.cache.block_size));
    while (seq_table.block_table[0].len < needed) try block_allocator.appendBlock(seq_table);
}

/// Append KV blocks until `seq_table` covers `n_positions` positions.
/// Paged tables are reserved to `max_seq_len` (`reservePagedKvBlocks`), so
/// this appends only after a reset that could not reserve them. Tiered
/// sequences grow here one block at a time; that `appendBlock` reallocates
/// the block tables, once per block boundary.
///
/// The model struct must have fields: tiered_cache, paged_cache,
/// seq_table, tiered_block_allocator, block_allocator.
///
/// The error set is spelled out: a generic function with an inferred error
/// set gets the global one, which every model's forward() then inherits and
/// the vtable cannot narrow back to ForwardError.
pub fn ensureKvBlocksFor(self: anytype, n_positions: usize) TieredAppendError!void {
    const bs = kvBlockSize(self);
    while (self.seq_table.block_table[0].len * bs < n_positions) {
        if (self.tiered_block_allocator) |*ta| {
            try ta.appendBlock(&self.seq_table);
        } else {
            try self.block_allocator.appendBlock(&self.seq_table);
        }
    }
}

/// `ensureKvBlocksFor` the next token position. Called at the start of
/// each forward() pass. The model struct must also have `kv_seq_len`.
pub fn ensureKvBlock(self: anytype) TieredAppendError!void {
    return ensureKvBlocksFor(self, self.kv_seq_len + 1);
}

/// Reset the paged KV cache for a new conversation: free all blocks in the
/// current sequence table, allocate a fresh table, and reserve its blocks
/// (paged: up to max_seq_len, tiered: the first block).
/// Also resets kv_seq_len and the cancellation flag.
///
/// The model struct must have fields: tiered_block_allocator, block_allocator,
/// seq_table, n_layers, max_seq_len, kv_seq_len, cancelled.
///
/// The fresh table is allocated before the old one is freed: if that
/// allocation fails, the old table stays in place (its blocks are reused from
/// position 0), so `seq_table` never points at freed memory.
pub fn resetKvCache(self: anytype) void {
    if (self.tiered_block_allocator) |*ta| {
        const fresh = ta.allocateSeqTable(self.n_layers) catch |err| {
            std.log.warn("KV cache reset kept the previous block table (tiered allocateSeqTable: {t})", .{err});
            resetInferenceState(&self.kv_seq_len, &self.cancelled);
            return;
        };
        ta.freeSeqTable(&self.seq_table);
        self.seq_table = fresh;
        ta.appendBlock(&self.seq_table) catch |err| {
            std.log.err("KV cache reset failed (tiered appendBlock): {t}", .{err});
            resetInferenceState(&self.kv_seq_len, &self.cancelled);
            return;
        };
    } else {
        const fresh = self.block_allocator.allocateSeqTable(self.n_layers) catch |err| {
            std.log.warn("KV cache reset kept the previous block table (allocateSeqTable: {t})", .{err});
            resetInferenceState(&self.kv_seq_len, &self.cancelled);
            return;
        };
        self.block_allocator.freeSeqTable(&self.seq_table);
        self.seq_table = fresh;
        reservePagedKvBlocks(&self.block_allocator, &self.seq_table, self.max_seq_len) catch |err| {
            std.log.err("KV cache reset failed (reservePagedKvBlocks): {t}", .{err});
            resetInferenceState(&self.kv_seq_len, &self.cancelled);
            return;
        };
    }
    resetInferenceState(&self.kv_seq_len, &self.cancelled);
}

/// Fixed-capacity pointer-keyed cache of f32-converted norm weights.
/// Populated at model init so hot-path lookups never allocate.
pub fn NormCache(comptime max_entries: usize) type {
    return struct {
        const Self = @This();
        entries: [max_entries]NormCacheEntry = undefined,
        len: usize = 0,

        /// Free all cached f32 buffers and reset `len` to 0.
        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            for (self.entries[0..self.len]) |entry| allocator.free(entry.data);
            self.len = 0;
        }

        /// Return cached f32 slice for `key`, or null on miss.
        pub fn find(self: *const Self, key: usize) ?[]const f32 {
            for (self.entries[0..self.len]) |entry| {
                if (entry.key == key) return entry.data;
            }
            return null;
        }

        /// Convert and insert `t` (`n` elements) if absent and non-f32 (or `bake_one` is true).
        /// Init only; returns `NormCacheFull` when capacity is exhausted.
        pub fn cache(
            self: *Self,
            allocator: std.mem.Allocator,
            t: format_mod.TensorInfo,
            n: usize,
            bake_one: bool,
        ) error{ OutOfMemory, NormCacheFull }!void {
            if (t.dtype == .f32 and !bake_one) return;
            const key = @intFromPtr(t.data_ptr);
            if (self.find(key) != null) return;
            if (self.len >= max_entries) return error.NormCacheFull;
            const buf = try allocator.alloc(f32, n);
            quant_ops.dequantToF32(buf, t.data_ptr, t.dtype, n);
            if (bake_one) {
                for (buf) |*v| v.* += 1.0;
            }
            self.entries[self.len] = .{ .key = key, .data = buf };
            self.len += 1;
        }

        /// Return f32 pointer for `t`: raw pointer when `t.dtype == .f32`, else the
        /// cached conversion. Asserts `data.len >= expected` when `n` is non-null.
        /// Panics with `miss_msg` on cache miss.
        pub fn get(
            self: *const Self,
            t: format_mod.TensorInfo,
            n: ?usize,
            comptime miss_msg: []const u8,
        ) [*]const f32 {
            if (t.dtype == .f32) return @ptrCast(@alignCast(t.data_ptr));
            if (self.find(@intFromPtr(t.data_ptr))) |data| {
                if (n) |expected| std.debug.assert(data.len >= expected);
                return data.ptr;
            }
            @panic(miss_msg);
        }

        /// Return f32 pointer for `t`, converting and caching on miss when non-f32
        /// or `bake_one` is true. Checks cache before the zero-copy f32 fast path.
        pub fn getOrInsert(
            self: *Self,
            allocator: std.mem.Allocator,
            t: format_mod.TensorInfo,
            n: usize,
            bake_one: bool,
        ) error{ OutOfMemory, NormCacheFull }![*]const f32 {
            const key = @intFromPtr(t.data_ptr);
            if (self.find(key)) |data| return data.ptr;
            if (t.dtype == .f32 and !bake_one) return @ptrCast(@alignCast(t.data_ptr));
            try self.cache(allocator, t, n, bake_one);
            return self.entries[self.len - 1].data.ptr;
        }

        /// Infallible `getOrInsert` that panics on overflow or OOM.
        pub fn getOrInsertPanic(
            self: *Self,
            allocator: std.mem.Allocator,
            t: format_mod.TensorInfo,
            n: usize,
            bake_one: bool,
        ) [*]const f32 {
            return self.getOrInsert(allocator, t, n, bake_one) catch |err| switch (err) {
                error.NormCacheFull => @panic("normAsF32: norm cache overflow, increase max_norm_entries"),
                error.OutOfMemory => @panic("normAsF32: out of memory converting norm weights"),
            };
        }
    };
}

/// Page-aligned scratch buffers for chunked prefill, shared across models.
/// Allocated with `std.heap.page_allocator` so Metal's `newBufferWithBytesNoCopy`
/// receives page-aligned pointers.
pub const PrefillScratch = struct {
    hidden: []f32 = &.{},
    hidden2: []f32 = &.{},
    q: []f32 = &.{},
    k: []f32 = &.{},
    v: []f32 = &.{},
    attn_out: []f32 = &.{},
    ff_gate: []f32 = &.{},
    ff_up: []f32 = &.{},
    positions: []u32 = &.{},

    /// Allocate all 9 prefill buffers for `cs` tokens with per-model dimensions.
    /// Frees partial allocations on `error.OutOfMemory`.
    pub fn init(
        cs: usize,
        n_embd: usize,
        q_dim: usize,
        kv_dim: usize,
        attn_out_dim: usize,
        ff_dim: usize,
    ) error{OutOfMemory}!PrefillScratch {
        const pa = std.heap.page_allocator;
        var pf: PrefillScratch = .{};
        errdefer pf.deinit();
        pf.hidden = try pa.alloc(f32, cs * n_embd);
        pf.hidden2 = try pa.alloc(f32, cs * n_embd);
        pf.q = try pa.alloc(f32, cs * q_dim);
        pf.k = try pa.alloc(f32, cs * kv_dim);
        pf.v = try pa.alloc(f32, cs * kv_dim);
        pf.attn_out = try pa.alloc(f32, cs * attn_out_dim);
        pf.ff_gate = try pa.alloc(f32, cs * ff_dim);
        pf.ff_up = try pa.alloc(f32, cs * ff_dim);
        pf.positions = try pa.alloc(u32, cs);
        return pf;
    }

    /// Release all non-empty page-aligned prefill buffers and reset fields.
    pub fn deinit(self: *PrefillScratch) void {
        const pa = std.heap.page_allocator;
        inline for (.{
            &self.hidden, &self.hidden2,  &self.q,       &self.k,
            &self.v,      &self.attn_out, &self.ff_gate, &self.ff_up,
        }) |buf| if (buf.len > 0) pa.free(buf.*);
        if (self.positions.len > 0) pa.free(self.positions);
        self.* = .{};
    }
};

/// Inject the next pre-computed visual embedding into `self.hidden` when
/// `token_id` matches `self.image_pad_token_id` (and is non-zero).
/// Always increments `self.visual_token_idx` when `idx < self.n_visual_tokens`.
/// Returns true when an embedding was copied into `self.hidden`.
pub fn injectImageToken(self: anytype, token_id: u32) bool {
    const vis_embd = self.image_embeddings orelse return false;
    if (self.image_pad_token_id == 0 or token_id != self.image_pad_token_id) return false;
    const idx = self.visual_token_idx;
    if (idx >= self.n_visual_tokens) return false;
    const offset = @as(usize, idx) * self.n_embd;
    const end = offset + self.n_embd;
    var copied = false;
    if (end <= vis_embd.len) {
        @memcpy(self.hidden, vis_embd[offset..end]);
        copied = true;
    }
    self.visual_token_idx = idx + 1;
    return copied;
}

/// Default block size (positions per block) for paged KV caches.
pub const paged_kv_block_size: u16 = 256;

/// Flat byte-slice view of one KV cache block's keys and values.
pub const KvBytesView = struct {
    keys: []u8,
    values: []u8,
};

/// Initialize a model's tiered or paged KV cache in place.
/// `self` must have fields: `tiered_cache`, `tiered_block_allocator`,
/// `paged_cache`, `block_allocator`, `seq_table`.
/// Because `BlockAllocator` stores `&self.paged_cache`, any caller that later
/// moves `self` by value must call `self.block_allocator.setCachePtr(&self.paged_cache)`.
pub fn initKvCache(
    self: anytype,
    allocator: std.mem.Allocator,
    n_layers: usize,
    kv_dim: usize,
    max_seq_len: usize,
    tiered_cache: ?*TieredKvCache,
) !void {
    if (tiered_cache) |tc| {
        self.tiered_cache = tc;
        var ta = TieredBlockAllocator.init(tc, allocator);
        self.seq_table = try ta.allocateSeqTable(n_layers);
        errdefer ta.freeSeqTable(&self.seq_table);
        try ta.appendBlock(&self.seq_table);
        self.tiered_block_allocator = ta;
    } else {
        const blocks_per_layer = @divCeil(max_seq_len, paged_kv_block_size);
        const num_blocks = n_layers * blocks_per_layer;
        self.paged_cache = try PagedKvCache.init(allocator, n_layers, kv_dim, num_blocks, paged_kv_block_size);
        errdefer self.paged_cache.deinit();
        self.block_allocator = BlockAllocator.init(&self.paged_cache, allocator);
        self.seq_table = try self.block_allocator.allocateSeqTable(n_layers);
        errdefer self.block_allocator.freeSeqTable(&self.seq_table);
        try reservePagedKvBlocks(&self.block_allocator, &self.seq_table, max_seq_len);
    }
}

/// Free a model's tiered or paged sequence table and paged cache.
pub fn deinitKvCache(self: anytype) void {
    if (self.tiered_block_allocator) |*ta| {
        ta.freeSeqTable(&self.seq_table);
    } else {
        self.block_allocator.freeSeqTable(&self.seq_table);
        self.paged_cache.deinit();
    }
}

/// First KV block for `layer` as f32 key/value slices (empty if unallocated).
pub fn layerKvF32View(self: anytype, layer: usize) KvF32View {
    if (self.seq_table.block_table[layer].len == 0) return .{ .keys = &[_]f32{}, .values = &[_]f32{} };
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

/// First KV block for `layer` as byte slices (empty if unallocated).
pub fn layerKvBytesView(self: anytype, layer: usize) KvBytesView {
    const kv = layerKvF32View(self, layer);
    return .{
        .keys = std.mem.sliceAsBytes(kv.keys),
        .values = std.mem.sliceAsBytes(kv.values),
    };
}

/// Paged view of `layer`'s KV from `first_pos` (a multiple of block size) to
/// `seq_len`, with position stride `layer_kvd` (or the cache's `kv_dim` when null).
/// Errors: a tiered block could not be restored from SSD.
pub fn pagedKvView(
    self: anytype,
    layer: usize,
    first_pos: usize,
    seq_len: usize,
    layer_kvd: ?usize,
) TieredRestoreError!PagedKvView {
    const bs = kvBlockSize(self);
    std.debug.assert(first_pos % bs == 0 and first_pos <= seq_len);
    const table = self.seq_table.block_table[layer][first_pos / bs ..];
    const blocks: []const CacheBlock, const kv_dim = if (self.tiered_cache) |tc|
        .{ try tc.residentBlocks(table), tc.kv_dim }
    else
        .{ self.paged_cache.blocks, self.paged_cache.kv_dim };
    const stride = layer_kvd orelse kv_dim;
    std.debug.assert(stride <= kv_dim);
    return PagedKvView.initView(table, blocks, @intCast(bs), stride, seq_len - first_pos);
}

/// Softmax over all `logits`, pick top-`k` experts, and renormalize selected
/// weights to sum to 1.0 (llama4, qwen35, qwen4exp).
pub fn routeSoftmaxTopKRenorm(
    logits: []f32,
    k: usize,
    out_ids: []usize,
    out_scores: []f32,
) void {
    const max_logit = std.mem.max(f32, logits);
    var sum_e: f32 = 0.0;
    for (logits) |*v| {
        v.* = @exp(v.* - max_logit);
        sum_e += v.*;
    }
    const inv = if (sum_e > 0.0) 1.0 / sum_e else 0.0;
    for (logits) |*v| v.* *= inv;

    math_ops.topKExperts(logits, k, out_ids[0..k], out_scores[0..k]);

    var sel_sum: f32 = 0.0;
    for (out_scores[0..k]) |w| sel_sum += w;
    const inv_sel = if (sel_sum > 0.0) 1.0 / sel_sum else 0.0;
    for (out_scores[0..k]) |*w| w.* *= inv_sel;
}

/// Pick top-`k` experts from `logits`, then softmax over the selected `k`
/// weights only (diffusion_gemma).
pub fn routeTopKSoftmax(
    logits: []const f32,
    k: usize,
    out_ids: []usize,
    out_scores: []f32,
) void {
    math_ops.topKExperts(logits, k, out_ids[0..k], out_scores[0..k]);
    var max_w: f32 = -std.math.inf(f32);
    for (out_scores[0..k]) |w| max_w = @max(max_w, w);
    var w_sum: f32 = 0.0;
    for (out_scores[0..k]) |*w| {
        w.* = @exp(w.* - max_w);
        w_sum += w.*;
    }
    const inv_w = if (w_sum > 0.0) 1.0 / w_sum else 0.0;
    for (out_scores[0..k]) |*w| w.* *= inv_w;
}

/// Ring buffer of captured hidden states for the DFlash2 drafter.
/// Layout: `[capture_slot][position % cap][n_embd]` stored as f16.
pub const CaptureRing = struct {
    ids: []u32 = &.{},
    ring: []f16 = &.{},
    cap: usize = 0,
    count: usize = 0,

    /// Replace capture configuration. `ids` must be sorted ascending, unique,
    /// and strictly less than `max_id_exclusive`. Returns true if capture is active,
    /// false if disabled (`ids.len == 0` or `capacity == 0`).
    pub fn configure(
        self: *CaptureRing,
        allocator: std.mem.Allocator,
        ids: []const u32,
        capacity: usize,
        n_embd: usize,
        max_id_exclusive: u32,
    ) error{ OutOfMemory, InvalidCaptureIds }!bool {
        self.clear(allocator);
        if (ids.len == 0 or capacity == 0) return false;
        for (ids, 0..) |id, i| {
            if (id >= max_id_exclusive or (i > 0 and id <= ids[i - 1])) return error.InvalidCaptureIds;
        }
        const owned = try allocator.dupe(u32, ids);
        errdefer allocator.free(owned);
        const ring = try allocator.alloc(f16, ids.len * capacity * n_embd);
        errdefer allocator.free(ring);
        @memset(ring, 0);
        self.ids = owned;
        self.ring = ring;
        self.cap = capacity;
        self.count = 0;
        return true;
    }

    /// Free owned buffers and reset all fields to empty.
    pub fn clear(self: *CaptureRing, allocator: std.mem.Allocator) void {
        if (self.ids.len > 0) allocator.free(self.ids);
        if (self.ring.len > 0) allocator.free(self.ring);
        self.* = .{};
    }

    /// Ring slot index for capture layer id `id`, or null when not captured.
    pub fn findSlot(self: *const CaptureRing, id: u32) ?usize {
        if (self.ids.len == 0) return null;
        return std.mem.findScalar(u32, self.ids, id);
    }

    /// Absolute position of the oldest retained capture.
    pub fn begin(self: *const CaptureRing, kv_seq_len: usize) usize {
        return kv_seq_len -| self.count;
    }

    /// Slice for capture slot `ci` and absolute position `pos`.
    pub fn slotSlice(self: *const CaptureRing, ci: usize, pos: usize, n_embd: usize) []f16 {
        const slot = pos % self.cap;
        return self.ring[(ci * self.cap + slot) * n_embd ..][0..n_embd];
    }

    /// Copy concatenated captured features for `pos` into `dst` ([n_capture * n_embd] f32).
    pub fn read(self: *const CaptureRing, begin_pos: usize, end_pos: usize, pos: usize, n_embd: usize, dst: []f32) void {
        std.debug.assert(pos >= begin_pos and pos < end_pos);
        for (0..self.ids.len) |ci| {
            const src = self.slotSlice(ci, pos, n_embd);
            for (dst[ci * n_embd ..][0..n_embd], src) |*d, s| d.* = @floatCast(s);
        }
    }
};

// ── Model container ─────────────────────────────────────────────

/// Opaque model container, holds any concrete model type and provides
/// lifecycle and configuration methods without exposing implementation types.
/// Uses `inline else` dispatch for zero-overhead method calls.
pub const ModelStorage = union(enum) {
    gemma4: Gemma4Model,
    diffusion_gemma: DiffusionGemmaModel,
    qwen35: Qwen35Model,
    qwen4exp: Qwen4ExpGgufModel,
    qwen4_exp: Qwen4ExpHfModel,
    deepseek4: Ds4Model,
    llama4: Llama4Model,
    dflash2: DFlash2Model,

    /// Initialize a model from its architecture type.
    /// Returns a ModelStorage union holding the initialized concrete model.
    pub fn initFromArch(arch: Arch, allocator: std.mem.Allocator, fmt: format_mod.Format, be: backend_mod.Backend, ctx_size: u32, kv_type_k: KvQuantType, kv_type_v: KvQuantType, kv_boundary_v: u32, kv_eviction_budget: u32, tiered_cache: ?*TieredKvCache, tp_rank: u32, tp_degree: u32) !ModelStorage {
        // nvfp4_ds_mla packs 512-d MLA records (448 NoPE NVFP4 + 64 RoPE f16).
        // GQA heads would treat the last 64 elems of a concatenated vector as RoPE,
        // so other architectures refuse it at load (use --kv-type q8_0 or f16).
        if ((kv_type_k.cpuSdpaOnly() or kv_type_v.cpuSdpaOnly()) and arch != .deepseek4)
            return error.KvTypeNeedsDeepSeekMla;
        switch (arch) {
            inline .gemma4, .diffusion_gemma, .qwen35, .qwen4exp, .qwen4_exp, .deepseek4, .llama4, .dflash2 => |a| {
                if (comptime !a.isEnabled()) unreachable;
                const M = comptime modelType(a);
                var mdl = try M.init(allocator, fmt, be, ctx_size, kv_type_k, kv_type_v, tiered_cache);
                // Set boundary V protection: first/last N layers use f16 for V
                if (comptime @hasField(M, "kv_boundary_v")) {
                    mdl.kv_boundary_v = kv_boundary_v;
                }
                if (comptime @hasDecl(M, "setEvictionBudget")) {
                    errdefer mdl.deinit();
                    try mdl.setEvictionBudget(kv_eviction_budget);
                }
                if (comptime @hasField(M, "tp_rank")) {
                    mdl.tp_rank = tp_rank;
                    mdl.tp_degree = tp_degree;
                    // Note: attention TP needs per-rank KV caches (not yet implemented).
                    // FFN TP works with the shared KV cache (attention runs TP=1).
                }
                return @unionInit(ModelStorage, @tagName(a), mdl);
            },
        }
    }

    /// Map Arch variant to concrete model type at comptime.
    fn modelType(comptime a: Arch) type {
        return switch (a) {
            .gemma4 => Gemma4Model,
            .diffusion_gemma => DiffusionGemmaModel,
            .qwen35 => Qwen35Model,
            .qwen4exp => Qwen4ExpGgufModel,
            .qwen4_exp => Qwen4ExpHfModel,
            .deepseek4 => Ds4Model,
            .llama4 => Llama4Model,
            .dflash2 => DFlash2Model,
        };
    }

    /// Get the type-erased Model interface for this model.
    pub fn model(self: *ModelStorage) Model {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) == void) unreachable;
                return Model.from(@TypeOf(m.*), m);
            },
        }
    }

    /// Release all resources owned by this model.
    pub fn deinit(self: *ModelStorage) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) m.deinit();
            },
        }
    }

    /// Pre-madvise expert weights for ALL layers before speculative verification.
    /// Warms the page cache so verification forwards hit cached expert pages.
    pub fn prefetchAllLayers(self: *ModelStorage) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasDecl(@TypeOf(m.*), "prefetchAllLayers"))
                        m.prefetchAllLayers();
                }
            },
        }
    }

    /// Set the SSD streaming expert cache and optional activation profiler.
    /// Both are borrowed and must outlive the model. No-op on models without
    /// an `expert_cache` field.
    pub fn setExpertCache(self: *ModelStorage, cache: *@import("../expert_cache.zig").ExpertCache, profile: ?*@import("../expert_profile.zig").ExpertProfile) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasField(@TypeOf(m.*), "expert_cache"))
                        m.expert_cache = cache;
                    if (comptime @hasField(@TypeOf(m.*), "expert_profile"))
                        m.expert_profile = profile;
                }
            },
        }
    }

    /// Set MTP (multi-token prediction) weights from a separate safetensors file.
    pub fn setMtpWeights(self: *ModelStorage, mtp: *MtpWeights) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasField(@TypeOf(m.*), "mtp_weights")) {
                        m.mtp_weights = mtp;
                        m.n_mtp_layers = mtp.n_depths;
                    }
                }
            },
        }
    }

    /// Set the thread pool reference for CPU parallelism.
    pub fn setPool(self: *ModelStorage, pool: ?*ThreadPool) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasField(@TypeOf(m.*), "pool")) m.pool = pool;
                    if (comptime @hasField(@TypeOf(m.*), "cpu")) m.cpu.pool = pool;
                }
            },
        }
    }

    /// Set directional steering for runtime activation editing.
    pub fn setSteering(self: *ModelStorage, steer: *const @import("../steering.zig").DirectionalSteering) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasField(@TypeOf(m.*), "steering"))
                        m.steering = steer
                    else
                        std.log.warn("steering not supported for this model architecture", .{});
                }
            },
        }
    }

    /// Set the TP row-shard scratch buffer for weight column extraction.
    pub fn setTpRowShardBuf(self: *ModelStorage, buf: []u8) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasField(@TypeOf(m.*), "tp_row_shard_buf")) m.tp_row_shard_buf = buf;
                }
            },
        }
    }

    /// Set the network transport for distributed TP all-reduce.
    pub fn setTpTransport(self: *ModelStorage, transport: *Transport) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasField(@TypeOf(m.*), "tp_transport")) m.tp_transport = transport;
                }
            },
        }
    }

    /// Prefault the local expert pages for distributed TP (see Ds4Model).
    /// No-op for models without the capability.
    pub fn prefaultLocalExperts(self: *ModelStorage) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasDecl(@TypeOf(m.*), "prefaultLocalExperts")) m.prefaultLocalExperts();
                }
            },
        }
    }

    /// Send KV cache via transport (disaggregated prefill).
    pub fn sendKvCache(self: *ModelStorage, transport: *Transport) !void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasDecl(@TypeOf(m.*), "sendKvCache")) try m.sendKvCache(transport);
                }
            },
        }
    }

    /// Receive KV cache via transport (disaggregated decode).
    pub fn recvKvCache(self: *ModelStorage, transport: *Transport) !void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasDecl(@TypeOf(m.*), "recvKvCache")) try m.recvKvCache(transport);
                }
            },
        }
    }

    /// Set PP config and transport.
    pub fn setPpConfig(self: *ModelStorage, rank: u32, degree: u32, transport: ?*Transport) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasField(@TypeOf(m.*), "pp_rank")) {
                        m.pp_rank = rank;
                        m.pp_degree = degree;
                        m.pp_transport = transport;
                    }
                }
            },
        }
    }

    /// Fix the block allocator's cache pointer after the struct has been moved.
    pub fn fixBlockAllocator(self: *ModelStorage) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasField(@TypeOf(m.*), "block_allocator")) {
                        m.block_allocator.setCachePtr(&m.paged_cache);
                    }
                }
            },
        }
    }

    /// Set the prefill chunk size for batched prefill.
    pub fn setChunkSize(self: *ModelStorage, size: u32) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasField(@TypeOf(m.*), "chunk_size")) m.chunk_size = size;
                }
            },
        }
    }

    /// Enable megakernel mode for fused single-dispatch forward pass.
    pub fn setMegakernel(self: *ModelStorage, enabled: bool) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasField(@TypeOf(m.*), "megakernel_enabled")) m.megakernel_enabled = enabled;
                }
            },
        }
    }

    /// Set TriAttention calibration data for frequency-domain KV eviction.
    pub fn setTriCalibration(self: *ModelStorage, cals: []const TriCalibration) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasField(@TypeOf(m.*), "tri_calibrations")) {
                        m.tri_calibrations = cals;
                    }
                }
            },
        }
    }

    /// Enable per-layer performance profiling.
    pub fn enableProfiling(self: *ModelStorage) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasField(@TypeOf(m.*), "perf")) m.perf.enabled = true;
                }
            },
        }
    }

    /// Type-erased reader for DFlash2 target-feature captures.
    /// Captured positions span [begin(), end()); readFeatures concatenates the
    /// per-layer hidden states for one absolute position into dst.
    pub const FeatureReader = struct {
        ptr: *anyopaque,
        beginFn: *const fn (*anyopaque) usize,
        endFn: *const fn (*anyopaque) usize,
        readFn: *const fn (*anyopaque, pos: usize, dst: []f32) void,

        /// First captured absolute position.
        pub fn begin(self: FeatureReader) usize {
            return self.beginFn(self.ptr);
        }
        /// One past the last captured absolute position.
        pub fn end(self: FeatureReader) usize {
            return self.endFn(self.ptr);
        }
        /// Write the captured features for `pos` (in [begin, end)) into `dst`.
        pub fn readAt(self: FeatureReader, pos: usize, dst: []f32) void {
            self.readFn(self.ptr, pos, dst);
        }
    };

    /// Pointer to the DFlash2 drafter when this storage holds one and the
    /// arch is compiled in. Null for every other payload (and when
    /// `-Denable-dflash2=false`, in which case the return type is `@TypeOf(null)`
    /// so wasm/tiny builds never form `*void`).
    pub fn dflash2Drafter(self: *ModelStorage) if (build_options.enable_dflash2) ?*DFlash2Model else @TypeOf(null) {
        if (comptime !build_options.enable_dflash2) return null;
        if (self.* != .dflash2) return null;
        return &self.dflash2;
    }

    /// Feature-capture surface for models that implement it (Qwen3.5/3.8
    /// feeding a DFlash2 drafter). Returns null when unsupported.
    pub fn featureReader(self: *ModelStorage) ?FeatureReader {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void and comptime @hasDecl(@TypeOf(m.*), "readFeatures")) {
                    const T = @TypeOf(m.*);
                    return .{
                        .ptr = m,
                        .beginFn = @ptrCast(&struct {
                            fn call(p: *T) usize {
                                return p.captureBegin();
                            }
                        }.call),
                        .endFn = @ptrCast(&struct {
                            fn call(p: *T) usize {
                                return p.captureEnd();
                            }
                        }.call),
                        .readFn = @ptrCast(&struct {
                            fn call(p: *T, pos: usize, dst: []f32) void {
                                p.readFeatures(pos, dst);
                            }
                        }.call),
                    };
                }
            },
        }
        return null;
    }

    /// Enable DFlash2 target-feature capture on models that support it.
    /// Returns error.UnsupportedArch when the model has no capture support.
    pub fn setCaptureLayers(self: *ModelStorage, ids: []const u32, capacity: usize) !void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void and comptime @hasDecl(@TypeOf(m.*), "setCaptureLayers")) {
                    return m.setCaptureLayers(ids, capacity);
                }
            },
        }
        return error.UnsupportedArch;
    }

    /// Print accumulated performance counters.
    pub fn reportPerf(self: *ModelStorage) void {
        switch (self.*) {
            inline else => |*m| {
                if (@TypeOf(m.*) != void) {
                    if (comptime @hasField(@TypeOf(m.*), "perf")) m.perf.report();
                }
            },
        }
    }
};

// ── Concrete model types (internal, access via ModelStorage) ────

const Gemma4Model = if (build_options.enable_gemma4) @import("gemma4.zig").Gemma4Model else void;
const DiffusionGemmaModel = if (build_options.enable_diffusion_gemma) @import("diffusion_gemma.zig").DiffusionGemmaModel else void;
const Qwen35Model = if (build_options.enable_qwen35) @import("qwen35.zig").Qwen35Model else void;
const Qwen4ExpGgufModel = if (build_options.enable_qwen4exp) @import("qwen4exp.zig").Qwen4ExpModel else void;
// Qwen4-Exp SafeTensors runs on the Qwen3.5 implementation: same DeltaNet/MoE
// layer stack, config read from the HF top-level keys. The arch stays separate
// only to keep its own display name.
const Qwen4ExpHfModel = if (build_options.enable_qwen4_exp) blk: {
    if (!build_options.enable_qwen35)
        @compileError("-Denable-qwen4-exp requires -Denable-qwen35: Qwen4-Exp SafeTensors runs on the Qwen3.5 implementation");
    break :blk Qwen35Model;
} else void;
const Ds4Model = if (build_options.enable_deepseek4) @import("deepseek4.zig").Ds4Model else void;
const Llama4Model = if (build_options.enable_llama4) @import("llama4.zig").Llama4Model else void;

// ── Tests ─────────────────────────────────────────────────────────

test "expertWeightStride f32 2x2 layout" {
    // GGUF 3D expert tensor: dims = [n_experts, rows, cols].
    // Per-expert stride = dims[1] * dims[2] elements × sizeof(dtype).
    const t = format_mod.TensorInfo{
        .name = "test",
        .n_dims = 3,
        .dims = .{ 2, 4, 4, 0 }, // 2 experts × 4 rows × 4 cols
        .dtype = .f32,
        .data_ptr = undefined,
    };
    // 4*4 = 16 elements per expert, 4 bytes each = 64 bytes.
    try std.testing.expectEqual(@as(usize, 64), expertWeightStride(t));
}

test "expertWeightStride q4_k quantized" {
    // Q4_K: super-block = 256 elems, 144 bytes per super-block.
    // dims = [8 experts, 256 rows, 512 cols], elems = 256×512 = 131072
    // nsb = 131072/256 = 512, stride = 512 × 144 = 73728
    const t = format_mod.TensorInfo{
        .name = "blk.0.ffn_gate_exps.weight",
        .n_dims = 3,
        .dims = .{ 8, 256, 512, 0 },
        .dtype = .q4_k,
        .data_ptr = undefined,
    };
    try std.testing.expectEqual(@as(usize, 73728), expertWeightStride(t));
}

test "expertWeightStride q8_0 quantized" {
    // Q8_0: block = 32 elems, 34 bytes per block.
    // dims = [4, 128, 256], elems = 128×256 = 32768
    // nb = 32768/32 = 1024, stride = 1024 × 34 = 34816
    const t = format_mod.TensorInfo{
        .name = "blk.0.ffn_up_exps.weight",
        .n_dims = 3,
        .dims = .{ 4, 128, 256, 0 },
        .dtype = .q8_0,
        .data_ptr = undefined,
    };
    try std.testing.expectEqual(@as(usize, 34816), expertWeightStride(t));
}

test "expertWeightStride f16" {
    // F16: 2 bytes per element. dims = [16, 64, 128], elems = 64×128 = 8192
    // stride = 8192 × 2 = 16384
    const t = format_mod.TensorInfo{
        .name = "test",
        .n_dims = 3,
        .dims = .{ 16, 64, 128, 0 },
        .dtype = .f16,
        .data_ptr = undefined,
    };
    try std.testing.expectEqual(@as(usize, 16384), expertWeightStride(t));
}

test "expertWeightStride nvfp4 compressed-tensors" {
    // NVFP4: dims = [rows, cols_packed, n_experts], stride = rows × cols_packed.
    // Unlike GGUF, compressed-tensors NVFP4 uses raw byte layout.
    const t = format_mod.TensorInfo{
        .name = "blk.0.ffn_gate_exps.weight",
        .n_dims = 3,
        .dims = .{ 128, 64, 4, 0 }, // 128 rows × 64 packed cols × 4 experts
        .dtype = .nvfp4,
        .data_ptr = undefined,
    };
    try std.testing.expectEqual(@as(usize, 8192), expertWeightStride(t));
}

test "expertWeightStride 4D tensor uses inner dims" {
    // 4D: dims = [batch, n_experts, rows, cols]. Only dims[1]×dims[2] used.
    // This tests the n_dims >= 3 path still uses dims[1] and dims[2].
    const t = format_mod.TensorInfo{
        .name = "test",
        .n_dims = 4,
        .dims = .{ 2, 8, 32, 64 },
        .dtype = .f32,
        .data_ptr = undefined,
    };
    // weightBytes(.f32, 1, 8*32) = 8*32*4 = 1024
    try std.testing.expectEqual(@as(usize, 1024), expertWeightStride(t));
}

// ── expertStride tests ───────────────────────────────────────────

test "expertStride mlx_q U32 packed" {
    // MLX: dims = [n_experts, rows, words_per_row] as U32.
    // Stride = rows × words_per_row × sizeof(u32).
    const t = format_mod.TensorInfo{
        .name = "blk.0.ffn_gate_exps.weight",
        .n_dims = 3,
        .dims = .{ 8, 256, 32, 0 }, // 8 experts × 256 rows × 32 u32 words
        .dtype = .mlx_q,
        .data_ptr = undefined,
    };
    // 256 × 32 × 4 = 32768
    try std.testing.expectEqual(@as(usize, 32768), expertStride(t));
}

test "expertStride non-mlx delegates to expertWeightStride" {
    // For non-MLX dtypes, expertStride should return same as expertWeightStride.
    const t = format_mod.TensorInfo{
        .name = "test",
        .n_dims = 3,
        .dims = .{ 2, 4, 4, 0 },
        .dtype = .f32,
        .data_ptr = undefined,
    };
    try std.testing.expectEqual(expertWeightStride(t), expertStride(t));
}

test "expertStride nvfp4 delegates to expertWeightStride" {
    const t = format_mod.TensorInfo{
        .name = "test",
        .n_dims = 3,
        .dims = .{ 128, 64, 4, 0 },
        .dtype = .nvfp4,
        .data_ptr = undefined,
    };
    try std.testing.expectEqual(expertWeightStride(t), expertStride(t));
}

// ── resetInferenceState tests ────────────────────────────────────

test "resetInferenceState clears position and cancel flag" {
    var kv_seq_len: usize = 42;
    var cancelled: std.atomic.Value(bool) = .init(true);
    resetInferenceState(&kv_seq_len, &cancelled);
    try std.testing.expectEqual(@as(usize, 0), kv_seq_len);
    try std.testing.expectEqual(false, cancelled.load(.acquire));
}

test "resetInferenceState idempotent on already-cleared state" {
    var kv_seq_len: usize = 0;
    var cancelled: std.atomic.Value(bool) = .init(false);
    resetInferenceState(&kv_seq_len, &cancelled);
    try std.testing.expectEqual(@as(usize, 0), kv_seq_len);
    try std.testing.expectEqual(false, cancelled.load(.acquire));
}

// ── signalCancel tests ───────────────────────────────────────────

test "signalCancel sets flag" {
    var cancelled: std.atomic.Value(bool) = .init(false);
    signalCancel(&cancelled);
    try std.testing.expectEqual(true, cancelled.load(.acquire));
}

test "signalCancel is idempotent" {
    var cancelled: std.atomic.Value(bool) = .init(true);
    signalCancel(&cancelled);
    try std.testing.expectEqual(true, cancelled.load(.acquire));
}

// ── findMlxCompanion tests (with mock Format) ────────────────────

/// Mock format that returns configurable tensors by name.
/// Implements the Format vtable for testing companion tensor lookup.
/// Public so model implementation tests (e.g. qwen35.zig) can reuse it.
pub const MockFormat = struct {
    tensors: []const NamedTensor,
    meta_bits: ?u32 = null,
    meta_u32: []const MetaU32 = &.{},
    meta_str: []const MetaStr = &.{},
    vocab: ?[]const []const u8 = null,

    pub const NamedTensor = struct { name: []const u8, info: format_mod.TensorInfo };
    pub const MetaU32 = struct { key: []const u8, value: u32 };
    pub const MetaStr = struct { key: []const u8, value: []const u8 };

    fn getTensorFn(self_ptr: *anyopaque, name: []const u8) ?format_mod.TensorInfo {
        const self: *MockFormat = @ptrCast(@alignCast(self_ptr));
        for (self.tensors) |entry| {
            if (std.mem.eql(u8, entry.name, name)) return entry.info;
        }
        return null;
    }

    fn getMetaU32Fn(self_ptr: *anyopaque, key: []const u8) ?u32 {
        const self: *MockFormat = @ptrCast(@alignCast(self_ptr));
        if (std.mem.eql(u8, key, "bits")) return self.meta_bits;
        for (self.meta_u32) |entry| {
            if (std.mem.eql(u8, entry.key, key)) return entry.value;
        }
        return null;
    }

    fn getMetaStrFn(self_ptr: *anyopaque, key: []const u8) ?[]const u8 {
        const self: *MockFormat = @ptrCast(@alignCast(self_ptr));
        for (self.meta_str) |entry| {
            if (std.mem.eql(u8, entry.key, key)) return entry.value;
        }
        return null;
    }
    fn nullF32Fn(_: *anyopaque, _: []const u8) ?f32 {
        return null;
    }
    fn nullU32ArrayFn(_: *anyopaque, _: []const u8) ?[]const u32 {
        return null;
    }
    fn getVocabFn(self_ptr: *anyopaque) ?[]const []const u8 {
        const self: *MockFormat = @ptrCast(@alignCast(self_ptr));
        return self.vocab;
    }
    fn nullMergesFn(_: *anyopaque) ?[]const []const u8 {
        return null;
    }

    const vtable = format_mod.Format.VTable{
        .get_tensor = @ptrCast(&getTensorFn),
        .get_meta_str = @ptrCast(&getMetaStrFn),
        .get_meta_u32 = @ptrCast(&getMetaU32Fn),
        .get_meta_f32 = @ptrCast(&nullF32Fn),
        .get_meta_u32_array = @ptrCast(&nullU32ArrayFn),
        .get_vocab = @ptrCast(&getVocabFn),
        .get_merges = @ptrCast(&nullMergesFn),
        .release_repacked = @ptrCast(&struct {
            fn f(_: *anyopaque) void {}
        }.f),
        .free_repacked_tensor = @ptrCast(&struct {
            fn f(_: *anyopaque, _: [*]const u8) void {}
        }.f),
    };

    pub fn format(self: *MockFormat) format_mod.Format {
        return .{ .ptr = self, .vtable = &vtable };
    }
};

/// Seeded f32 weights for a tiny dense transformer under GGUF tensor names,
/// served through `MockFormat`. Model tests build a real model on the CPU
/// backend from it. The caller supplies the architecture metadata, which
/// must outlive the format. Pinned: initialize in place.
pub const SyntheticDense = struct {
    pub const embd: usize = 8;
    pub const n_head: usize = 2;
    pub const n_head_kv: usize = 1;
    pub const head_dim: usize = 4;
    pub const n_ff: usize = 8;
    pub const vocab_size: usize = 16;
    pub const n_layers: usize = 2;
    const tensors_per_layer: usize = 9;
    const n_tensors: usize = 3 + tensors_per_layer * n_layers;
    const weight_seed: u64 = 0x11a4;
    /// Half-width of the uniform weight range, small enough to keep
    /// activations bounded across layers.
    const weight_scale: f32 = 0.25;

    const Spec = struct { name: []const u8, rows: usize, cols: usize, is_norm: bool = false };

    const specs: [n_tensors]Spec = blk: {
        var s: [n_tensors]Spec = undefined;
        s[0] = .{ .name = "token_embd.weight", .rows = vocab_size, .cols = embd };
        s[1] = .{ .name = "output_norm.weight", .rows = 1, .cols = embd, .is_norm = true };
        s[2] = .{ .name = "output.weight", .rows = vocab_size, .cols = embd };
        for (0..n_layers) |li| {
            const b = 3 + li * tensors_per_layer;
            const p = std.fmt.comptimePrint("blk.{d}.", .{li});
            s[b + 0] = .{ .name = p ++ "attn_norm.weight", .rows = 1, .cols = embd, .is_norm = true };
            s[b + 1] = .{ .name = p ++ "attn_q.weight", .rows = n_head * head_dim, .cols = embd };
            s[b + 2] = .{ .name = p ++ "attn_k.weight", .rows = n_head_kv * head_dim, .cols = embd };
            s[b + 3] = .{ .name = p ++ "attn_v.weight", .rows = n_head_kv * head_dim, .cols = embd };
            s[b + 4] = .{ .name = p ++ "attn_output.weight", .rows = embd, .cols = n_head * head_dim };
            s[b + 5] = .{ .name = p ++ "ffn_norm.weight", .rows = 1, .cols = embd, .is_norm = true };
            s[b + 6] = .{ .name = p ++ "ffn_gate.weight", .rows = n_ff, .cols = embd };
            s[b + 7] = .{ .name = p ++ "ffn_up.weight", .rows = n_ff, .cols = embd };
            s[b + 8] = .{ .name = p ++ "ffn_down.weight", .rows = embd, .cols = n_ff };
        }
        break :blk s;
    };

    const weight_count: usize = blk: {
        var n: usize = 0;
        for (specs) |spec| n += spec.rows * spec.cols;
        break :blk n;
    };

    weights: [weight_count]f32,
    tensors: [n_tensors]MockFormat.NamedTensor,
    vocab: [vocab_size][]const u8,
    mock: MockFormat,

    pub fn init(self: *SyntheticDense, meta_u32: []const MockFormat.MetaU32) void {
        var prng = std.Random.DefaultPrng.init(weight_seed);
        const rand = prng.random();
        var off: usize = 0;
        for (specs, 0..) |spec, i| {
            const w = self.weights[off..][0 .. spec.rows * spec.cols];
            for (w) |*x| x.* = if (spec.is_norm) 1.0 else (rand.float(f32) * 2 - 1) * weight_scale;
            self.tensors[i] = .{ .name = spec.name, .info = .{
                .name = spec.name,
                .n_dims = 2,
                .dims = .{ spec.cols, spec.rows, 0, 0 },
                .dtype = .f32,
                .data_ptr = @ptrCast(w.ptr),
            } };
            off += w.len;
        }
        for (&self.vocab) |*v| v.* = "t";
        self.mock = .{ .tensors = &self.tensors, .meta_u32 = meta_u32, .vocab = &self.vocab };
    }

    pub fn format(self: *SyntheticDense) format_mod.Format {
        return self.mock.format();
    }

    /// Deterministic token ids below `vocab_size`.
    pub fn tokens(comptime n: usize) [n]u32 {
        var out: [n]u32 = undefined;
        for (&out, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % vocab_size);
        return out;
    }

    /// Element-wise logits comparison at the tolerance float reordering
    /// between batched and sequential paths needs.
    pub fn expectLogitsClose(expected: []const f32, actual: []const f32) !void {
        try std.testing.expectEqual(expected.len, actual.len);
        for (expected, actual) |x, y| try std.testing.expectApproxEqAbs(x, y, 1e-3);
    }
};

// ── MockModel for vtable dispatch tests ─────────────────────────

/// Minimal mock model that satisfies the Model.from() comptime requirements.
/// Used to test vtable dispatch without requiring a real backend or format.
/// Mock that reports a configurable KV sequence count, so the scheduler can
/// be tested against both a single-sequence model and a multi-slot one
/// without constructing either for real.
pub const SchedulerSlotMock = struct {
    slots: u32 = 1,
    selected: u32 = 0,
    eos_token_id: u32 = 0,
    vocab_size: u32 = 1,
    n_layers: u32 = 1,
    n_embd: u32 = 1,
    n_head: u32 = 1,
    n_head_kv: u32 = 1,
    kv_seq_len: usize = 0,
    logits_buf: []f32 = &.{},
    cancelled: std.atomic.Value(bool) = .init(false),
    be: struct {
        pub fn setThreadContext(_: *@This()) void {}
    } = .{},

    pub fn kvSlotCount(self: *const SchedulerSlotMock) u32 {
        return self.slots;
    }
    pub fn selectKvSlot(self: *SchedulerSlotMock, slot: u32) bool {
        if (slot >= self.slots) return false;
        self.selected = slot;
        return true;
    }
    pub fn forward(_: *SchedulerSlotMock, _: u32) ForwardError!u32 {
        return 0;
    }
    pub fn prefill(_: *SchedulerSlotMock, _: []const u32) ForwardError!u32 {
        return 0;
    }
    pub fn resetCache(_: *SchedulerSlotMock) void {}
    pub fn cancel(_: *SchedulerSlotMock) void {}
    pub fn getBlockTable(_: *SchedulerSlotMock) []const u32 {
        return &.{};
    }
};

const MockModel = struct {
    eos_token_id: u32 = 42,
    vocab_size: u32 = 1000,
    n_layers: u32 = 8,
    n_embd: u32 = 256,
    n_head: u32 = 4,
    n_head_kv: u32 = 2,
    kv_seq_len: usize = 10,
    logits_buf: []f32 = &.{},
    cancelled: std.atomic.Value(bool) = .init(false),
    be: MockBackend = .{},
    layer_skip_start: u32 = 0,
    layer_skip_end: u32 = 0,
    image_embeddings: ?[]const f32 = null,
    n_visual_tokens: u32 = 0,
    image_pad_token_id: u32 = 0,
    visual_token_idx: u32 = 0,
    cache_reset_count: u32 = 0,
    ssm_restore_count: u32 = 0,
    mtp_reset_count: u32 = 0,

    const MockBackend = struct {
        thread_context_count: u32 = 0,
        pub fn setThreadContext(self: *MockBackend) void {
            self.thread_context_count += 1;
        }
    };

    fn forward(_: *MockModel, _: u32) ForwardError!u32 {
        return 7;
    }
    fn prefill(_: *MockModel, _: []const u32) ForwardError!u32 {
        return 7;
    }
    fn resetCache(self: *MockModel) void {
        self.cache_reset_count += 1;
    }
    fn cancel(self: *MockModel) void {
        signalCancel(&self.cancelled);
    }
    fn getBlockTable(_: *MockModel) []const u32 {
        return &.{};
    }
    pub fn restoreSsmState(self: *MockModel, _: []const u8) void {
        self.ssm_restore_count += 1;
    }
    pub fn resetMtpCache(self: *MockModel) void {
        self.mtp_reset_count += 1;
    }
};

/// Mock model variant that implements the optional KV prefix transfer methods
/// (mirrors Gemma4; only models with these get 200s from /v1/kv_cache).
const MockKvTransferModel = struct {
    eos_token_id: u32 = 42,
    vocab_size: u32 = 1000,
    n_layers: u32 = 8,
    n_embd: u32 = 256,
    n_head: u32 = 4,
    n_head_kv: u32 = 2,
    kv_seq_len: usize = 10,
    logits_buf: []f32 = &.{},
    cancelled: std.atomic.Value(bool) = .init(false),
    be: MockModel.MockBackend = .{},
    exported_n_tokens: usize = 0,

    fn forward(_: *MockKvTransferModel, _: u32) ForwardError!u32 {
        return 7;
    }
    fn prefill(_: *MockKvTransferModel, _: []const u32) ForwardError!u32 {
        return 7;
    }
    fn resetCache(_: *MockKvTransferModel) void {}
    fn cancel(self: *MockKvTransferModel) void {
        signalCancel(&self.cancelled);
    }
    fn getBlockTable(_: *MockKvTransferModel) []const u32 {
        return &.{};
    }
    pub fn exportKvPrefix(_: *MockKvTransferModel, dst: []u8, n_tokens: usize) usize {
        const bytes = @min(dst.len, n_tokens * @sizeOf(f32));
        @memset(dst[0..bytes], 0);
        return bytes;
    }
    pub fn importKvPrefix(self: *MockKvTransferModel, _: []const u8, n_tokens: usize) bool {
        self.exported_n_tokens = n_tokens;
        return true;
    }
};

test "Model.from and vtable dispatch, eosId" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    try std.testing.expectEqual(@as(u32, 42), m.eosId());
}

test "Model.from and vtable dispatch, vocabSize" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    try std.testing.expectEqual(@as(u32, 1000), m.vocabSize());
}

test "Model.from and vtable dispatch, nLayers" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    try std.testing.expectEqual(@as(u32, 8), m.nLayers());
}

test "Model.from and vtable dispatch, nEmbd" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    try std.testing.expectEqual(@as(u32, 256), m.nEmbd());
}

test "Model.from and vtable dispatch, nHead" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    try std.testing.expectEqual(@as(u32, 4), m.nHead());
}

test "Model.from and vtable dispatch, nHeadKv" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    try std.testing.expectEqual(@as(u32, 2), m.nHeadKv());
}

test "Model.from and vtable dispatch, kvSeqLen and setKvSeqLen" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    try std.testing.expectEqual(@as(usize, 10), m.kvSeqLen());
    m.setKvSeqLen(5);
    try std.testing.expectEqual(@as(usize, 5), m.kvSeqLen());
}

test "Model.from and vtable dispatch, getLogits empty" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    try std.testing.expectEqual(@as(usize, 0), m.getLogits().len);
}

test "Model.from and vtable dispatch, getLogits with buffer" {
    var logits = [_]f32{ 1.0, 2.0, 3.0 };
    var mock = MockModel{ .logits_buf = &logits };
    const m = Model.from(MockModel, &mock);
    try std.testing.expectEqual(@as(usize, 3), m.getLogits().len);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), m.getLogits()[1], 1e-6);
}

test "Model.from and vtable dispatch, forward" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    const result = try m.forward(0);
    try std.testing.expectEqual(@as(u32, 7), result);
}

test "Model.from and vtable dispatch, prefill" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    const ids = [_]u32{ 1, 2, 3 };
    const result = try m.prefill(&ids);
    try std.testing.expectEqual(@as(u32, 7), result);
}

test "Model.from and vtable dispatch, resetCache" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    m.resetCache();
    try std.testing.expectEqual(@as(u32, 1), mock.cache_reset_count);
}

test "Model.from and vtable dispatch, cancel" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    m.cancel();
    try std.testing.expectEqual(true, mock.cancelled.load(.acquire));
}

test "Model.from and vtable dispatch, setThreadContext" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    m.setThreadContext();
    try std.testing.expectEqual(@as(u32, 1), mock.be.thread_context_count);
}

test "Model.from and vtable dispatch, getBlockTable" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    try std.testing.expectEqual(@as(usize, 0), m.getBlockTable().len);
}

test "Model.from and vtable dispatch, kv transfer capability probes" {
    // MockModel omits exportKvPrefix/importKvPrefix: both probes must report
    // unsupported (export returns 0, import returns false) so the HTTP layer
    // can return 501 instead of a misleading 400.
    var bare = MockModel{};
    const m_bare = Model.from(MockModel, &bare);
    try std.testing.expectEqual(@as(usize, 0), m_bare.exportKvPrefix(&.{}, 1));
    try std.testing.expect(!m_bare.importKvPrefix(&.{}, 1));

    // Variant implementing the methods: dispatch reaches them.
    var full = MockKvTransferModel{};
    const m_full = Model.from(MockKvTransferModel, &full);
    var dst: [8]u8 = undefined;
    try std.testing.expectEqual(@as(usize, 8), m_full.exportKvPrefix(&dst, 2));
    try std.testing.expect(m_full.importKvPrefix(&dst, 3));
    try std.testing.expectEqual(@as(usize, 3), full.exported_n_tokens);
}

test "Model.from and vtable dispatch, setLayerSkip" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    m.setLayerSkip(2, 6);
    try std.testing.expectEqual(@as(u32, 2), mock.layer_skip_start);
    try std.testing.expectEqual(@as(u32, 6), mock.layer_skip_end);
}

test "Model.from and vtable dispatch, setImageEmbeddings" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    var embd = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    m.setImageEmbeddings(&embd, 2, 99);
    try std.testing.expectEqual(@as(u32, 2), mock.n_visual_tokens);
    try std.testing.expectEqual(@as(u32, 99), mock.image_pad_token_id);
    try std.testing.expectEqual(@as(u32, 0), mock.visual_token_idx);
    // Clear
    m.setImageEmbeddings(null, 0, 0);
    try std.testing.expect(mock.image_embeddings == null);
}

test "Model.from and vtable dispatch, forwardTree returns MissingTensor for mock" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    // MockModel has no forwardTree → vtable returns error.MissingTensor
    try std.testing.expectError(error.MissingTensor, m.forwardTree(&.{}, &.{}, @ptrFromInt(0x1000), 0));
}

test "Model.from and vtable dispatch, forwardCanvas returns MissingTensor for mock" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    var logits: [1]f32 = .{0};
    try std.testing.expectError(error.MissingTensor, m.forwardCanvas(&.{1}, &logits));
}

test "Model.from and vtable dispatch, treeLogits returns 0 for mock" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    // MockModel has no treeLogits → vtable returns 0
    try std.testing.expectEqual(@as(u32, 0), m.treeLogits(0));
}

test "Model.from and vtable dispatch, attention-only model reports no SSM state" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    var buf: [8]u8 = @splat(0);
    try std.testing.expectEqual(@as(usize, 0), m.ssmStateBytes());
    try std.testing.expectEqual(@as(usize, 0), m.saveSsmState(&buf));
}

test "Model.from and vtable dispatch, restoreSsmState no-op for mock" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    m.restoreSsmState(&[_]u8{ 1, 2, 3 });
    try std.testing.expectEqual(@as(u32, 1), mock.ssm_restore_count);
}

test "Model.from and vtable dispatch, getMtpDepth returns 0 for mock" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    try std.testing.expectEqual(@as(u32, 0), m.getMtpDepth());
}

test "Model.from and vtable dispatch, getMtpLogits returns empty for mock" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    try std.testing.expectEqual(@as(usize, 0), m.getMtpLogits().len);
}

test "Model.from and vtable dispatch, resetMtpCache no-op for mock" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    m.resetMtpCache();
    try std.testing.expectEqual(@as(u32, 1), mock.mtp_reset_count);
}

test "Model.from and vtable dispatch, mtpForward returns MissingTensor for mock" {
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    try std.testing.expectError(error.MissingTensor, m.mtpForward(0, 0));
}

// ── mlxGemv tests ───────────────────────────────────────────────

test "mlxGemv returns false for non-mlx tensor" {
    var cpu = @import("../backend/backend.zig").CpuBackend{};
    var mock = MockFormat{ .tensors = &.{} };
    const t = format_mod.TensorInfo{
        .name = "blk.0.attn_q.weight",
        .n_dims = 2,
        .dims = .{ 4, 4, 0, 0 },
        .dtype = .f32,
        .data_ptr = undefined,
    };
    var y: [4]f32 = undefined;
    var x = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const handled = mlxGemv(.{ .cpu = &cpu }, mock.format(), &x, t, &y, 4, 4);
    try std.testing.expect(!handled);
}

test "mlxGemv returns false for name without .weight" {
    var cpu = @import("../backend/backend.zig").CpuBackend{};
    var mock = MockFormat{ .tensors = &.{} };
    const t = format_mod.TensorInfo{
        .name = "blk.0.attn_q.bias",
        .n_dims = 2,
        .dims = .{ 4, 4, 0, 0 },
        .dtype = .mlx_q,
        .data_ptr = undefined,
    };
    var y: [4]f32 = undefined;
    var x = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const handled = mlxGemv(.{ .cpu = &cpu }, mock.format(), &x, t, &y, 4, 4);
    try std.testing.expect(!handled);
}

test "findMlxCompanion returns null for non-mlx tensor" {
    var mock = MockFormat{ .tensors = &.{} };
    const t = format_mod.TensorInfo{
        .name = "blk.0.attn_q.weight",
        .n_dims = 2,
        .dims = .{ 1024, 1024, 0, 0 },
        .dtype = .q4_k,
        .data_ptr = undefined,
    };
    try std.testing.expect(findMlxCompanion(mock.format(), t, 1024) == null);
}

test "findMlxCompanion returns null for name without .weight suffix" {
    var mock = MockFormat{ .tensors = &.{} };
    const t = format_mod.TensorInfo{
        .name = "blk.0.attn_q.bias",
        .n_dims = 2,
        .dims = .{ 1024, 32, 0, 0 },
        .dtype = .mlx_q,
        .data_ptr = undefined,
    };
    try std.testing.expect(findMlxCompanion(mock.format(), t, 1024) == null);
}

test "findMlxCompanion returns null when scales tensor is missing" {
    var mock = MockFormat{ .tensors = &.{} };
    const t = format_mod.TensorInfo{
        .name = "blk.0.attn_q.weight",
        .n_dims = 2,
        .dims = .{ 1024, 128, 0, 0 },
        .dtype = .mlx_q,
        .data_ptr = undefined,
    };
    try std.testing.expect(findMlxCompanion(mock.format(), t, 1024) == null);
}

test "findMlxCompanion returns null for MXFP4 (scales dtype .unknown)" {
    // MXFP4 scales use .unknown dtype (U8 E8M0), should not be treated as MLX affine.
    var dummy: u8 = 0;
    var tensors = [_]MockFormat.NamedTensor{
        .{ .name = "blk.0.attn_q.scales", .info = .{
            .name = "blk.0.attn_q.scales",
            .n_dims = 2,
            .dims = .{ 1024, 32, 0, 0 },
            .dtype = .unknown,
            .data_ptr = @ptrCast(&dummy),
        } },
    };
    var mock = MockFormat{ .tensors = &tensors };
    const t = format_mod.TensorInfo{
        .name = "blk.0.attn_q.weight",
        .n_dims = 2,
        .dims = .{ 1024, 128, 0, 0 },
        .dtype = .mlx_q,
        .data_ptr = undefined,
    };
    try std.testing.expect(findMlxCompanion(mock.format(), t, 1024) == null);
}

test "findMlxCompanion returns null when biases tensor is missing" {
    var dummy: u8 = 0;
    var tensors = [_]MockFormat.NamedTensor{
        .{ .name = "blk.0.attn_q.scales", .info = .{
            .name = "blk.0.attn_q.scales",
            .n_dims = 2,
            .dims = .{ 32, 1024, 0, 0 },
            .dtype = .bf16,
            .data_ptr = @ptrCast(&dummy),
        } },
        // no biases tensor
    };
    var mock = MockFormat{ .tensors = &tensors };
    const t = format_mod.TensorInfo{
        .name = "blk.0.attn_q.weight",
        .n_dims = 2,
        .dims = .{ 1024, 128, 0, 0 },
        .dtype = .mlx_q,
        .data_ptr = undefined,
    };
    try std.testing.expect(findMlxCompanion(mock.format(), t, 1024) == null);
}

test "findMlxCompanion 4-bit: bits computed from dims" {
    // 4-bit MLX: k=1024, words_per_row = 1024*4/32 = 128
    // bits = 128 * 32 / 1024 = 4
    var scales_data: u8 = 0;
    var biases_data: u8 = 0;
    var tensors = [_]MockFormat.NamedTensor{
        .{ .name = "blk.0.attn_q.scales", .info = .{
            .name = "blk.0.attn_q.scales",
            .n_dims = 2,
            .dims = .{ 32, 1024, 0, 0 },
            .dtype = .bf16,
            .data_ptr = @ptrCast(&scales_data),
        } },
        .{ .name = "blk.0.attn_q.biases", .info = .{
            .name = "blk.0.attn_q.biases",
            .n_dims = 2,
            .dims = .{ 32, 1024, 0, 0 },
            .dtype = .bf16,
            .data_ptr = @ptrCast(&biases_data),
        } },
    };
    var mock = MockFormat{ .tensors = &tensors };
    const t = format_mod.TensorInfo{
        .name = "blk.0.attn_q.weight",
        .n_dims = 2,
        .dims = .{ 1024, 128, 0, 0 }, // 128 u32 words per row
        .dtype = .mlx_q,
        .data_ptr = undefined,
    };
    const companion = findMlxCompanion(mock.format(), t, 1024).?;
    try std.testing.expectEqual(@as(u32, 4), companion.bits);
    try std.testing.expectEqual(@as([*]const u8, @ptrCast(&scales_data)), companion.scales);
    try std.testing.expectEqual(@as([*]const u8, @ptrCast(&biases_data)), companion.biases);
}

test "findMlxCompanion 8-bit: bits computed from dims" {
    // 8-bit MLX: k=1024, words_per_row = 1024*8/32 = 256
    // bits = 256 * 32 / 1024 = 8
    var scales_data: u8 = 0;
    var biases_data: u8 = 0;
    var tensors = [_]MockFormat.NamedTensor{
        .{ .name = "blk.0.ffn_gate.scales", .info = .{
            .name = "blk.0.ffn_gate.scales",
            .n_dims = 2,
            .dims = .{ 32, 1024, 0, 0 },
            .dtype = .bf16,
            .data_ptr = @ptrCast(&scales_data),
        } },
        .{ .name = "blk.0.ffn_gate.biases", .info = .{
            .name = "blk.0.ffn_gate.biases",
            .n_dims = 2,
            .dims = .{ 32, 1024, 0, 0 },
            .dtype = .bf16,
            .data_ptr = @ptrCast(&biases_data),
        } },
    };
    var mock = MockFormat{ .tensors = &tensors };
    const t = format_mod.TensorInfo{
        .name = "blk.0.ffn_gate.weight",
        .n_dims = 2,
        .dims = .{ 1024, 256, 0, 0 }, // 256 u32 words per row
        .dtype = .mlx_q,
        .data_ptr = undefined,
    };
    const companion = findMlxCompanion(mock.format(), t, 1024).?;
    try std.testing.expectEqual(@as(u32, 8), companion.bits);
}

test "findMlxCompanion 2-bit: bits computed from dims" {
    // 2-bit MLX: k=1024, words_per_row = 1024*2/32 = 64
    // bits = 64 * 32 / 1024 = 2
    var scales_data: u8 = 0;
    var biases_data: u8 = 0;
    var tensors = [_]MockFormat.NamedTensor{
        .{ .name = "blk.0.attn_v.scales", .info = .{
            .name = "blk.0.attn_v.scales",
            .n_dims = 2,
            .dims = .{ 32, 1024, 0, 0 },
            .dtype = .bf16,
            .data_ptr = @ptrCast(&scales_data),
        } },
        .{ .name = "blk.0.attn_v.biases", .info = .{
            .name = "blk.0.attn_v.biases",
            .n_dims = 2,
            .dims = .{ 32, 1024, 0, 0 },
            .dtype = .bf16,
            .data_ptr = @ptrCast(&biases_data),
        } },
    };
    var mock = MockFormat{ .tensors = &tensors };
    const t = format_mod.TensorInfo{
        .name = "blk.0.attn_v.weight",
        .n_dims = 2,
        .dims = .{ 1024, 64, 0, 0 }, // 64 u32 words per row
        .dtype = .mlx_q,
        .data_ptr = undefined,
    };
    const companion = findMlxCompanion(mock.format(), t, 1024).?;
    try std.testing.expectEqual(@as(u32, 2), companion.bits);
}

test "findMlxCompanion falls back to metadata bits when k=0" {
    // When k=0 (can't compute from dims), should use format metadata "bits" key.
    var scales_data: u8 = 0;
    var biases_data: u8 = 0;
    var tensors = [_]MockFormat.NamedTensor{
        .{ .name = "blk.0.attn_q.scales", .info = .{
            .name = "blk.0.attn_q.scales",
            .n_dims = 2,
            .dims = .{ 32, 1024, 0, 0 },
            .dtype = .bf16,
            .data_ptr = @ptrCast(&scales_data),
        } },
        .{ .name = "blk.0.attn_q.biases", .info = .{
            .name = "blk.0.attn_q.biases",
            .n_dims = 2,
            .dims = .{ 32, 1024, 0, 0 },
            .dtype = .bf16,
            .data_ptr = @ptrCast(&biases_data),
        } },
    };
    var mock = MockFormat{ .tensors = &tensors, .meta_bits = 6 };
    const t = format_mod.TensorInfo{
        .name = "blk.0.attn_q.weight",
        .n_dims = 2,
        .dims = .{ 1024, 128, 0, 0 },
        .dtype = .mlx_q,
        .data_ptr = undefined,
    };
    const companion = findMlxCompanion(mock.format(), t, 0).?;
    try std.testing.expectEqual(@as(u32, 6), companion.bits);
}

test "findMlxCompanion defaults to 4-bit when no metadata" {
    // When k=0 and no "bits" metadata, should default to default_mlx_bits (4).
    var scales_data: u8 = 0;
    var biases_data: u8 = 0;
    var tensors = [_]MockFormat.NamedTensor{
        .{ .name = "blk.0.attn_q.scales", .info = .{
            .name = "blk.0.attn_q.scales",
            .n_dims = 2,
            .dims = .{ 32, 1024, 0, 0 },
            .dtype = .bf16,
            .data_ptr = @ptrCast(&scales_data),
        } },
        .{ .name = "blk.0.attn_q.biases", .info = .{
            .name = "blk.0.attn_q.biases",
            .n_dims = 2,
            .dims = .{ 32, 1024, 0, 0 },
            .dtype = .bf16,
            .data_ptr = @ptrCast(&biases_data),
        } },
    };
    var mock = MockFormat{ .tensors = &tensors, .meta_bits = null };
    const t = format_mod.TensorInfo{
        .name = "blk.0.attn_q.weight",
        .n_dims = 1, // n_dims < 2 triggers fallback path
        .dims = .{ 1024, 0, 0, 0 },
        .dtype = .mlx_q,
        .data_ptr = undefined,
    };
    const companion = findMlxCompanion(mock.format(), t, 0).?;
    try std.testing.expectEqual(@as(u32, default_mlx_bits), companion.bits);
}

test "findMlxCompanion 3D expert tensor computes bits from last dim" {
    // 3D MLX expert tensor: dims = [n_experts, rows, words_per_row]
    // bits = dims[n_dims-1] * 32 / k = dims[2] * 32 / k
    // 4-bit with k=2048: words_per_row = 2048*4/32 = 256
    var scales_data: u8 = 0;
    var biases_data: u8 = 0;
    var tensors = [_]MockFormat.NamedTensor{
        .{ .name = "blk.0.ffn_gate_exps.scales", .info = .{
            .name = "blk.0.ffn_gate_exps.scales",
            .n_dims = 3,
            .dims = .{ 8, 32, 2048, 0 },
            .dtype = .bf16,
            .data_ptr = @ptrCast(&scales_data),
        } },
        .{ .name = "blk.0.ffn_gate_exps.biases", .info = .{
            .name = "blk.0.ffn_gate_exps.biases",
            .n_dims = 3,
            .dims = .{ 8, 32, 2048, 0 },
            .dtype = .bf16,
            .data_ptr = @ptrCast(&biases_data),
        } },
    };
    var mock = MockFormat{ .tensors = &tensors };
    const t = format_mod.TensorInfo{
        .name = "blk.0.ffn_gate_exps.weight",
        .n_dims = 3,
        .dims = .{ 8, 2048, 256, 0 }, // 256 u32 words per row
        .dtype = .mlx_q,
        .data_ptr = undefined,
    };
    const companion = findMlxCompanion(mock.format(), t, 2048).?;
    try std.testing.expectEqual(@as(u32, 4), companion.bits);
}

/// Minimal model-like struct satisfying the field requirements of
/// `ensureKvBlock` and `resetKvCache`, backed by a real `PagedKvCache`.
const KvMockModel = struct {
    tiered_cache: ?*TieredKvCache = null,
    paged_cache: PagedKvCache,
    kv_seq_len: usize = 0,
    seq_table: SeqBlockTable,
    tiered_block_allocator: ?TieredBlockAllocator = null,
    block_allocator: BlockAllocator,
    n_layers: usize = 2,
    max_seq_len: usize = 8,
    cancelled: std.atomic.Value(bool) = .init(false),
};

test "ensureKvBlock appends a block only when crossing a boundary" {
    const allocator = std.testing.allocator;

    var paged = try PagedKvCache.init(allocator, 2, 4, 16, 4); // block_size = 4
    defer paged.deinit();

    var block_allocator = BlockAllocator.init(&paged, allocator);
    var seq_table = try block_allocator.allocateSeqTable(2);
    defer block_allocator.freeSeqTable(&seq_table);

    var mock = KvMockModel{
        .paged_cache = paged,
        .seq_table = seq_table,
        .block_allocator = block_allocator,
    };
    // Initial state: no blocks held.
    try std.testing.expectEqual(@as(usize, 0), mock.seq_table.block_table[0].len);

    // kv_seq_len = 0: needs 1 block (positions 0..3 fit in block 0).
    mock.kv_seq_len = 0;
    try ensureKvBlock(&mock);
    try std.testing.expectEqual(@as(usize, 1), mock.seq_table.block_table[0].len);
    try std.testing.expectEqual(@as(usize, 1), mock.seq_table.block_table[1].len);

    // kv_seq_len = 3: still 1 block (3+1 == block_size, no growth).
    mock.kv_seq_len = 3;
    try ensureKvBlock(&mock);
    try std.testing.expectEqual(@as(usize, 1), mock.seq_table.block_table[0].len);

    // kv_seq_len = 4: crosses into a second block.
    mock.kv_seq_len = 4;
    try ensureKvBlock(&mock);
    try std.testing.expectEqual(@as(usize, 2), mock.seq_table.block_table[0].len);
    try std.testing.expectEqual(@as(usize, 2), mock.seq_table.block_table[1].len);

    // Each layer draws its own physical blocks, so the two layers must differ,
    // and the table must not reuse the same block id across layers.
    try std.testing.expect(mock.seq_table.block_table[0][0] != mock.seq_table.block_table[1][0]);
    try std.testing.expect(mock.seq_table.block_table[0][1] != mock.seq_table.block_table[1][1]);
}

test "ensureKvBlock propagates OutOfBlocks on exhausted cache" {
    const allocator = std.testing.allocator;

    var paged = try PagedKvCache.init(allocator, 1, 4, 1, 4); // single block total
    defer paged.deinit();

    var block_allocator = BlockAllocator.init(&paged, allocator);
    var seq_table = try block_allocator.allocateSeqTable(2);
    defer block_allocator.freeSeqTable(&seq_table);

    var mock = KvMockModel{
        .paged_cache = paged,
        .seq_table = seq_table,
        .block_allocator = block_allocator,
    };
    // 2 layers need 2 blocks but only 1 exists: append must fail.
    mock.kv_seq_len = 0;
    try std.testing.expectError(error.OutOfBlocks, ensureKvBlock(&mock));
}

test "resetKvCache frees old blocks and resets sequence state" {
    const allocator = std.testing.allocator;

    var paged = try PagedKvCache.init(allocator, 2, 4, 16, 4);
    defer paged.deinit();

    var block_allocator = BlockAllocator.init(&paged, allocator);
    const seq_table = try block_allocator.allocateSeqTable(2);

    var mock = KvMockModel{
        .paged_cache = paged,
        .seq_table = seq_table,
        .block_allocator = block_allocator,
        .kv_seq_len = 7,
        .max_seq_len = 12,
        .cancelled = .init(true),
    };
    // kv_seq_len = 7: the next position (7) needs blocks 0 and 1, and
    // ensureKvBlock appends both.
    try ensureKvBlock(&mock);
    try std.testing.expectEqual(@as(usize, 2), mock.seq_table.block_table[0].len);
    const free_before_reset = paged.freeCount();

    resetKvCache(&mock);

    // Sequence state is cleared and the cancellation flag is reset.
    try std.testing.expectEqual(@as(usize, 0), mock.kv_seq_len);
    try std.testing.expectEqual(false, mock.cancelled.load(.acquire));

    // Fresh table is reserved up to max_seq_len (12 positions, block size 4),
    // so decode never has to grow it.
    try std.testing.expectEqual(@as(usize, 3), mock.seq_table.block_table[0].len);
    try std.testing.expectEqual(@as(usize, 3), mock.seq_table.block_table[1].len);

    // The 4 blocks freed from the old table were returned, minus the 6 taken
    // by the fresh table: net free count drops by 2.
    try std.testing.expectEqual(free_before_reset - 2, paged.freeCount());

    block_allocator.freeSeqTable(&mock.seq_table);
}

test "initFromArch refuses the DeepSeek MLA KV type for other architectures" {
    var mock = MockFormat{ .tensors = &.{} };
    var cpu = backend_mod.CpuBackend{};
    try std.testing.expectError(error.KvTypeNeedsDeepSeekMla, ModelStorage.initFromArch(.llama4, std.testing.allocator, mock.format(), .{ .cpu = &cpu }, 0, .nvfp4_ds_mla, .f32, 0, 0, null, 0, 1));
}

test "resetKvCache keeps a valid table when the new table allocation fails" {
    var paged = try PagedKvCache.init(std.testing.allocator, 2, 4, 16, 4);
    defer paged.deinit();

    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    var block_allocator = BlockAllocator.init(&paged, failing.allocator());
    var mock = KvMockModel{
        .paged_cache = paged,
        .seq_table = try block_allocator.allocateSeqTable(2),
        .block_allocator = block_allocator,
        .kv_seq_len = 3,
    };
    try ensureKvBlock(&mock);

    // The next allocation (the fresh outer table) fails.
    failing.fail_index = failing.alloc_index;
    resetKvCache(&mock);
    try std.testing.expectEqual(@as(usize, 0), mock.kv_seq_len);

    // The table must still be live: reading and appending must not touch freed memory.
    failing.fail_index = std.math.maxInt(usize);
    try std.testing.expectEqual(@as(usize, 1), mock.seq_table.block_table[0].len);
    try ensureKvBlock(&mock);
    mock.block_allocator.freeSeqTable(&mock.seq_table);
}

test "dispatchGemv HQQ path, CPU" {
    // k=4, n=1, group_size defaults to 64 (g=0 for all elements).
    // w_q: nibbles [1,2,3,4] (bytes [0x21, 0x43])
    // scale: bf16 1.0 (0x3F80), zero: bf16 0.0 (0x0000)
    // x=[1,1,1,1] → y = (1+2+3+4)*1*1 = 10.0
    var w_q_data = [_]u8{ 0x21, 0x43 }; // nibbles: lo=1,hi=2 and lo=3,hi=4
    // scale and zero are [1] element tensors (one group)
    var scale_data = [_]u8{ 0x80, 0x3F }; // bf16 1.0
    var zero_data = [_]u8{ 0x00, 0x00 }; // bf16 0.0

    var tensors = [_]MockFormat.NamedTensor{
        .{ .name = "blk.0.attn_q.W_q", .info = .{
            .name = "blk.0.attn_q.W_q",
            .n_dims = 2,
            .dims = .{ 1, 2, 0, 0 },
            .dtype = .hqq,
            .data_ptr = @ptrCast(&w_q_data),
        } },
        .{ .name = "blk.0.attn_q.meta.scale", .info = .{
            .name = "blk.0.attn_q.meta.scale",
            .n_dims = 1,
            .dims = .{ 1, 0, 0, 0 },
            .dtype = .bf16,
            .data_ptr = @ptrCast(&scale_data),
        } },
        .{ .name = "blk.0.attn_q.meta.zero", .info = .{
            .name = "blk.0.attn_q.meta.zero",
            .n_dims = 1,
            .dims = .{ 1, 0, 0, 0 },
            .dtype = .bf16,
            .data_ptr = @ptrCast(&zero_data),
        } },
    };
    var mock = MockFormat{ .tensors = &tensors };
    var cpu_be = backend_mod.CpuBackend{};
    const be = backend_mod.Backend{ .cpu = &cpu_be };

    const t = tensors[0].info;
    var x = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    var y = [_]f32{0.0};
    dispatchGemv(be, mock.format(), &x, t, &y, 1, 4);
    // y ≈ (1+2+3+4)*1 = 10.0 (nibbles - 0) * 1.0 * x
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), y[0], 0.5);
}

test "dispatchGemv HQQ path, zero group_size metadata falls back to the default" {
    // The scale tensor is 1-D, so the group size comes from metadata, which
    // says 0. That must not reach the kernel as a divisor.
    var w_q_data = [_]u8{ 0x21, 0x43 };
    var scale_data = [_]u8{ 0x80, 0x3F }; // bf16 1.0
    var zero_data = [_]u8{ 0x00, 0x00 }; // bf16 0.0
    var tensors = [_]MockFormat.NamedTensor{
        .{ .name = "blk.0.attn_q.W_q", .info = .{ .name = "blk.0.attn_q.W_q", .n_dims = 2, .dims = .{ 1, 2, 0, 0 }, .dtype = .hqq, .data_ptr = @ptrCast(&w_q_data) } },
        .{ .name = "blk.0.attn_q.meta.scale", .info = .{ .name = "blk.0.attn_q.meta.scale", .n_dims = 1, .dims = .{ 1, 0, 0, 0 }, .dtype = .bf16, .data_ptr = @ptrCast(&scale_data) } },
        .{ .name = "blk.0.attn_q.meta.zero", .info = .{ .name = "blk.0.attn_q.meta.zero", .n_dims = 1, .dims = .{ 1, 0, 0, 0 }, .dtype = .bf16, .data_ptr = @ptrCast(&zero_data) } },
    };
    var mock = MockFormat{ .tensors = &tensors, .meta_u32 = &.{.{ .key = "group_size", .value = 0 }} };
    var cpu_be = backend_mod.CpuBackend{};
    var x = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    var y = [_]f32{0.0};
    dispatchGemv(.{ .cpu = &cpu_be }, mock.format(), &x, tensors[0].info, &y, 1, 4);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), y[0], 0.5);
}

test "fuzz: all model functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            // ── Pub constants/types: verify they exist at comptime ───
            comptime {
                _ = VisionEncoder;
                _ = @as(usize, tensor_name_buf_size);
                _ = @as(u32, default_mlx_bits);
                _ = NormCacheEntry;
                _ = ForwardError;
                _ = Model;
                _ = Model.VTable;
                _ = MlxCompanion;
                _ = ModelStorage;
                _ = MockFormat;
            }

            // ── resetInferenceState ─────────────────────────────────
            {
                var kv_len: usize = smith.valueWithHash(usize, 0);
                var cancelled: std.atomic.Value(bool) = .init(smith.valueWithHash(bool, 1));
                resetInferenceState(&kv_len, &cancelled);
                std.debug.assert(kv_len == 0);
                std.debug.assert(!cancelled.load(.acquire));
            }

            // ── signalCancel ────────────────────────────────────────
            {
                var cancelled: std.atomic.Value(bool) = .init(smith.valueWithHash(bool, 2));
                signalCancel(&cancelled);
                std.debug.assert(cancelled.load(.acquire));
            }

            // ── expertWeightStride (f32, 3D) ────────────────────────
            {
                const d1: u64 = smith.valueWithHash(u8, 3) | 1; // non-zero
                const d2: u64 = smith.valueWithHash(u8, 4) | 1;
                const t = format_mod.TensorInfo{
                    .name = "test",
                    .n_dims = 3,
                    .dims = .{ 2, d1, d2, 0 },
                    .dtype = .f32,
                    .data_ptr = undefined,
                };
                const stride = expertWeightStride(t);
                std.debug.assert(stride > 0);
            }

            // ── expertWeightStride (nvfp4) ──────────────────────────
            {
                const d0: u64 = smith.valueWithHash(u8, 5) | 1;
                const d1: u64 = smith.valueWithHash(u8, 6) | 1;
                const t = format_mod.TensorInfo{
                    .name = "test",
                    .n_dims = 3,
                    .dims = .{ d0, d1, 4, 0 },
                    .dtype = .nvfp4,
                    .data_ptr = undefined,
                };
                const stride = expertWeightStride(t);
                std.debug.assert(stride == d0 * d1);
            }

            // ── expertStride (mlx_q) ────────────────────────────────
            {
                const d1: u64 = smith.valueWithHash(u8, 7) | 1;
                const d2: u64 = smith.valueWithHash(u8, 8) | 1;
                const t = format_mod.TensorInfo{
                    .name = "test",
                    .n_dims = 3,
                    .dims = .{ 8, d1, d2, 0 },
                    .dtype = .mlx_q,
                    .data_ptr = undefined,
                };
                const stride = expertStride(t);
                std.debug.assert(stride == d1 * d2 * @sizeOf(u32));
            }

            // ── expertStride (non-mlx delegates) ────────────────────
            {
                const t = format_mod.TensorInfo{
                    .name = "test",
                    .n_dims = 3,
                    .dims = .{ 2, 4, 4, 0 },
                    .dtype = .f32,
                    .data_ptr = undefined,
                };
                std.debug.assert(expertStride(t) == expertWeightStride(t));
            }

            // ── findMlxCompanion (non-mlx returns null) ─────────────
            {
                var mock = MockFormat{ .tensors = &.{} };
                const t = format_mod.TensorInfo{
                    .name = "blk.0.attn_q.weight",
                    .n_dims = 2,
                    .dims = .{ 1024, 128, 0, 0 },
                    .dtype = .f32,
                    .data_ptr = undefined,
                };
                const k: usize = smith.valueWithHash(u16, 9);
                std.debug.assert(findMlxCompanion(mock.format(), t, k) == null);
            }

            // ── findMlxCompanion (missing .weight suffix) ───────────
            {
                var mock = MockFormat{ .tensors = &.{} };
                const t = format_mod.TensorInfo{
                    .name = "blk.0.attn_q.bias",
                    .n_dims = 2,
                    .dims = .{ 1024, 128, 0, 0 },
                    .dtype = .mlx_q,
                    .data_ptr = undefined,
                };
                std.debug.assert(findMlxCompanion(mock.format(), t, 1024) == null);
            }

            // ── mlxGemv (non-mlx returns false) ─────────────────────
            {
                var cpu = @import("../backend/backend.zig").CpuBackend{};
                var mock = MockFormat{ .tensors = &.{} };
                const t = format_mod.TensorInfo{
                    .name = "blk.0.attn_q.weight",
                    .n_dims = 2,
                    .dims = .{ 4, 4, 0, 0 },
                    .dtype = .f32,
                    .data_ptr = undefined,
                };
                var y: [4]f32 = undefined;
                var x = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
                std.debug.assert(!mlxGemv(.{ .cpu = &cpu }, mock.format(), &x, t, &y, 4, 4));
            }

            // ── mlxGemv (mlx_q without .weight returns false) ───────
            {
                var cpu = @import("../backend/backend.zig").CpuBackend{};
                var mock = MockFormat{ .tensors = &.{} };
                const t = format_mod.TensorInfo{
                    .name = "blk.0.attn_q.bias",
                    .n_dims = 2,
                    .dims = .{ 4, 4, 0, 0 },
                    .dtype = .mlx_q,
                    .data_ptr = undefined,
                };
                var y: [4]f32 = undefined;
                var x = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
                std.debug.assert(!mlxGemv(.{ .cpu = &cpu }, mock.format(), &x, t, &y, 4, 4));
            }

            // ── dispatchGemv / ensureKvBlock / resetKvCache: comptime ref ──
            comptime {
                _ = &dispatchGemv;
                _ = &ensureKvBlock;
                _ = &resetKvCache;
            }

            // ── MockFormat.format() ─────────────────────────────────
            {
                var mock = MockFormat{ .tensors = &.{}, .meta_bits = smith.valueWithHash(u4, 10) };
                const fmt = mock.format();
                std.debug.assert(fmt.getTensor("nonexistent") == null);
            }

            // ── Model vtable dispatch via MockModel ─────────────────
            {
                const eos = smith.valueWithHash(u32, 11);
                const vocab = smith.valueWithHash(u32, 12);
                const layers = smith.valueWithHash(u32, 13);
                const embd = smith.valueWithHash(u32, 14);
                const head = smith.valueWithHash(u32, 15);
                const head_kv = smith.valueWithHash(u32, 16);
                const seq_len = smith.valueWithHash(usize, 17);

                var mock = MockModel{
                    .eos_token_id = eos,
                    .vocab_size = vocab,
                    .n_layers = layers,
                    .n_embd = embd,
                    .n_head = head,
                    .n_head_kv = head_kv,
                    .kv_seq_len = seq_len,
                };
                // Model.from
                const m = Model.from(MockModel, &mock);

                // eosId
                std.debug.assert(m.eosId() == eos);
                // vocabSize
                std.debug.assert(m.vocabSize() == vocab);
                // nLayers
                std.debug.assert(m.nLayers() == layers);
                // nEmbd
                std.debug.assert(m.nEmbd() == embd);
                // nHead
                std.debug.assert(m.nHead() == head);
                // nHeadKv
                std.debug.assert(m.nHeadKv() == head_kv);
                // kvSeqLen
                std.debug.assert(m.kvSeqLen() == seq_len);

                // setKvSeqLen
                const new_len = smith.valueWithHash(usize, 18);
                m.setKvSeqLen(new_len);
                std.debug.assert(m.kvSeqLen() == new_len);

                // getLogits (empty)
                std.debug.assert(m.getLogits().len == 0);

                // getBlockTable
                std.debug.assert(m.getBlockTable().len == 0);

                // forward
                const fwd = m.forward(smith.valueWithHash(u32, 19)) catch return;
                std.debug.assert(fwd == 7);

                // prefill
                const ids = [_]u32{smith.valueWithHash(u32, 20)};
                const pfx = m.prefill(&ids) catch return;
                std.debug.assert(pfx == 7);

                // forwardTree (MockModel has none -> MissingTensor)
                _ = m.forwardTree(&.{}, &.{}, @ptrFromInt(0x1000), 0) catch {};

                // forwardCanvas (MockModel has none -> MissingTensor)
                var canvas_logits: [1]f32 = .{0};
                _ = m.forwardCanvas(&.{1}, &canvas_logits) catch {};

                // treeLogits
                std.debug.assert(m.treeLogits(smith.valueWithHash(u32, 21)) == 0);

                // resetCache
                m.resetCache();

                // setThreadContext
                m.setThreadContext();

                // cancel
                m.cancel();
                std.debug.assert(mock.cancelled.load(.acquire));

                // ssmStateBytes / saveSsmState (0 for mock: attention only)
                var ssm_buf: [8]u8 = @splat(0);
                std.debug.assert(m.ssmStateBytes() == 0);
                std.debug.assert(m.saveSsmState(&ssm_buf) == 0);

                // restoreSsmState (no-op for mock)
                m.restoreSsmState(&[_]u8{ 1, 2, 3 });

                // mtpForward (MissingTensor for mock)
                _ = m.mtpForward(smith.valueWithHash(u32, 22), smith.valueWithHash(u32, 23)) catch {};

                // getMtpDepth
                std.debug.assert(m.getMtpDepth() == 0);

                // getMtpLogits
                std.debug.assert(m.getMtpLogits().len == 0);

                // resetMtpCache
                m.resetMtpCache();

                // setLayerSkip
                const skip_start = smith.valueWithHash(u32, 24);
                const skip_end = smith.valueWithHash(u32, 25);
                m.setLayerSkip(skip_start, skip_end);
                std.debug.assert(mock.layer_skip_start == skip_start);
                std.debug.assert(mock.layer_skip_end == skip_end);

                // setImageEmbeddings
                var embd_data = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
                const n_tokens = smith.valueWithHash(u32, 26);
                const pad_id = smith.valueWithHash(u32, 27);
                m.setImageEmbeddings(&embd_data, n_tokens, pad_id);
                std.debug.assert(mock.n_visual_tokens == n_tokens);
                std.debug.assert(mock.image_pad_token_id == pad_id);
                std.debug.assert(mock.visual_token_idx == 0);
                // Clear
                m.setImageEmbeddings(null, 0, 0);
                std.debug.assert(mock.image_embeddings == null);
            }

            // ── ModelStorage: comptime verify all pub methods ───────
            comptime {
                _ = &ModelStorage.initFromArch;
                _ = &ModelStorage.model;
                _ = &ModelStorage.deinit;
                _ = &ModelStorage.setPool;
                _ = &ModelStorage.setTpRowShardBuf;
                _ = &ModelStorage.setTpTransport;
                _ = &ModelStorage.sendKvCache;
                _ = &ModelStorage.recvKvCache;
                _ = &ModelStorage.setPpConfig;
                _ = &ModelStorage.fixBlockAllocator;
                _ = &ModelStorage.setChunkSize;
                _ = &ModelStorage.setMegakernel;
                _ = &ModelStorage.setTriCalibration;
                _ = &ModelStorage.enableProfiling;
                _ = &ModelStorage.reportPerf;
            }
        }
    }.f, .{});
}

test "models without KV slots report one and accept only slot 0" {
    // The capability is probed by @hasDecl, so a model that does not
    // implement it must still answer coherently: one sequence, and any
    // other slot refused rather than silently aliasing slot 0.
    var mock = MockModel{};
    const m = Model.from(MockModel, &mock);
    try std.testing.expectEqual(@as(u32, 1), m.kvSlotCount());
    try std.testing.expect(m.selectKvSlot(0));
    try std.testing.expect(!m.selectKvSlot(1));
    try std.testing.expect(!m.selectKvSlot(7));
}
