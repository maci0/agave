//! Vision encoder for multimodal inference, supports multiple mmproj architectures.
//!
//! Loads weights from an mmproj GGUF file and runs the vision transformer
//! forward pass: image -> patch embedding -> ViT blocks -> LLM projection.
//!
//! Supported architectures (auto-detected from available tensors):
//!
//!   Gemma 4 SigLIP-2 (`gemma4_siglip2`):
//!     - Conv2D patch embedding (16×16 patches), no bias
//!     - Learned 2D position encoding [embd_dim, max_pos, 2]
//!     - ViT blocks with: QK RMSNorm, post-attn/FFN RMSNorm, SwiGLU FFN
//!     - Single linear projection (mm.input_projection.weight)
//!     - 26B-A4B sub-variant: 768×768 effective image, 3×3 spatial merge → 256 tokens,
//!       standardization via v.std_scale/v.std_bias (embd=1152, blocks=27, heads=16)
//!     - E2B/E4B sub-variant: 224×224 image, no merge → 196 tokens,
//!       no standardization (embd=768, blocks=16, heads=12). mmproj also contains
//!       a.blk.* audio encoder tensors which are ignored by the vision path.
//!
//!   Qwen VL (`qwen_vl`):
//!     - Conv2D/Conv3d patch embedding with bias; dual conv weights on Qwen2-VL mmproj
//!     - Qwen3.5/3.8 in-checkpoint ViT: Conv3d (temporal_patch_size=2), still images
//!       duplicate the frame; 2×2 spatial-merge packing then merger.norm + MLP
//!     - Learned 2D pos table (side = sqrt(n_pos)), bilinear resample with
//!       align_corners=True onto the native patch grid (HF pos_embed)
//!     - ViT RoPE is 2D rotate_half (height then width), not llama.cpp 4-section M-RoPE
//!     - ViT blocks: fused QKV, LayerNorm or RMSNorm, GELU FFN
//!     - Optional post-encoder LayerNorm (v.post_ln) for GGUF mmproj

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const math = std.math;
const backend_mod = @import("../backend/backend.zig");
const format_mod = @import("../format/format.zig");
const quant = @import("../ops/quant.zig");
const math_ops = @import("../ops/math.zig");
const ThreadPool = @import("../thread_pool.zig").ThreadPool;
const model_mod = @import("model.zig");
const config = @import("../config.zig");

const Backend = backend_mod.Backend;
const Format = format_mod.Format;
const TensorInfo = format_mod.TensorInfo;
const Allocator = std.mem.Allocator;

// ── Named constants ──────────────────────────────────────────────

/// Maximum number of ViT transformer blocks (compile-time array size).
const max_blocks: usize = 64;
/// Most tensors `warmNormCache` converts per block: ln1/ln2 weights plus nine
/// biases (ln1, ln2, qkv, q, k, v, attn_out, ffn_up, ffn_down).
const max_converted_per_block: usize = 11;
/// Most encoder-wide tensors `warmNormCache` converts: position table, patch
/// bias, std scale and bias, post_ln weight and bias, mm.norm weight and
/// bias, mm.0 and mm.2 biases.
const max_converted_global: usize = 10;
/// Norm cache capacity: every conversion of a `max_blocks` encoder fits.
const max_norm_entries: usize = max_converted_per_block * max_blocks + max_converted_global;
/// Vision tensor name buffer size.
const name_buf_size: usize = 64;
/// Number of image channels (RGB).
const n_channels: usize = 3;
/// Pixel value normalization: map [0..255] to [0..1].
const pixel_scale: f32 = 1.0 / 255.0;
/// Query chunk size for chunked attention (number of query rows per tile).
/// When n_patches exceeds this, attention is computed in chunks to keep the
/// scores buffer at n_heads * chunk_size * n_patches instead of n_heads * n_patches^2.
/// With 4096 patches and chunk=64: 16 * 64 * 4096 * 4 = 16MB (vs 1GB for full).
const attention_chunk_size: u32 = 64;
/// SIMD vector width for attention dot products and value accumulation.
const vec_len: usize = 8;

/// Gemma 4 spatial merge factor: 3×3 average pooling after ViT.
/// Reduces n_patches by 9x (e.g. 48×48=2304 → 16×16=256).
const gemma4_merge_kernel: u32 = 3;
/// ViT RoPE theta for Gemma 4 SigLIP-2 (from llama.cpp hparams.rope_theta).
const vit_rope_theta: f32 = 100.0;
/// Qwen VL ViT RoPE theta (HF Qwen3_5VisionRotaryEmbedding default).
const qwen_rope_theta: f32 = 10000.0;
/// Qwen3.5 spatial merge window (config.spatial_merge_size). Groups 2×2 patches
/// into one LLM token after the ViT; sequence layout is merge-block major.
const qwen_spatial_merge: u32 = 2;
/// Default Gemma 4 effective image size: 768 = 48 patches/side × 16 pixels/patch.
/// Chosen to produce 2304 pre-merge patches → 256 post-merge tokens.
const gemma4_effective_image_size: u32 = 768;

// ── Default SigLIP-2 config (Gemma 4 mmproj) ────────────────────

const default_image_size: u32 = 224;
const default_patch_size: u32 = 16;
const default_embd_dim: u32 = 1152;
const default_ffn_dim: u32 = 4304;
const default_n_blocks: u32 = 27;
const default_n_heads: u32 = 16;
const default_projection_dim: u32 = 2816;
const default_norm_eps: f32 = 1e-6;

const gelu_sqrt_2_over_pi = math_ops.sqrt_2_over_pi;
const gelu_cubic_coeff = math_ops.gelu_coeff;

/// Vision encoder architecture variant, auto-detected from available tensors.
const VisionVariant = enum {
    /// Gemma 4 SigLIP-2: QK norms, SwiGLU, 2D pos, no bias, mm.input_projection.
    /// Used by 26B-A4B (with spatial merge + standardization) and E2B/E4B (without).
    gemma4_siglip2,
    /// Qwen VL: fused QKV, bias, GELU FFN, 1D pos, MLP projector mm.0 + mm.2.
    qwen_vl,
};

/// Cached pointer-keyed entry for converted norm weights (defined in model.zig).
const NormCacheEntry = model_mod.NormCacheEntry;
/// Converting a weight into the norm cache fails on allocation or when the
/// cache holds `max_norm_entries` already.
const NormCacheError = Allocator.Error || error{NormCacheFull};

/// Vision encoder, loads from mmproj GGUF and produces visual token embeddings.
/// Supports Gemma 4 SigLIP-2, Gemma 3 SigLIP, and Qwen VL architectures.
pub const VisionEncoder = struct {
    /// Qwen VL patches per LLM token: the 2×2 spatial merge window.
    pub const qwen_merge_factor: u32 = qwen_spatial_merge * qwen_spatial_merge;

    // ── Configuration ────────────────────────────────────────────
    /// When true, dump intermediate f32 buffers to disk for debugging.
    /// Enabled by setting the environment variable AGAVE_VISION_DEBUG=1.
    debug: bool = false,

    image_size: u32,
    patch_size: u32,
    n_patches: u32,
    /// Number of output patches AFTER spatial merge (= n_patches when n_merge == 0).
    n_output_patches: u32,
    /// Spatial merge kernel size (3 for Gemma 4, 0 for others = no merge).
    n_merge: u32,
    /// Whether image should use native resolution instead of fixed image_size.
    /// When true, the caller should resize to the original image dims rounded up
    /// to a multiple of patch_size * 2 (Qwen VL) instead of image_size.
    use_native_resolution: bool = false,
    /// Conv3d temporal kernel (1 for Conv2d, 2 for Qwen3.8 still-image duplicate).
    temporal_patch_size: u32 = 1,
    /// MLX Conv3d stores `[out, T, H, W, C]` (channels last). PyTorch/GGUF store
    /// `[out, C, T, H, W]`. When true, patch unfold uses T,H,W,C flattening.
    patch_channels_last: bool = false,
    embd_dim: u32,
    ffn_dim: u32,
    n_blocks: u32,
    n_heads: u32,
    head_dim: u32,
    projection_dim: u32,
    norm_eps: f32,

    // ── Architecture variant and feature flags ───────────────────
    variant: VisionVariant,
    /// Gemma3/Qwen: true, all projections and norms carry additive bias.
    has_bias: bool,
    /// Gemma4: true, per-head RMSNorm on Q and K after projection.
    has_qk_norm: bool,
    /// Gemma4: true, RMSNorm after attention output and after FFN.
    has_post_norms: bool,
    /// Qwen: true, single fused QKV weight matrix instead of separate Q/K/V.
    fused_qkv: bool,
    /// Gemma4: true (SwiGLU: gate+up+down). Others: false (GELU: up+down, no gate).
    ffn_has_gate: bool,
    /// Gemma3/Qwen: true, LayerNorm applied after all ViT blocks, before projection.
    has_post_ln: bool,
    /// Gemma4: true, 2D position embedding [embd_dim, max_pos, 2]. Others: 1D.
    pos_embd_is_2d: bool,
    /// Gemma4 26B: true, input standardization via v.std_scale + v.std_bias.
    has_standardization: bool,
    /// Pixel normalization scale: (pixel/255) * pixel_norm_scale + pixel_norm_bias.
    /// 26B SigLIP-2 (mean=0.5, std=0.5): scale=2.0, bias=-1.0 → [-1,1].
    /// E2B/E4B SigLIP-2 (mean=0.0, std=1.0): scale=1.0, bias=0.0 → [0,1].
    pixel_norm_scale: f32,
    pixel_norm_bias: f32,

    // ── Dependencies ─────────────────────────────────────────────
    fmt: Format,
    be: Backend,
    allocator: Allocator,
    pool: ?*ThreadPool = null,

    // ── Norm weight cache ────────────────────────────────────────
    norm_cache: [max_norm_entries]NormCacheEntry = undefined,
    norm_cache_len: usize = 0,

    // ── Working buffers (allocated once, reused per image) ────────
    /// Patch-embedded input: [n_patches, embd_dim].
    patch_buf: []f32 = &.{},
    /// Residual / hidden state: [n_patches, embd_dim].
    hidden: []f32 = &.{},
    /// Temporary buffer for norm output: [n_patches, embd_dim].
    norm_buf: []f32 = &.{},
    /// Q projection buffer: [n_patches, embd_dim].
    q_buf: []f32 = &.{},
    /// K projection buffer: [n_patches, embd_dim].
    k_buf: []f32 = &.{},
    /// V projection buffer: [n_patches, embd_dim].
    v_buf: []f32 = &.{},
    /// Attention output buffer: [n_patches, embd_dim].
    attn_out: []f32 = &.{},
    /// Attention scores buffer: [n_heads, attention_chunk_size, n_patches],
    /// sized for chunked attention.
    scores: []f32 = &.{},
    /// FFN gate buffer: [n_patches, ffn_dim] (only used for SwiGLU variants).
    ffn_gate: []f32 = &.{},
    /// FFN up buffer: [n_patches, ffn_dim].
    ffn_up: []f32 = &.{},
    /// FFN down / temp buffer: [n_patches, embd_dim].
    ffn_down: []f32 = &.{},
    /// Output projection buffer: [n_patches, projection_dim].
    output: []f32 = &.{},
    /// MLP projector intermediate buffer (Qwen only): [n_patches, mlp_intermediate_dim].
    mlp_buf: []f32 = &.{},
    /// MLP projector intermediate dimension (Qwen: mm.0 output rows).
    mlp_intermediate_dim: u32 = 0,

    /// Errors from `init`: `InvalidMetadata` for a header dimension or tensor
    /// shape the encoder cannot run, `MissingTensor` for an absent required
    /// tensor, `UnsupportedWeightDtype` for a matrix `Backend.gemm` cannot
    /// multiply, plus norm cache conversion failures.
    pub const InitError = NormCacheError || error{ InvalidMetadata, MissingTensor, UnsupportedWeightDtype };
    /// Errors from `encode`: `InvalidImageSize` for a pixel buffer that is not
    /// `image_size * image_size * 3` bytes. The rest are unreachable after a
    /// successful `init` and fail closed if the format changes underneath.
    pub const EncodeError = NormCacheError || error{ InvalidImageSize, MissingTensor };

    /// Header dimensions that must be sane before any of them is divided by.
    const Dims = struct {
        variant: VisionVariant,
        patch_size: u32,
        image_size: u32,
        embd_dim: u32,
        ffn_dim: u32,
        n_blocks: u32,
        n_heads: u32,
        projection_dim: u32,
    };

    /// Reject metadata that would divide by zero, silently truncate a
    /// derived size, or overrun a working buffer. Every field is read from
    /// the model file header, so a corrupt or hand-edited file reaches these
    /// checks.
    ///
    /// `patch_size == 0` divides by zero in `patches_per_side` and in the
    /// per-patch element count; `image_size < patch_size` yields zero patches
    /// and empty working buffers; `image_size % patch_size != 0` truncates
    /// `patches_per_side` and encodes only `patches_per_side * patch_size`
    /// pixels per side, silently dropping the rest of the image;
    /// `embd_dim % n_heads != 0` truncates `head_dim`; a zero
    /// `projection_dim` produces a zero-width output. `n_blocks` must fit the
    /// norm cache (`max_blocks`). Qwen VL writes its fused QKV output
    /// (`3 * embd_dim` per patch) into the `ffn_dim`-wide `ffn_up` buffer, and
    /// its ViT RoPE splits each head into four equal quarters.
    fn validateDims(d: Dims) error{InvalidMetadata}!void {
        if (d.patch_size == 0) return error.InvalidMetadata;
        if (d.image_size < d.patch_size) return error.InvalidMetadata;
        if (d.image_size % d.patch_size != 0) return error.InvalidMetadata;
        if (d.embd_dim == 0 or d.embd_dim % d.n_heads != 0) return error.InvalidMetadata;
        if (d.projection_dim == 0) return error.InvalidMetadata;
        if (d.n_blocks == 0 or d.n_blocks > max_blocks) return error.InvalidMetadata;
        if (d.variant == .qwen_vl) {
            if (d.ffn_dim < 3 * @as(u64, d.embd_dim)) return error.InvalidMetadata;
            const head_dim = d.embd_dim / d.n_heads;
            if (head_dim < 4 or head_dim % 4 != 0) return error.InvalidMetadata;
        }
    }

    /// Initialize the vision encoder from mmproj format metadata.
    /// Auto-detects the architecture variant from available tensors and
    /// allocates all working buffers and converted norm weights; the caller
    /// owns the result and frees it with `deinit`. Errors: see `InitError`.
    pub fn init(allocator: Allocator, fmt: Format, be: Backend, pool: ?*ThreadPool) InitError!VisionEncoder {
        const arch = "clip.vision";

        const patch_size = fmt.getArchU32(arch, "patch_size") orelse default_patch_size;
        const embd_dim = fmt.getArchU32(arch, "embedding_length") orelse default_embd_dim;
        const ffn_dim = fmt.getArchU32(arch, "feed_forward_length") orelse default_ffn_dim;
        const n_blocks = fmt.getArchU32(arch, "block_count") orelse default_n_blocks;
        const n_heads = @max(fmt.getArchU32(arch, "attention.head_count") orelse default_n_heads, 1);
        const projection_dim = fmt.getArchU32(arch, "projection_dim") orelse default_projection_dim;
        const norm_eps = fmt.getArchF32(arch, "attention.layer_norm_epsilon") orelse default_norm_eps;

        // ── Auto-detect architecture variant ─────────────────────
        const variant = detectVariant(fmt);

        // ── Spatial merge and effective resolution ───────────────
        // Gemma 4 SigLIP-2 (26B): 3×3 avg pool after ViT → 9× reduction
        //   768×768 → 48×48=2304 patches → 3×3 pool → 16×16=256 output tokens
        // Gemma 4 SigLIP-2 (E2B/E4B): NO spatial merge, 224×224 → 14×14=196 tokens.
        //   Detected by absence of v.std_scale (standardization tensors).
        // Qwen VL: 4× merge in MLP projector → n_patches/4 output tokens
        //   Process at native resolution (not upscaled). metadata image_size is the MAX.
        //   For 224×224 input: 14×14=196 patches → 4× merge → 49 output tokens.
        // Gemma 3: no merge, process at metadata image_size (896)
        const meta_image_size = fmt.getArchU32(arch, "image_size") orelse default_image_size;
        const has_std_tensors = fmt.getTensor("v.std_scale") != null;
        // Only apply 3×3 merge when standardization tensors are present (26B-A4B variant).
        // E2B/E4B SigLIP-2 uses 224×224 without merge, patches_per_side=14 is not divisible by 3.
        const n_merge: u32 = if (variant == .gemma4_siglip2 and has_std_tensors) gemma4_merge_kernel else 0;
        const image_size: u32 = if (n_merge > 0) gemma4_effective_image_size else meta_image_size;
        try validateDims(.{
            .variant = variant,
            .patch_size = patch_size,
            .image_size = image_size,
            .embd_dim = embd_dim,
            .ffn_dim = ffn_dim,
            .n_blocks = n_blocks,
            .n_heads = n_heads,
            .projection_dim = projection_dim,
        });

        const patches_per_side = image_size / patch_size;
        const n_patches = patches_per_side * patches_per_side;
        const merge_factor: u32 = if (variant == .qwen_vl) qwen_merge_factor else 1;
        // Both merges are exact grids: an uneven side would drop whole rows or
        // columns of patches without any error, so reject the header instead.
        const side_merge: u32 = if (n_merge > 0) n_merge else if (variant == .qwen_vl) qwen_spatial_merge else 1;
        if (side_merge > 1 and patches_per_side % side_merge != 0) return error.InvalidMetadata;
        const n_output_patches: u32 = if (n_merge > 0) blk: {
            const out_side = patches_per_side / n_merge;
            break :blk out_side * out_side;
        } else n_patches / merge_factor;
        const head_dim = embd_dim / n_heads;

        const has_bias = variant != .gemma4_siglip2;
        const has_qk_norm = variant == .gemma4_siglip2;
        const has_post_norms = variant == .gemma4_siglip2;
        const fused_qkv = variant == .qwen_vl;
        const ffn_has_gate = variant == .gemma4_siglip2;
        const has_post_ln = fmt.getTensor("v.post_ln.weight") != null;
        const pos_embd_is_2d = variant == .gemma4_siglip2;
        // Standardization only when v.std_scale/v.std_bias tensors exist (26B-A4B).
        // E2B/E4B SigLIP-2 omits these, image_mean=[0,0,0], image_std=[1,1,1].
        const has_standardization = has_std_tensors;

        const pos_t = fmt.getTensor("v.position_embd.weight") orelse return error.MissingTensor;
        try validatePosTable(pos_t, embd_dim, patches_per_side, n_patches, pos_embd_is_2d);

        // Pixel normalization parameters derived from image_mean/image_std metadata.
        // 26B/Gemma3 (mean=0.5, std=0.5): (pix/255 - 0.5)/0.5 = 2*pix/255 - 1 → [-1,1]
        // E2B/E4B (mean=0, std=1): (pix/255 - 0)/1 = pix/255 → [0,1]
        // Qwen VL also uses mean=0.5, std=0.5 → [-1,1]
        const pix_scale: f32 = if (variant == .gemma4_siglip2 and !has_std_tensors)
            pixel_scale // 1/255 → [0,1]
        else
            2.0 * pixel_scale; // 2/255 → scale part of [-1,1]
        const pix_bias: f32 = if (variant == .gemma4_siglip2 and !has_std_tensors)
            0.0 // no bias → [0,1]
        else
            -1.0; // bias part of [-1,1]

        // Determine MLP projector intermediate dim for Qwen
        var mlp_intermediate_dim: u32 = 0;
        if (variant == .qwen_vl) {
            if (fmt.getTensor("mm.0.weight")) |mm0| {
                mlp_intermediate_dim = @intCast(mm0.dims[0]);
            }
        }

        const emb_t = fmt.getTensor("v.patch_embd.weight") orelse return error.MissingTensor;
        const patch_spatial: usize = @as(usize, patch_size) * patch_size * n_channels;
        var temporal_patch_size: u32 = @max(fmt.getArchU32(arch, "temporal_patch_size") orelse 1, 1);
        var patch_channels_last = false;
        {
            const n_out = emb_t.dims[0];
            const n_elem = emb_t.numElements();
            if (n_out > 0 and n_elem >= n_out) {
                const patch_in_dim = n_elem / n_out;
                if (patch_in_dim % patch_spatial == 0) {
                    // numElements() comes from the file header, so the ratio can
                    // exceed u32 on a crafted file: keep the metadata value
                    // instead of truncating it into a wrong temporal patch size.
                    if (std.math.cast(u32, patch_in_dim / patch_spatial)) |t_from_w| {
                        if (t_from_w > temporal_patch_size) temporal_patch_size = t_from_w;
                    }
                }
            }
            // Folded Conv3d: PyTorch [out,C,T,H,W] keeps dims[1]==C.
            // MLX [out,T,H,W,C] keeps dims[1]==T (not C).
            if (variant == .qwen_vl and emb_t.n_dims >= 2 and emb_t.dims[1] != n_channels) {
                patch_channels_last = true;
            }
        }
        // patchEmbed unfolds patch_spatial * T values per patch and multiplies
        // them by embd_dim weight rows, in both kernels when Qwen2-VL ships two.
        const patch_elems = std.math.mul(usize, patch_spatial, temporal_patch_size) catch return error.InvalidMetadata;
        const emb_elems = std.math.mul(usize, embd_dim, patch_elems) catch return error.InvalidMetadata;
        if (emb_t.numElements() != emb_elems) return error.InvalidMetadata;
        if (fmt.getTensor("v.patch_embd.weight.1")) |emb_t2| {
            if (emb_t2.numElements() != emb_elems) return error.InvalidMetadata;
        }

        const np: usize = n_patches;
        const ed: usize = embd_dim;
        const fd: usize = ffn_dim;
        const nh: usize = n_heads;
        const pd: usize = projection_dim;

        // Scores buffer is sized for chunked attention: n_heads * chunk * n_patches.
        // When n_patches <= chunk_size, this equals full n_heads * np * np.
        // When n_patches > chunk_size (e.g., Gemma3 with 4096 patches), chunked
        // attention processes queries in tiles, keeping peak memory bounded.
        const chunk: usize = @min(np, attention_chunk_size);

        // Debug mode requires AGAVE_VISION_DEBUG=1 exactly (docs promise "=1",
        // so "0"/empty must not turn buffer dumping on).
        const vision_debug = config.envFlagIsOne(config.getenv("AGAVE_VISION_DEBUG"));

        var self = VisionEncoder{
            .debug = vision_debug,
            .image_size = image_size,
            .patch_size = patch_size,
            .n_patches = n_patches,
            .n_output_patches = n_output_patches,
            .n_merge = n_merge,
            .use_native_resolution = variant == .qwen_vl,
            .temporal_patch_size = temporal_patch_size,
            .patch_channels_last = patch_channels_last,
            .embd_dim = embd_dim,
            .ffn_dim = ffn_dim,
            .n_blocks = n_blocks,
            .n_heads = n_heads,
            .head_dim = head_dim,
            .projection_dim = projection_dim,
            .norm_eps = norm_eps,
            .variant = variant,
            .has_bias = has_bias,
            .has_qk_norm = has_qk_norm,
            .has_post_norms = has_post_norms,
            .fused_qkv = fused_qkv,
            .ffn_has_gate = ffn_has_gate,
            .has_post_ln = has_post_ln,
            .pos_embd_is_2d = pos_embd_is_2d,
            .has_standardization = has_standardization,
            .pixel_norm_scale = pix_scale,
            .pixel_norm_bias = pix_bias,
            .mlp_intermediate_dim = mlp_intermediate_dim,
            .fmt = fmt,
            .be = be,
            .allocator = allocator,
            .pool = pool,
        };
        try self.checkGemmWeights();

        const variant_name: []const u8 = switch (variant) {
            .gemma4_siglip2 => "Gemma4 SigLIP-2",
            .qwen_vl => "Qwen VL",
        };
        if (n_merge > 0) {
            std.log.info("vision: detected variant={s} image={d}×{d} patch={d} patches={d} merge={d}×{d} -> {d} tokens embd={d} heads={d}", .{
                variant_name, image_size, image_size, patch_size, n_patches, n_merge, n_merge, n_output_patches, embd_dim, n_heads,
            });
        } else {
            std.log.info("vision: detected variant={s} image={d}×{d} patch={d} patches={d} embd={d} heads={d}", .{
                variant_name, image_size, image_size, patch_size, n_patches, embd_dim, n_heads,
            });
        }

        // ── Working buffer allocation ────────────────────────────
        // patch_buf first holds the channel-first image (np * patch_spatial
        // values), norm_buf the unfolded patches (np * patch_elems).
        self.patch_buf = try allocator.alloc(f32, np * @max(ed, patch_spatial));
        errdefer allocator.free(self.patch_buf);
        self.hidden = try allocator.alloc(f32, np * ed);
        errdefer allocator.free(self.hidden);
        self.norm_buf = try allocator.alloc(f32, np * @max(ed, patch_elems));
        errdefer allocator.free(self.norm_buf);
        self.q_buf = try allocator.alloc(f32, np * ed);
        errdefer allocator.free(self.q_buf);
        self.k_buf = try allocator.alloc(f32, np * ed);
        errdefer allocator.free(self.k_buf);
        self.v_buf = try allocator.alloc(f32, np * ed);
        errdefer allocator.free(self.v_buf);
        self.attn_out = try allocator.alloc(f32, np * ed);
        errdefer allocator.free(self.attn_out);
        // Scores buffer sized for chunked attention: n_heads * chunk * n_patches
        const scores_elems = std.math.mul(usize, std.math.mul(usize, nh, chunk) catch return error.OutOfMemory, np) catch return error.OutOfMemory;
        self.scores = try allocator.alloc(f32, scores_elems);
        errdefer allocator.free(self.scores);
        if (ffn_has_gate) {
            self.ffn_gate = try allocator.alloc(f32, np * fd);
        }
        // Function-scoped errdefer for conditional ffn_gate (block-scoped errdefer
        // inside the if above would expire before subsequent try calls).
        errdefer if (self.ffn_gate.len > 0) allocator.free(self.ffn_gate);
        self.ffn_up = try allocator.alloc(f32, np * fd);
        errdefer allocator.free(self.ffn_up);
        self.ffn_down = try allocator.alloc(f32, np * ed);
        errdefer allocator.free(self.ffn_down);
        const np_out: usize = n_output_patches;
        self.output = try allocator.alloc(f32, np_out * pd);
        errdefer allocator.free(self.output);

        // Qwen MLP projector intermediate buffer (sized for merged token count)
        if (mlp_intermediate_dim > 0) {
            const mid: usize = mlp_intermediate_dim;
            self.mlp_buf = try allocator.alloc(f32, np_out * mid);
        }
        // Function-scoped for the same reason as ffn_gate above.
        errdefer if (self.mlp_buf.len > 0) allocator.free(self.mlp_buf);

        errdefer for (self.norm_cache[0..self.norm_cache_len]) |entry| allocator.free(entry.data);
        try self.warmNormCache();
        return self;
    }

    /// Convert every tensor `encode` reads through `normAsF32`/`tensorAsF32`
    /// at init, with the same element counts, so `encode` only hits the cache.
    /// Keep in step with the lookups in `encode` and the functions it calls.
    fn warmNormCache(self: *VisionEncoder) (NormCacheError || error{MissingTensor})!void {
        const ed: usize = self.embd_dim;
        const hd: usize = self.head_dim;
        const fmt = self.fmt;
        _ = try self.tensorAsF32(fmt.getTensor("v.position_embd.weight") orelse return error.MissingTensor);
        if (self.has_bias) {
            if (fmt.getTensor("v.patch_embd.bias")) |t| _ = try self.tensorAsF32(t);
        }
        if (self.has_standardization) {
            _ = try self.tensorAsF32(fmt.getTensor("v.std_scale") orelse return error.MissingTensor);
            _ = try self.tensorAsF32(fmt.getTensor("v.std_bias") orelse return error.MissingTensor);
        }
        if (self.has_post_ln) {
            _ = try self.normAsF32(fmt.getTensor("v.post_ln.weight") orelse return error.MissingTensor, ed);
            if (fmt.getTensor("v.post_ln.bias")) |t| _ = try self.tensorAsF32(t);
        }
        if (self.variant == .qwen_vl) {
            if (fmt.getTensor("mm.norm.weight")) |t| {
                _ = try self.normAsF32(t, ed);
                if (fmt.getTensor("mm.norm.bias")) |b| _ = try self.tensorAsF32(b);
            }
            if (fmt.getTensor("mm.0.bias")) |t| _ = try self.tensorAsF32(t);
            if (fmt.getTensor("mm.2.bias")) |t| _ = try self.tensorAsF32(t);
        }
        const block_biases = [_][]const u8{
            "ln1.bias",      "ln2.bias",    "attn_qkv.bias", "attn_q.bias",
            "attn_k.bias",   "attn_v.bias", "attn_out.bias", "ffn_up.bias",
            "ffn_down.bias",
        };
        for (0..self.n_blocks) |i| {
            const bi: u32 = @intCast(i);
            _ = try self.normAsF32(self.blockTensor(bi, "ln1.weight") orelse return error.MissingTensor, ed);
            _ = try self.normAsF32(self.blockTensor(bi, "ln2.weight") orelse return error.MissingTensor, ed);
            if (self.has_bias) for (block_biases) |suffix| {
                if (self.blockTensor(bi, suffix)) |t| _ = try self.tensorAsF32(t);
            };
            if (self.has_qk_norm) {
                if (self.blockTensor(bi, "attn_q_norm.weight")) |t| _ = try self.normAsF32(t, hd);
                if (self.blockTensor(bi, "attn_k_norm.weight")) |t| _ = try self.normAsF32(t, hd);
            }
            if (self.has_post_norms) {
                if (self.blockTensor(bi, "attn_post_norm.weight")) |t| _ = try self.normAsF32(t, ed);
                if (self.blockTensor(bi, "ffn_post_norm.weight")) |t| _ = try self.normAsF32(t, ed);
            }
        }
    }

    /// Require every matrix `encode` multiplies by, in a dtype `batchGemm`
    /// can run, so a bad file fails at load instead of mid-encode.
    fn checkGemmWeights(self: *VisionEncoder) error{ MissingTensor, UnsupportedWeightDtype }!void {
        try requireGemmWeight(self.fmt.getTensor("v.patch_embd.weight"));
        if (self.fmt.getTensor("v.patch_embd.weight.1")) |t| try requireGemmWeight(t);
        for (0..self.n_blocks) |i| {
            const bi: u32 = @intCast(i);
            if (self.fused_qkv) {
                try requireGemmWeight(self.blockTensor(bi, "attn_qkv.weight"));
            } else {
                try requireGemmWeight(self.blockTensor(bi, "attn_q.weight"));
                try requireGemmWeight(self.blockTensor(bi, "attn_k.weight"));
                try requireGemmWeight(self.blockTensor(bi, "attn_v.weight"));
            }
            try requireGemmWeight(self.blockTensor(bi, "attn_out.weight"));
            if (self.ffn_has_gate) try requireGemmWeight(self.blockTensor(bi, "ffn_gate.weight"));
            try requireGemmWeight(self.blockTensor(bi, "ffn_up.weight"));
            try requireGemmWeight(self.blockTensor(bi, "ffn_down.weight"));
        }
        switch (self.variant) {
            .gemma4_siglip2 => try requireGemmWeight(self.fmt.getTensor("mm.input_projection.weight")),
            .qwen_vl => {
                try requireGemmWeight(self.fmt.getTensor("mm.0.weight"));
                try requireGemmWeight(self.fmt.getTensor("mm.2.weight"));
            },
        }
    }

    /// Detect the vision encoder variant from available tensors in the mmproj file.
    fn detectVariant(fmt: Format) VisionVariant {
        // Gemma 4 SigLIP-2: has per-head QK RMSNorm weights.
        // Check this FIRST, E2B/E4B mmproj files contain both v.blk.* (SigLIP-2 ViT)
        // and a.blk.* (audio encoder) tensors. The vision path uses the standard ViT.
        if (fmt.getTensor("v.blk.0.attn_q_norm.weight") != null) return .gemma4_siglip2;
        // Qwen VL: has fused QKV projection
        if (fmt.getTensor("v.blk.0.attn_qkv.weight") != null) return .qwen_vl;
        // Fallback: assume Gemma 4 SigLIP-2
        return .gemma4_siglip2;
    }

    /// Release all heap allocations owned by this encoder.
    pub fn deinit(self: *VisionEncoder) void {
        self.be.sync();
        for (self.norm_cache[0..self.norm_cache_len]) |entry| self.allocator.free(entry.data);
        const bufs = .{
            &self.patch_buf, &self.hidden,   &self.norm_buf,
            &self.q_buf,     &self.k_buf,    &self.v_buf,
            &self.attn_out,  &self.scores,   &self.ffn_gate,
            &self.ffn_up,    &self.ffn_down, &self.output,
            &self.mlp_buf,
        };
        inline for (bufs) |buf| {
            if (buf.len > 0) self.allocator.free(buf.*);
        }
    }

    // ── Public API ────────────────────────────────────────────────

    /// Run the full vision encoder pipeline on a raw RGB image.
    /// Input: u8 RGB pixel data [image_size * image_size * 3], row-major, channel-last (R,G,B per pixel).
    /// Output: visual token embeddings [n_patches, projection_dim] in self.output.
    /// Returns a slice of the output buffer.
    pub fn encode(self: *VisionEncoder, pixels: []const u8) EncodeError![]const f32 {
        const np: usize = self.n_patches;
        const ed: usize = self.embd_dim;
        const expected_len = @as(usize, self.image_size) * self.image_size * n_channels;
        if (pixels.len != expected_len) return error.InvalidImageSize;

        if (self.debug) std.log.info("vision debug: encode start, np={d} ed={d}", .{ np, ed });

        // 1. Preprocess: u8 RGB -> f32 channel-first ([-1,1] for Gemma4, [0,1] for others)
        self.preprocessImage(pixels);

        // 2. Patch embedding: conv2d-style unfold + linear projection
        try self.patchEmbed();
        if (self.debug) self.dumpBuf("agave_01_after_patch_embed.bin", self.patch_buf[0 .. np * ed]);

        // 2b. Qwen VL: pack patches into spatial-merge order before pos embed
        // and ViT RoPE. Matches HF Qwen3.5: processor emits merge-block-major
        // tokens; merger.norm then views groups of 4 as one LLM token.
        if (self.variant == .qwen_vl) {
            const pps = self.image_size / self.patch_size;
            const merge: usize = qwen_spatial_merge;
            const hx = pps / merge;
            const hy = pps / merge;
            @memcpy(self.hidden[0 .. np * ed], self.patch_buf[0 .. np * ed]);
            for (0..hy) |by| {
                for (0..hx) |bx| {
                    for (0..merge) |dy| {
                        for (0..merge) |dx| {
                            const si = ((by * merge + dy) * pps + (bx * merge + dx)) * ed;
                            const di = ((by * hx + bx) * (merge * merge) + dy * merge + dx) * ed;
                            @memcpy(self.patch_buf[di..][0..ed], self.hidden[si..][0..ed]);
                        }
                    }
                }
            }
        }

        // 3. Add position embedding (2D for Gemma4, interpolated 2D for Qwen,
        // 1D for Gemma3). Gemma 4 standardization happens AFTER pooling (step 7b).
        try self.addPositionEmbedding();
        if (self.debug) self.dumpBuf("agave_02_after_pos.bin", self.patch_buf[0 .. np * ed]);

        // 4. Copy patch_buf to hidden (initial residual)
        @memcpy(self.hidden[0 .. np * ed], self.patch_buf[0 .. np * ed]);

        // 5. Run all ViT transformer blocks
        for (0..self.n_blocks) |bi| {
            try self.visionBlock(@intCast(bi));
            if (self.debug and (bi == 0)) self.dumpBuf("agave_03_after_block_00.bin", self.hidden[0 .. np * ed]);
            if (self.debug and (bi == self.n_blocks - 1)) self.dumpBuf("agave_04_after_block_last.bin", self.hidden[0 .. np * ed]);
        }

        // 6. Apply post-encoder LayerNorm (Gemma3, Qwen only)
        if (self.has_post_ln) {
            try self.applyPostLn();
        }

        // 7. Spatial merge: 3×3 average pooling + sqrt(embd_dim) scaling (Gemma 4).
        const np_proj: usize = self.n_output_patches;
        if (self.n_merge > 0) {
            self.avgPool2d();
        }

        // 7b. Post-pool standardization (Gemma 4 only).
        // Formula: (x - bias) * scale (NOT x * scale + bias).
        // Matches llama.cpp: ggml_sub(cur, std_bias) then ggml_mul(cur, std_scale).
        if (self.has_standardization) {
            try self.applyStandardization();
        }

        // 8. Project to LLM hidden dimension
        try self.projectToLlm();
        const pd: usize = self.projection_dim;
        if (self.debug) self.dumpBuf("agave_05_after_projection.bin", self.output[0 .. np_proj * pd]);

        return self.output[0 .. np_proj * pd];
    }

    /// Dump a float buffer to a file for debug comparison.
    /// Only called when self.debug is true.
    fn dumpBuf(self: *const VisionEncoder, filename: []const u8, data: []const f32) void {
        _ = self;
        writeDump(std.posix.AT.FDCWD, filename, data) catch |err| {
            std.log.warn("vision debug: failed to write {s}: {t}", .{ filename, err });
            return;
        };
        std.log.info("vision debug: dumped {s} ({d} floats, {d} bytes)", .{ filename, data.len, data.len * @sizeOf(f32) });
    }

    // ── Preprocessing ─────────────────────────────────────────────

    /// Convert u8 RGB pixels (channel-last, row-major) to f32 channel-first [C, H, W].
    /// Normalization is per-instance: pixel_norm_scale * (pixel/255) + pixel_norm_bias.
    ///   26B/Gemma3/Qwen (mean=0.5, std=0.5): 2/255 * pixel - 1.0 → [-1,1]
    ///   E2B/E4B (mean=0, std=1): 1/255 * pixel + 0.0 → [0,1]
    fn preprocessImage(self: *VisionEncoder, pixels: []const u8) void {
        const h: usize = self.image_size;
        const w: usize = self.image_size;
        const scale: f32 = self.pixel_norm_scale;
        const bias: f32 = self.pixel_norm_bias;
        // Convert from [H, W, 3] (channel-last) to [3, H, W] (channel-first)
        for (0..h) |y| {
            for (0..w) |x| {
                const src_idx = (y * w + x) * n_channels;
                for (0..n_channels) |c| {
                    const dst_idx = c * h * w + y * w + x;
                    self.patch_buf[dst_idx] = @as(f32, @floatFromInt(pixels[src_idx + c])) * scale + bias;
                }
            }
        }
    }

    /// Apply conv2d-style patch embedding.
    /// Unfolds image into non-overlapping patches and projects each through the
    /// patch embedding weight matrix. Adds bias if present (Gemma3, Qwen).
    ///
    /// Input: self.patch_buf contains channel-first f32 pixels [3, H, W].
    /// Output: self.hidden[0..n_patches*embd_dim] = patch embeddings.
    /// Then copies result back to self.patch_buf for subsequent steps.
    fn patchEmbed(self: *VisionEncoder) !void {
        const ps: usize = self.patch_size;
        const ed: usize = self.embd_dim;
        const h: usize = self.image_size;
        const w: usize = self.image_size;
        const pps = h / ps; // patches per side

        // Get patch embedding weight: [patch_size, patch_size, 3, embd_dim] in GGUF
        // This is a conv2d kernel. For each patch, we flatten the pixels and do a dot product
        // with each output channel (embd_dim rows).
        const emb_t = self.fmt.getTensor("v.patch_embd.weight") orelse return error.MissingTensor;
        const spatial = ps * ps * n_channels;
        const temporal: usize = @max(@as(usize, self.temporal_patch_size), 1);
        const patch_elems = spatial * temporal;

        // Optional bias: Gemma3 and Qwen have v.patch_embd.bias [embd_dim]
        const emb_bias: ?[*]const f32 = if (self.has_bias)
            if (self.fmt.getTensor("v.patch_embd.bias")) |bt| try self.tensorAsF32(bt) else null
        else
            null;

        // Flatten all patches into norm_buf first, then batch the GEMV.
        // Conv3d weights are [out, C, T, H, W]; still images duplicate the frame on T.
        const np: usize = pps * pps;
        for (0..pps) |py| {
            for (0..pps) |px| {
                const patch_idx = py * pps + px;
                const flat_base = patch_idx * patch_elems;

                for (0..n_channels) |c| {
                    for (0..temporal) |t| {
                        for (0..ps) |dy| {
                            for (0..ps) |dx| {
                                const src_y = py * ps + dy;
                                const src_x = px * ps + dx;
                                const src_idx = c * h * w + src_y * w + src_x;
                                const flat_idx = patchFlatIndex(c, t, dy, dx, ps, temporal, self.patch_channels_last);
                                self.norm_buf[flat_base + flat_idx] = self.patch_buf[src_idx];
                            }
                        }
                    }
                }
            }
        }

        // Batched projection: hidden[p, :] = emb_weight @ flat_patches[p, :]
        self.batchGemm(self.norm_buf.ptr, emb_t, self.hidden.ptr, np, ed, patch_elems);

        // Qwen VL: add second conv2d kernel output (dual patch embedding)
        if (self.fmt.getTensor("v.patch_embd.weight.1")) |emb_t2| {
            // Use attn_out as temp buffer for second conv result
            self.batchGemm(self.norm_buf.ptr, emb_t2, self.attn_out.ptr, np, ed, patch_elems);
            for (0..np * ed) |i| self.hidden[i] += self.attn_out[i];
        }

        // Add bias if present
        if (emb_bias) |bias| for (0..np) |p| {
            const out_base = p * ed;
            for (0..ed) |d| {
                self.hidden[out_base + d] += bias[d];
            }
        };

        // Copy result to patch_buf for position embedding (pixel shuffle applied later)
        @memcpy(self.patch_buf[0 .. np * ed], self.hidden[0 .. np * ed]);
    }

    /// Apply standardization: x = (x - bias) * scale.
    /// For Gemma 4, this runs AFTER avg pooling on self.hidden (n_output_patches).
    /// Matches llama.cpp: ggml_sub(cur, std_bias) then ggml_mul(cur, std_scale).
    fn applyStandardization(self: *VisionEncoder) !void {
        const ed: usize = self.embd_dim;
        const np: usize = self.n_output_patches;

        const scale_t = self.fmt.getTensor("v.std_scale") orelse return error.MissingTensor;
        const bias_t = self.fmt.getTensor("v.std_bias") orelse return error.MissingTensor;

        const scale_ptr = try self.tensorAsF32(scale_t);
        const bias_ptr = try self.tensorAsF32(bias_t);

        for (0..np) |p| {
            const base = p * ed;
            for (0..ed) |d| {
                self.hidden[base + d] = (self.hidden[base + d] - bias_ptr[d]) * scale_ptr[d];
            }
        }
    }

    /// Add position embedding to patch embeddings.
    /// Gemma4: 2D embedding [embd_dim, max_positions, 2], row + col channels.
    /// Gemma3/Qwen: 1D embedding [embd_dim, n_patches], one vector per patch index.
    fn addPositionEmbedding(self: *VisionEncoder) !void {
        const ed: usize = self.embd_dim;
        const ps: usize = self.patch_size;
        const h: usize = self.image_size;
        const pps = h / ps; // patches per side

        const pos_t = self.fmt.getTensor("v.position_embd.weight") orelse return error.MissingTensor;
        const n_elem = pos_t.numElements();
        const pos_data = try self.normAsF32(pos_t, n_elem);

        // Debug: check position embedding values
        if (self.debug) {
            std.log.info("vision debug: pos_embd dims=[{d},{d},{d}] first 5 values: {d:.6},{d:.6},{d:.6},{d:.6},{d:.6}", .{
                pos_t.dims[0], pos_t.dims[1], pos_t.dims[2],
                pos_data[0],   pos_data[1],   pos_data[2],
                pos_data[3],   pos_data[4],
            });
        }

        if (self.pos_embd_is_2d) {
            // 2D position embedding: GGUF dims [embd_dim, max_positions, 2]
            // (TensorInfo order [2, max_positions, embd_dim], checked by
            // validatePosTable). Memory layout, dim0 fastest varying:
            //   data[rc * max_pos * ed + pos * ed + d]
            // where rc=0 for row, rc=1 for col.
            // For each patch at grid (row, col):
            //   hidden[d] += data[0 * max_pos * ed + row * ed + d]   (row component)
            //              + data[1 * max_pos * ed + col * ed + d]   (col component)
            const max_pos: usize = @intCast(pos_t.dims[1]);
            const stride_rc = max_pos * ed;

            for (0..pps) |py| {
                for (0..pps) |px| {
                    const patch_idx = py * pps + px;
                    const base = patch_idx * ed;
                    for (0..ed) |d| {
                        const row_val = pos_data[0 * stride_rc + py * ed + d];
                        const col_val = pos_data[1 * stride_rc + px * ed + d];
                        self.patch_buf[base + d] += row_val + col_val;
                    }
                }
            }
        } else {
            const np: usize = self.n_patches;
            const table = posTable1d(pos_t, ed, np);
            const hf_row = table.hf_row;
            const n_pos = table.n_pos;

            // Qwen3.5: nn.Embedding(num_position_embeddings, hidden) is a square
            // 2D grid. HF bilinear-resamples it onto the native patch grid with
            // align_corners=True, in spatial-merge order (already packed above).
            if (self.variant == .qwen_vl and hf_row) {
                const side: usize = std.math.sqrt(n_pos);
                if (side * side == n_pos and side > 0) {
                    const merge: usize = qwen_spatial_merge;
                    // Axis taps depend only on the row/column index, which
                    // repeats across every patch row/column: build the
                    // table once, then read it per patch. Entries are
                    // bilinearAxis(index, pps, side) verbatim.
                    const axis_table = try bilinearAxisTable(self.allocator, pps, side);
                    defer self.allocator.free(axis_table);
                    for (0..np) |p| {
                        const hw = qwenMergeCoords(p, pps, merge);
                        const ht = axis_table[hw.h];
                        const wt = axis_table[hw.w];
                        const base = p * ed;
                        const idx00 = ht.tap0 * side + wt.tap0;
                        const idx01 = ht.tap0 * side + wt.tap1;
                        const idx10 = ht.tap1 * side + wt.tap0;
                        const idx11 = ht.tap1 * side + wt.tap1;
                        const w00 = ht.w0 * wt.w0;
                        const w01 = ht.w0 * wt.w1;
                        const w10 = ht.w1 * wt.w0;
                        const w11 = ht.w1 * wt.w1;
                        for (0..ed) |d| {
                            const v = pos_data[idx00 * ed + d] * w00 +
                                pos_data[idx01 * ed + d] * w01 +
                                pos_data[idx10 * ed + d] * w10 +
                                pos_data[idx11 * ed + d] * w11;
                            self.patch_buf[base + d] += v;
                        }
                    }
                    return;
                }
            }

            for (0..np) |p| {
                if (p >= n_pos) break;
                const base = p * ed;
                for (0..ed) |d| {
                    const val = if (hf_row) pos_data[p * ed + d] else pos_data[d * n_pos + p];
                    self.patch_buf[base + d] += val;
                }
            }
        }
    }

    // ── Transformer block ─────────────────────────────────────────

    /// Run one ViT transformer block. The exact operations depend on the variant:
    ///   All:    LayerNorm → Attention → residual, LayerNorm → FFN → residual
    ///   Gemma4: RMSNorm (no bias), QK norms, SwiGLU FFN, post-attn/FFN RMSNorm
    ///   Gemma3: LayerNorm (with bias), no QK norms, GELU FFN (no gate), no post-norms
    ///   Qwen:   LayerNorm (with bias), fused QKV, no QK norms, GELU FFN (no gate), no post-norms
    fn visionBlock(self: *VisionEncoder, bi: u32) !void {
        const np: usize = self.n_patches;
        const ed: usize = self.embd_dim;
        const nh: usize = self.n_heads;
        const hd: usize = self.head_dim;
        const fd: usize = self.ffn_dim;

        // ── 1. Pre-attention LayerNorm ───────────────────────────
        const ln1_w = self.blockTensor(bi, "ln1.weight") orelse return error.MissingTensor;
        const ln1_ptr = try self.normAsF32(ln1_w, ed);
        const ln1_bias: ?[*]const f32 = if (self.has_bias)
            if (self.blockTensor(bi, "ln1.bias")) |bt| try self.tensorAsF32(bt) else null
        else
            null;

        for (0..np) |p| {
            const base = p * ed;
            if (ln1_bias) |bias| {
                layerNormCpu(
                    self.hidden[base..][0..ed],
                    self.norm_buf[base..][0..ed],
                    ln1_ptr,
                    bias,
                    ed,
                    self.norm_eps,
                );
            } else {
                rmsNormCpu(
                    self.hidden[base..][0..ed],
                    self.norm_buf[base..][0..ed],
                    ln1_ptr,
                    ed,
                    self.norm_eps,
                );
            }
        }

        // ── 2. Q/K/V projections ────────────────────────────────
        if (self.fused_qkv) {
            // Qwen: fused QKV, single batched GEMV producing [np, 3*embd_dim],
            // then scatter into separate Q/K/V buffers.
            // ffn_up is [np * ffn_dim], and validateDims guarantees ffn_dim >= 3*embd_dim.
            std.debug.assert(self.ffn_dim >= 3 * self.embd_dim);
            const qkv_w = self.blockTensor(bi, "attn_qkv.weight") orelse return error.MissingTensor;
            const qkv_bias: ?[*]const f32 = if (self.has_bias)
                if (self.blockTensor(bi, "attn_qkv.bias")) |bt| try self.tensorAsF32(bt) else null
            else
                null;

            const qkv_dim = 3 * ed;
            self.batchGemm(self.norm_buf.ptr, qkv_w, self.ffn_up.ptr, np, qkv_dim, ed);

            // Add bias and scatter into Q, K, V buffers
            for (0..np) |p| {
                const qkv_base = p * qkv_dim;
                const base = p * ed;
                if (qkv_bias) |bias| {
                    for (0..qkv_dim) |d| {
                        self.ffn_up[qkv_base + d] += bias[d];
                    }
                }
                @memcpy(self.q_buf[base..][0..ed], self.ffn_up[qkv_base..][0..ed]);
                @memcpy(self.k_buf[base..][0..ed], self.ffn_up[qkv_base + ed ..][0..ed]);
                @memcpy(self.v_buf[base..][0..ed], self.ffn_up[qkv_base + 2 * ed ..][0..ed]);
            }
        } else {
            // Separate Q/K/V projections, batched across all patches.
            // Each weight matrix is loaded once (row-by-row), multiplied against
            // all patch inputs, giving np× cache reuse vs per-patch calls.
            const qw = self.blockTensor(bi, "attn_q.weight") orelse return error.MissingTensor;
            const kw = self.blockTensor(bi, "attn_k.weight") orelse return error.MissingTensor;
            const vw = self.blockTensor(bi, "attn_v.weight") orelse return error.MissingTensor;

            const q_bias: ?[*]const f32 = if (self.has_bias)
                if (self.blockTensor(bi, "attn_q.bias")) |bt| try self.tensorAsF32(bt) else null
            else
                null;
            const k_bias: ?[*]const f32 = if (self.has_bias)
                if (self.blockTensor(bi, "attn_k.bias")) |bt| try self.tensorAsF32(bt) else null
            else
                null;
            const v_bias: ?[*]const f32 = if (self.has_bias)
                if (self.blockTensor(bi, "attn_v.bias")) |bt| try self.tensorAsF32(bt) else null
            else
                null;

            self.batchGemm(self.norm_buf.ptr, qw, self.q_buf.ptr, np, ed, ed);
            self.batchGemm(self.norm_buf.ptr, kw, self.k_buf.ptr, np, ed, ed);
            self.batchGemm(self.norm_buf.ptr, vw, self.v_buf.ptr, np, ed, ed);

            if (q_bias) |bias| for (0..np) |p| {
                const base = p * ed;
                for (0..ed) |d| self.q_buf[base + d] += bias[d];
            };
            if (k_bias) |bias| for (0..np) |p| {
                const base = p * ed;
                for (0..ed) |d| self.k_buf[base + d] += bias[d];
            };
            if (v_bias) |bias| for (0..np) |p| {
                const base = p * ed;
                for (0..ed) |d| self.v_buf[base + d] += bias[d];
            };
        }

        // ── 3. Per-head QK RMSNorm (Gemma4 only) ────────────────
        if (self.has_qk_norm) {
            const qn_t = self.blockTensor(bi, "attn_q_norm.weight");
            const kn_t = self.blockTensor(bi, "attn_k_norm.weight");

            if (qn_t) |qn| {
                const qn_ptr = try self.normAsF32(qn, hd);
                for (0..np) |p| {
                    for (0..nh) |h| {
                        const off = p * ed + h * hd;
                        rmsNormInPlace(self.q_buf[off..][0..hd], qn_ptr, hd, self.norm_eps);
                    }
                }
            }
            if (kn_t) |kn| {
                const kn_ptr = try self.normAsF32(kn, hd);
                for (0..np) |p| {
                    for (0..nh) |h| {
                        const off = p * ed + h * hd;
                        rmsNormInPlace(self.k_buf[off..][0..hd], kn_ptr, hd, self.norm_eps);
                    }
                }
            }
        }

        // ── 3b. Rotary position encoding in attention ──────────────
        {
            const pps = self.image_size / self.patch_size;
            if (self.variant == .gemma4_siglip2) {
                // Gemma 4: 2D RoPE, first half x-pos, second half y-pos (theta=100)
                applyRope2d(self.q_buf, np, nh, hd, pps, vit_rope_theta);
                applyRope2d(self.k_buf, np, nh, hd, pps, vit_rope_theta);
            } else if (self.variant == .qwen_vl) {
                // Qwen3.5 ViT: 2D rotate_half RoPE (height, width) in merge-block order.
                applyQwenVisionRope(self.q_buf, np, nh, hd, pps, qwen_spatial_merge, qwen_rope_theta);
                applyQwenVisionRope(self.k_buf, np, nh, hd, pps, qwen_spatial_merge, qwen_rope_theta);
            }
        }

        // ── 4. Full bidirectional attention ──────────────────────
        self.fullAttention();

        // ── 5. Output projection (batched across all patches) ───
        const ow = self.blockTensor(bi, "attn_out.weight") orelse return error.MissingTensor;
        const out_bias: ?[*]const f32 = if (self.has_bias)
            if (self.blockTensor(bi, "attn_out.bias")) |bt| try self.tensorAsF32(bt) else null
        else
            null;

        self.batchGemm(self.attn_out.ptr, ow, self.ffn_down.ptr, np, ed, ed);
        if (out_bias) |bias| for (0..np) |p| {
            const base = p * ed;
            for (0..ed) |d| self.ffn_down[base + d] += bias[d];
        };

        // ── 6. Post-attention RMSNorm + residual ────────────────
        if (self.has_post_norms) {
            const post_attn_t = self.blockTensor(bi, "attn_post_norm.weight");
            if (post_attn_t) |pan| {
                const pan_ptr = try self.normAsF32(pan, ed);
                for (0..np) |p| {
                    const base = p * ed;
                    rmsNormInPlace(self.ffn_down[base..][0..ed], pan_ptr, ed, self.norm_eps);
                }
            }
        }
        for (0..np * ed) |i| {
            self.hidden[i] += self.ffn_down[i];
        }

        // ── 7. Pre-FFN LayerNorm ────────────────────────────────
        const ln2_w = self.blockTensor(bi, "ln2.weight") orelse return error.MissingTensor;
        const ln2_ptr = try self.normAsF32(ln2_w, ed);
        const ln2_bias: ?[*]const f32 = if (self.has_bias)
            if (self.blockTensor(bi, "ln2.bias")) |bt| try self.tensorAsF32(bt) else null
        else
            null;

        for (0..np) |p| {
            const base = p * ed;
            if (ln2_bias) |bias| {
                layerNormCpu(
                    self.hidden[base..][0..ed],
                    self.norm_buf[base..][0..ed],
                    ln2_ptr,
                    bias,
                    ed,
                    self.norm_eps,
                );
            } else {
                rmsNormCpu(
                    self.hidden[base..][0..ed],
                    self.norm_buf[base..][0..ed],
                    ln2_ptr,
                    ed,
                    self.norm_eps,
                );
            }
        }

        // ── 8. FFN ──────────────────────────────────────────────
        if (self.ffn_has_gate) {
            // SwiGLU FFN (Gemma4): gate + up → SiLU(gate) * up → down
            // All three projections batched across patches.
            const gw = self.blockTensor(bi, "ffn_gate.weight") orelse return error.MissingTensor;
            const uw = self.blockTensor(bi, "ffn_up.weight") orelse return error.MissingTensor;
            const dw = self.blockTensor(bi, "ffn_down.weight") orelse return error.MissingTensor;

            self.batchGemm(self.norm_buf.ptr, gw, self.ffn_gate.ptr, np, fd, ed);
            self.batchGemm(self.norm_buf.ptr, uw, self.ffn_up.ptr, np, fd, ed);

            // SiLU(gate) * up, fused across all patches
            for (0..np * fd) |i| {
                self.ffn_gate[i] = silu(self.ffn_gate[i]) * self.ffn_up[i];
            }

            // Down projection (batched)
            self.batchGemm(self.ffn_gate.ptr, dw, self.ffn_down.ptr, np, ed, fd);
        } else {
            // GELU FFN (Gemma3, Qwen): up → GELU(up) → down (no gate)
            // Up and down projections batched across patches.
            const uw = self.blockTensor(bi, "ffn_up.weight") orelse return error.MissingTensor;
            const dw = self.blockTensor(bi, "ffn_down.weight") orelse return error.MissingTensor;

            const up_bias: ?[*]const f32 = if (self.has_bias)
                if (self.blockTensor(bi, "ffn_up.bias")) |bt| try self.tensorAsF32(bt) else null
            else
                null;
            const down_bias: ?[*]const f32 = if (self.has_bias)
                if (self.blockTensor(bi, "ffn_down.bias")) |bt| try self.tensorAsF32(bt) else null
            else
                null;

            self.batchGemm(self.norm_buf.ptr, uw, self.ffn_up.ptr, np, fd, ed);
            if (up_bias) |bias| for (0..np) |p| {
                const ff_base = p * fd;
                for (0..fd) |d| self.ffn_up[ff_base + d] += bias[d];
            };

            // GELU activation in-place (all patches contiguous)
            geluInPlace(self.ffn_up[0 .. np * fd]);

            // Down projection (batched)
            self.batchGemm(self.ffn_up.ptr, dw, self.ffn_down.ptr, np, ed, fd);
            if (down_bias) |bias| for (0..np) |p| {
                const in_base = p * ed;
                for (0..ed) |d| self.ffn_down[in_base + d] += bias[d];
            };
        }

        // ── 9. Post-FFN RMSNorm + residual ──────────────────────
        if (self.has_post_norms) {
            const post_ffn_t = self.blockTensor(bi, "ffn_post_norm.weight");
            if (post_ffn_t) |pfn| {
                const pfn_ptr = try self.normAsF32(pfn, ed);
                for (0..np) |p| {
                    const base = p * ed;
                    rmsNormInPlace(self.ffn_down[base..][0..ed], pfn_ptr, ed, self.norm_eps);
                }
            }
        }
        for (0..np * ed) |i| {
            self.hidden[i] += self.ffn_down[i];
        }
    }

    /// Non-causal multi-head self-attention over all patches.
    /// Every patch attends to every other patch (bidirectional).
    /// Parallelized across heads using the thread pool (if available).
    /// SIMD-optimized: vectorized QK dot products, softmax, and V accumulation.
    ///
    /// Uses chunked query processing: queries are tiled in groups of
    /// attention_chunk_size so the scores buffer stays bounded at
    /// n_heads * chunk * n_patches (instead of n_heads * n_patches^2).
    ///
    /// Input: self.q_buf, self.k_buf, self.v_buf [n_patches, embd_dim]
    /// Output: self.attn_out [n_patches, embd_dim]
    fn fullAttention(self: *VisionEncoder) void {
        const np: usize = self.n_patches;
        const nh: usize = self.n_heads;
        const chunk: usize = @min(np, attention_chunk_size);

        // Process queries in chunks to keep scores buffer bounded.
        var q_start: usize = 0;
        while (q_start < np) {
            const q_end = @min(q_start + chunk, np);

            // Parallelize across heads within each chunk.
            // Each head reads from shared q/k/v buffers and writes to non-overlapping
            // slices of scores[h*chunk*np..] and attn_out[..+h*hd..].
            const ctx = AttnChunkCtx{
                .self = self,
                .q_start = q_start,
                .q_count = q_end - q_start,
            };
            if (self.pool) |p| {
                p.parallelFor(nh, 1, @ptrCast(@constCast(&ctx)), &attnChunkWorker);
            } else {
                attnChunkWorker(@ptrCast(@constCast(&ctx)), 0, nh);
            }

            q_start = q_end;
        }
    }

    const AttnChunkCtx = struct {
        self: *VisionEncoder,
        q_start: usize,
        q_count: usize,
    };

    /// Worker function for parallelFor: processes heads [h_start..h_end) for one chunk.
    fn attnChunkWorker(raw_ctx: *anyopaque, h_start: usize, h_end: usize) void {
        const ctx: *const AttnChunkCtx = @ptrCast(@alignCast(raw_ctx));
        const s = ctx.self;
        const np: usize = s.n_patches;
        const hd: usize = s.head_dim;
        const ed: usize = s.embd_dim;
        const scale: f32 = if (s.variant == .gemma4_siglip2) 1.0 else 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const chunk: usize = @min(np, attention_chunk_size);
        const q_start = ctx.q_start;
        const q_count = ctx.q_count;

        const Vec = @Vector(vec_len, f32);
        const vec_zero: Vec = @splat(0.0);

        for (h_start..h_end) |h| {
            // QK dot products: scores[h, qi, j] = Q[q_start+qi, h] . K[j, h] * scale
            for (0..q_count) |qi| {
                const i = q_start + qi;
                const q_off = i * ed + h * hd;
                const q_ptr = s.q_buf[q_off..];

                for (0..np) |j| {
                    const k_off = j * ed + h * hd;
                    const k_ptr = s.k_buf[k_off..];

                    var acc: Vec = vec_zero;
                    var d: usize = 0;
                    while (d + vec_len <= hd) : (d += vec_len) {
                        const qv: Vec = q_ptr[d..][0..vec_len].*;
                        const kv: Vec = k_ptr[d..][0..vec_len].*;
                        acc = @mulAdd(Vec, qv, kv, acc);
                    }
                    var dot: f32 = @reduce(.Add, acc);
                    while (d < hd) : (d += 1) {
                        dot = @mulAdd(f32, q_ptr[d], k_ptr[d], dot);
                    }
                    s.scores[h * chunk * np + qi * np + j] = dot * scale;
                }
            }

            // Softmax over each row
            for (0..q_count) |qi| {
                const row_start = h * chunk * np + qi * np;
                softmaxSimd(s.scores[row_start..][0..np]);
            }

            // V accumulation: attn_out[i, h] = sum_j scores[h, qi, j] * V[j, h]
            for (0..q_count) |qi| {
                const i = q_start + qi;
                const out_off = i * ed + h * hd;
                {
                    var d: usize = 0;
                    while (d + vec_len <= hd) : (d += vec_len) {
                        s.attn_out[out_off + d ..][0..vec_len].* = vec_zero;
                    }
                    while (d < hd) : (d += 1) s.attn_out[out_off + d] = 0;
                }

                for (0..np) |j| {
                    const score = s.scores[h * chunk * np + qi * np + j];
                    const sv: Vec = @splat(score);
                    const v_off = j * ed + h * hd;
                    var d: usize = 0;
                    while (d + vec_len <= hd) : (d += vec_len) {
                        const vv: Vec = s.v_buf[v_off + d ..][0..vec_len].*;
                        const cur: Vec = s.attn_out[out_off + d ..][0..vec_len].*;
                        s.attn_out[out_off + d ..][0..vec_len].* = @mulAdd(Vec, sv, vv, cur);
                    }
                    while (d < hd) : (d += 1) {
                        s.attn_out[out_off + d] = @mulAdd(f32, score, s.v_buf[v_off + d], s.attn_out[out_off + d]);
                    }
                }
            }
        }
    }

    /// Project vision embeddings to LLM hidden dimension.
    ///   Gemma4: mm.input_projection.weight → RMSNorm (no weights)
    ///           The unweighted RMSNorm runs after the linear, unlike the
    ///           Gemma3 order below.
    ///   Gemma3: mm.soft_emb_norm → mm.input_projection.weight
    ///   Qwen:   MLP projector: GELU(x @ mm.0.weight + mm.0.bias) @ mm.2.weight + mm.2.bias
    fn projectToLlm(self: *VisionEncoder) !void {
        // After spatial merge, we project n_output_patches (not n_patches).
        const np: usize = self.n_output_patches;
        const ed: usize = self.embd_dim;
        const pd: usize = self.projection_dim;

        switch (self.variant) {
            .gemma4_siglip2 => {
                // Gemma 4: linear projection THEN RMSNorm (post-projection).
                const proj_t = self.fmt.getTensor("mm.input_projection.weight") orelse return error.MissingTensor;
                self.batchGemm(self.hidden.ptr, proj_t, self.output.ptr, np, pd, ed);

                // Post-projection RMSNorm without learnable weights
                for (0..np) |p| {
                    const base = p * pd;
                    rmsNormInPlaceNoWeight(self.output[base..][0..pd], pd, self.norm_eps);
                }
            },
            .qwen_vl => {
                // hidden is [n_patches, embd] (pixel-shuffled). Merge 2×2 → n_patches/4 tokens.
                const merge_factor: usize = qwen_merge_factor;
                const n_vit: usize = self.n_patches;
                const np_merged = n_vit / merge_factor;
                const merged_dim = ed * merge_factor;

                // Qwen3.8 merger.norm: per-token norm on ViT output before 2×2 concat.
                if (self.fmt.getTensor("mm.norm.weight")) |nw| {
                    const nptr = try self.normAsF32(nw, ed);
                    const nbias: ?[*]const f32 = if (self.fmt.getTensor("mm.norm.bias")) |bt| try self.tensorAsF32(bt) else null;
                    for (0..n_vit) |p| {
                        const base = p * ed;
                        if (nbias) |bias| {
                            layerNormInPlace(self.hidden[base..][0..ed], nptr, bias, ed, self.norm_eps);
                        } else {
                            rmsNormInPlace(self.hidden[base..][0..ed], nptr, ed, self.norm_eps);
                        }
                    }
                }

                const mm0_w = self.fmt.getTensor("mm.0.weight") orelse return error.MissingTensor;
                const mm0_bias: ?[*]const f32 = if (self.fmt.getTensor("mm.0.bias")) |bt| try self.tensorAsF32(bt) else null;
                const mm2_w = self.fmt.getTensor("mm.2.weight") orelse return error.MissingTensor;
                const mm2_bias: ?[*]const f32 = if (self.fmt.getTensor("mm.2.bias")) |bt| try self.tensorAsF32(bt) else null;

                const mid: usize = self.mlp_intermediate_dim;

                // The hidden buffer is already contiguous [np, ed].
                // Treating it as [np/4, 4*ed] is a zero-cost reshape.
                // Layer 0: intermediate = GELU(merged @ mm.0.weight + mm.0.bias)
                self.batchGemm(self.hidden.ptr, mm0_w, self.mlp_buf.ptr, np_merged, mid, merged_dim);
                if (mm0_bias) |bias| for (0..np_merged) |p| {
                    const mlp_base = p * mid;
                    for (0..mid) |d| self.mlp_buf[mlp_base + d] += bias[d];
                };
                geluInPlace(self.mlp_buf[0 .. np_merged * mid]);

                // Layer 2: output = intermediate @ mm.2.weight + mm.2.bias
                self.batchGemm(self.mlp_buf.ptr, mm2_w, self.output.ptr, np_merged, pd, mid);
                if (mm2_bias) |bias| for (0..np_merged) |p| {
                    const out_base = p * pd;
                    for (0..pd) |d| self.output[out_base + d] += bias[d];
                };
            },
        }
    }

    /// Apply post-encoder LayerNorm (v.post_ln) for Gemma3 and Qwen variants.
    /// Called after all ViT blocks, before projection to LLM dimension.
    fn applyPostLn(self: *VisionEncoder) !void {
        const np: usize = self.n_patches;
        const ed: usize = self.embd_dim;

        const ln_w = self.fmt.getTensor("v.post_ln.weight") orelse return error.MissingTensor;
        const ln_ptr = try self.normAsF32(ln_w, ed);
        const ln_bias: ?[*]const f32 = if (self.fmt.getTensor("v.post_ln.bias")) |bt| try self.tensorAsF32(bt) else null;

        for (0..np) |p| {
            const base = p * ed;
            if (ln_bias) |bias| {
                // Full LayerNorm (mean + variance) with bias
                layerNormInPlace(self.hidden[base..][0..ed], ln_ptr, bias, ed, self.norm_eps);
            } else {
                // RMSNorm (no mean subtraction, no bias)
                rmsNormInPlace(self.hidden[base..][0..ed], ln_ptr, ed, self.norm_eps);
            }
        }
    }

    /// 2D average pooling with kernel=n_merge, stride=n_merge (no padding).
    /// Reduces the hidden state grid from [pps_in, pps_in, embd_dim] to
    /// [pps_out, pps_out, embd_dim] by averaging non-overlapping blocks.
    /// Result is written to the BEGINNING of self.hidden, followed by
    /// sqrt(embd_dim) scaling to match llama.cpp's Gemma4V projector.
    fn avgPool2d(self: *VisionEncoder) void {
        const ed: usize = self.embd_dim;
        const k: usize = self.n_merge;
        const pps_in: usize = self.image_size / self.patch_size;
        const pps_out = pps_in / k;
        const inv_k2: f32 = 1.0 / @as(f32, @floatFromInt(k * k));
        const embd_scale: f32 = @sqrt(@as(f32, @floatFromInt(ed)));

        // Use norm_buf as temp output to avoid aliasing with self.hidden
        const out = self.norm_buf;

        for (0..pps_out) |oy| {
            for (0..pps_out) |ox| {
                const out_idx = oy * pps_out + ox;
                const out_base = out_idx * ed;
                // Zero the output slot
                @memset(out[out_base..][0..ed], 0);
                // Accumulate k×k input patches
                for (0..k) |dy| {
                    for (0..k) |dx| {
                        const iy = oy * k + dy;
                        const ix = ox * k + dx;
                        const in_idx = iy * pps_in + ix;
                        const in_base = in_idx * ed;
                        for (0..ed) |d| {
                            out[out_base + d] += self.hidden[in_base + d];
                        }
                    }
                }
                // Average and scale by sqrt(embd_dim)
                for (0..ed) |d| {
                    out[out_base + d] *= inv_k2 * embd_scale;
                }
            }
        }

        // Copy pooled result back to self.hidden (compact, n_output_patches × ed)
        const n_out = pps_out * pps_out;
        @memcpy(self.hidden[0 .. n_out * ed], out[0 .. n_out * ed]);
    }

    // ── Tensor lookup helpers ─────────────────────────────────────

    /// Look up a block-scoped tensor by block index and suffix.
    fn blockTensor(self: *VisionEncoder, bi: u32, suffix: []const u8) ?TensorInfo {
        var buf: [name_buf_size]u8 = undefined;
        const name = std.mem.print(&buf, "v.blk.{d}.{s}", .{ bi, suffix }) catch return null;
        return self.fmt.getTensor(name);
    }

    /// Batched matrix multiply on the backend: Y[np, n] = X[np, k] @ W[n, k]^T.
    /// `checkGemmWeights` admitted only `gemmDtype` weights at init.
    inline fn batchGemm(self: *VisionEncoder, x: [*]const f32, t: TensorInfo, y: [*]f32, np: usize, n: usize, k: usize) void {
        std.debug.assert(gemmDtype(t.dtype));
        self.be.gemm(x, .{ .data = t.data_ptr, .dtype = t.dtype }, y, np, n, k);
        self.be.sync();
    }

    /// Get weights as f32 pointer. Caches conversion (and SafeTensors RMS +1 bake)
    /// so subsequent images return a stable pointer with zero work.
    /// `warmNormCache` makes every conversion at init; after that this only
    /// hits the cache.
    fn normAsF32(self: *VisionEncoder, t: TensorInfo, n: usize) NormCacheError![*]const f32 {
        const key = @intFromPtr(t.data_ptr);
        for (self.norm_cache[0..self.norm_cache_len]) |entry| {
            if (entry.key == key) return entry.data.ptr;
        }

        const bake_one = self.shouldBakeRmsPlusOne(t);
        if (t.dtype == .f32 and !bake_one) return @ptrCast(@alignCast(t.data_ptr));

        if (self.norm_cache_len >= max_norm_entries)
            return error.NormCacheFull;
        const buf = try self.allocator.alloc(f32, n);
        quant.dequantToF32(buf, t.data_ptr, t.dtype, n);
        if (bake_one) {
            for (buf) |*v| v.* += 1.0;
        }
        self.norm_cache[self.norm_cache_len] = .{ .key = key, .data = buf };
        self.norm_cache_len += 1;
        return buf.ptr;
    }

    /// HuggingFace Qwen3_5RMSNorm is `(1+w)*x/rms` with zero-init `w`.
    /// GGUF converters bake the +1. MLX sanitize() also bakes it (conv1d `[C,K,1]`).
    /// LayerNorm (has a sibling .bias) must not bake.
    fn shouldBakeRmsPlusOne(self: *VisionEncoder, t: TensorInfo) bool {
        if (!self.fmt.is_safetensors) return false;
        if (self.fmt.qwen35MlxNormsShifted()) return false;
        if (std.mem.endsWith(u8, t.name, ".bias")) return false;
        const is_norm = std.mem.find(u8, t.name, "norm") != null or
            std.mem.find(u8, t.name, "ln1") != null or
            std.mem.find(u8, t.name, "ln2") != null or
            std.mem.find(u8, t.name, "post_ln") != null or
            std.mem.find(u8, t.name, "ln_q") != null;
        if (!is_norm) return false;
        if (std.mem.endsWith(u8, t.name, ".weight")) {
            var bias_buf: [name_buf_size]u8 = undefined;
            const base_len = t.name.len - ".weight".len;
            if (base_len + ".bias".len > bias_buf.len) return false;
            @memcpy(bias_buf[0..base_len], t.name[0..base_len]);
            const bias_suffix = ".bias";
            @memcpy(bias_buf[base_len..][0..bias_suffix.len], bias_suffix);
            if (self.fmt.getTensor(bias_buf[0 .. base_len + bias_suffix.len]) != null) return false;
        }
        return true;
    }

    /// `normAsF32` over every element of `t`.
    fn tensorAsF32(self: *VisionEncoder, t: TensorInfo) NormCacheError![*]const f32 {
        return self.normAsF32(t, t.numElements());
    }
};

// ── Module-level helper functions ─────────────────────────────────

/// Write `data` as raw f32 bytes to `filename` under `dir`, replacing any
/// earlier contents. The dump derives from the user's image (patch
/// embedding onward), so it is owner-only (0600), not world-readable:
/// CREAT mode alone does not narrow a pre-existing file, so fchmod
/// tightens it before any bytes land.
fn writeDump(dir: std.posix.fd_t, filename: []const u8, data: []const f32) (std.posix.OpenError || error{WriteFailed})!void {
    const fd = try std.posix.openat(dir, filename, .{
        .ACCMODE = .WRONLY,
        .CREAT = true,
        .TRUNC = true,
    }, 0o600);
    defer _ = std.posix.system.close(fd);
    if (comptime builtin.target.os.tag != .wasi and builtin.target.os.tag != .freestanding) {
        if (std.c.fchmod(fd, 0o600) != 0) return error.WriteFailed;
    }
    const bytes = std.mem.sliceAsBytes(data);
    var off: usize = 0;
    while (off < bytes.len) {
        const n = std.posix.system.write(fd, bytes[off..].ptr, bytes.len - off);
        if (n <= 0) return error.WriteFailed;
        off += @intCast(n);
    }
}

/// Weight dtypes `batchGemm` hands to `Backend.gemm`. The vision encoder has
/// no other matmul path.
fn gemmDtype(dtype: format_mod.DType) bool {
    return switch (dtype) {
        .f32, .bf16, .f16, .q8_0, .q4_0 => true,
        else => false,
    };
}

/// A matrix `encode` needs: present, in a `gemmDtype`.
fn requireGemmWeight(t: ?TensorInfo) error{ MissingTensor, UnsupportedWeightDtype }!void {
    const w = t orelse return error.MissingTensor;
    if (!gemmDtype(w.dtype)) return error.UnsupportedWeightDtype;
}

/// CPU-side RMS normalization with learned weights (no bias).
/// output[i] = input[i] / rms(input) * weight[i]
/// where rms = sqrt(mean(x^2) + eps).
fn rmsNormCpu(input: []const f32, output: []f32, weight: [*]const f32, n: usize, eps: f32) void {
    const V8 = @Vector(8, f32);
    const sum_sq = math_ops.simdDotF32(input.ptr, input.ptr, n);
    const inv_rms = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(n)) + eps);
    const inv_v: V8 = @splat(inv_rms);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        output[i..][0..8].* = @as(V8, input[i..][0..8].*) * inv_v * @as(V8, weight[i..][0..8].*);
    }
    while (i < n) : (i += 1) output[i] = input[i] * inv_rms * weight[i];
}

/// CPU-side in-place RMS normalization with learned weights (no bias).
/// x[i] = x[i] / rms(x) * weight[i]
fn rmsNormInPlace(x: []f32, weight: [*]const f32, n: usize, eps: f32) void {
    const V8 = @Vector(8, f32);
    const sum_sq = math_ops.simdDotF32(x.ptr, x.ptr, n);
    const inv_rms = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(n)) + eps);
    const inv_v: V8 = @splat(inv_rms);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        x[i..][0..8].* = @as(V8, x[i..][0..8].*) * inv_v * @as(V8, weight[i..][0..8].*);
    }
    while (i < n) : (i += 1) x[i] = x[i] * inv_rms * weight[i];
}

/// CPU-side in-place RMS normalization without learned weights.
/// x[i] = x[i] / rms(x)
/// Used for the Gemma4 post-projection norm (with_scale=False).
fn rmsNormInPlaceNoWeight(x: []f32, n: usize, eps: f32) void {
    const sum_sq = math_ops.simdDotF32(x.ptr, x.ptr, n);
    const inv_rms = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(n)) + eps);
    math_ops.simdScaleF32(x.ptr, inv_rms, n);
}

/// CPU-side full LayerNorm (mean subtraction + variance normalization) with weight and bias.
/// output[i] = (input[i] - mean) / sqrt(var + eps) * weight[i] + bias[i]
fn layerNormCpu(input: []const f32, output: []f32, weight: [*]const f32, bias: [*]const f32, n: usize, eps: f32) void {
    const V8 = @Vector(8, f32);
    // SIMD mean
    var sum_v: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) sum_v += @as(V8, input[i..][0..8].*);
    var sum: f32 = @reduce(.Add, sum_v);
    while (i < n) : (i += 1) sum += input[i];
    const mean = sum / @as(f32, @floatFromInt(n));

    // SIMD variance
    const mean_v: V8 = @splat(mean);
    var sq_v: V8 = @splat(0.0);
    i = 0;
    while (i + 8 <= n) : (i += 8) {
        const d = @as(V8, input[i..][0..8].*) - mean_v;
        sq_v = @mulAdd(V8, d, d, sq_v);
    }
    var sum_sq: f32 = @reduce(.Add, sq_v);
    while (i < n) : (i += 1) {
        const diff = input[i] - mean;
        sum_sq += diff * diff;
    }
    const inv_std = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(n)) + eps);

    // SIMD normalize, scale, shift
    const inv_v: V8 = @splat(inv_std);
    i = 0;
    while (i + 8 <= n) : (i += 8) {
        output[i..][0..8].* = (@as(V8, input[i..][0..8].*) - mean_v) * inv_v * @as(V8, weight[i..][0..8].*) + @as(V8, bias[i..][0..8].*);
    }
    while (i < n) : (i += 1) output[i] = (input[i] - mean) * inv_std * weight[i] + bias[i];
}

/// CPU-side in-place full LayerNorm with weight and bias.
/// x[i] = (x[i] - mean) / sqrt(var + eps) * weight[i] + bias[i]
fn layerNormInPlace(x: []f32, weight: [*]const f32, bias: [*]const f32, n: usize, eps: f32) void {
    const V8 = @Vector(8, f32);
    var sum_v: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) sum_v += @as(V8, x[i..][0..8].*);
    var sum: f32 = @reduce(.Add, sum_v);
    while (i < n) : (i += 1) sum += x[i];
    const mean = sum / @as(f32, @floatFromInt(n));

    const mean_v: V8 = @splat(mean);
    var sq_v: V8 = @splat(0.0);
    i = 0;
    while (i + 8 <= n) : (i += 8) {
        const d = @as(V8, x[i..][0..8].*) - mean_v;
        sq_v = @mulAdd(V8, d, d, sq_v);
    }
    var sum_sq: f32 = @reduce(.Add, sq_v);
    while (i < n) : (i += 1) {
        const diff = x[i] - mean;
        sum_sq += diff * diff;
    }
    const inv_std = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(n)) + eps);

    const inv_v: V8 = @splat(inv_std);
    i = 0;
    while (i + 8 <= n) : (i += 8) {
        x[i..][0..8].* = (@as(V8, x[i..][0..8].*) - mean_v) * inv_v * @as(V8, weight[i..][0..8].*) + @as(V8, bias[i..][0..8].*);
    }
    while (i < n) : (i += 1) x[i] = (x[i] - mean) * inv_std * weight[i] + bias[i];
}

/// SiLU activation: x * sigmoid(x). Forward to `math_ops.silu`.
inline fn silu(x: f32) f32 {
    return math_ops.silu(x);
}

/// Scalar GELU activation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
inline fn geluScalar(x: f32) f32 {
    const inner = @mulAdd(f32, gelu_cubic_coeff, x * x * x, x);
    const t = std.math.clamp(gelu_sqrt_2_over_pi * inner, math_ops.gelu_clamp_lo, math_ops.gelu_clamp_hi);
    const e2t = @exp(2.0 * t);
    return 0.5 * x * (1.0 + (e2t - 1.0) / (e2t + 1.0));
}

/// In-place GELU activation over a float slice.
/// Uses tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715*x^3))).
fn geluInPlace(x: []f32) void {
    for (x) |*v| {
        v.* = geluScalar(v.*);
    }
}

/// In-place SIMD-accelerated softmax over a float slice.
/// Numerically stable: subtracts max before exp to prevent overflow.
/// Follows the same vectorized pattern as sdpa.zig softmax.
fn softmaxSimd(x: []f32) void {
    const n = x.len;
    if (n == 0) return;
    const Vec = @Vector(vec_len, f32);

    // Pass 1: find max (SIMD)
    var max_acc: Vec = @splat(x[0]);
    var i: usize = 0;
    while (i + vec_len <= n) : (i += vec_len) {
        const sv: Vec = x[i..][0..vec_len].*;
        max_acc = @max(max_acc, sv);
    }
    var max_val: f32 = @reduce(.Max, max_acc);
    while (i < n) : (i += 1) max_val = @max(max_val, x[i]);

    // Pass 2: exp(x - max) and sum (fused, SIMD)
    const max_v: Vec = @splat(max_val);
    var sum_acc: Vec = @as(Vec, @splat(0.0));
    i = 0;
    while (i + vec_len <= n) : (i += vec_len) {
        const sv: Vec = x[i..][0..vec_len].*;
        const ev = @exp(sv - max_v);
        x[i..][0..vec_len].* = ev;
        sum_acc += ev;
    }
    var sum_exp: f32 = @reduce(.Add, sum_acc);
    while (i < n) : (i += 1) {
        x[i] = @exp(x[i] - max_val);
        sum_exp += x[i];
    }

    // Pass 3: normalize (SIMD)
    if (sum_exp > 0.0) {
        const inv_sum = 1.0 / sum_exp;
        const inv_v: Vec = @splat(inv_sum);
        i = 0;
        while (i + vec_len <= n) : (i += vec_len) {
            x[i..][0..vec_len].* = @as(Vec, x[i..][0..vec_len].*) * inv_v;
        }
        while (i < n) : (i += 1) x[i] *= inv_sum;
    }
}

/// Flatten a patch pixel into the conv-kernel vector.
/// PyTorch Conv3d: `[C, T, H, W]`. MLX Conv3d: `[T, H, W, C]`.
fn patchFlatIndex(c: usize, t: usize, dy: usize, dx: usize, ps: usize, temporal: usize, channels_last: bool) usize {
    if (channels_last) {
        return t * (ps * ps * n_channels) + dy * (ps * n_channels) + dx * n_channels + c;
    }
    return c * (temporal * ps * ps) + t * (ps * ps) + dy * ps + dx;
}

/// Layout of a 1D (Gemma3/Qwen) position table.
/// GGUF: [embd_dim, n_pos] column-major-ish → pos[d * n_pos + p]
/// HuggingFace: [n_pos, embd_dim] (or [1, n_pos, embd]) → pos[p * ed + d]
/// A table with no row dimension is read as `np` rows.
fn posTable1d(pos_t: TensorInfo, ed: usize, np: usize) struct { n_pos: usize, hf_row: bool } {
    const last = if (pos_t.n_dims > 0) pos_t.dims[pos_t.n_dims - 1] else 0;
    const hf_row = last == ed;
    var n_pos: usize = np;
    if (hf_row) {
        if (pos_t.n_dims >= 2) n_pos = @intCast(pos_t.dims[pos_t.n_dims - 2]);
    } else if (pos_t.n_dims >= 2) {
        n_pos = @intCast(pos_t.dims[1]);
    }
    return .{ .n_pos = n_pos, .hf_row = hf_row };
}

/// Reject a position table that `addPositionEmbedding` would read past.
/// 2D (Gemma 4): TensorInfo dims [2, max_pos, ed] with `max_pos >= pps`.
/// 1D: at least one row and `n_pos * ed` elements, where `np` is the
/// largest patch count the encoder runs.
fn validatePosTable(pos_t: TensorInfo, ed: usize, pps: usize, np: usize, is_2d: bool) error{InvalidMetadata}!void {
    if (is_2d) {
        if (pos_t.n_dims != 3 or pos_t.dims[0] < 2 or pos_t.dims[1] < pps or pos_t.dims[2] != ed)
            return error.InvalidMetadata;
        return;
    }
    const n_pos = posTable1d(pos_t, ed, np).n_pos;
    const need = std.math.mul(usize, n_pos, ed) catch return error.InvalidMetadata;
    if (n_pos == 0 or pos_t.numElements() < need) return error.InvalidMetadata;
}

/// Map a merge-block-major token index to the original (row, col) on a
/// `pps × pps` patch grid. Inverse of HF `get_vision_position_ids` packing:
/// reshape (h/m, m, w/m, m) then transpose the inner merge axes.
fn qwenMergeCoords(p: usize, pps: usize, merge: usize) struct { h: usize, w: usize } {
    const unit = merge * merge;
    const blocks_w = pps / merge;
    const group = p / unit;
    const inner = p % unit;
    const by = group / blocks_w;
    const bx = group % blocks_w;
    const dy = inner / merge;
    const dx = inner % merge;
    return .{ .h = by * merge + dy, .w = bx * merge + dx };
}

/// One-axis bilinear taps with `align_corners=True` (HF Qwen3.5 pos embed).
const BilinearAxis = struct { tap0: usize, tap1: usize, w0: f32, w1: f32 };

/// Cap on vision RoPE frequencies held in a stack buffer: head_dim/4 pairs
/// are needed, and no shipped ViT head exceeds 512 dims (hd/4 <= 128).
const max_freq_buf: usize = 128;

fn bilinearAxis(index: usize, size: usize, side: usize) BilinearAxis {
    if (size <= 1 or side <= 1) return .{ .tap0 = 0, .tap1 = 0, .w0 = 1.0, .w1 = 0.0 };
    const src = @as(f32, @floatFromInt(index)) * @as(f32, @floatFromInt(side - 1)) /
        @as(f32, @floatFromInt(size - 1));
    const floor_s = @floor(src);
    var tap0: usize = @intFromFloat(floor_s);
    if (tap0 >= side) tap0 = side - 1;
    const tap1 = @min(tap0 + 1, side - 1);
    const frac = src - floor_s;
    if (frac <= 0 or tap0 == tap1) return .{ .tap0 = tap0, .tap1 = tap0, .w0 = 1.0, .w1 = 0.0 };
    return .{ .tap0 = tap0, .tap1 = tap1, .w0 = 1.0 - frac, .w1 = frac };
}

/// Per-index `bilinearAxis` table for one (size, side) pair. The Qwen
/// resample asks for the same axis on every row and column patch, so the
/// caller builds this once and reads it per patch; `bilinearAxis` stays
/// the reference each entry must match bit for bit (see tests).
fn bilinearAxisTable(allocator: std.mem.Allocator, size: usize, side: usize) ![]BilinearAxis {
    const table = try allocator.alloc(BilinearAxis, size);
    for (0..size) |index| table[index] = bilinearAxis(index, size, side);
    return table;
}

/// Apply 2D neox-style RoPE to Q or K buffer for all patches.
/// For each patch at grid position (col=px, row=py):
///   - First half of each head: RoPE with position = px (column)
///   - Second half of each head: RoPE with position = py (row)
/// This matches llama.cpp's gemma4v.cpp add_pos callback which splits
/// each head dimension in two and applies separate RoPE for x and y.
fn applyRope2d(buf: []f32, np: usize, nh: usize, hd: usize, pps: usize, theta: f32) void {
    const half = hd / 2;
    const rope_dim = half; // each half gets its own RoPE
    const half_half = rope_dim / 2;
    const inv_rd: f32 = 1.0 / @as(f32, @floatFromInt(rope_dim));
    const neg_log_theta: f32 = -@log(theta);
    const ed = nh * hd;

    // freq[i] depends only on i, theta, and rope_dim: compute it once for
    // every patch instead of per patch. Expression is verbatim, so the
    // angles (and every rotated element) keep their exact bits.
    var freq_buf: [max_freq_buf]f32 = undefined;
    std.debug.assert(half_half <= freq_buf.len); // validateDims caps head_dim
    for (0..half_half) |i| {
        freq_buf[i] = @exp(neg_log_theta * @as(f32, @floatFromInt(2 * i)) * inv_rd);
    }

    for (0..np) |p| {
        const py = p / pps;
        const px = p % pps;
        const p_base = p * ed;

        // freq and cos/sin depend only on (i, px, py), not on the head:
        // compute them once per patch, then apply to every head. The
        // expressions are verbatim, so each element keeps its exact bits;
        // every element is still written exactly once.
        const px_f: f32 = @floatFromInt(px);
        const py_f: f32 = @floatFromInt(py);
        for (0..half_half) |i| {
            const freq = freq_buf[i];
            const angle_x = px_f * freq;
            const cos_x = @cos(angle_x);
            const sin_x = @sin(angle_x);
            const angle_y = py_f * freq;
            const cos_y = @cos(angle_y);
            const sin_y = @sin(angle_y);
            for (0..nh) |h| {
                const h_base = p_base + h * hd;

                // First half of head: RoPE with position = px (column)
                {
                    const r = buf[h_base + i];
                    const im = buf[h_base + i + half_half];
                    buf[h_base + i] = @mulAdd(f32, r, cos_x, -(im * sin_x));
                    buf[h_base + i + half_half] = @mulAdd(f32, r, sin_x, im * cos_x);
                }

                // Second half of head: RoPE with position = py (row)
                {
                    const off = h_base + half;
                    const r = buf[off + i];
                    const im = buf[off + i + half_half];
                    buf[off + i] = @mulAdd(f32, r, cos_y, -(im * sin_y));
                    buf[off + i + half_half] = @mulAdd(f32, r, sin_y, im * cos_y);
                }
            }
        }
    }
}

/// Qwen3.5 ViT rotary: HF `Qwen3_5VisionRotaryEmbedding` + `rotate_half`.
///
/// `rotary_dim = head_dim / 2`. Frequencies are `theta^(-2i/rotary_dim)` for
/// `i in 0 .. rotary_dim/2`. Height uses pairs `(i, i+half)`, width uses
/// `(i+n_freq, i+n_freq+half)`, with `half = head_dim/2` and `n_freq = half/2`.
/// Token index `p` is merge-block-major; spatial (h, w) come from `qwenMergeCoords`.
fn applyQwenVisionRope(buf: []f32, np: usize, nh: usize, hd: usize, pps: usize, merge: usize, theta: f32) void {
    std.debug.assert(hd >= 4 and hd % 4 == 0); // validateDims
    const half = hd / 2;
    const n_freq = half / 2;
    const rot_dim = half;
    const inv_rd: f32 = 1.0 / @as(f32, @floatFromInt(rot_dim));
    const neg_log_theta: f32 = -@log(theta);
    const ed = nh * hd;

    // freq[i] depends only on i, theta, and rot_dim: compute it once for
    // every patch instead of per patch. Expression is verbatim, so the
    // angles (and every rotated element) keep their exact bits.
    var freq_buf: [max_freq_buf]f32 = undefined;
    std.debug.assert(n_freq <= freq_buf.len); // validateDims caps head_dim
    for (0..n_freq) |i| {
        freq_buf[i] = @exp(neg_log_theta * @as(f32, @floatFromInt(2 * i)) * inv_rd);
    }

    for (0..np) |p| {
        const hw = qwenMergeCoords(p, pps, merge);
        const h_pos: f32 = @floatFromInt(hw.h);
        const w_pos: f32 = @floatFromInt(hw.w);
        const p_base = p * ed;

        // freq and cos/sin depend only on (i, h_pos, w_pos), not on the
        // head: compute them once per patch, then apply to every head.
        // The expressions are verbatim, so each element keeps its exact
        // bits; every element is still written exactly once.
        for (0..n_freq) |i| {
            const freq = freq_buf[i];
            const angle_h = h_pos * freq;
            const cos_h = @cos(angle_h);
            const sin_h = @sin(angle_h);
            const angle_w = w_pos * freq;
            const cos_w = @cos(angle_w);
            const sin_w = @sin(angle_w);
            for (0..nh) |h| {
                const h_base = p_base + h * hd;
                {
                    const r = buf[h_base + i];
                    const im = buf[h_base + i + half];
                    buf[h_base + i] = @mulAdd(f32, r, cos_h, -(im * sin_h));
                    buf[h_base + i + half] = @mulAdd(f32, r, sin_h, im * cos_h);
                }
                {
                    const j = i + n_freq;
                    const r = buf[h_base + j];
                    const im = buf[h_base + j + half];
                    buf[h_base + j] = @mulAdd(f32, r, cos_w, -(im * sin_w));
                    buf[h_base + j + half] = @mulAdd(f32, r, sin_w, im * cos_w);
                }
            }
        }
    }
}

// ── Tests ─────────────────────────────────────────────────────────

test "validateDims rejects degenerate header dimensions" {
    const good: VisionEncoder.Dims = .{
        .variant = .gemma4_siglip2,
        .patch_size = default_patch_size,
        .image_size = default_image_size,
        .embd_dim = default_embd_dim,
        .ffn_dim = default_ffn_dim,
        .n_blocks = default_n_blocks,
        .n_heads = default_n_heads,
        .projection_dim = default_projection_dim,
    };
    try VisionEncoder.validateDims(good);

    var d: VisionEncoder.Dims = good;
    d.patch_size = 0;
    try std.testing.expectError(error.InvalidMetadata, VisionEncoder.validateDims(d));

    d = good;
    d.image_size = d.patch_size - 1;
    try std.testing.expectError(error.InvalidMetadata, VisionEncoder.validateDims(d));

    d = good;
    // 100 / 32 = 3 patches per side covers 96 of 100 pixels; the encoder would
    // silently drop the last 4 rows and columns of the image.
    d.image_size = 100;
    d.patch_size = 32;
    try std.testing.expectError(error.InvalidMetadata, VisionEncoder.validateDims(d));

    d = good;
    d.embd_dim = 0;
    try std.testing.expectError(error.InvalidMetadata, VisionEncoder.validateDims(d));

    d = good;
    // head_dim would truncate from 43.5 to 43.
    d.embd_dim = default_n_heads * 43 + 1;
    try std.testing.expectError(error.InvalidMetadata, VisionEncoder.validateDims(d));

    d = good;
    d.projection_dim = 0;
    try std.testing.expectError(error.InvalidMetadata, VisionEncoder.validateDims(d));

    d = good;
    d.n_blocks = 0;
    try std.testing.expectError(error.InvalidMetadata, VisionEncoder.validateDims(d));
    d.n_blocks = max_blocks + 1;
    try std.testing.expectError(error.InvalidMetadata, VisionEncoder.validateDims(d));
}

test "VisionEncoder config defaults" {
    // Verify default SigLIP-2 configuration values
    try std.testing.expectEqual(@as(u32, 224), default_image_size);
    try std.testing.expectEqual(@as(u32, 16), default_patch_size);
    try std.testing.expectEqual(@as(u32, 196), default_image_size / default_patch_size * (default_image_size / default_patch_size));
    try std.testing.expectEqual(@as(u32, 1152), default_embd_dim);
    try std.testing.expectEqual(@as(u32, 72), default_embd_dim / default_n_heads);
    try std.testing.expectEqual(@as(u32, 4304), default_ffn_dim);
    try std.testing.expectEqual(@as(u32, 27), default_n_blocks);
}

test "softmaxSimd basic" {
    var x = [_]f32{ 1.0, 2.0, 3.0 };
    softmaxSimd(&x);
    // Sum should be 1.0
    var sum: f32 = 0.0;
    for (x) |v| sum += v;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-6);
    // Largest input should have largest probability
    try std.testing.expect(x[2] > x[1]);
    try std.testing.expect(x[1] > x[0]);
}

test "softmaxSimd uniform" {
    var x = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    softmaxSimd(&x);
    for (x) |v| {
        try std.testing.expectApproxEqAbs(@as(f32, 0.25), v, 1e-6);
    }
}

test "softmaxSimd exercises SIMD path" {
    // 16 elements ensures the vec_len=8 SIMD loop runs at least twice.
    var x: [16]f32 = undefined;
    for (0..16) |i| x[i] = @as(f32, @floatFromInt(i)) * 0.5;
    softmaxSimd(&x);
    var sum: f32 = 0.0;
    for (x) |v| {
        try std.testing.expect(v >= 0.0);
        sum += v;
    }
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-5);
    // Monotonically increasing input should yield monotonically increasing output
    for (1..16) |i| try std.testing.expect(x[i] >= x[i - 1]);
}

test "silu activation" {
    // silu(0) = 0
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), silu(0.0), 1e-6);
    // silu(x) ≈ x for large positive x
    const large_val = silu(10.0);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), large_val, 0.01);
    // silu is odd-ish: silu(-x) = -x * sigmoid(-x)
    const neg_val = silu(-2.0);
    try std.testing.expect(neg_val < 0.0);
}

test "geluScalar activation" {
    // gelu(0) = 0
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), geluScalar(0.0), 1e-6);
    // gelu(x) ≈ x for large positive x
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), geluScalar(3.0), 0.01);
    // gelu is negative for small negative x
    try std.testing.expect(geluScalar(-0.5) < 0.0);
    // gelu(-x) approaches 0 for large negative x
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), geluScalar(-5.0), 0.01);
}

test "geluInPlace" {
    var x = [_]f32{ 0.0, 1.0, -1.0, 2.0 };
    geluInPlace(&x);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), x[0], 1e-6);
    // GELU(1.0) ≈ 0.8412
    try std.testing.expectApproxEqAbs(@as(f32, 0.8412), x[1], 0.01);
    // GELU(-1.0) ≈ -0.1588
    try std.testing.expectApproxEqAbs(@as(f32, -0.1588), x[2], 0.01);
}

test "layerNormCpu basic" {
    const input = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var output: [4]f32 = undefined;
    const weight = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    const bias = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    layerNormCpu(&input, &output, &weight, &bias, 4, 1e-6);
    // mean = 2.5, var = 1.25, std = sqrt(1.25)
    const mean: f32 = 2.5;
    const inv_std = 1.0 / @sqrt(@as(f32, 1.25) + 1e-6);
    for (0..4) |i| {
        const expected = (@as(f32, @floatFromInt(i + 1)) - mean) * inv_std;
        try std.testing.expectApproxEqAbs(expected, output[i], 1e-4);
    }
}

test "layerNormCpu with bias" {
    const input = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var output: [4]f32 = undefined;
    const weight = [_]f32{ 2.0, 2.0, 2.0, 2.0 };
    const bias = [_]f32{ 0.5, 0.5, 0.5, 0.5 };
    layerNormCpu(&input, &output, &weight, &bias, 4, 1e-6);
    const mean: f32 = 2.5;
    const inv_std = 1.0 / @sqrt(@as(f32, 1.25) + 1e-6);
    for (0..4) |i| {
        const expected = (@as(f32, @floatFromInt(i + 1)) - mean) * inv_std * 2.0 + 0.5;
        try std.testing.expectApproxEqAbs(expected, output[i], 1e-4);
    }
}

test "layerNormInPlace basic" {
    var x = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const weight = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    const bias = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    const original = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    layerNormInPlace(&x, &weight, &bias, 4, 1e-6);
    const mean: f32 = 2.5;
    const inv_std = 1.0 / @sqrt(@as(f32, 1.25) + 1e-6);
    for (0..4) |i| {
        const expected = (original[i] - mean) * inv_std;
        try std.testing.expectApproxEqAbs(expected, x[i], 1e-4);
    }
}

test "rmsNormCpu basic" {
    const input = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var output: [4]f32 = undefined;
    const weight = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    rmsNormCpu(&input, &output, &weight, 4, 1e-6);
    // RMS = sqrt((1+4+9+16)/4) = sqrt(7.5)
    const rms = @sqrt(@as(f32, 7.5));
    for (0..4) |i| {
        const expected = @as(f32, @floatFromInt(i + 1)) / rms;
        try std.testing.expectApproxEqAbs(expected, output[i], 1e-4);
    }
}

test "rmsNormInPlace basic" {
    var x = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const weight = [_]f32{ 2.0, 2.0, 2.0, 2.0 };
    rmsNormInPlace(&x, &weight, 4, 1e-6);
    const rms = @sqrt(@as(f32, 7.5));
    for (0..4) |i| {
        const expected = @as(f32, @floatFromInt(i + 1)) / rms * 2.0;
        try std.testing.expectApproxEqAbs(expected, x[i], 1e-4);
    }
}

test "pixel normalization" {
    // Verify pixel_scale maps 255 -> ~1.0
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), 255.0 * pixel_scale, 1e-6);
}

test "VisionVariant detection constants" {
    // Verify variant enum values exist and are distinct
    try std.testing.expect(@backingInt(VisionVariant.gemma4_siglip2) != @backingInt(VisionVariant.qwen_vl));
}

test "qwen merge-block coords match HF spatial merge order" {
    const pps: usize = 4;
    const merge: usize = 2;
    // First 2×2 group at origin
    try std.testing.expectEqual(@as(usize, 0), qwenMergeCoords(0, pps, merge).h);
    try std.testing.expectEqual(@as(usize, 0), qwenMergeCoords(0, pps, merge).w);
    try std.testing.expectEqual(@as(usize, 0), qwenMergeCoords(1, pps, merge).h);
    try std.testing.expectEqual(@as(usize, 1), qwenMergeCoords(1, pps, merge).w);
    try std.testing.expectEqual(@as(usize, 1), qwenMergeCoords(2, pps, merge).h);
    try std.testing.expectEqual(@as(usize, 0), qwenMergeCoords(2, pps, merge).w);
    try std.testing.expectEqual(@as(usize, 1), qwenMergeCoords(3, pps, merge).h);
    try std.testing.expectEqual(@as(usize, 1), qwenMergeCoords(3, pps, merge).w);
    // Next group starts at col 2
    try std.testing.expectEqual(@as(usize, 0), qwenMergeCoords(4, pps, merge).h);
    try std.testing.expectEqual(@as(usize, 2), qwenMergeCoords(4, pps, merge).w);
    // Row-major p/pps would map p=2 → (0, 2). Merge-block maps it to (1, 0).
    try std.testing.expect(qwenMergeCoords(2, pps, merge).h != 2 / pps or qwenMergeCoords(2, pps, merge).w != 2 % pps);
}

test "bilinearAxis identity on matching grid" {
    const t = bilinearAxis(5, 48, 48);
    try std.testing.expectEqual(@as(usize, 5), t.tap0);
    try std.testing.expectEqual(@as(usize, 5), t.tap1);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), t.w0, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), t.w1, 1e-6);
}

test "bilinearAxis table matches per-call reference bit for bit" {
    // Pins the axis-table hoist used by the Qwen position resample: the
    // table is bilinearAxis(index, size, side) for every index, and the
    // resample loop must keep the same taps and weights.
    const sizes = [_]usize{ 1, 2, 4, 48 };
    const sides = [_]usize{ 1, 4, 48, 49 };
    for (sizes) |size| {
        for (sides) |side| {
            const table = try bilinearAxisTable(std.testing.allocator, size, side);
            defer std.testing.allocator.free(table);
            for (0..size) |index| {
                const want = bilinearAxis(index, size, side);
                const got = table[index];
                try std.testing.expectEqual(want.tap0, got.tap0);
                try std.testing.expectEqual(want.tap1, got.tap1);
                try std.testing.expectEqual(@as(u32, @bitCast(want.w0)), @as(u32, @bitCast(got.w0)));
                try std.testing.expectEqual(@as(u32, @bitCast(want.w1)), @as(u32, @bitCast(got.w1)));
            }
        }
    }
}

test "bilinearAxis align_corners downsamples 48→4" {
    // src = index * 47 / 3. index=0 → 0; index=3 → 47.
    const t0 = bilinearAxis(0, 4, 48);
    try std.testing.expectEqual(@as(usize, 0), t0.tap0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), t0.w0, 1e-5);
    const t3 = bilinearAxis(3, 4, 48);
    try std.testing.expectEqual(@as(usize, 47), t3.tap0);
    try std.testing.expectEqual(@as(usize, 47), t3.tap1);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), t3.w0, 1e-5);
}

test "applyQwenVisionRope height rotates pair (0, half)" {
    // hd=4 → half=2, n_freq=1. Token 0 at merge-block (0,0) is identity.
    // Token 2 at pps=4 merge=2 is spatial (1,0): height=1, width=0.
    var buf = [_]f32{ 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0 };
    applyQwenVisionRope(&buf, 3, 1, 4, 4, 2, 10000.0);
    // p=0 (0,0): unchanged
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), buf[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), buf[2], 1e-5);
    // p=2 (1,0): height pair (0,2) rotated by angle=1, width pair (1,3) stays 0
    const base = 8;
    try std.testing.expectApproxEqAbs(@cos(@as(f32, 1.0)), buf[base], 1e-5);
    try std.testing.expectApproxEqAbs(@sin(@as(f32, 1.0)), buf[base + 2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), buf[base + 1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), buf[base + 3], 1e-5);
}

test "applyRope2d multi-head keeps per-head bits" {
    // The head-hoisted loop computes freq/cos/sin once per patch instead of
    // per head; the reference below is the original per-head loop. Every
    // element must match bit for bit, including sign of zero.
    const np: usize = 5;
    const nh: usize = 3;
    const hd: usize = 8;
    const pps: usize = 3;
    const theta: f32 = 100.0;
    var buf: [np * nh * hd]f32 = undefined;
    var want: [np * nh * hd]f32 = undefined;
    for (0..buf.len) |i| {
        buf[i] = switch (i % 5) {
            0 => 0.0,
            1 => -0.0,
            else => @as(f32, @floatFromInt(i)) * 0.37 - 4.0,
        };
        want[i] = buf[i];
    }
    applyRope2d(&buf, np, nh, hd, pps, theta);
    const half = hd / 2;
    const half_half = half / 2;
    const inv_rd: f32 = 1.0 / @as(f32, @floatFromInt(half));
    const neg_log_theta: f32 = -@log(theta);
    for (0..np) |p| {
        const py = p / pps;
        const px = p % pps;
        for (0..nh) |h| {
            const h_base = p * nh * hd + h * hd;
            {
                const pos: f32 = @floatFromInt(px);
                for (0..half_half) |i| {
                    const freq = @exp(neg_log_theta * @as(f32, @floatFromInt(2 * i)) * inv_rd);
                    const angle = pos * freq;
                    const cos_a = @cos(angle);
                    const sin_a = @sin(angle);
                    const r = want[h_base + i];
                    const im = want[h_base + i + half_half];
                    want[h_base + i] = @mulAdd(f32, r, cos_a, -(im * sin_a));
                    want[h_base + i + half_half] = @mulAdd(f32, r, sin_a, im * cos_a);
                }
            }
            {
                const pos: f32 = @floatFromInt(py);
                const off = h_base + half;
                for (0..half_half) |i| {
                    const freq = @exp(neg_log_theta * @as(f32, @floatFromInt(2 * i)) * inv_rd);
                    const angle = pos * freq;
                    const cos_a = @cos(angle);
                    const sin_a = @sin(angle);
                    const r = want[off + i];
                    const im = want[off + i + half_half];
                    want[off + i] = @mulAdd(f32, r, cos_a, -(im * sin_a));
                    want[off + i + half_half] = @mulAdd(f32, r, sin_a, im * cos_a);
                }
            }
        }
    }
    for (0..buf.len) |i| {
        try std.testing.expectEqual(@as(u32, @bitCast(want[i])), @as(u32, @bitCast(buf[i])));
    }
}

test "applyQwenVisionRope multi-head keeps per-head bits" {
    // Same pin as applyRope2d: reference is the original per-head loop.
    const np: usize = 5;
    const nh: usize = 3;
    const hd: usize = 8;
    const pps: usize = 4;
    const merge: usize = 2;
    const theta: f32 = 10000.0;
    var buf: [np * nh * hd]f32 = undefined;
    var want: [np * nh * hd]f32 = undefined;
    for (0..buf.len) |i| {
        buf[i] = switch (i % 5) {
            0 => 0.0,
            1 => -0.0,
            else => @as(f32, @floatFromInt(i)) * 0.37 - 4.0,
        };
        want[i] = buf[i];
    }
    applyQwenVisionRope(&buf, np, nh, hd, pps, merge, theta);
    const half = hd / 2;
    const n_freq = half / 2;
    const inv_rd: f32 = 1.0 / @as(f32, @floatFromInt(half));
    const neg_log_theta: f32 = -@log(theta);
    for (0..np) |p| {
        const hw = qwenMergeCoords(p, pps, merge);
        const h_pos: f32 = @floatFromInt(hw.h);
        const w_pos: f32 = @floatFromInt(hw.w);
        for (0..nh) |h| {
            const h_base = p * nh * hd + h * hd;
            for (0..n_freq) |i| {
                const freq = @exp(neg_log_theta * @as(f32, @floatFromInt(2 * i)) * inv_rd);
                {
                    const angle = h_pos * freq;
                    const cos_a = @cos(angle);
                    const sin_a = @sin(angle);
                    const r = want[h_base + i];
                    const im = want[h_base + i + half];
                    want[h_base + i] = @mulAdd(f32, r, cos_a, -(im * sin_a));
                    want[h_base + i + half] = @mulAdd(f32, r, sin_a, im * cos_a);
                }
                {
                    const angle = w_pos * freq;
                    const cos_a = @cos(angle);
                    const sin_a = @sin(angle);
                    const j = i + n_freq;
                    const r = want[h_base + j];
                    const im = want[h_base + j + half];
                    want[h_base + j] = @mulAdd(f32, r, cos_a, -(im * sin_a));
                    want[h_base + j + half] = @mulAdd(f32, r, sin_a, im * cos_a);
                }
            }
        }
    }
    for (0..buf.len) |i| {
        try std.testing.expectEqual(@as(u32, @bitCast(want[i])), @as(u32, @bitCast(buf[i])));
    }
}

test "patchFlatIndex PyTorch CTHW vs MLX THWC" {
    const ps: usize = 16;
    const temporal: usize = 2;
    // Channel 0, first row, x=1, CTHW vs THWC disagree here.
    const c: usize = 0;
    const t: usize = 0;
    const dy: usize = 0;
    const dx: usize = 1;
    const pt = patchFlatIndex(c, t, dy, dx, ps, temporal, false);
    try std.testing.expectEqual(@as(usize, 1), pt);
    const mlx = patchFlatIndex(c, t, dy, dx, ps, temporal, true);
    try std.testing.expectEqual(@as(usize, 3), mlx);
}

test "fuzz: all vision functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            _ = smith;
            comptime {
                _ = &VisionEncoder.init;
                _ = &VisionEncoder.deinit;
                _ = &VisionEncoder.encode;
            }
        }
    }.f, .{});
}

// ── Synthetic Qwen ViT tests ──────────────────────────────────────

/// Tiny Qwen VL ViT under GGUF tensor names, run on the CPU backend: an 8×8
/// image in 2×2 patches (a 4×4 grid), one block, f32 matrices, and f16 norms,
/// biases, and position table so init has conversions to cache. Tests edit
/// `meta` or `tensors` before calling `encoder`. Pinned: initialize in place.
const TestQwenVit = struct {
    const ps: u32 = 2;
    const image: u32 = 8;
    const embd: u32 = 8;
    const heads: u32 = 2;
    const ffn: u32 = 3 * embd;
    const proj: u32 = 8;
    const mlp_mid: usize = 8;
    const patch_in: usize = ps * ps * n_channels;
    const grid: usize = image / ps;
    const merged: usize = embd * qwen_spatial_merge * qwen_spatial_merge;
    const weight_seed: u64 = 0x5651;
    /// Half-width of the uniform weight range.
    const weight_scale: f32 = 0.25;

    const Spec = struct { name: []const u8, rows: usize, cols: usize, half: bool = false, norm: bool = false };
    const specs = [_]Spec{
        .{ .name = "v.patch_embd.weight", .rows = embd, .cols = patch_in },
        .{ .name = "v.blk.0.attn_qkv.weight", .rows = 3 * embd, .cols = embd },
        .{ .name = "v.blk.0.attn_out.weight", .rows = embd, .cols = embd },
        .{ .name = "v.blk.0.ffn_up.weight", .rows = ffn, .cols = embd },
        .{ .name = "v.blk.0.ffn_down.weight", .rows = embd, .cols = ffn },
        .{ .name = "mm.0.weight", .rows = mlp_mid, .cols = merged },
        .{ .name = "mm.2.weight", .rows = proj, .cols = mlp_mid },
        .{ .name = "v.patch_embd.bias", .rows = 1, .cols = embd, .half = true },
        .{ .name = "v.position_embd.weight", .rows = grid * grid, .cols = embd, .half = true },
        .{ .name = "v.blk.0.ln1.weight", .rows = 1, .cols = embd, .half = true, .norm = true },
        .{ .name = "v.blk.0.ln1.bias", .rows = 1, .cols = embd, .half = true },
        .{ .name = "v.blk.0.ln2.weight", .rows = 1, .cols = embd, .half = true, .norm = true },
        .{ .name = "v.blk.0.ln2.bias", .rows = 1, .cols = embd, .half = true },
        .{ .name = "v.blk.0.attn_qkv.bias", .rows = 1, .cols = 3 * embd, .half = true },
        .{ .name = "v.blk.0.attn_out.bias", .rows = 1, .cols = embd, .half = true },
        .{ .name = "v.blk.0.ffn_up.bias", .rows = 1, .cols = ffn, .half = true },
        .{ .name = "v.blk.0.ffn_down.bias", .rows = 1, .cols = embd, .half = true },
        .{ .name = "mm.0.bias", .rows = 1, .cols = mlp_mid, .half = true },
        .{ .name = "mm.2.bias", .rows = 1, .cols = proj, .half = true },
    };
    const f32_count: usize = blk: {
        var n: usize = 0;
        for (specs) |s| n += if (s.half) 0 else s.rows * s.cols;
        break :blk n;
    };
    const f16_count: usize = blk: {
        var n: usize = 0;
        for (specs) |s| n += if (s.half) s.rows * s.cols else 0;
        break :blk n;
    };

    f32s: [f32_count]f32,
    f16s: [f16_count]u16,
    tensors: [specs.len]MockFormatT.NamedTensor,
    meta: [8]MockFormatT.MetaU32,
    mock: MockFormatT,
    cpu_be: backend_mod.CpuBackend,

    const MockFormatT = model_mod.MockFormat;

    fn init(self: *TestQwenVit) void {
        var prng = std.Random.DefaultPrng.init(weight_seed);
        const rand = prng.random();
        var off32: usize = 0;
        var off16: usize = 0;
        for (specs, 0..) |s, i| {
            const n = s.rows * s.cols;
            const ptr: [*]const u8 = if (s.half) blk: {
                for (self.f16s[off16..][0..n]) |*h| {
                    const v: f32 = if (s.norm) 1.0 else (rand.float(f32) * 2 - 1) * weight_scale;
                    h.* = @bitCast(@as(f16, @floatCast(v)));
                }
                defer off16 += n;
                break :blk @ptrCast(&self.f16s[off16]);
            } else blk: {
                for (self.f32s[off32..][0..n]) |*w| w.* = (rand.float(f32) * 2 - 1) * weight_scale;
                defer off32 += n;
                break :blk @ptrCast(&self.f32s[off32]);
            };
            self.tensors[i] = .{ .name = s.name, .info = .{
                .name = s.name,
                .n_dims = if (s.rows == 1) 1 else 2,
                .dims = if (s.rows == 1) .{ s.cols, 0, 0, 0 } else .{ s.rows, s.cols, 0, 0 },
                .dtype = if (s.half) .f16 else .f32,
                .data_ptr = ptr,
            } };
        }
        self.meta = .{
            .{ .key = "clip.vision.patch_size", .value = ps },
            .{ .key = "clip.vision.image_size", .value = image },
            .{ .key = "clip.vision.embedding_length", .value = embd },
            .{ .key = "clip.vision.feed_forward_length", .value = ffn },
            .{ .key = "clip.vision.block_count", .value = 1 },
            .{ .key = "clip.vision.attention.head_count", .value = heads },
            .{ .key = "clip.vision.projection_dim", .value = proj },
            .{ .key = "clip.vision.temporal_patch_size", .value = 1 },
        };
        self.mock = .{ .tensors = &self.tensors, .meta_u32 = &self.meta };
        self.cpu_be = .{};
    }

    fn setMeta(self: *TestQwenVit, key: []const u8, value: u32) void {
        for (&self.meta) |*m| {
            if (std.mem.eql(u8, m.key, key)) {
                m.value = value;
                return;
            }
        }
        unreachable;
    }

    fn tensor(self: *TestQwenVit, name: []const u8) *TensorInfo {
        for (&self.tensors) |*t| {
            if (std.mem.eql(u8, t.name, name)) return &t.info;
        }
        unreachable;
    }

    /// Hide a tensor from lookups by renaming its table entry.
    fn drop(self: *TestQwenVit, name: []const u8) void {
        for (&self.tensors) |*t| {
            if (std.mem.eql(u8, t.name, name)) {
                t.name = "dropped";
                return;
            }
        }
        unreachable;
    }

    fn encoder(self: *TestQwenVit) !VisionEncoder {
        return VisionEncoder.init(std.testing.allocator, self.mock.format(), .{ .cpu = &self.cpu_be }, null);
    }
};

fn newTestQwenVit() !*TestQwenVit {
    const tv = try std.testing.allocator.create(TestQwenVit);
    tv.init();
    return tv;
}

/// Init must fail with `expected`; a returned encoder is freed so the
/// failure reads as the wrong result, not as a leak.
fn expectInitError(expected: anyerror, tv: *TestQwenVit) !void {
    if (tv.encoder()) |enc| {
        var e = enc;
        e.deinit();
        return error.TestUnexpectedResult;
    } else |err| try std.testing.expectEqual(expected, err);
}

test "vision init rejects a fused QKV wider than the FFN buffer" {
    const tv = try newTestQwenVit();
    defer std.testing.allocator.destroy(tv);
    tv.setMeta("clip.vision.feed_forward_length", 3 * TestQwenVit.embd - 1);
    try expectInitError(error.InvalidMetadata, tv);
}

test "vision encode runs a synthetic Qwen ViT" {
    const tv = try newTestQwenVit();
    defer std.testing.allocator.destroy(tv);
    var enc = try tv.encoder();
    defer enc.deinit();

    // patch_spatial (12) exceeds embd (8): the channel-first image is larger
    // than np * embd_dim.
    var pixels: [TestQwenVit.image * TestQwenVit.image * n_channels]u8 = undefined;
    for (&pixels, 0..) |*p, i| p.* = @intCast(i * 37 % 256);

    const cached = enc.norm_cache_len;
    const out = try enc.encode(&pixels);
    // Every f16 norm, bias and position table was converted at init.
    try std.testing.expectEqual(cached, enc.norm_cache_len);
    const n_tokens = TestQwenVit.grid * TestQwenVit.grid / (qwen_spatial_merge * qwen_spatial_merge);
    try std.testing.expectEqual(n_tokens * TestQwenVit.proj, out.len);
    var any_nonzero = false;
    for (out) |v| {
        try std.testing.expect(std.math.isFinite(v));
        if (v != 0) any_nonzero = true;
    }
    try std.testing.expect(any_nonzero);
}

test "vision encode rejects a pixel buffer of the wrong size" {
    const tv = try newTestQwenVit();
    defer std.testing.allocator.destroy(tv);
    var enc = try tv.encoder();
    defer enc.deinit();
    var pixels: [3]u8 = .{ 0, 0, 0 };
    try std.testing.expectError(error.InvalidImageSize, enc.encode(&pixels));
}

fn initDeinitVision(allocator: Allocator, tv: *TestQwenVit) !void {
    var enc = try VisionEncoder.init(allocator, tv.mock.format(), .{ .cpu = &tv.cpu_be }, null);
    enc.deinit();
}

test "vision init frees everything when an allocation fails" {
    const tv = try newTestQwenVit();
    defer std.testing.allocator.destroy(tv);
    try std.testing.checkAllAllocationFailures(std.testing.allocator, initDeinitVision, .{tv});
}

test "vision init rejects a temporal patch size the patch weight does not hold" {
    const tv = try newTestQwenVit();
    defer std.testing.allocator.destroy(tv);
    // Metadata T=2 over a Conv2d weight: patchEmbed would unfold 2x the
    // values the weight rows (and norm_buf) hold.
    tv.setMeta("clip.vision.temporal_patch_size", 2);
    try expectInitError(error.InvalidMetadata, tv);
}

test "vision init rejects a position table smaller than the patch grid" {
    const tv = try newTestQwenVit();
    defer std.testing.allocator.destroy(tv);
    // One row of embd values: encode would read grid*grid rows from it.
    const pos = tv.tensor("v.position_embd.weight");
    pos.n_dims = 1;
    pos.dims = .{ TestQwenVit.embd, 0, 0, 0 };
    try expectInitError(error.InvalidMetadata, tv);
}

test "vision validatePosTable checks the Gemma 4 2D table shape" {
    const ed: usize = 8;
    const pps: usize = 4;
    const data = [_]u8{0};
    var t: TensorInfo = .{ .name = "v.position_embd.weight", .n_dims = 3, .dims = .{ 2, pps, ed, 0 }, .dtype = .f32, .data_ptr = &data };
    try validatePosTable(t, ed, pps, pps * pps, true);

    t.dims = .{ 2, pps - 1, ed, 0 };
    try std.testing.expectError(error.InvalidMetadata, validatePosTable(t, ed, pps, pps * pps, true));
    t.dims = .{ 1, pps, ed, 0 };
    try std.testing.expectError(error.InvalidMetadata, validatePosTable(t, ed, pps, pps * pps, true));
    t.dims = .{ 2, pps, ed - 1, 0 };
    try std.testing.expectError(error.InvalidMetadata, validatePosTable(t, ed, pps, pps * pps, true));
    t.n_dims = 2;
    t.dims = .{ pps, ed, 0, 0 };
    try std.testing.expectError(error.InvalidMetadata, validatePosTable(t, ed, pps, pps * pps, true));
}

test "vision init rejects a weight dtype the GEMM path cannot run" {
    const tv = try newTestQwenVit();
    defer std.testing.allocator.destroy(tv);
    tv.tensor("v.blk.0.ffn_up.weight").dtype = .q4_k;
    try expectInitError(error.UnsupportedWeightDtype, tv);
}

test "vision init rejects a missing projector weight" {
    const tv = try newTestQwenVit();
    defer std.testing.allocator.destroy(tv);
    tv.drop("mm.2.weight");
    try expectInitError(error.MissingTensor, tv);
}

test "vision init rejects a Qwen head_dim not divisible by 4" {
    const tv = try newTestQwenVit();
    defer std.testing.allocator.destroy(tv);
    // embd 8 over 4 heads is head_dim 2.
    tv.setMeta("clip.vision.attention.head_count", 4);
    try expectInitError(error.InvalidMetadata, tv);
}

test "vision writeDump replaces a longer earlier dump" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const long = [_]f32{ 1, 2, 3, 4 };
    const short = [_]f32{5};
    try writeDump(tmp.dir.handle, "dump.bin", &long);
    try writeDump(tmp.dir.handle, "dump.bin", &short);
    var buf: [64]u8 = undefined;
    const got = try tmp.dir.readFile(std.testing.io, "dump.bin", &buf);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&short), got);
}

test "vision encode pooled bands match inline bits" {
    // fullAttention splits heads across the pool; each head owns disjoint
    // scores/attn_out rows, so pooled output must equal inline bit-for-bit.
    // Two encoders over the same mock weights: a pool ignored by the pooled
    // encoder would compare one-thread code with itself and pass, so the
    // pool must actually be attached. Deterministic weights make any band
    // offset (a head written late, a chunk boundary missed) visible.
    const allocator = std.testing.allocator;
    var threaded = Io.Threaded.init(allocator, .{});
    defer threaded.deinit();
    var pool = ThreadPool.init(2);
    pool.spawn(threaded.io());
    defer pool.deinit();
    try std.testing.expect(pool.n_workers >= 2);

    const tv = try newTestQwenVit();
    defer allocator.destroy(tv);
    var inline_enc = try VisionEncoder.init(allocator, tv.mock.format(), .{ .cpu = &tv.cpu_be }, null);
    defer inline_enc.deinit();
    var pooled_enc = try VisionEncoder.init(allocator, tv.mock.format(), .{ .cpu = &tv.cpu_be }, &pool);
    defer pooled_enc.deinit();

    var pixels: [TestQwenVit.image * TestQwenVit.image * n_channels]u8 = undefined;
    for (&pixels, 0..) |*p, i| p.* = @intCast(i * 37 % 256);
    const out_inline = try inline_enc.encode(&pixels);
    const buf_inline = try allocator.dupe(f32, out_inline);
    defer allocator.free(buf_inline);
    const out_pooled = try pooled_enc.encode(&pixels);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(buf_inline), std.mem.sliceAsBytes(out_pooled));
}

test "attention_chunk_size guard" {
    // Verify the chunk constant is reasonable: with chunk_size=64 and 4096 patches,
    // scores buffer is 16 * 64 * 4096 * 4 = 16MB (bounded, vs 1GB for full n^2).
    try std.testing.expectEqual(@as(u32, 64), attention_chunk_size);
    const scores_bytes = @as(usize, default_n_heads) * attention_chunk_size * 4096 * @sizeOf(f32);
    // Bound, not a restatement: raising attention_chunk_size to 1024 would
    // push this to 256MB and the name's promise would quietly break.
    try std.testing.expect(scores_bytes <= 32 * 1024 * 1024);
}
