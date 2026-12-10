# Megakernel Implementation

**Status**: `--megakernel` enables Tier 1 (fused FFN). Tier 2/3 kernels and dispatch helpers exist, but model forward paths do not call them.
**Last verified**: 2026-09-27 (tier status, kernel/file counts, `ModelDesc` fields, and `--megakernel` arch/backend gate checked against source; throughput table from the recorded run).

Three-tier fused GPU kernel system eliminating per-layer dispatch overhead (inspired by [Luce Megakernel](https://github.com/Luce-Org/luce-megakernel), 3.4× prefill and 1.55× decode on Qwen 3.5-0.8B):
1. **Fused FFN** (active via `--megakernel`): 3→1 dispatch per FFN layer; up to +93% short decode.
2. **True Megakernel** (hand-written): single dispatch for all layers; 4 Metal + 3 CUDA + 1 ROCm files. Only Metal implements attention (CUDA/ROCm are scaffolds). Dispatch helpers exist; not wired to `--megakernel`.
3. **Composed Megakernel** (auto-generated): `mega_compose.zig` generates MSL from metadata at runtime; not selected by `--megakernel`.

## CLI

```bash
agave model.gguf --megakernel "prompt"     # Fused FFN (active)
agave model.gguf "prompt"                  # Standard dispatch (default)
```

`--megakernel` CLI gate (`src/main.zig`): Qwen 3.5 and Gemma 4 on Metal; Qwen 3.5 on CUDA. Other arches/backends error (including ROCm), even where Tier 2 files exist.

## Tier 1: Fused FFN Kernels (Active)

Fuses gate GEMV + up GEMV + activation into one dispatch per FFN layer (saves 2 dispatches/layer, 48-84 per token).

### Metal: 13 kernels in `megakernel.metal`

| Kernel | Activation | Quant | Models |
|--------|-----------|-------|--------|
| `fused_ffn_gate_up_silu_q8` | SiLU | Q8_0 | Qwen 3.5 |
| `fused_ffn_gate_up_silu_q4_k` | SiLU | Q4_K | Qwen 3.5 |
| `fused_ffn_gate_up_silu_q5_k` | SiLU | Q5_K | Qwen 3.5 |
| `fused_ffn_gate_up_silu_q6_k` | SiLU | Q6_K | Qwen 3.5 |
| `fused_ffn_gate_up_silu_q4_0` | SiLU | Q4_0 | Qwen 3.5 |
| `fused_ffn_gate_up_gelu_q8` | GELU | Q8_0 | Gemma 4 |
| `fused_ffn_gate_up_gelu_q4_k` | GELU | Q4_K | Gemma 4 |
| `fused_ffn_gate_up_gelu_q5_k` | GELU | Q5_K | Gemma 4 |
| `fused_ffn_gate_up_gelu_q6_k` | GELU | Q6_K | Gemma 4 |
| `fused_ffn_gate_up_gelu_q4_0` | GELU | Q4_0 | Gemma 4 |
| `fused_ffn_gate_up_silu_mlx_q4` | SiLU | MLX_Q4 | Compiled, not dispatched (`--megakernel` admits only Qwen 3.5/Gemma 4; DS4 fused FFN is off) |
| `fused_ffn_gate_up_clamped_silu_q2_k` | clamped SiLU | Q2_K | DeepSeek V4 (compiled, not dispatched; see below) |
| `fused_ffn_gate_up_clamped_silu_mxfp4` | clamped SiLU | MXFP4 | DeepSeek V4 (compiled, not dispatched; see below) |

Both clamped-SiLU kernels compile, but `Ds4Model.ffnLayer` (`src/models/deepseek4.zig`) sets `const use_fused = false`, running the 3-phase unfused gate/up/clampedSiluMul path. That constant disables MXFP4 (Metal compiler issue) and Q2_K (quantization too aggressive for coherent output) together, with no runtime switch.

### CUDA: 4 kernel files (Q8_0, Q4_K, Q5_K, Q6_K)

SiLU for Q8_0/Q4_K/Q5_K/Q6_K, GELU for Q8_0. PTX compiled and appended to `all.ptx`.

### Performance (M4 Pro 48GB)

| Model | Quant | Standard | Megakernel | Delta |
|-------|-------|----------|------------|-------|
| Qwen 3.5 0.8B | Q8_0 | 111.7 tok/s | 116.3 tok/s | **+4%** |
| Qwen 3.5 0.8B | Q8_0 (profiled) | 23.8 tok/s | 25.5 tok/s | **+7%** |
| Gemma 4 E2B | Q4_K_M (short) | 9.9 tok/s | 19.1 tok/s | **+93%** |
| Gemma 4 E2B | Q4_K_M (100 tok) | 12.4 tok/s | 12.7 tok/s | +2% |
| Gemma 4 E2B | Q4_K_M (prefill) | 2206 ms | 1702 ms | **−23%** |

With Q5_K/Q6_K fused kernels, every FFN layer in Q4_K_M mixed quant uses the fused path; short sequences gain most (+93%) where dispatch overhead dominates.

## Tier 2: True Megakernels (Architecture Built)

Single GPU dispatch for all layers using composable building blocks and atomic grid sync.

### Composable Building Blocks (`mega_common.metal`, 752 lines)

| Block | Purpose |
|-------|---------|
| `mega_grid_sync` | Atomic counter barrier (Metal `memory_order_relaxed`) |
| `mega_rms_norm` / `mega_add_rms_norm` | Multi-TG cooperative norm with atomic sum-of-squares |
| `mega_gemv_q8` / `mega_gemv_q4k` / `mega_gemv_q4_0` / `mega_gemv_q5k` / `mega_gemv_q6k` | Per-TG GEMV stages (all K-quant formats) |
| `mega_silu_mul` / `mega_gelu_mul` / `mega_relu_squared` / `mega_silu_mul_clamp` | All activation types |
| `mega_rope` | Rotary position encoding |
| `mega_add` | Residual addition |
| `mega_kv_append_f32` / `mega_kv_append_tq` | KV cache append (f32 + TurboQuant WHT encode) |
| `mega_sync_reset` | Reset atomic sync counter between stages |
| `mega_sdpa_inline` | Full inline SDPA with TQ+ dequant, sparse V (1e-6), GQA, online softmax |

### True Megakernel Files

| Backend | File | Model | Quant |
|---------|------|-------|-------|
| Metal | `mega_qwen35_q8.metal` | Qwen 3.5 | Q8_0 |
| Metal | `mega_qwen35_q4k.metal` | Qwen 3.5 | Q4_K |
| Metal | `mega_gemma_q4k.metal` | Gemma 4 | Q4_K |
| Metal | `mega_gemma_q8.metal` | Gemma 4 | Q8_0 |
| CUDA | `mega_qwen35_q8.zig` | Qwen 3.5 | Q8_0 |
| CUDA | `mega_gemma_q4k.zig` | Gemma 4 | Q4_K |
| CUDA | `mega_gemma_q8.zig` | Gemma 4 | Q8_0 |
| ROCm | `mega_qwen35_q8.zig` | Qwen 3.5 | Q8_0 |

### TurboQuant+ in Megakernels

The `mega_sdpa_inline` block supports:
- **Asymmetric K/V types**: different bits_k and bits_v per call
- **Sparse V threshold** (1e-6): skip positions with negligible softmax weight
- **Boundary V**: caller passes per-layer bits_v (f16 for first/last N layers)
- **TurboQuant 2/3/4-bit**: WHT inverse + Lloyd-Max codebook dequantization
- **Online softmax**: FlashAttention-2 incremental max/sum tracking

### Integration Status

Sources compile and `dispatchMegakernel*` helpers exist on Metal, CUDA, and ROCm (signature tests only), but model forward paths never call them: `--megakernel` sets `megakernel_enabled` for Tier 1 fused FFN only. Paged KV, DeltaNet recurrence, and Qwen 3.5 Q+gate deinterleave use standard per-op dispatch.

Known limitations:
- Qwen 3.5: Q+gate deinterleave, per-head QK norms, and sigmoid gate are not in the megakernel.
- Gemma 4: sliding-window vs global attention layers differ in head dims.
- Paged KV cache is incompatible with flat KV arrays in the megakernel (needs flat allocation mode).
- CUDA/ROCm `mega_qwen35_q8.zig` and `mega_gemma_{q8,q4k}.zig`: attention is a scaffold feeding `q_buf` straight to output projection without writing the KV cache; not valid forward passes and must not be dispatched.
- DeltaNet SSM: sequential recurrence does not parallelize across TGs.

## Tier 3: Composed Megakernels (Auto-Generated)

`mega_compose.zig` generates model-specific MSL at runtime from model metadata, avoiding hand-written per-model files; Metal compiles it via `newLibraryWithSource`.

### Architecture

```
Model Metadata (GGUF/SafeTensors)
        |
        v
    ModelDesc struct         ← populated from format metadata at model init
        |
        v
    composeMSL(buf, desc)    ← generates MSL source string in a stack buffer
        |
        v
    MSL source               ← references building blocks from mega_common.metal
        |
        v
    compileComposedMegakernel()  ← Metal runtime compile (newLibraryWithSource)
        |
        v
    dispatchMegakernelAuto()     ← single GPU dispatch for all layers
```

### Key Files

| File | Role |
|------|------|
| `src/backend/mega_compose.zig` | `ModelDesc` struct, `composeMSL()` function, helper constructors |
| `src/backend/kernels/metal/mega_common.metal` | 18 composable building blocks (752 lines) |
| `src/backend/metal.zig` | `compileComposedMegakernel()`, `dispatchMegakernelAuto()` |

### What the Composer Handles Automatically

From `ModelDesc`, the composer selects building blocks per stage:
- **Quant dispatch**: Q8_0, Q4_K, Q5_K, Q6_K, Q4_0 (`mega_gemv_*`)
- **Activation**: SiLU (`mega_silu_mul`), GELU (`mega_gelu_mul`), ReLU-squared (`mega_relu_squared`)
- **Layer types**: attention (gets SDPA), DeltaNet, MoE, FFN-only (skips SDPA)
- **Residual pattern**: fused (Qwen `addRmsNorm`) or separate (Gemma `add` + `norm`)
- **Post-attention norm**: optional fused `mega_add_rms_norm`
- **Inline SDPA & TurboQuant+**: KV append (`mega_kv_append_f32` or `mega_kv_append_tq`), online softmax, sparse V, GQA, and `mega_sdpa_inline`

### Adding a New Model

Define a `ModelDesc` with no MSL or shader code:

```zig
const mega_compose = @import("backend/mega_compose.zig");
const ModelDesc = mega_compose.ModelDesc;

const desc = ModelDesc{
    .name = "new_model",
    .n_layers = 32,
    .n_embd = 4096,
    .n_ff = 11008,
    .n_head = 32,
    .n_kv = 8,
    .head_dim = 128,
    .rope_dim = 128,
    .rope_theta = 10000.0,
    .rms_eps = 1e-6,
    .max_seq_len = 4096,
    .activation = .silu,
    .quant = .q4_k,
    .layer_types = ModelDesc.uniform(32, .attention),
    // Per-layer overrides (0 = use default). For models with varying dims:
    // .layer_n_head = ...,      // per-layer Q head count
    // .layer_n_kv = ...,        // per-layer KV head count
    // .layer_head_dim = ...,    // per-layer head dimension
    // .layer_n_ff = ...,        // per-layer FFN dimension
    // .layer_rope_theta = ...,  // per-layer RoPE theta
    // .layer_sliding_window = ..., // per-layer sliding window size
};

// Generate MSL and compile at init
var buf: [32768]u8 = undefined;
const msl = mega_compose.composeMSL(&buf, desc);
try metal_be.compileComposedMegakernel(msl);

// Dispatch in forward pass (see metal.zig for full parameter list:
// weights, layer_offsets, kv_keys, kv_values, hidden, scratch, sync_ctrs, params, n_tgs)
metal_be.dispatchMegakernelAuto(weights, weights_size, layer_offsets, ...);
```

Helper constructors simplify common patterns:

| Constructor | Pattern |
|-------------|---------|
| `ModelDesc.uniform(n, .attention)` | All layers are attention (Gemma 4 dense) |
| `ModelDesc.qwenHybrid(n, interval)` | DeltaNet except every Nth layer is attention (Qwen 3.5) |

### ModelDesc Flags

| Flag | Default | Effect |
|------|---------|--------|
| `has_gate` | false | Q projection includes interleaved gate (Qwen 3.5) |
| `has_qk_norm` | false | Per-head Q/K RMS norms after projection |
| `has_post_attn_norm` | false | Post-attention fused addRmsNorm |
| `fuse_residual` | false | Deferred residual pattern (Qwen addRmsNorm) |

### Composed vs Hand-Written

| Aspect | Hand-Written (Tier 2) | Composed (Tier 3) |
|--------|----------------------|-------------------|
| Adding a model | Write ~200-400 lines MSL/PTX | Define a `ModelDesc` struct |
| Quant variants | Separate file per quant | Automatic from `desc.quant` |
| Optimization level | Maximum (hand-tuned) | Good (building block composition) |
| Maintenance | Per-file updates | Update building blocks once |
| Backend support | Metal + CUDA + ROCm | Metal only (runtime MSL compile) |

## Model Coverage

| Model | Fused FFN | True Megakernel | Composed Megakernel | Notes |
|-------|:---------:|:---------------:|:-------------------:|-------|
| Qwen 3.5 | SiLU (all quants) | Q8_0 + Q4_K | Yes (SiLU, fused residual) | DeltaNet breaks out to standard dispatch |
| Gemma 4 (dense) | GELU (all quants) | Q4_K + Q8_0 | Yes (GELU, uniform) | SL/GL attention complicates true megakernel |
| Gemma 4 (MoE) | GELU (per-expert) | n/a | n/a | MoE routing is CPU-side |

## Pipeline/Kernel Counts

| Backend | Pipelines/Kernels | Megakernel Files | Composed |
|---------|:-----------------:|:----------------:|:--------:|
| Metal | 94 | 6 (4 true + megakernel.metal + mega_common.metal) | Yes (runtime MSL) |
| CUDA | 63 | 7 (3 scaffolds + 4 fused FFN) | No |
| ROCm | 49 | 1 (Qwen 3.5 Q8_0 scaffold) | No |

Runtime pipelines from `compileComposedMegakernel()` (`mega_compose.zig`) are excluded from the static totals above.

## Key Source Files

| File | Lines | Purpose |
|------|-------|---------|
| `src/backend/mega_compose.zig` | ~1,054 | Composable megakernel generator (ModelDesc, composeMSL) |
| `src/backend/kernels/metal/mega_common.metal` | 752 | 18 composable building blocks |
| `src/backend/kernels/metal/megakernel.metal` | n/a | 13 fused FFN kernels (Tier 1) |
| `src/backend/kernels/metal/mega_*.metal` | n/a | 4 hand-written true megakernels (Tier 2) |
| `src/backend/metal.zig` | n/a | `compileComposedMegakernel()`, `dispatchMegakernelAuto()` |

## References

- [Luce Megakernel](https://github.com/Luce-Org/luce-megakernel), Qwen 3.5-0.8B CUDA megakernel, 3.4× prefill speedup
- [Cooperative Groups (CUDA)](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cooperative-groups), Grid-level synchronization
- [Metal Atomic Operations](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf), `atomic_fetch_add_explicit` with `memory_order_relaxed`
