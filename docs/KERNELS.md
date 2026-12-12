# Kernel Implementation Status

**Last Updated**: 2026-12-11

Compute kernel status across backends:
- **Native**: implemented on target hardware (GPU shader or CPU SIMD)
- **CPU perf**: routed to CPU where CPU beats GPU dispatch
- **Missing**: no GPU kernel; `@panic` at runtime if called

**Policy**: Each backend implements an op or deliberately routes it to CPU with a justifying comment (recorded below). Missing kernels at load panic; backends never silently fall back to CPU on load failure. Documented CPU routing (non-exhaustive; see `AGENTS.md`, "GPU backends") covers faster-on-CPU ops (embLookup single-row read on CUDA/ROCm/Metal/WebGPU, Metal softmax below 128 elements, Metal rmsNorm at or below 8192 elements) and KV layouts without a GPU kernel (`KvQuantType.cpuSdpaOnly`).

---

## Compute Operations

| Operation | CPU | Metal | Vulkan | CUDA | ROCm | WebGPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| RMS Norm | Native (SIMD) | Native (fused) | Native (fused) | Native | Native | Native |
| RMS Norm Multi (per-head) | Native | Native | Native | Native | Native | Native |
| L2 Norm | Native (SIMD) | Native | Native (fused) | Native | Native | Native |
| Softmax | Native (SIMD) | Native (3-pass) | Native (fused) | Native | Native | Native |
| SiLU | Native (SIMD) | Native | Native | Native | Native | Native |
| SiLU Mul (fused) | Native | Native | Native | Native | Native | Native |
| GELU | Native (SIMD) | Native | Native | Native | Native | Native |
| Add | Native (SIMD) | Native | Native | Native | Native | Native |
| Mul | Native (SIMD) | Native | Native | Native | Native | Native |
| Add+RmsNorm (fused) | Native (fused) | Native (fused) | Native (fused) | Native (fused) | Native (fused) | Native (fused) |
| Add Scaled | Native | Native | Native | Native | CPU perf | Native |
| GEMV Transposed (Q8_0) | Native | Native | Native | Native | Native | Native |
| RoPE | Native (SIMD) | Native | Native | Native | Native | Native |
| Sigmoid Mul | Native | Native | Native | Native | Native | Native |
| GELU Mul (fused) | Native | Native | Native | Native | Native | Native |
| Deinterleave | Native | Native | Native | Native | Native | Native |
| Embedding Lookup | Native | CPU perf¹ | Native (f32/bf16/f16, CPU otherwise) | CPU perf¹ | CPU perf¹ | CPU perf¹ |
| SDPA (FlashAttn-2) | Native (SIMD) | Native² | Native | Native | Native | Native |
| SDPA with Stats (`sdpaWithStats`) | Native (SIMD) | Native (wraps SDPA)³ | Native (wraps SDPA)³ | Native (wraps SDPA)³ | Native (wraps SDPA)³ | Native (wraps SDPA)³ |
| SDPA Tree (DDTree verify) | Native (SIMD) | Native (f32 + turbo) | Native (f32) | Native (f32) | Native (f32) | Native (f32) |
| Paged SDPA | Native | Native | Native | Native | Native | Native |
| Causal Conv1d | Native | Native (DeltaNet) | Native | In DeltaNet | In DeltaNet | Native |
| DeltaNet (gate_beta, conv1d, l2_norm, recurrence; Metal also has batched conv1d/recurrence) | Native | Native | Native | Hybrid (GPU recur)⁴ | Hybrid (GPU norm+recur)⁶ | Native |
| Argmax / Final Logits | Native | CPU perf | CPU perf | CPU perf | CPU perf | CPU perf |
| **Batched Prefill Ops** | | | | | | |
| GEMM (batched matmul) | Native (SIMD) | Native (f32/Q8_0/Q4_0/BF16) | Loop-of-GEMV | Native (Q8_0) | Loop-of-GEMV | Loop-of-GEMV |
| RMS Norm Batched | Native | Native (fused) | Loop-of-single | Native | Loop-of-single | Loop-of-single |
| RoPE Batched | Native | Native | Loop-of-single | Native | Loop-of-single | Loop-of-single |
| SDPA Prefill (causal FA2) | Native (SIMD) | Native (dual-source FA2) | Loop-of-SDPA | Native | Loop-of-SDPA | Loop-of-SDPA |
| **Fused FFN (Megakernel Tier 1)** | | | | | | |
| Fused Gate+Up+SiLU (Q8_0) | N/A | Native | N/A | Native | N/A | N/A |
| Fused Gate+Up+SiLU (Q4_K/Q5_K/Q6_K/Q4_0/MLX_Q4) | N/A | Native | N/A | Native for Q4_K/Q5_K/Q6_K⁵; no Q4_0 or MLX_Q4 kernel | N/A | N/A |
| Fused Gate+Up+GELU (Q8_0/Q4_K/Q5_K/Q6_K/Q4_0) | N/A | Native | N/A | Native for Q8_0 only | N/A | N/A |

¹ Single-row table read; CPU memcpy beats GPU dispatch + sync overhead.
² Metal FlashAttention-2 (block_size=16, fits 32KB threadgroup memory), online softmax, no blit encoders. **Sparse V threshold** (1e-6) in Metal, CUDA, and ROCm SDPA skips V dequantization when softmax weight < 1e-6 (+22.8% decode speed at 32K context, zero measured PPL impact); CPU windowed-attention fallback (`src/ops/attention.zig`) also uses sparse V dequantization.
³ `sdpaWithStats` reports real per-head max/sum: natively on CPU, via stats kernel on Metal, by CPU delegation on other GPUs (identity stats are never written because they silently reweight merges). **Mixed-tier** split-attention (`--kv-tiers`) merges GPU/CPU partials exactly; interleaved tiers fall back to full-sequence CPU SDPA (`src/ops/split_attention.zig`).
⁴ CUDA DeltaNet: `deltanet_recurrence.zig` compiles into `all.ptx` as `deltanet_recurrence_kernel` (GPU recurrence); conv and gate run on CPU (same split as ROCm). Re-run `zig build ptx` after editing source. Qwen3.8-27B uses 48 V heads (`max_deltanet_v_heads=128`).
⁵ CUDA fused FFN entries for Q4_K/Q5_K/Q6_K need `callconv(.nvptx_device)` + `fix_kernel_alias.py` because Zig + LLVM NVPTX rejects `callconv(.kernel)` GlobalAliases from cross-file imports. Committed `all.ptx` includes all three.
⁶ ROCm DeltaNet: L2 norm + recurrence on GPU; conv1d and gate/beta on CPU.

## True Megakernels (Tier 2)

Execute an entire transformer layer (or multiple layers) in one GPU dispatch using `mega_common.metal` (752 lines, 18 primitives) and atomic-counter grid sync.

### Building Blocks (`mega_common.metal`)

| Primitive | Description |
| :--- | :--- |
| `mega_grid_sync` | Atomic counter barrier (`memory_order_relaxed` on Metal) |
| `mega_rms_norm` / `mega_add_rms_norm` | Multi-threadgroup cooperative normalization |
| `mega_gemv_q8` / `mega_gemv_q4k` / `mega_gemv_q4_0` / `mega_gemv_q5k` / `mega_gemv_q6k` | Quantized GEMV per format |
| `mega_silu_mul` / `mega_gelu_mul` / `mega_relu_squared` / `mega_silu_mul_clamp` | Activation functions |
| `mega_rope` | Rotary position encoding |
| `mega_add` | Residual addition |
| `mega_kv_append_f32` / `mega_kv_append_tq` | KV cache append with TurboQuant encoding |
| `mega_sync_reset` | Reset atomic sync counter between stages |
| `mega_sdpa_inline` | Full inline SDPA with TQ+ dequant, sparse V (1e-6), online softmax, GQA |

### True Megakernel Implementations

| Megakernel | Model | Quant | Metal | CUDA | ROCm |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `mega_qwen35_q8` | Qwen 3.5 | Q8_0 | Native | Scaffold⁷ | Scaffold⁷ |
| `mega_qwen35_q4k` | Qwen 3.5 | Q4_K | Native | Missing | Missing |
| `mega_gemma_q4k` | Gemma 4 | Q4_K | Native | Scaffold⁷ | Missing |
| `mega_gemma_q8` | Gemma 4 | Q8_0 | Native | Scaffold⁷ | Missing |

**Total**: 4 Metal, 3 CUDA, 1 ROCm files; only the 4 Metal ones implement attention⁷.

⁷ CUDA and ROCm ports have FFN and projection stages only: no SDPA, KV cache is never written, and output projection reads `q_buf`. They are undispatched scaffolds, not valid forward passes (see [MEGAKERNEL.md](MEGAKERNEL.md) "Known limitations").

## Composed Megakernels (Tier 3)

`mega_compose.zig` generates model-specific MSL at runtime from a `ModelDesc` struct (populated from GGUF/SafeTensors metadata), referencing `mega_common.metal` blocks and compiling via Metal `compileComposedMegakernel()` (`newLibraryWithSource`). It selects GEMV format (Q8_0/Q4_K/Q5_K/Q6_K/Q4_0), activation (SiLU/GELU/ReLU-squared), layer type (attention/DeltaNet/MoE/FFN-only), and residual pattern (fused or separate). New models need only a `ModelDesc`, with no shader code; see [MEGAKERNEL.md](MEGAKERNEL.md).

---

## GEMV by Data Type

**NR multi-row optimization** computes NR output rows per thread/threadgroup to amortize input vector loads: CPU NR=4 (Q8_0/Q4_0/BF16/F16), NR=2 (Q4_K/Q5_K/Q6_K); Metal NR=4 (Q4_0/Q8_0), NR=2 (Q4_K/Q5_K/Q6_K/Q2_K/Q3_K/BF16/F16); CUDA NR=4 (Q4_0/Q8_0), NR=2 (Q4_K/Q5_K/Q6_K); ROCm NR=4 (Q4_0/Q8_0), NR=2 (Q5_K/Q6_K), single-row lane/copy for Q4_K (below).

**ROCm Q4_K / BF16 GEMV (TileLang-derived)**: one output row per 256-thread workgroup split as copies x lanes. For Q4_K, each lane owns one 32-element sub-block slice read as u32 words with constant-shift nibble extraction, and copies split the super-block range for contiguous dword streaming instead of byte-strided walks across 144-byte blocks. BF16 pairs weights into dword loads. Replaces tid-strided scalar walks (~9x on 17408x5120). Validated against host reference in `agave-bench gemv_q4_k` (`max_rel_err` JSON); see `research/kernels/tilelang/`.

WebGPU and Vulkan cap workgroups per dimension at 65535: vocab-sized GEMV (Qwen3.8-27B `n=248320`) chunks via `row_offset` on WebGPU and uses a 2D grid on Vulkan (`gl_WorkGroupID.y * 65535 + x`). CUDA, ROCm, and Metal grids need no splitting.

| Data Type | CPU | Metal | Vulkan | CUDA | ROCm | WebGPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| f32 | Native (SIMD) | Native | Native | Native | Native | Native |
| f16 | Native (SIMD) | Native | Native | Native | Native | Native |
| bf16 | Native (SIMD) | Native | Native | Native | Native | Native |
| q8_0 | Native (SIMD) | Native | Native | Native | Native | Native |
| q4_0 | Native (SIMD) | Native | Native | Native | Native | Native |
| q4_1 | Native (SIMD) | Native | Native | Native | Native | Native |
| q5_0 | Native (SIMD) | Native | Native | Native | Native | Native |
| q4_k | Native (SIMD) | Native | Native | Native | Native | Native |
| q5_k | Native (SIMD) | Native | Native | Native | Native | Native |
| q6_k | Native (SIMD) | Native | Native | Native | Native | Native |
| q2_k | Native (SIMD) | Native | Native | Native | Native | Native |
| q3_k | Native (SIMD) | Native | Native | Native | Native | Native |
| iq4_nl | Native (SIMD) | Native | Native | Native | Native | Native |
| iq4_xs | Native (SIMD) | Native | Native | Native | Native | Native |
| fp8_e4m3 | Native | Native | Native | Native | Native | Native |
| fp8_e5m2 | Native | Native | Native | Native | Native | Native |
| nvfp4 (GGUF) | Native | Missing | Missing | Missing | Missing | Missing |
| nvfp4_st (SafeTensors) | Native | Native | Native | Native | Native | Native |
| mxfp4 | Native | Native | Native | Native | Native | Native |
| mlx_q | Native | Native (4/6/8-bit) | Native (4-bit) | Native (4/6/8-bit) | Native | Native (4-bit) |

## Kernel File Locations

| Backend | Directory | Files |
| :--- | :--- | :--- |
| CPU | `src/backend/kernels/cpu/` | `gemv.zig` (dispatcher), `gemv_*.zig` (per-format), `norm.zig`, `activation.zig`, `elementwise.zig`, `rope.zig`, `softmax.zig`, `sdpa.zig`, `sdpa_tree.zig` (DDTree), `embedding.zig`, `deltanet.zig` |
| Metal | `src/backend/kernels/metal/` | `common.metal`, `elementwise.metal` (incl. `copy_f32`), `norm.metal`, `rope.metal` (incl. `rope_batched_f32`), `gemv.metal`, `gemv_tiled.metal` (Q4_K/Q8_0 tiled), `gemm.metal` (f32/Q8_0/Q4_0/BF16), `sdpa.metal` (incl. `sdpa_prefill_fa2`), `sdpa_tree.metal` (DDTree), `deltanet.metal`, `ds4.metal` (1 DeepSeek V4 kernel: turbo SDPA hd512), `megakernel.metal` (13 fused FFN kernels: SiLU x {Q8_0, Q4_K, Q5_K, Q6_K, Q4_0, MLX_Q4} + GELU x {Q8_0, Q4_K, Q5_K, Q6_K, Q4_0} + clamped SiLU x {Q2_K, MXFP4}; the two clamped-SiLU ones compile but are never dispatched, since `Ds4Model.ffnLayer` sets `use_fused = false`), `mega_common.metal` (18 composable building blocks, 752 lines), `mega_qwen35_q8.metal`, `mega_qwen35_q4k.metal`, `mega_gemma_q4k.metal`, `mega_gemma_q8.metal` (true megakernels) |
| Vulkan | `src/backend/kernels/vulkan/` | `silu.comp`, `silu_mul.comp`, `gelu.comp`, `gelu_mul.comp`, `add.comp`, `add_rms_norm.comp`, `rms_norm_add.comp`, `add_scaled.comp`, `mul.comp`, `rms_norm.comp`, `rms_norm_multi.comp`, `softmax.comp`, `l2_norm.comp`, `rope.comp`, `sigmoid_mul.comp`, `deinterleave.comp`, `split_qgate.comp`, `embedding.comp`, `conv1d.comp`, `deltanet_recurrence.comp`, `sdpa.comp`, `sdpa_turbo.comp`, `sdpa_paged.comp`, `sdpa_tree.comp`, `gemv_{f32,q8_0,q4_0,q4_1,q5_0,bf16,f16,q4_k,q5_k,q6_k,q2_k,q3_k,iq4_nl,iq4_xs,fp8_e4m3,fp8_e5m2,gptq,awq,hqq,mlx_q4,nvfp4_st,mxfp4_st,t_q8_0,tq1_0,tq2_0}.comp` (+compiled `.spv`) |
| CUDA | `src/backend/kernels/cuda/` | `common.zig` (shared primitives), `silu.zig`, `silu_mul.zig`, `gelu.zig`, `gelu_mul.zig`, `add.zig`, `add_scaled.zig`, `add_rms_norm.zig`, `rms_norm_add.zig`, `mul.zig`, `rms_norm.zig`, `rms_norm_batched.zig`, `softmax.zig`, `l2_norm.zig`, `rope.zig`, `rope_batched.zig`, `sigmoid_mul.zig`, `deinterleave.zig`, `split_qgate.zig`, `sdpa.zig`, `sdpa_turbo.zig`, `sdpa_prefill.zig`, `sdpa_tree.zig`, `gemv_{f32,bf16,f16,q8_0,q4_0,q4_0_batch,q4_1,q5_0,q4_k,q5_k,q6_k,q2_k,q3_k,iq4_nl,iq4_xs,fp8_e4m3,fp8_e5m2,fp4_tc,gptq,awq,hqq,mlx_q4,mlx_q6,mlx_q8,nvfp4_st,mxfp4_st,tq1_0,tq2_0}.zig`, `gemv_t_q8_0.zig`, `gemm_q8_0.zig`, `fused_ffn_{q8_0,q4_k,q5_k,q6_k}.zig` (fused FFN megakernels)⁵, `mega_qwen35_q8.zig`, `mega_gemma_q4k.zig`, `mega_gemma_q8.zig` (true megakernels), `all.zig` (aggregator), compiled to PTX via `zig build ptx` |
| ROCm | `src/backend/kernels/rocm/` | `common.zig` (shared primitives), `silu.zig`, `silu_mul.zig`, `gelu.zig`, `gelu_mul.zig`, `add.zig`, `add_rms_norm.zig`, `mul.zig`, `rms_norm.zig`, `rms_norm_multi.zig`, `softmax.zig`, `l2_norm.zig`, `rope.zig`, `sigmoid_mul.zig`, `deinterleave.zig`, `split_qgate.zig`, `sdpa.zig`, `sdpa_paged.zig`, `sdpa_tree.zig`, `deltanet.zig`, `deltanet_recurrence.zig`, `gemv_{f32,bf16,f16,q8_0,q4_0,q4_1,q5_0,q4_k,q5_k,q6_k,q2_k,q3_k,iq4_nl,iq4_xs,fp8_e4m3,fp8_e5m2,mlx_q4,nvfp4_st,mxfp4_st,t_q8_0,tq1_0,tq2_0}.zig`, `gemv_gptq.zig`, `gemv_awq.zig`, `gemv_hqq.zig`, `mega_qwen35_q8.zig` (true megakernel), `all.zig` (aggregator), compiled to HSACO via `zig build amdgcn` |
| WebGPU | `src/backend/kernels/webgpu/` | `silu.wgsl`, `silu_mul.wgsl`, `gelu.wgsl`, `gelu_mul.wgsl`, `add.wgsl`, `add_rms_norm.wgsl`, `rms_norm_add.wgsl`, `add_scaled.wgsl`, `mul.wgsl`, `rms_norm.wgsl`, `rms_norm_multi.wgsl`, `softmax.wgsl`, `l2_norm.wgsl`, `rope.wgsl`, `sigmoid_mul.wgsl`, `deinterleave.wgsl`, `split_qgate.wgsl`, `sdpa.wgsl`, `sdpa_paged.wgsl`, `sdpa_tree.wgsl`, `conv1d.wgsl`, `deltanet_recurrence.wgsl`, `gemv_f32.wgsl`, `gemv_bf16.wgsl`, `gemv_f16.wgsl`, `gemv_fp8_e4m3.wgsl`, `gemv_fp8_e5m2.wgsl`, `gemv_q4_1.wgsl`, `gemv_q5_0.wgsl`, `gemv_q8_0.wgsl`, `gemv_q4_0.wgsl`, `gemv_q4_k.wgsl`, `gemv_q5_k.wgsl`, `gemv_q6_k.wgsl`, `gemv_q2_k.wgsl`, `gemv_q3_k.wgsl`, `gemv_iq4_nl.wgsl`, `gemv_iq4_xs.wgsl`, `gemv_t_q8_0.wgsl`, `gemv_gptq.wgsl`, `gemv_awq.wgsl`, `gemv_hqq.wgsl`, `gemv_mlx_q4.wgsl`, `gemv_nvfp4_st.wgsl`, `gemv_mxfp4_st.wgsl`, `gemv_tq1_0.wgsl`, `gemv_tq2_0.wgsl` |

**Pipeline/kernel counts** (from backend constants): Metal `n_pipelines = 120` (incl. DS4 turbo SDPA + runtime-composed megakernels), CUDA `n_kernels = 63`, ROCm `n_kernels = 49`, Vulkan `n_pipelines = 49`, WebGPU 47 WGSL shaders. Megakernel code: ~3,700 lines across 10 files (6 Metal incl. `mega_common.metal`, 3 CUDA, 1 ROCm) plus ~1,050 lines in `mega_compose.zig`.

## DeepSeek V4 Metal Kernel (`ds4.metal`)

Single remaining dedicated Metal kernel for DeepSeek V4 Flash, reached from Metal SDPA when KV type and head dim match:

| Kernel | Description | Threadgroup |
| :--- | :--- | :--- |
| `sdpa_fa2_turbo_hd512` | FlashAttention-2 for turbo/Q8_0 KV at hd=512, block_size=8 | 1 TG/head, 256 threads |

DS4 GGUF models with native GPU GEMV types use GPU kernels; Flash 0731 generate (MLX-Q SafeTensors, default q8_0 KV) routes the DS4 hot path through a dedicated `CpuBackend` on every backend because CSA/HCA pooling, LID, and HC mixing read host f32 (cache-based GPU GEMV would leave slices stale or UMA-incoherent). Vulkan, WebGPU, and CUDA run MLX-Q attention projections and MLX-Q/MXFP4 expert GEMVs natively via `gemvBackend()`, copying back per call (`syncGemvOutput` on CUDA; pooled upload/download on Vulkan/WebGPU) so CPU passes see fresh activations. `--backend metal|rocm` must match `--backend cpu`; `--backend vulkan|webgpu|cuda` must match `--backend cpu` on CPU-side passes. Metal's long-sequence q8_0 decode SDPA kernel serves other models, not DS4.

## Sparse GEMV (Activation Sparsity)

All CPU and GPU quantized GEMV kernels skip weight blocks (dequant + MAC) when every input value in the block has magnitude < 0.005 (~40% of post-SiLU/GELU FFN values). Measured speedup: CPU +21%, Metal +12%, Vulkan/WebGPU (compile-verified). Inspired by [PowerInfer](https://github.com/Tiiny-AI/PowerInfer) and [TurboSparse](https://arxiv.org/abs/2406.05955).

Formats: Q4_K, Q8_0, Q4_0, Q4_1, Q5_0, Q5_K, Q6_K, Q2_K, Q3_K, IQ4_NL, IQ4_XS; BF16, F16, FP8 (CPU only for element-level formats).

## Vision Encoder

ViT patch embedding, positional encoding, and layer norm run on CPU; ViT GEMM/GEMV dispatches to GPU for supported dtypes (f32, q8_0, q4_0, bf16). Init-time only (off token-generation hot path). See `src/models/vision.zig`.

---

## Priority Roadmap

### Remaining Gaps

**All backends**: all quantized GEMV formats (q2_k through q8_0, q4_0/q4_1/q5_0, q4_k/q5_k/q6_k, iq4_nl/iq4_xs, f16/bf16/fp8, nvfp4_st/mxfp4, mlx_q, gptq, awq, hqq, tq1_0/tq2_0) are native on all 6 backends.

**CUDA functional gap**: Causal Conv1d delegates to CPU.

**CUDA PTX build**: Zig + LLVM NVPTX rejects `callconv(.kernel)` aliases. Use `callconv(.nvptx_device)` (emits `.func`), then `src/backend/kernels/cuda/fix_kernel_alias.py` (in build graph) promotes `*_kernel` to `.entry`. Run `zig build ptx` (default `-Dcuda-sm=sm_120`), copy `zig-out/ptx/*.ptx` to `src/backend/kernels/cuda/` before `-Denable-cuda=true`, and verify with `scripts/check-shader-artifacts.sh --ptx-only`.

**Vulkan SPIR-V build**: compile manually with `glslangValidator -V --target-env vulkan1.1 foo.comp -o foo.spv` (committed `.spv` binaries are `@embedFile`d). Verify locally with `scripts/check-shader-artifacts.sh` (byte-compare; pins glslangValidator (GLSLANG_PIN in the script, default 11, matching generator word 0x0008000b) and fails closed on version mismatch; bump pin and regenerate `.spv` together). CI runs `--ptx-only` because runner glslang versions float.

**Metal format gap**: GEMV nvfp4 (GGUF); GPU backends use SafeTensors `nvfp4_st` instead.

**KV cache `nvfp4_ds_mla`**: CPU `kvDot`/`kvMulAccum` on all backends (NVFP4 on 448 NoPE dims, f16 on 64 RoPE dims); GPU backends route through `CpuBackend`.

**KV cache `q8_0` (DS4 default)**: CUDA, ROCm, Vulkan, and WebGPU lack a q8_0 SDPA kernel and use CPU SDPA; Metal has a long-sequence decode kernel (tree/prefill use CPU). DS4 scores via dedicated CpuBackend; Vulkan/WebGPU/CUDA run `gemv_mlx_q4` and `gemv_mxfp4_st` (`gs` + E8M0 for Flash experts) on GPU (CUDA syncs per call via `syncGemvOutput` in `cuda.zig`). GGUF-quantized DS4 checkpoints (such as Q2_K and Q8_0) still route through cache-based `be.gemv` on CUDA/Vulkan; use `--backend cpu` until a sync variant is added.

**Megakernel ports** (optimization, not correctness): ROCm (gemma_q4k, gemma_q8, qwen35_q4k; Metal to AMDGCN) and CUDA (qwen35_q4k; Metal to PTX); each is 200-500 lines of inline GPU assembly.
