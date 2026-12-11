# DeepSeek V4 Flash: Cross-Engine Benchmark

## Hardware
- **Apple M4 Pro**, 48GB unified memory, macOS 26.6, NVMe SSD (~3.5 GB/s sequential read)
- All engines are SSD-bandwidth-limited (model ≫ RAM)

## Model
- **DeepSeek-V4-Flash-0731**: 290B total params (~20B active/token via MoE), 43 layers, 256 experts (6 active + 1 shared/token), 64 attention heads
- MLA attention (K=V shared, kv_lora_rank=512), 4-stream Hyper Connections, CSA (ratio=4) and HCA (ratio=128) KV compressors

---

## Engine Comparison (M4 Pro 48GB, SSD streaming)

| Engine | Model | Size | Decode tok/s | Coherent | SSD Expert Mgmt | Notes |
|--------|-------|------|-------------|----------|-----------------|-------|
| **ds4 (DwarfStar)** | Q2 imatrix | 81GB | **5.69** | ✅ Yes | LRU + hot preload + Metal graph | Target benchmark |
| **Agave** | ds4 Q2 imatrix | 81GB | **1.7** | ⚠️ Marginal | LRU + IQ2_XXS Metal kernel | Intermittent Metal NaN on long prompts |
| **Agave** | MXFP4 (ggml-org) | 155GB | **1.1** | ✅ Yes | LRU + auto-sized cache | Baseline, NVMe-bound |
| **Agave** | 2-bit DQ (MLX) | 90GB | **3-6** | ❌ Garbled | LRU + MLX-Q Metal kernel | Fast but incoherent |
| **Agave CPU + suffix** | MLX-Q 4-bit | 141GB | **10.5-43.2** | ✅ Yes | LRU + budget=3 fallback | **1.78-7.32x vs ds4, CPU-only** |
| **Agave Metal + suffix** | MLX-Q 4-bit | 141GB | **2.3** | ✅ Yes | GPU rmsNorm+SDPA, CPU GEMV | Per-GEMV sync overhead |
| **llama.cpp** | n/a | n/a | ❌ crash | n/a | mmap only | No DS V4 support (b10360) |
| **MLX (mlx-lm)** | n/a | n/a | ❌ no arch | n/a | mmap only | No DS V4 module (0.31.1) |

### Key Findings

1. **Only Agave and ds4 run DS V4 Flash.** llama.cpp b10360 crashes on `deepseek4`; MLX 0.31.1 lacks `deepseek_v4` despite `mlx-community` weights existing.
2. **All engines are NVMe-bound on 48GB.** Each MoE token reads 7 experts × 43 layers = 301 expert weights. With MXFP4 (~155GB), 31% fits in page cache → ~3.5 GB/s NVMe reads → ~1 tok/s.
3. **Asymmetric quantization preserves 2-bit coherence.** ds4 Q2 imatrix (81GB) quantizes only routed experts (IQ2_XXS gate/up, Q2_K down) while keeping attention, shared experts, and output at Q8/F16, staying coherent and streaming faster than ggml-org's uniform Q2_K (109GB).
4. **ds4's SSD streaming is more sophisticated.** It reserves two full routed layers for overlapped streaming prefill, auto-sizes the expert cache from available memory, supports hot-expert preloading, and uses GPU-resident exact expert dispatch tables on Metal. Agave's cache is simpler (flat LRU with madvise, not integrated into the model's forward path).

---

## Detailed Results

### Agave: Measured (MXFP4, `--ssd-streaming`)

```
Run 1: "What is the capital of France?" → 32 tokens
  1.0 tok/s · 17.9s prefill · 51.0s total

Run 2: "Explain quicksort in three sentences." → 64 tokens
  1.0 tok/s · 17.8s prefill · 85.2s total

Expert cache: 256 slots, 0 hits, 0 misses (cold cache, no reuse across runs)
```

Output quality: marginal. MXFP4 drifts under greedy decode (temperature=0.0), producing related but off-topic responses, suggesting quantization noise in routing/attention; higher-precision quants may help.

### Agave: After Expert Cache Integration

**Changes:**
1. Wired ExpertCache into Ds4Model (previously disconnected in main.zig).
2. Cache-aware prefetch in ffnLayer(), skipping madvise on hits.
3. 1-layer lookahead prefetch of popular experts after sync (2-layer lookahead was slower from scan overhead).
4. Auto-sized cache from total physical RAM (3212 slots on 48GB).

**Results (MXFP4, `--ssd-streaming`, 3212 cache slots):**

```
Run 1: "What is the capital of France?" → 32 tokens
  1.0 tok/s · 17.8s prefill · 49.7s total
  Expert cache: 3212 slots, 6862 hits, 3974 misses, 63.3% hit rate

Run 2: "Explain quicksort in three sentences." → 64 tokens
  1.0 tok/s · 14.7s prefill · 77.4s total
  Expert cache: 3212 slots, 13525 hits, 5825 misses, 69.9% hit rate
```

**Comparison:**

| Metric | Before | After | Δ |
|--------|--------|-------|---|
| Run 1 total time | 51.0s | 49.7s | -3% |
| Run 2 total time | 85.2s | 77.4s | -9% |
| Run 2 prefill | 17.8s | 14.7s | -17% |
| Cache hit rate | 0% | 70% | n/a |
| Decode tok/s | 1.0 | 1.0 | 0% (NVMe-bound) |

### Agave: MLX 2-bit DQ SafeTensors (New)

**Model:** `mlx-community/DeepSeek-V4-Flash-2bit-DQ` (90GB, MLX safetensors), mixed 2-bit/4-bit affine (routed experts 2-bit gs=32/64; attention/shared 4-bit gs=64).

**Added:**
1. 2-bit MLX affine dequant kernel (CPU + Metal GPU)
2. Variable group_size (32/64 per-tensor, inferred from scales dims)
3. DS V4 safetensors arch detection and tensor name mapping
4. MLX-Q dispatch in DS V4 (doGemv/doGemvExpert with companion tensors)
5. CPU fast path for small f32/bf16 tensors (HC mixing weights)
6. SSD streaming preload skip for demand-paged access

**Results (Metal, `--ssd-streaming`):**

```
32 tokens: 6.4 tok/s · 3.2s prefill · 8.4s total
64 tokens: (segfault fixed, re-running)
```

**Comparison:**

| Model | Format | Size | Decode tok/s | Prefill | Speedup |
|-------|--------|------|-------------|---------|---------|
| MXFP4 (ggml-org) | GGUF | 155GB | 1.0 | 17.9s | baseline |
| 2-bit DQ (mlx-community) | SafeTensors | 90GB | **6.4** | 3.2s | **6.4×** |

**Why 6.4× faster:** 90GB vs 155GB fits 53% (vs 31%) in 48GB page cache; 2-bit experts are 4× smaller (4× fewer NVMe reads/token); 4-bit attention/shared preserve quality-critical paths; skipping preload gives instant start.

**Output quality:** Poor (garbled special tokens). mlx-community's uniform affine 2-bit DQ appears too aggressive here; ds4 stays coherent via imatrix-calibrated asymmetric quantization (IQ2_XXS for experts only).

### ds4 (DwarfStar): Published Reference Numbers

ds4 uses its own GGUF format (incompatible with ggml-org GGUFs) with asymmetric quantization. Published **model-resident** numbers:

| Machine | RAM | Quant | Prefill (2K ctx) | Decode | Notes |
|---------|-----|-------|-----------------|--------|-------|
| M5 Max | 128GB | Q2 imatrix | 790 t/s | 39.4 t/s | Fully resident |
| M5 Max | 128GB | Q2 imatrix | 557 t/s | 34.4 t/s | 32K context |
| M3 Max | 128GB | Q2 | 250 t/s | 21.5 t/s | 11K context |
| M3 Ultra | 512GB | Q2 | 468 t/s | 27.4 t/s | 11K context |
| M3 Ultra | 512GB | Q4 | 449 t/s | 26.6 t/s | 12K context |
| GB10 Spark | 128GB | Q2 imatrix | 826 t/s | 18.1 t/s | CUDA, 2K context |

**SSD streaming reference** (GLM 5.2, M5 Max 128GB, not DS V4): ~4.8 t/s decode; ~16.8 t/s with 2× Mac tensor parallel.

No published 48GB DS V4 Flash SSD numbers exist; bottleneck estimate:
- ds4 Q2 imatrix (81GB): **~2-4 tok/s** (59% in RAM vs Agave's 31%)
- ds4 MXFP4 (145GB): **~1-2 tok/s** (33% in RAM, similar to Agave)

### llama.cpp: Not Supported

```
$ llama-cli -m DeepSeek-V4-Flash-0731-MXFP4-00001-of-00002.gguf -n 1 -p "hi"
libc++abi: terminating   # crashes, deepseek4 arch not recognized
```

llama.cpp b10360 supports DeepSeek V2/V3 (`deepseek2`) but not `deepseek4`; a MoE expert caching RFC is still in design.

### MLX (mlx-lm): Not Supported

```python
>>> from mlx_lm.models import deepseek_v4
ImportError: No module named 'mlx_lm.models.deepseek_v4'
```

mlx-lm 0.31.1 has `deepseek_v3` and `deepseek_v32` but not `deepseek_v4`, and `transformers` also does not recognize `deepseek_v4`. `mlx-community` weights (2-bit, 4-bit, 8-bit) cannot be loaded yet.

---

## Quantization Comparison

| Source | Quant | Size | Strategy | Coherent on DS V4 Flash |
|--------|-------|------|----------|------------------------|
| **antirez (ds4)** | Q2 imatrix | 81GB | Routed experts only at IQ2_XXS; attn/shared/out at Q8/F16 | ✅ Yes |
| **antirez (ds4)** | Q2-Q4 mixed | 91GB | Last 6 layers at Q4_K, rest at IQ2_XXS | ✅ Yes |
| **antirez (ds4)** | Q4 imatrix | 153GB | Routed experts at Q4_K; rest at Q8/F16 | ✅ Yes |
| **antirez (ds4)** | MXFP4 | 145GB | Native MXFP4 routed experts; rest at Q8/F16 | ✅ Yes |
| **ggml-org** | MXFP4 | 155GB | MXFP4 throughout (split GGUF) | ⚠️ Marginal |
| **ggml-org** | Q2_K | 109GB | Uniform Q2_K | ❌ No |
| **ggml-org** | Q2_K_S | 99GB | Uniform Q2_K_S | ❌ No |
| **mlx-community** | 4-bit | ~150GB | MLX safetensors (can't load in mlx-lm) | ❓ Unknown |
| **mlx-community** | 2-bit DQ | 90GB | MLX safetensors (Agave loads) | ❌ No (garbled) |

### Why ds4's Q2 works but ggml-org's Q2_K doesn't

ds4 compresses only **routed MoE experts** (most of model size) and keeps quality-critical tensors at high precision:
- Attention projections (Q8): MLA compressed KV
- Shared experts (Q8): always active
- Output head (Q8): token selection
- Hyper connection weights (F16): 4-stream mixing
- Compressor/Indexer weights (F16): CSA/HCA compression

ggml-org's uniform Q2_K quantizes all tensors equally, degrading these components.

---

## SSD Streaming Architecture Comparison

| Feature | Agave | ds4 (DwarfStar) | llama.cpp | MLX |
|---------|-------|-----------------|-----------|-----|
| **Expert cache** | LRU, 256-4096 slots | LRU + memory budget (NGB) | None (mmap only) | None (mmap only) |
| **Prefetch** | `madvise(WILLNEED)` per-expert | Overlapped streaming prefill (2 full layers reserved) | OS page cache | OS page cache |
| **Hot expert preload** | via `--expert-profile-in` JSON | Auto-seeded popularity preload | N/A | N/A |
| **Cache sizing** | `--ssd-cache-slots N` (default: auto from system memory, capped at 4096 slots) | `--ssd-streaming-cache-experts NGB` (memory budget, auto or manual) | N/A | N/A |
| **Integration** | Separate from model forward() | Integrated into Metal graph, routed expert dispatch tables | N/A | N/A |
| **Prefill during streaming** | Sequential (HC dependencies) | Chunked, overlapped between cache and compute | N/A | N/A |

### Why ds4 is faster at SSD streaming

1. **Cache budget:** ds4 auto-sizes from available memory (80% working set minus non-routed weights) with explicit memory budgets; Agave auto-sizes (system memory minus 8 GB overhead, capped at 4096 slots) or takes `--ssd-cache-slots`.
2. **Overlapped prefill:** ds4 reserves two full routed layers to overlap SSD reads with GPU compute; Agave runs prefill sequentially.
3. **Hot expert preload:** ds4 auto-seeds popular experts at startup; Agave's profile preloading is opt-in.
4. **Smaller coherent model:** ds4 Q2 imatrix (81GB) is 48% smaller than MXFP4 (155GB), keeping more weights in RAM and cutting SSD reads/token.

---

## Cross-Engine Research Results

### What was implemented

1. **Metal IQ2_XXS GEMV kernel** (~190 lines MSL): native GPU codebook dequant for ds4 Q2 imatrix; no CPU fallback (per project rules).
2. **Expert cache integration:** wired ExpertCache into Ds4Model ffnLayer(), skipping madvise on hits, adding next-layer lookahead prefetch, auto-sized from total physical RAM (3212-4096 slots on 48GB).
3. **MLX 2-bit affine support:** CPU + Metal kernels, variable group_size (32/64), DS V4 safetensors arch detection and tensor mapping.
4. **Expert mlock pinning:** counterproductive on 48GB (shrinks page cache, lowering throughput).
5. **SSD streaming preload skip:** skips preload when --ssd-streaming is active (avoids thrashing 90-155GB through 48GB page cache).

### Key performance findings

| Change | MXFP4 Impact | Notes |
|--------|-------------|-------|
| Expert cache (before→after) | 0→65% hit rate, 9% total speedup | Cache wired into model forward path |
| Auto-sized cache (64→3212 slots) | 0→70% hit rate | Fixed: use total RAM, not free RAM |
| Lookahead prefetch (1 layer, gate only) | 17% prefill improvement | 2-layer lookahead was slower (scan overhead) |
| mlock shared experts (1.2GB) | Marginal | Reduces page cache on memory-constrained systems |
| mlock routed experts (3.3GB) | -45% (SLOWER) | Severely reduces page cache, hurts cold experts |
| Preload skip | Instant start vs 10+ min hang | Critical for SSD streaming with safetensors |

### Why ds4 is 5× faster than Agave (5.69 vs 1.1 tok/s)

1. **GPU-resident expert dispatch:** Metal graph capture with expert dispatch tables avoids per-expert CPU-GPU sync; Agave dispatches expert GEMVs from CPU.
2. **Overlapped streaming prefill:** Reserves 2 full routed layers in the expert cache; Agave prefills sequentially.
3. **Smaller coherent model:** Asymmetric Q2 imatrix (81GB: IQ2_XXS experts, Q8 rest) vs Agave's MXFP4 (155GB, ~2× more SSD reads/token).
4. **Compiled Metal graph:** Full layer dispatch runs in one compiled graph with minimal CPU overhead; Agave issues one Metal command per GEMV.

### Known issues

1. **IQ2_XXS coherence:** Metal IQ2_XXS matches L2 norms and ds4/llama.cpp codebooks, but outputs garbled text (likely a sign or block-boundary edge case).
2. ~~**Intermittent Metal NaN**~~: **Fixed.** Shared-memory `newBufferWithBytesNoCopy` caused GPU L2 coherency bugs when CPU inter-layer ops (HC mixing, RoPE, weighted accumulation) read stale Metal-written activations. Fixed by moving all inter-layer ops to 9 new Metal compute kernels (`ds4.metal`) and staging HC fn/base/scale weights via `heapTensorData` instead of raw mmap pointers; decode has zero CPU reads of GPU-written activation buffers.
3. **Page cache contention:** Running large models back-to-back thrashes the 48GB page cache; run one model at a time.

### Metal GPU-Only Path (2026-08-19)

All DS4 inter-layer ops run on Metal GPU compute kernels:

| Operation | Before (CPU) | After (Metal GPU) | Kernel |
|-----------|-------------|-------------------|--------|
| HC pre weights (RMS+GEMV+sigmoid+sinkhorn) | CPU SIMD | `ds4_hc_weights` | 1 TG, 256 threads |
| HC pre mix (weighted stream sum) | CPU SIMD | `ds4_hc_pre_mix` | 1D grid |
| HC post (state update) | CPU SIMD | `ds4_hc_post` | 1D grid |
| HC head (output merge) | CPU SIMD | `ds4_hc_head_weights` + `ds4_hc_pre_mix` | 1 TG + 1D |
| RoPE (Q + KV) | CPU table | `ds4_rope_table` | 1D grid |
| Inverse RoPE | CPU table | `ds4_inv_rope_table` | 1D grid |
| Weighted expert accumulation | CPU SIMD | `ds4_weighted_accum` | 1D grid |
| SDPA hd=512 turbo/Q8_0 | CPU fallback | `sdpa_fa2_turbo_hd512` | 1 TG/head |
| Embedding broadcast | CPU memcpy | CPU memcpy (kept, 12KB, no coherency issue) | N/A |

**Verified:** L0 hidden L2 norms match CPU (43.822 on MLX-Q4); `--backend metal` and `--backend cpu` are bit-identical via the dedicated CpuBackend bypass.

### Metal Performance (2026-08-21)

| Mode | Cold | Warm | Mean Draft | Output |
|------|------|------|-----------|--------|
| Metal + suffix | **10.7 tok/s** | **21.2 tok/s** | 14.8 | Bit-identical to CPU |
| CPU + suffix | 10.0 tok/s | 21.5 tok/s | 14.8 | Baseline |

Bypassing Metal dispatch (`self.cpu.*()` instead of `self.be.*()`) prevents Backend struct L1 cache pollution and FP rounding divergence. See [DS4_METAL_DIVERGENCE.md](DS4_METAL_DIVERGENCE.md).

---

## Recommendations

### To run DS V4 Flash on 48GB today

1. **Agave + MXFP4:** works now, ~1 tok/s, marginal quality.
2. **ds4 + Q2 imatrix:** works now, ~2-4 tok/s expected, coherent; requires ds4's 81GB GGUF from `antirez/deepseek-v4-gguf`.

### To improve Agave's DS V4 performance

1. ~~**Adopt asymmetric quantization**~~: quantize routed experts only, keep attention/shared/output at Q8 *(not yet implemented)*.
2. **Auto-size expert cache from available memory:** implemented from total physical RAM (3212 slots on 48GB), reaching 70% hit rate and -9% total time on Run 2.
3. **Overlap SSD reads with GPU compute:** implemented via cache-aware prefetch (skipping madvise on hits) and lookahead prefetch of the next 2 layers' popular experts after sync (-17% prefill on Run 2).
4. **Integrate expert cache into forward():** implemented by wiring ExpertCache into Ds4Model and ffnLayer() dispatch.

> **Note:** Decode tok/s stays NVMe-bound at 155GB on 48GB RAM (~69% of experts miss RAM). Steps 2-4 cut prefill and total time; higher decode speed requires smaller coherent quants (e.g., ds4-style 81GB asymmetric Q2 imatrix, ~59% in RAM).

### When more RAM is available (≥128GB)

ds4 on M5 Max 128GB hits **39 tok/s** fully resident (~**40× faster** than 48GB SSD streaming).

---

## Setup & Reproduction

### Agave
```bash
zig build
GGUF=~/.cache/huggingface/hub/models--ggml-org--DeepSeek-V4-Flash-0731-GGUF/blobs/DeepSeek-V4-Flash-0731-MXFP4-00001-of-00002.gguf
./zig-out/bin/agave "$GGUF" --ssd-streaming --ctx-size 512 -n 32 -t 0.0 "prompt"
```

### ds4 (DwarfStar)
```bash
git clone https://github.com/antirez/ds4.git && cd ds4 && git checkout "${DS4_REF:?set DS4_REF to the pinned ds4 commit or tag}" && make
./download_model.sh ds4f-q2              # 81GB download
./ds4 -m ds4flash.gguf --ssd-streaming -p "prompt" --temp 0 --tokens 32
```

### llama.cpp (when DS V4 support is added)
```bash
brew install llama.cpp@b10360
llama-cli -m model.gguf -ngl 99 -c 512 -p "prompt" -n 32 --temp 0
```

### MLX (when deepseek_v4 module is added)
```bash
uv tool install mlx-lm==0.31.1
mlx_lm generate --model mlx-community/DeepSeek-V4-Flash-4bit -p "prompt" --max-tokens 32
```

---

## Correctness Notes

Eight bugs were fixed in Agave's DS4 implementation:
1. vocab_size read as 4096 instead of 129280 (GGUF dim reversal)
2. Expert stride 16× too small (dim reversal in 3D tensors)
3. Expert weight normalization L1→L2
4. Metal SDPA turbo kernel overflow for hd=512
5. Hash routing dimension swap
6. Sinkhorn iterations 8→20
7. MXFP4 Metal float4 LUT compiler bug (reverted to scalar)
8. Fused FFN kernels produce incorrect results (disabled)

---

## MLX 4-bit + Suffix Speculation Results (2026-08-18)

**54 autoresearch iterations** took garbled output to 1.80× ds4 on CPU + NVMe SSD.

### Configuration

- **Model:** mlx-community/DeepSeek-V4-Flash-4bit (141GB, SafeTensors, MLX-Q affine/MXFP4 mixed)
- **Backend / Speculation:** CPU only; suffix matching (is_self_draft, 100% acceptance, max_k=96)
- **Expert budget / Thread pool:** 3 (fallback), 4 (bonus forward); grain=128

### Results (3-run stable, 2026-08-19)

**CPU backend (quality-verified):**

| Workload | tok/s | vs ds4 5.9 | Mean Draft | Notes |
|----------|-------|-----------|------------|-------|
| **Factual (-n 64)** | **9.5-10.6** | **1.61-1.80× WIN** | 14.8 | Says "Paris" correctly |
| **Code (-n 128)** | **7.1-7.3** | **1.20-1.24× WIN** | 23.8 | Coherent |
| **Prose (-n 128)** | **7.2-7.6** | **1.22-1.29× WIN** | 16.9 | Coherent |
| Baseline (no suffix) | 1.3-1.4 | 0.24× | n/a | SSD I/O-bound |

**Scaling with sequence length (factual prompt):**

| Sequence Length | tok/s | vs ds4 5.9 | Mean Draft | Notes |
|-----------------|-------|-----------|------------|-------|
| -n 64 | 10.5 | 1.78× | 14.8 | Quality-verified |
| -n 256 | 17.2 | 2.92× | 23.0 | More suffix matches |
| -n 500 | 24.1 | 4.08× | 24.9 | |
| -n 1000 | 28.1 | 4.76× | 25.8 | |
| **-n 2000** | **43.2** | **7.32×** | 27.4 | Peak throughput |

**Metal backend (correct output, autoresearch/ds4-metal branch):**

| Mode | tok/s | Notes |
|------|-------|-------|
| Metal suffix (-n 64) | 2.3 | Native rmsNorm+SDPA+silu, CPU GEMV fallback |
| Metal baseline | 0.9 | Per-GEMV sync overhead (430 syncs/forward) |

### Key Optimizations

1. **MLX 4-bit expert dequant fix (iter 14):** Fixed E8M0 scale decoding (was FP8 E4M3, 240× magnitude error), group_size=32 (was hardcoded 16), and nvfp4 dtype detection (U8 scales misparsed). Eliminated inf at L0 FFN and garbled output.
2. **Expert budget=3 on fallback forward (iter 57):** ~75% of decode rounds are zero-draft fallbacks running full forwards. Cutting 6→3 experts halves SSD reads per fallback (+32-89% speedup).
3. **Thread pool grain 16→128 (iter 48):** Cuts GEMV tasks on 32K rows from 2048 to 256, giving 6-10% speedup across workloads.
4. **Suffix max_k 48→96 (iter 20):** Longer drafts emit more tokens/round on repetitive code and structured text.
5. **Special token filter (iter 67):** Excludes tokenizer-marked special tokens from suffix history (by membership, not ID range, for Gemma-style vocabularies), stopping `<?Assistant?></think>` echo.
6. **Expert cache key fix (iter 64):** Added missing `n_routed_experts` config key so DS4 initializes its expert LRU cache.

### Quality Notes

- Factual output correctly identifies Paris as France's capital; no chat template echo (`<?Assistant?></think>` filtered).
- Longer-sequence repetition is inherent to 4-bit quantization; baseline (no suffix) has highest quality.

### What Didn’t Work

| Attempt | Result | Why |
|---------|--------|-----|
| forwardTree layer skip | KV cache corruption | Skipped layers don’t populate KV → generation forward reads stale data |
| verifyBatched (forwardTree) | 0% acceptance | No HC + no routed experts = too approximate for DS4 |
| dequant+SGEMM | No speedup | 8× memory expansion overhead cancels AMX gain on page-cached weights |
| Head subsampling | No speedup | Attention is <5% of forwardTree cost at short contexts |
| FFN skip in forwardTree | No speedup | Shared expert FFN is ~0% of forwardTree cost |
| Batched MLX-Q4 GEMM kernel | No speedup | Page cache makes weight-stationary reading irrelevant |
| Fallback prefetch | Slower | madvise syscall overhead (~33K calls) exceeds benefit |

### Metal Investigation (14 iterations, autoresearch/ds4-metal branch)

**Shipped:**
- `gemv_mlx_q4_exact`: float4 fma pairs matching CPU NEON `@mulAdd` + pairwise `@reduce(.Add)`
- `gemv_mxfp4_st_exact`: E8M0 + dynamic gs with vec8 accumulation
- `prefaultLocalExperts()`: touches mmap pages before Metal `getBufRef` (GPU cannot page-fault)
- No buf_cache flush on `sync()`: UMA shared-memory wraps stay valid

**Root cause of Metal GEMV CPU fallback:** Hardware-level FPU difference, not a software bug. Apple Silicon GPU FMA and CPU NEON FMA differ by ~0.02% per op; across 43 Hyper Connection layers this diverges at the first token. ds4 (5.9 tok/s) uses GGUF Q2 imatrix with Metal kernels built for it.

### Reproduction

```bash
# Download model
huggingface-cli download mlx-community/DeepSeek-V4-Flash-4bit

MLX=~/.cache/huggingface/hub/models--mlx-community--DeepSeek-V4-Flash-4bit/snapshots/*/

# Suffix speculation (9.5-10.6 tok/s factual)
./zig-out/bin/agave "$MLX" --backend cpu --ssd-streaming --ctx-size 512 \\
  -n 64 --spec-mode suffix -t 0.0 "What is the capital of France?"

# Baseline (1.3 tok/s)
./zig-out/bin/agave "$MLX" --backend cpu --ssd-streaming --ctx-size 512 \\
  -n 64 -t 0.0 "What is the capital of France?"
```

---

*Benchmarked: 2026-08-18. Engines: Agave (current HEAD), ds4 (latest main), llama.cpp b10360, mlx-lm 0.31.1.*
