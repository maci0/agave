# Agave vs llama.cpp: Performance Benchmarks

**Source of truth for throughput claims.** Cite this file from README, MODELS, and TEST_MATRIX instead of duplicating numbers.

**Date**: 2026-05-18 (M4 Pro benchmarks from 2026-03-24, CUDA GB10 from 2026-05-12, NCCL RoCE from 2026-05-18)
**Hardware**: Apple M4 Pro (14-core CPU, 20-core GPU), 48 GB unified memory
**OS**: macOS 26.3.1 (aarch64)
**llama.cpp**: latest (commit ~March 2026), Metal enabled, GGML_CPU_REPACK=OFF
**Agave**: commit 7e3314a + KV cache fix

## Decode Throughput (tok/s, higher is better)

Single-token autoregressive generation (batch=1), primary metric for interactive chat.

| Model | Quant | Size | llama.cpp Metal | Agave Metal | Agave CPU | Ratio (Metal) |
|-------|-------|------|---------------:|------------:|----------:|--------------:|
| Qwen3.5 0.8B | Q8_0 | 764 MB | 140.4 | 125† | 51.7† | n/a |
| Qwen3.5 9B | Q8_0 | 8.9 GB | 25.0 | 41.7 | 11.3 | **1.67x** |
| Qwen3.5 9B | Q4_K_M | 5.2 GB | 36.4 | 15.6† | 6.4† | n/a |
| Qwen3.5 9B | MLX-4bit | 5.5 GB | n/a | 24.9† | n/a | n/a |
| Gemma 4 E2B | Q4_K_M | n/a | n/a | 21.8† | n/a | n/a |
| Gemma 4 26B-A4B | Q4_K_M | n/a | n/a | 4.2† | n/a | n/a |
| Gemma 3 12B (historic, arch removed) | Q8_0 | 11.6 GB | 18.7 | 22.3 | 6.3 | **1.19x** |

†Updated 2026-05-26 with sparse GEMV + Accelerate.framework

### Notes

- **Agave is 1.2–1.7x faster than llama.cpp on Metal** on supported quants.
- llama.cpp Q4_K_M Metal comparison pending (Agave Metal needs the small-context workaround; see Known Issues).
- MLX-Q4 is an Agave-only SafeTensors format (no llama.cpp equivalent).
- llama.cpp uses Metal GPU offload; Agave Metal uses native MSL kernels.
- CPU: 14 threads (Agave) vs 10 threads (llama.cpp default).
- Qwen3.5 0.8B Q8_0: +7% decode with `--megakernel` (see Megakernel System).

## Megakernel System

Three tiers (see [MEGAKERNEL.md](MEGAKERNEL.md)); deltas below measure Tier 1 fused FFN (`--megakernel`).

### Tier 1: Fused FFN

Fuses gate+up GEMV + activation into one GPU dispatch per FFN layer (~48 fewer dispatches/token across 24 layers x 2). Metal dispatches 11 kernels: SiLU x {Q8_0, Q4_K, Q5_K, Q6_K, Q4_0} and GELU x {Q8_0, Q4_K, Q5_K, Q6_K, Q4_0}; `megakernel.metal` compiles 13 total (adding an undispatched SiLU MLX_Q4 kernel and 2 clamped-SiLU kernels gated off in DS4; see MEGAKERNEL.md). CUDA has 5 kernels (SiLU x {Q8_0, Q4_K, Q5_K, Q6_K} + GELU x {Q8_0}). ROCm has 0 fused FFN kernels, and `--megakernel` rejects ROCm outright, so its Tier 2 file is never dispatched via that flag.

| Model | Quant | Standard | Megakernel | Delta | Notes |
|-------|-------|----------|------------|-------|-------|
| Qwen3.5 0.8B | Q8_0 | 111.7 tok/s | 116.3 tok/s | +4% | Short decode |
| Qwen3.5 0.8B | Q8_0 | 23.8 tok/s | 25.5 tok/s | +7% | Profiled decode |
| Gemma 4 E2B | Q4_K_M | 9.9 tok/s | 19.1 tok/s | **+93%** | Short decode (9 tok) |
| Gemma 4 E2B | Q4_K_M | 12.4 tok/s | 12.7 tok/s | +2% | 100 tok decode |
| Gemma 4 E2B | Q4_K_M | 2206 ms | 1702 ms | **-23%** | Prefill |

Largest gains appear on mixed quants (Q4_K_M = Q4_K + Q6_K) where fused kernels cover every layer. Wired into Qwen 3.5 and Gemma 4 (dense+MoE) on Metal and Qwen 3.5 on CUDA (`--megakernel` gate in `src/main.zig`).

### Tier 2: True Megakernels

Executes a full transformer layer in one GPU dispatch via composable primitives with atomic grid sync. `mega_common.metal` (752 lines, 18 primitives) covers cooperative RMS norm, per-format GEMV, activations, RoPE, KV append with TurboQuant encoding, and inline SDPA with TQ+ dequant and sparse V.

**Implementations**: 4 Metal per-model kernels (Qwen Q8/Q4K, Gemma Q4K/Q8) + `mega_common.metal`, 3 CUDA (Qwen Q8, Gemma Q4K/Q8), 1 ROCm (Qwen Q8). CUDA/ROCm ports are scaffolds without SDPA (see KERNELS.md).

## Prefill Throughput

Historical (Gemma 3, removed): batched GEMM + fused FlashAttention-2 for Gemma 3 prefill; sequential `forward()` elsewhere. Current models use per-model prefill paths (see MODELS.md).

| Model | Quant | Prompt | llama.cpp | Agave Sequential | Agave Batched | Speedup |
|-------|-------|--------|----------:|------------------:|--------------:|--------:|
| Gemma 3 12B | Q8_0 | 58 tok | n/a | 14.9 tok/s | 21.9 tok/s | **1.47×** |
| Gemma 3 12B | Q8_0 | 208 tok | 280 tok/s | 12.4 tok/s | 20.6 tok/s | **1.65×** |
| Gemma 3 1B | Q4_0 | 208 tok (CUDA GB10) | n/a | n/a | 44.7 tok/s | **1.19×** |

Batched prefill speedup sources:
- **GEMM weight reuse**: each weight row loads once per N tokens (N× bandwidth savings).
- **GPU kernels**: native Metal GEMM (f32/Q8_0/Q4_0), batched RoPE, causal FlashAttention-2.
- **Zero per-layer flush**: one GPU command buffer per layer.

CLI: `--prefill-batch-size <N>` (default 512; `--prefill-batch-size 1` for sequential fallback).

## Supported Quantization Formats

| Format | Agave CPU | Agave Metal | llama.cpp |
|--------|:---------:|:-----------:|:---------:|
| Q8_0 | ✅ | ✅ | ✅ |
| Q4_0 | ✅ | ✅ | ✅ |
| Q4_K_M | ✅ | ✅ | ✅ |
| Q5_K | ✅ | ✅ | ✅ |
| Q6_K | ✅ | ✅ | ✅ |
| bf16 | ✅ | ✅ | ✅ |
| f16 | ✅ | ✅ | ✅ |
| MLX-Q4 | ✅ | ✅ | ❌ |
| NVFP4 (GGUF) | ✅ | ❌ | ✅ |
| NVFP4 (SafeTensors) | ✅ | ✅ | n/a |
| MXFP4 | ✅ | ✅ | ✅ |
| IQ4_XS/NL | ✅ | ✅ | ✅ |

## Supported Model Architectures

| Architecture | Models | Status | Notes |
|-------------|--------|--------|-------|
| Gemma 4 | E2B, E4B, 12B, 26B-A4B | ✅ Working | E2B/E4B/12B dense, 26B MoE. + SigLIP-2 vision |
| Qwen3.5 | 0.8B, 9B, 27B, 35B | ✅ Working | DeltaNet hybrid. + Qwen vision (structural) |
| Qwen4-Exp GGUF (`qwen4exp`) | Flash-Next | ✅ Working | QSA indexer, hyper-connections, n-gram PLE |
| Qwen4-Exp SafeTensors (`qwen4_exp`) | Flash-Next | ⚠️ Partial | Runs `qwen35`; PLE, hyper-connections, QSA indexer, MTP not implemented (see MODELS.md) |
| Llama 4 | Scout | ✅ Working | iRoPE, chunked attention, MoE top-1 + shared expert |
| DeepSeek V4 | Flash | ✅ Working | Hyper connections, MLA, CSA/HCA compressors, LID |
| DiffusionGemma | 26B-A4B | ✅ Working | Block diffusion generation |
| DFlash2 | drafter | ✅ Working | Block-diffusion drafter, not a chat model |

## KV Cache Quantization (Gemma 4 26B, Metal)

TurboQuant+ asymmetric KV compression with boundary V protection and sparse V dequantization.

| KV Type | Compression | Correct Output | Notes |
|---------|-------------|:--------------:|-------|
| f16 (default) | 1× | ✅ | Baseline |
| q8_0 | 2× | ✅ | |
| fp8 | 2× | ✅ | |
| turbo4 | 3.8× | ✅ | |
| **turbo** (preset) | K=q8_0, V=3.8× | ✅ | Recommended. Boundary V protects first/last 2 layers |
| turbo3 | 4.6× | ⚠️ | Quality loss with symmetric; use turbo preset instead |
| turbo2 | 6.4× | ⚠️ | Quality loss with symmetric |

The `turbo` preset configures asymmetric quantization (K=q8_0, V=turbo4), boundary V protection, and sparse V dequantization.

### KV Cache Eviction

`--kv-eviction` generates past `--ctx-size` by periodically compressing the KV cache.

| Model | ctx_size | Budget | Eviction | Tokens Generated | Eviction Events | Notes |
|-------|----------|--------|----------|:----------------:|:---------------:|-------|
| Gemma 4 E2B | 256 | 64 | norm | 188 | 2 | Coherent output past ctx limit |

Complementary to TurboQuant: eviction reduces entry count, TurboQuant reduces bits per entry.

## Vision / Multimodal

| Model | Encoder | Patches | Output Tokens | Encode Time (Metal) |
|-------|---------|---------|:-------------:|:-------------------:|
| Gemma 4 26B | SigLIP-2 | 2304 (48×48) | 256 (3×3 pool) | ~41s |
| Gemma 3 27B | SigLIP | 4096 (64×64) | 4096 (no pool) | ~minutes (CPU bottleneck) |
| Qwen 3.5 9B | Qwen VL | varies | n/4 (4× merge) | ~11s |

Uses BF16 Metal GEMM + parallel CPU head attention.

## CUDA Benchmarks (NVIDIA GB10 Blackwell)

**Hardware**: NVIDIA GB10 (Blackwell sm_121), 128 GB unified memory, aarch64
**OS**: Ubuntu 24.04, CUDA 13.0, Driver 580.142
**Date**: 2026-05-12 (Zig 0.16.0, UMA zero-copy via cuMemHostRegister)

| Model | Quant | Size | CUDA tok/s | CPU tok/s | Speedup | Prefill (CUDA) |
|-------|-------|------|:----------:|:---------:|:-------:|:--------------:|
| Qwen2.5 0.5B | Q8_0 | 644 MB | 95.2 | n/a | n/a | 232ms |
| Qwen3 0.6B | Q8_0 | 610 MB | 89.3 | 71.4 | 1.25x | 245ms |
| Qwen3 1.7B | Q8_0 | 1.7 GB | 44.7 | 28.6 | **1.56x** | 488ms |
| Qwen3 4B | Q8_0 | 4.0 GB | 21.4 | 13.9 | **1.54x** | 1031ms |
| Qwen3 8B | Q8_0 | 8.1 GB | 12.4 | 8.2 | **1.51x** | 1769ms |

Notes:
- UMA zero-copy: mmap'd weights registered via `cuMemHostRegister`, accessed directly by GPU
- Q4_K/Q6_K fall back to CPU (Zig LLVM nvptx aliasee bug prevents PTX recompilation)
- 61 CUDA PTX kernels, committed for sm_120 and loaded on sm_121 by PTX forward compatibility
- Server mode (`--serve`) works correctly (cuCtxSetCurrent on scheduler thread)

## Distributed Inference (Multi-Node)

### NCCL RoCE RDMA (dual NVIDIA GB10 Blackwell)

**Hardware**: 2× NVIDIA GB10 (Blackwell sm_121, aarch64, Ubuntu 24.04), 4× ConnectX NICs each
**Network**: RoCE RDMA via NCCL
**Date**: 2026-05-18

| Model | Config | Transport | tok/s | vs Single GPU |
|-------|--------|-----------|:-----:|:-------------:|
| Qwen3.5 0.8B Q8_0 | Single GPU | n/a | 9.2 | 100% |
| Qwen3.5 0.8B Q8_0 | PP=2 | NCCL RoCE | **40.2** | 112% |
| Qwen3.5 0.8B Q8_0 | TP=2 | NCCL RoCE | 5.1 | 56% |
| Qwen3.5 9B Q4_K_M | Single GPU | n/a | 2.2 | 100% |
| Qwen3.5 9B Q4_K_M | PP=2 | NCCL RoCE | 2.2 | 100% |
| Qwen3.5 9B Q4_K_M | TP=2 | NCCL RoCE | 1.7 | 77% |

NCCL loads via `dlopen("libnccl.so.2")`. Unique ID exchanges over TCP; collectives run over RoCE RDMA. Device-pointer allReduceAdd passes GPU activation cache pointers directly to NCCL with no host↔device copy for GPU-dirty buffers.

### TCP (Heterogeneous x86_64 + aarch64)

**Hardware**: Node A: AMD Ryzen 9950X (x86_64, CachyOS), Node B: NVIDIA GB10 (aarch64, Ubuntu)
**Network**: TCP over LAN (~1ms RTT)
**Model**: Qwen2.5 0.5B Q8_0 (24 layers, 896 embd, 2 KV heads)
**Date**: 2026-05-13

| Mode | Command | tok/s | Network per token | Notes |
|------|---------|:-----:|:-----------------:|-------|
| Single (baseline) | `--backend cpu` | 72.5 | None | M4 Pro local |
| Local TP=2 | `--tp 2` | 49.0 | None | Sequential dual-rank |
| Distributed PP=2 | `--pp 2 --rank N --peers addr` | **28.2** | ~7 KB | 1 activation transfer |
| Distributed TP=2 | `--tp 2 --rank N --peers addr` | 16.2 | ~82 KB | 24 all-reduces |
| Hybrid TP+PP | `--tp 2 --pp 2 --rank N --peers addr` | 16.8 | ~48 KB | Local TP + remote PP |
| Disaggregated | `--disagg --rank N --peers addr` | 39.4 | ~2.4 MB once | Prefill→KV transfer→decode |

Notes:
- PP is 1.7× faster than TP over network (less per-token traffic)
- Disaggregated is fastest for decode (no per-token network overhead after KV transfer)
- Heterogeneous x86_64 + aarch64 works
- POSIX shm auto-selected for same-node peers (`--transport auto`)

## DeepSeek V4 Flash (MoE 290B, MLX 4-bit, CPU + SSD Streaming)

Suffix speculation on the 141GB MLX-community 4-bit model beats GPU ds4 inference by up to 7.32×.

| Mode | Model | Size | tok/s | vs ds4 Metal GPU | Notes |
|------|-------|------|-------|-----------------|-------|
| **CPU suffix (-n 64)** | MLX-Q 4-bit | 141GB | **9.5-10.6** | **1.80× WIN** | Quality-verified, says "Paris" |
| **CPU suffix (-n 256)** | MLX-Q 4-bit | 141GB | **17.2** | **2.92× WIN** | More suffix history |
| **CPU suffix (-n 1000)** | MLX-Q 4-bit | 141GB | **28.1** | **4.76× WIN** | |
| **CPU suffix (-n 2000)** | MLX-Q 4-bit | 141GB | **43.2** | **7.32× WIN** | Peak throughput |
| Metal suffix (-n 64) | MLX-Q 4-bit | 141GB | 2.3 | 0.39× | GPU rmsNorm+SDPA, CPU GEMV |
| Baseline (no suffix) | MLX-Q 4-bit | 141GB | 1.3-1.4 | 0.24× | SSD I/O-bound |
| ds4 reference | Q2 imatrix | 81GB | 5.9 | 1.00× | Metal GPU + graph capture |

**Hardware:** Apple M4 Pro 48GB, macOS 26.6.1, NVMe SSD (~3.5 GB/s). Throughput scales with sequence length (more suffix history → more matches → fewer SSD-bound forwards). See [DS4_BENCHMARK.md](DS4_BENCHMARK.md) for methodology, Metal investigation, and optimizations.

## CPU Thread Placement (AMD Ryzen 9 9950X, 16C/32T)

**Date**: 2026-09-01. Qwen2.5 0.5B Q4_K_M, `--backend cpu -n 128 -t 0 --seed 7`, 5 runs each, identical flags and prompt.

| Pool sizing | tok/s (5 runs) | Median |
|-------------|----------------|-------:|
| One worker per logical CPU, unpinned (previous) | 55.3, 50.8, 55.4, 51.9, 57.1 | 55.3 |
| One worker per physical core, pinned (current)  | 56.3, 61.5, 60.0, 59.9, 59.7 | **59.9** |

+8.3% median; spread narrows from 6.3 to 5.2 tok/s. Quantized GEMV is DRAM-bandwidth-bound, so SMT siblings contend for load ports without adding bandwidth and degrade `parallelFor` spin-wait. Verified placement: 15 workers hold single-CPU affinity masks (1-15); the main thread runs `parallelFor` chunks unpinned on core 0. Without sysfs topology (`/sys/devices/system/cpu/cpuN/topology/thread_siblings_list`), falls back to unpinned logical CPUs. macOS sizes by `hw.physicalcpu` without pinning (advisory API is a no-op on Apple Silicon).

## CPU GEMV Software Prefetch (AMD Ryzen 9 9950X)

**Date**: 2026-09-01. `agave-bench <kernel> --iters 200/60`, median of 5 runs per side, GB/s from bench JSON. Output is bit-identical (prefetch is a hint).

L3-resident shape, n=8192 k=4096 (q4_k weights ~19 MB, L3 is 32 MB):

| Kernel | Base | With prefetch | Delta |
|--------|-----:|--------------:|------:|
| gemv_q4_k | 51.3 | 51.4 | +0.2% |
| gemv_q4_0 | 94.5 | 94.1 | -0.4% |
| gemv_q8_0 | 161.2 | 161.3 | +0.1% |

DRAM-bound shape, n=32768 k=8192 (~151 MB of weights):

| Kernel | Base | With prefetch | Delta |
|--------|-----:|--------------:|------:|
| gemv_q4_k | 48.2 | 49.3 | **+2.3%** |
| gemv_q4_0 | 48.0 | 50.6 | **+5.4%** |
| gemv_q8_0 | 43.0 | 44.5 | **+3.5%** |

Neutral in L3 (Zen 5's hardware prefetcher already saturates cache scans), positive from DRAM, zero regressions. All three formats hit the ~48-50 GB/s DRAM wall at n=32768 k=8192; the L3 gap between q4_k and q8_0 is compute-bound nibble/scale unpacking.

**Closed lead, do not retry: 512-bit vectors for q4_k.** `std.simd.suggestVectorLength(f32)` returns **8** (not 16) on this Zen 5 part, so Zig already picks 256-bit. Forcing a rewrite measured 78.8 -> 59.9 GB/s (-24%) at n=8192 k=4096 due to LLVM unrolling changes. Remaining q4_k headroom is scalar per-super-block work (8 `getScaleMinK4` calls and 2 f16 conversions per row), not lane width.

## CPU GEMV Hoisted Sparsity Mask (AMD Ryzen 9 9950X)

**Date**: 2026-09-01. `agave-bench <kernel> --iters 60`, median of 9 interleaved runs per side; bit-identical output. A resident VM and llama-server lowered absolute GB/s, but interleaved ratios hold.

| Kernel | n=8192 k=4096 (L3-resident) | n=32768 k=8192 (DRAM-bound) |
|--------|----------------------------:|----------------------------:|
| gemv_q4_k | 52.4 -> 78.1 (**+49.0%**) | 47.1 -> 51.2 (**+8.7%**) |
| gemv_q4_0 | 97.5 -> 113.9 (**+16.8%**) | 44.8 -> 46.3 (+3.3%) |
| gemv_q8_0 | 169.6 -> 197.0 (**+16.2%**) | 43.4 -> 46.8 (**+7.8%**) |

Previously `isBlockSparse` ran per (block, row group), rescanning the unchanging activation vector 16384 times at n=32768 (2-row batching). Now computed once per call as a bitmask (includes the weight prefetch above, which was flat in L3). End-to-end on Qwen2.5-0.5B Q4_K_M (`-n 192 -t 0`, median of 7): 53.3 -> 55.2 tok/s (+3.6%; smaller e2e gain because small-model GEMVs are a minor share of decode, while kernel gains scale with model size). Applied to q4_0, q4_1, q5_0, q4_k, q5_k, q6_k, q8_0, q2_k, q3_k, iq4_nl, iq4_xs, and tq2_0; also clamps the final block to `k`, fixing out-of-bounds reads past the activation buffer.

## Checkpoint Load Time (AMD Ryzen 9 9950X, NVMe)

**Date**: 2026-09-01. `agave <model> --backend cpu -n 1`, loader-reported time.

| Model | Size | First load | Warm (page cache) |
|-------|-----:|-----------:|------------------:|
| Qwen2.5 0.5B Q4_K_M | 468 MB | 101 ms | 20-22 ms |
| Qwen3.5 Q4_K_M | 6.6 GB | 2590 ms | 326 ms |

~2.5 GB/s cold via mmap + page cache. At these sizes load time is not the bottleneck, so an O_DIRECT-friendly aligned checkpoint layout (like FreeToken's FTW for 137 GB expert banks) stays unbuilt; re-measure on a checkpoint exceeding page cache before revisiting.

## Weight Residency Budget (Vulkan, RX 7900 XTX)

**Date**: 2026-09-01. Qwen2.5 0.5B Q4_K_M, `--backend vulkan --vram-budget <GiB>` (~373 MB cached weights). Output is byte-identical at every budget.

| `--vram-budget` | Resident | Evictions | tok/s |
|-----------------|---------:|----------:|------:|
| 2 GiB (above working set) | 373 MB | 0 | 33.3 |
| 0.25 GiB | 255 MB | 543 | 12.3 |
| 0.1 GiB | 102 MB | 558 | 11.0 |
| 0.05 GiB | 50 MB | 604 | 7.2 |

Budgets above the working set incur zero evictions and zero overhead; below it, every eviction forces a re-upload on next touch. Unset (default) remains unbounded. `--vram-budget auto` uses 75% of free device memory (leaving room for untracked KV cache and activations): 13830 MB on the 7900 XTX via ROCm `hipMemGetInfo`, or 75% of 24560 MB total on Vulkan (with a notice, since Vulkan lacks a free-memory query). Returns 0 on unified memory (eviction frees nothing) and warns on backends with no device weight cache.

## Device Buffer Reuse Under a Budget (RX 7900 XTX)

**Date**: 2026-09-01. Qwen2.5 0.5B Q4_K_M, `-n 16 -t 0`, 3 runs each. Output is identical with/without pool and unbudgeted.

| Backend | Budget | Without pool | With pool | Delta |
|---------|--------|-------------:|----------:|------:|
| ROCm | 0.25 GiB | 19.3 | 23.7 | **+22.8%** |
| ROCm | 0.1 GiB | 23.8 | 30.6 | **+28.6%** |
| Vulkan | 0.25 GiB | 12.7 | 13.6 | +7.1% |
| Vulkan | 0.1 GiB | 16.0 | 17.2 | +7.5% |

**Why reuse, not transfer overlap.** At 0.25 GiB, decode adds 51 ms/token while re-uploading ~118 MB (~7 ms at 16 GB/s PCIe). ~7/8 of the penalty is driver allocate/free round trips, so transfer overlap (FreeToken's prefill double-buffering) could recover at most 1/8. Exact-size reuse matches transformer layers (layer N and N+1 share identical tensor sizes per role, as with FreeToken's fixed slots). ROCm gains more than Vulkan because `hipMalloc`/`hipFree` cost more than Vulkan create/destroy plus the command-buffer flush.

## Re-upload Cost, and Two Things It Is Not (RX 7900 XTX)

**Date**: 2026-09-01. `agave-bench <kernel> --reupload` evicts the weight before each iteration (delta vs cached = one `--vram-budget` eviction). n=8192 k=8192, median of 5.

| Backend | Kernel | Cached | Re-upload | Delta | Weight | Effective |
|---------|--------|-------:|----------:|------:|-------:|----------:|
| ROCm | q8_0 | 0.22 ms | 6.04 ms | 5.82 ms | 68 MB | 12.3 GB/s |
| ROCm | q4_k | 0.08 ms | 3.17 ms | 3.09 ms | 36 MB | 12.2 GB/s |
| Vulkan | q8_0 | 0.67 ms | 8.86 ms | 8.20 ms | 68 MB | 8.7 GB/s |
| Vulkan | q4_k | 0.64 ms | 5.01 ms | 4.37 ms | 36 MB | 8.6 GB/s |

**Not PCIe bandwidth.** On PCIe 4.0 x16 (`current_link_speed` 16.0 GT/s, 31.5 GB/s), 12.3 GB/s is 39% of link rate because driver buffer free/allocate round trips dominate; read Effective as re-upload cost under a budget.

**Closed lead, do not retry: page-locking the weight mapping under a budget.** `hostRegister` over the 468 MB mapping had no effect (ROCm 0.1 GiB: 30.6 -> 30.6 tok/s; 0.25 GiB: 23.7 -> 23.8 tok/s) while wiring reclaimable host RAM; allocation churn is the bottleneck, already addressed by buffer reuse.

## GPU Kernel Validation (RX 7900 XTX)

**Date**: 2026-09-01. `agave-bench <kernel> --validate` re-runs the same inputs on CPU (swapping only `ctx.be`), reports max relative difference, and exits non-zero past 2% tolerance.

```bash
agave-bench gemv_q6_k --n 1024 --k 896 --backend rocm --validate   # one kernel
zig build validate -Dvalidate-backend=rocm                          # the whole sweep
```

`zig build validate` sweeps the 44-kernel base list at k=896 and k=900 (neither a multiple of 32 nor 256), 7 codebook GEMVs at k=1024, and 4 single-token SDPA kernels (f32/turbo2/3/4, `--n 32 --k 128`) and fails on any mismatch; `sdpa_f16` stays out because the f16 layout routes to CPU SDPA on discrete GPUs (validates on Metal only); excluded from `zig build test` so GPU-less CI/cross-compile hosts pass. Regression check verified: re-introducing the Q3_K scale transposition exits 1.

44 kernels x {ROCm, Vulkan}: **88 of 88 pass**, covering all 18 dispatched GEMV dtypes, batched prefill (`gemm_q8_0`, `gemm_q4_0`, `gemm_q4_k`, `gemm_q5_k`, `gemm_q6_k`, `rms_norm_batched`, `rope_batched`, `sdpa_prefill`, `sdpa`, `sdpa_turbo4`, `sdpa_turbo3`, `sdpa_turbo2`, `rms_norm_multi`), elementwise/norm ops, aliased-output prefill forms, and `deinterleave` / `split_q_gate` / `add_rms_norm` / `rms_norm_add` / `sigmoid_mul` / `gelu_mul` / `clamped_silu_mul` / `add_scaled`. Quantized fixture bytes are capped at 63 (any two adjacent bytes as f16 are finite, <= ~1.81, never NaN) to test raw byte agreement harder than structured block layouts.

**Kernel bugs found and fixed:**

| Bug | Symptom | Cause |
|-----|---------|-------|
| ROCm `gemv_q6_k` | rel err 6-8 at every shape | Decoded Q6_K as a sequential nibble stream. GGML interleaves each 128-element half so `ql[l]` holds elements `l` and `l+64`, `ql[l+32]` holds `l+32` and `l+96`, with `qh[l]` supplying all four high-bit pairs. Rewritten against `kernels/cpu/gemv_q6_k.zig`. |
| ROCm `gemv_q4_k` | rel err 0.1-1.1 when `k % 256 != 0` | `nblk = k / 256` truncated while the host row stride uses the rounded-up count, so the kernel both dropped the tail and read the wrong row. |
| CPU **and** Vulkan `gemv_q3_k` | rel err 27 / 3.2 vs ROCm | The 6-bit scale takes its BYTE index from `j % 4` and its SHIFT from `j / 4` (ggml's `aux[]` shuffle). Both had them swapped, which permutes the 16 group scales and is invisible whenever the scales happen to be uniform. **ROCm was the only correct one**, so the harness first flagged the right implementation as the outlier; an independent test against ggml's formula settled it. |

Fixing these makes Qwen2.5 0.5B (Q8_0), 0.5B (Q4_K_M mix), and 1.5B (Q4_K) match CPU output on ROCm and Vulkan (previously garbage).

**Multi-token prefill bug (fixed on ROCm):** Individual and batched ops passed validation, yet chunk sizes > 1 failed. GPU activation caches key on exact host addresses, so looping over `ptr + t * stride` allocated separate per-token device slices; a subsequent whole-range op (`add(hidden, hidden2, hidden, n_tok * e)`) found no covering entry, evicted the slices, and re-uploaded stale host bytes. `Backend.reserveActivation` allocates one covering device buffer up front so sub-ranges resolve via `findContaining`, fixing ROCm at every chunk size:

| ROCm prefill, Qwen2.5 1.5B Q4_K, 24-token prompt | Time |
|---|---:|
| `--prefill-batch-size 1` | 1154 ms |
| batched (default) | **456 ms** |

**Vulkan fixes:** Added buffer offsets to descriptors (`VkBuf.offset`, honoured in `dispatch`) and containing-range lookup to the activation cache (256-aligned sub-range offsets per Vulkan required limits; unaligned falls back to a private buffer). Also fixed two backend-independent cross-chunk holes: explicitly invalidating `pf_hidden` after CPU embedding writes, and syncing at chunk boundaries so chunk *n+1* reads KV written by chunk *n*.

**Chunk size is now a speed choice, not a correctness one:**

| Backend | `--prefill-batch-size 1` | batched (512) | Default |
|---------|-------------------------:|--------------:|---------|
| ROCm | 1150 ms | **456 ms** | batched |
| Vulkan | **2516 ms** | 5366 ms | 1 |

Vulkan's slowdown is parent-buffer reservation, not slice lookup (stubbing reserves: 2858 ms vs 5405 ms with reserves and 2586 ms at chunk size 1; a 1-entry sub-range memo gave no gain and was dropped). Reserves are required for correctness until activation-cache freshness tracking avoids re-establishing up-to-date ranges per op/layer; until then Vulkan defaults to 1 (both paths match identically, and explicit flags win).

- **Vulkan OOB read (found by coverage):** `embLookup` uploaded `dim * bytes * emb_max_vocab_size` (256000 rows), segfaulting a 512-row fixture and over-reading smaller checkpoints. Now `getOrUpload` grows only through the largest seen token id.
- **Missing ROCm kernel (found by coverage):** Gemma 4's post-norm residual `rmsNormAdd` panicked with "kernel not loaded" on ROCm; added `kernels/rocm/rms_norm_add.zig` (distinct from `add_rms_norm`, which adds before normalizing) and validated.
- **`sdpa_prefill` fixture fix (not a kernel bug):** Seeding KV in host memory worked on Vulkan (uploads KV) but not ROCm (device-side append, matching real inference). Now runs a 16-token chunk from an empty cache with strictly positive values (avoiding near-zero cancellation where float noise flips signs); both backends match.

## Placement Under Budget Pressure (RX 7900 XTX)

**Date**: 2026-09-01. Qwen2.5 1.5B Q4_K, 934 MB cached weights, `-n 32 -t 0`, median of 3.

| Config | tok/s | Resident | Evictions |
|--------|------:|---------:|----------:|
| `--backend cpu` | 38.4 | n/a | n/a |
| ROCm, budget 4 GiB | 38.6 | 934 MB | 0 |
| ROCm, budget 1.0 GiB | 39.1 | 934 MB | 0 |
| ROCm, budget 0.75 GiB | **10.4** | 762 MB | 7935 |
| ROCm, budget 0.5 GiB | **10.3** | 508 MB | 8017 |
| ROCm, budget 0.25 GiB | **10.4** | 251 MB | 8106 |

**Cliff, not a slope.** Once eviction starts, GPU decode drops ~4x below CPU and saturates re-upload rate regardless of smaller budgets. Agave applies FreeToken's q* placement at backend granularity: startup compares model weight bytes against the budget and reports which device is faster (silent when budget exceeds working set). Per-expert q* (splitting routed experts across CPU and PCIe by bandwidth ratio) is **not implemented** (no CPU MoE executor and no local MoE checkpoint to validate against).

## Weight Budget Eviction Policy (RX 7900 XTX)

**Date**: 2026-09-01. Qwen2.5 1.5B Q4_K, 934 MB cached weights; CPU 38.4 tok/s, unbudgeted GPU 38.9 tok/s. Median of 3; evictions from an 8-token run.

| Budget | LRU | MRU | LRU evictions | MRU evictions |
|--------|----:|----:|--------------:|--------------:|
| 0.85 GiB | 10.3 | **32.3** | 7899 | 755 |
| 0.75 GiB | 10.3 | **25.8** | 7935 | 1854 |
| 0.50 GiB | 10.3 | **16.9** | 8017 | 4546 |
| 0.25 GiB | 10.3 | **12.5** | 8106 | 7322 |

**LRU collapses on dense transformers.** Cyclic layer scans make layer 0 least-recently-used right before it is needed again, collapsing hit rate to ~0 (10.3 tok/s even at 91% residency). MRU retains the prefix that fits, scaling hit rate as budget/working-set. `--vram-budget-policy` defaults to `mru`; `lru` stays available for skewed MoE expert reuse. A unit test pins this: on a 40-entry cyclic scan under a 30-entry budget, LRU gets 0 hits and MRU >65%.

Two ops sit outside the validation gate: `rope_mrope` (CPU and Metal only; panics elsewhere by design per the missing-kernel contract) and `all_reduce_add` (CPU only; silently skipped on GPU backends, currently unused since models reduce via `transport.allReduceAdd`, so calling `Backend.allReduceAdd` on GPU would silently corrupt tensor-parallel reductions).

## Prefill Double-Buffering: Built, Measured, Not Shipped

**Date**: 2026-09-01. FreeToken technique 04 (overlapping layer N+1 weight transfer with layer N compute) was implemented on ROCm, measured on budgeted Qwen2.5 1.5B Q4_K, and reverted.

| Budget | Without prefetch | With prefetch |
|--------|-----------------:|--------------:|
| 0.85 GiB | 31.5 | 27.5 |
| 0.75 GiB | 25.6 | 18.5 |
| 0.50 GiB | 16.8 | **10.2** |

**Structural regression.** Admitting prefetched layer N+1 weights under MRU evicts the most-recently-used entry: layer N's live weights. The reverted ROCm implementation used `hipStreamCreate` / `hipMemcpyAsync` on a copy stream with fresh allocations (never from the recycle pool): synchronous `hipMemcpy` on the null stream is ordered after prior kernels, whereas a separate copy stream has no such ordering and MRU's newest pooled entry is most likely still in flight. Doing this safely requires a dedicated buffer region outside the eviction pool with its own budget accounting; MRU already recovers 3x in this regime without that subsystem.

## MoE Path Validation Without a MoE Checkpoint

**Date**: 2026-09-01. Supported MoE checkpoints start around 17 GB, so `tools/synth-moe/moeify_gguf.py` derives a MoE model from a dense GGUF: each layer's `ffn_{gate,up,down}.weight` becomes an `_exps` tensor of N identical copies plus an f32 router and `expert_count` / `expert_used_count` / `expert_feed_forward_length` metadata. Equal router logits yield uniform 1/k top-k weights, so `sum_i (1/k) * FFN(x) = FFN(x)` must match the dense model token-for-token across backends. Qwen2.5 0.5B Q4_K_M (4 experts, 2 used):

| Backend | MoE vs dense | Cross-backend |
|---------|--------------|---------------|
| CPU | byte-identical | |
| ROCm | byte-identical | all three agree |
| Vulkan | byte-identical | |

**Fix:** `moeLayer` unconditionally required `ffn_gate_shexp.weight` (`orelse return error.MissingTensor`), breaking purely routed models without shared experts (Mixtral, Qwen3-30B-A3B, OLMoE; unlike Qwen3.5-A3B and Nex-N2-Pro). Now conditional; unchanged when `shexp` tensors exist.

## Known Issues

1. **Metal large-context hang**: Default contexts (2048–4096) with many layers trigger slow PagedKV pre-allocation. Workaround: `--ctx-size 128` for benchmarks (CPU unaffected).
2. **Batched prefill gap vs llama.cpp**: 1.5–1.7× over sequential, still behind llama.cpp on long prompts due to GEMM compute density (one threadgroup per output row vs llama.cpp's tiled 2D shared-memory GEMM).
3. **Q4_K_M Metal**: Works with small contexts due to issue 1.

## Methodology

- **Decode throughput**: Engine stats line after N greedy tokens (temperature=0); prompt "Hello" with model chat template.
- **llama.cpp**: `llama-bench -p 16 -n 32/128 -r 1` (Metal enabled).
- **Agave**: `agave <model.gguf> -n N --backend {cpu,metal} "Hello"`, tok/s from stats output.
- Single-pass (unaveraged), cold-start (reloaded from disk each run), minimal background memory pressure.
