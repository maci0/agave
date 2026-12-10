# TileLang Kernel-Generation Experiment

Research-only evaluation of [TileLang](https://github.com/tile-ai/tilelang) for Agave backend kernels. Nothing here ships in the binary (per AGENTS.md): output is a reference for manual Zig porting, not a build dependency.

## TL;DR

| Agave backend | TileLang target | Status here | Verdict |
|---|---|---|---|
| ROCm/HIP | `hip` | **Compiles + runs + validates on RX 7900 XTX** | Viable now |
| CUDA | `cuda` | Needs nvcc (absent on this host) | Viable on NVIDIA hosts; scripts select `cuda` from installed torch |
| CPU | `cpu` | Unsupported in TileLang 0.1.13 | Not viable; native Zig stays |
| Metal | - | No target (macOS-only) | Not viable |
| Vulkan / WebGPU | - | No SPIR-V/WGSL codegen | Not viable |

Verdict: useful as a **CUDA/HIP prototyping and tuning harness** whose output is hand-ported into native Zig kernels, like Triton/CUTLASS prototypes.

## Setup

```bash
cd research/kernels/tilelang
uv venv --python 3.12 .venv
VIRTUAL_ENV=$PWD/.venv uv pip install .
# ROCm execution needs a ROCm torch build (CUDA torch cannot allocate HIP tensors):
VIRTUAL_ENV=$PWD/.venv uv pip install "torch==2.8.0+rocm6.4" --index-url https://download.pytorch.org/whl/rocm6.4
```

## Probe results (`probes/target_probe.py`)

```
target=cuda: FAIL  no CUDA_HOME/nvcc on this host
target=hip : COMPILE OK, RUN OK   (gfx1100, ROCm 7.2.4 host runtime)
target=cpu : FAIL  unsupported target
```

## Kernels & validation (`experiments/agave_ops.py`)

Ops mirror agave's decode hot path at Qwen3.8-27B shapes:

| kernel | shape | max err vs reference |
|---|---|---|
| rms_norm | n=5120 | 4.8e-7 |
| silu_mul | n=17408 | 4.8e-7 |
| gemv_bf16 | 4096x5120 | rel 2e-7 |
| gemv_q8_0 (dequant-in-kernel, gguf layout) | 4096x5120 | rel 3e-7 |

Q8_0 dequantizes in-kernel (`Scales[m,kb] fp16`, `Qs[m,k] int8`), matching native `gemv_q8_0`.

## Benchmarks (RX 7900 XTX, decode batch=1)

| op | TileLang us | torch us | note |
|---|---|---|---|
| rms_norm 5120 | 8.4 | 30.4 | 3.6x faster than unfused torch composite |
| silu_mul 17408 | 11.2 | 10.4 | parity, both bandwidth-bound |
| gemv_bf16 4096x5120 | 129 | 231 | 1.8x faster than torch GEMM path |
| gemv_q8_0 4096x5120 | 136 | 50* | *torch baseline is pre-dequantized fp32 GEMM (84 MB reads vs our 31 MB); untuned config is latency-bound |

Untuned TileLang reduction-tree codegen beats rocBLAS bf16 GEMM by 1.8x on skinny decode shapes.

## Generated source

`artifacts/*.hip.c` contains plain `__global__` HIP C++ (`hip_runtime.h`), compilable to HSACO via `hipcc` and loadable unchanged via `hipModuleLoadData` / `hipModuleGetFunction`.

## Porting path to agave backends

1. Prototype/tune against golden vectors in `research/kernels/golden/`.
2. Port into native Zig kernels (`src/backend/kernels/cuda/*.zig` -> PTX; `src/backend/kernels/rocm/*.zig` -> `kernels.hsaco`).
3. Benchmark via `research/kernels/run.py bench`; merge only on a win (per the >5% regression rule).

## Case study: Qwen3.8-27B Q4_K_M (`experiments/qwen38_q4k.py`)

Reads `blk.1.ffn_gate.weight` / `blk.1.ffn_down.weight` from `--gguf` (`Qwen3.8-27B-Q4_K_M.gguf`), uploads **packed bytes only**, and runs fused Q4_K dequant-in-kernel GEMV (ggml layout: 144 B / 256 elems, fp16 d/dmin, 12 B 6-bit scale/min pairs, nibble payload). Python unpacker is bit-exact against `gguf.dequantize`; both kernel variants match full-precision reference to `rel_err <= 2e-7`.

| variant | shape | us | eff. GB/s |
|---|---|---|---|
| v1 byte loads, 128 thr | gate 17408x5120 | 481 | 104 |
| v2 u32-word loads, 128 thr | gate 17408x5120 | 456 | 110 |
| v2, 256 thr | gate 17408x5120 | **456** | **110** |
| v2, 256 thr | down 5120x17408 | 653 | 77 |

Roofline: 50.1 MB @ ~900 GB/s HBM = ~56 us floor (~8-13% of peak). Identical-work diagnostics rule out the epilogue reduce; the bottleneck is one workgroup per output row (1-2 superblocks/thread, byte-granular gather across 144 B strides, one barrier per row across m = 17k rows).

Unexplored levers:
- multi-row workgroups + per-row segmented reduction (amortize barriers),
- split-K two-phase (partials to gmem, tiny second kernel),
- 128-bit vector loads over packed stream + LDS staging,
- occupancy shaping verified with `rocprof`.

## Head-to-head: agave native (Zig/HIP) vs TileLang, RX 7900 XTX

**Measurement correction:** the initial "native" run happened while `hipModuleGetFunction` was broken (Bug 3 below), causing silent CPU fallback mislabeled as ROCm; those numbers are void. After fixing the loader (metadata/symbol normalization, regenerated HSACO), the designs were **ported into Zig HIP kernels**:

- `gemv_q4_k.zig`: 1 row/workgroup, 32 copies x 8 lanes; each lane reads one 32-elem sub-block as 8 u32 words with constant-shift nibble extraction, then block-wide reduce. Launcher grid `n`.
- `gemv_bf16.zig`: paired bf16 weights per u32 load; removed per-chunk activation rescans.
- `agave-bench gemv_q4_k`: added host-reference validator (`max_rel_err` JSON line) mirroring `gguf.dequantize`.

Results (validated; host under external load, treat +-30%):

| kernel | shape | old native* | ported Zig | TileLang gen |
|---|---|---|---|---|
| gemv_q4_k | 17408x5120 | ~1480 us (CPU fallback) | **183 us / 276 GB/s, err 1.2e-7** | 456 us |
| gemv_q4_k | 5120x17408 | - | **199 us / 252 GB/s, err 1.2e-7** | 653 us |
| gemv_bf16 | 4096x5120 | ~910 us (suspect) | **155 us / 272 GB/s** | 129 us |
| gemv_q8_0 | 4096x5120 | already good | unchanged | 136 us |

Hand-ported Zig beats TileLang ~2.5x on Q4_K GEMV (two-phase LDS `blockReduceAdd` + f32 activations vs generic `tl::AllReduce`) with built-in numeric validation.

## Pre-existing gap this work surfaced

Small-model greedy runs (Qwen2.5-0.5B/1.5B GGUF) output garbage on both Vulkan and ROCm while CPU is correct. This predates the port (Vulkan shares none of these kernels) and matches `docs/TEST_MATRIX.md` noting missing Vulkan/ROCm correctness coverage. Next: extend the host-vs-device bench validator to remaining GEMV dtypes (`q5_0`, `q6_k`, `q2_k`, and others) plus `rms_norm`/`rope`/`sdpa`, then bisect E2E divergence per layer.

## Gotchas found

- Do not use `from __future__ import annotations` in eager mode: string-only dim annotations are not closure cells and raise `NameError`.
- `T.reduce_sum` takes a single dim (no tuple); flatten fragments.
- HIP requires a **ROCm** torch build; CUDA torch dlpacks as the wrong device type.
- Clear `~/.tilelang` after swapping torch variants (JIT cache can serve stale host libs).
- Avoid rocBLAS (rocm6.4 wheel) as a skinny-shape baseline on gfx1100 (segfaults/Tensile-throws on `mv`/`matmul`).
- `Tensor.view(torch.uint32)` + dlpack provides zero-copy dual views (uint8 scalar and uint32 vector) of one packed buffer.
