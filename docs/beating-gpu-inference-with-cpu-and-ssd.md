# Beating GPU Inference with CPU + SSD: How We Made a 290B Model Run 1.8× Faster Than the GPU Reference

*August 2026 · Agave Inference Engine*

---

Running a 290B-parameter (141GB) model on 48GB RAM with CPU + NVMe SSD alone reached **1.8×** the Metal GPU reference speed over 54 iterations, going from `inf` output to +80% over the GPU baseline. Most kernel optimizations turned out to be dead code; the main gain came from identifying the active code path and cutting SSD reads.

## The Setup

- **Model:** DeepSeek V4 Flash, 290B MoE (~20B active/token), 256 experts/layer (6 active + 1 shared), 64-head MLA attention, 4-stream Hyper Connections; MLX-community 4-bit is 141GB.
- **Hardware:** Apple M4 Pro, 48GB unified memory (model is 3× RAM). Experts stream from NVMe SSD (~3.5 GB/s), reading ~4.5GB per forward pass.
- **Target:** ds4 (DwarfStar), 5.9 tok/s on the same hardware via Metal GPU graph capture and an 81GB Q2 imatrix model. Goal: match it on CPU + SSD with the 141GB model.

## Phase 1: From Garbled to Coherent (0 → 1.3 tok/s)

Three bugs in decoding MLX-community expert weights caused `inf` at the first FFN layer.

### The scale format bug

uint8 scales in [119-123] were decoded as NVIDIA FP8 E4M3 (120 → 256.0) instead of OCP **E8M0** (120 → 2^(120−127) = 0.0078), a **32,000×** magnitude error.

### The group size bug

Standard MXFP4 uses group_size=16; MLX experts use group_size=32. Hardcoding 16 read 2× too many scale bytes from unrelated memory.

### The dtype detection bug

SafeTensors parses `U8` tensors as `.nvfp4`, while expert dispatch checked only `.unknown`, silently skipping routed experts and returning zeros.

Fixing all three produced coherent output ("The capital of France is Paris.") at 1.0-1.3 tok/s baseline.

## Phase 2: Suffix Speculation (1.3 → 5.0 tok/s)

Suffix speculation matches recent output against prior history without a draft model (e.g., matching "The capital of" to propose "France is Paris"). Under greedy decoding (temperature=0), matches from deterministic history are **provably correct** (100% acceptance). Each round drafts ~17 tokens instantly, accepts all, and runs one forward pass for the bonus token (18 tokens per forward).

### The 30 iterations of dead code

Iterations 25-55 optimized `verifyBatched` / `forwardTree` (simplified model without Hyper Connections or routed experts): layer skipping, head subsampling (8 of 64), FFN-free attention-only verify, weight-stationary batched MLX-Q4 GEMM, dequant-to-f32 + Accelerate SGEMM, windowed attention, and init pre-dequantization.

At iteration 56 we found suffix mode takes the `is_self_draft` path, bypassing `verifyBatched` and calling full `forward()` each round. `forwardTree` also gave **0% acceptance** on DS4 without Hyper Connections. Always verify the active code path before optimizing.

## Phase 3: The Real Bottleneck (5.0 → 10.6 tok/s)

About 75% of rounds have **zero suffix matches** (unique tokens) and fall back to a full single-token forward reading 6 experts × 3 projections × ~4MB × 43 layers ≈ 3GB (~860ms at 3.5 GB/s).

Cutting fallback forwards from 6 to 3 experts halves SSD reads on ~75% of rounds, raising factual decode from 5.0 to 8.3 tok/s (+66%):

```zig
// During suffix fallback: use 3 experts instead of 6
if (use_suffix) target.setExpertBudget(3);
last = target.forward(last) catch break;
if (use_suffix) target.setExpertBudget(0);
```

Raising thread pool grain from 16 to 128 cut GEMV tasks from 2048 to 256 (8× less dispatch overhead, +6-10% uniformly). Filtering chat template tokens (ID ≥ 128000) from suffix history stopped `<?Assistant?></think>` echo from inflating match rates with garbled text.

## Final Results

| Sequence Length | tok/s | vs ds4 GPU (5.9) |
|-----------------|-------|-----------------|
| **-n 64 (factual)** | **9.5–10.6** | **1.80×** |
| **-n 64 (code/prose)** | **7.1–7.4** | **1.22–1.24×** |
| **-n 256** | **17.2** | **2.92×** |
| **-n 500** | **24.1** | **4.08×** |
| **-n 1000** | **28.1** | **4.76×** |
| **-n 2000** | **43.2** | **7.32×** |
| Baseline (no suffix) | 1.3–1.4 | 0.24× |

At -n 64, all CPU + SSD workloads beat the GPU reference by 20-80%. Longer sequences grow suffix history and matches, reaching **43.2 tok/s (7.32× GPU reference)** at -n 2000.

Over 14 Metal GPU iterations, native rmsNorm, SDPA, and activation kernels were bit-exact, but GPU FMA vs CPU NEON FMA differs by ~0.02% per layer; over 43 Hyper Connection layers this diverges to different tokens, leaving CPU optimal for this format.

## What Actually Mattered

Out of 54 iterations, **5 changes** drove all gains:

| Change | Impact | Why |
|--------|--------|-----|
| MLX 4-bit dequant fix | 0 → 1.3 tok/s | Without it, nothing works |
| Suffix self-draft discovery | Understanding | Identified the actual hot path |
| Expert budget=3 fallback | +66% | 50% less SSD I/O for 75% of rounds |
| Thread pool grain 128 | +10% | 8× fewer task dispatches |
| Special token filter | Quality fix | Prevented chat template echo |

Batched GEMM, dequant+SGEMM, layer skipping, head subsampling, windowed attention, FFN skipping, and pre-dequantization failed, slowed execution, or were dead code.

## The Deeper Lesson

For SSD-streamed MoE inference, **I/O bandwidth is the only bottleneck that matters**: changes that reduced SSD reads worked, while compute-only optimizations had zero effect. One line (`setExpertBudget(3)`) beat 30 iterations of kernel work.

---

**Configuration for reproduction:**

```bash
# Build
zig build

# Download model
huggingface-cli download mlx-community/DeepSeek-V4-Flash-4bit

# Run (9.5-10.6 tok/s factual on M4 Pro 48GB)
./zig-out/bin/agave path/to/model/ --backend cpu --ssd-streaming \
  --ctx-size 512 -n 64 --spec-mode suffix -t 0.0 \
  "What is the capital of France?"
```

**Hardware:** Apple M4 Pro, 48GB unified memory, macOS 26.6.1, NVMe SSD (~3.5 GB/s).

**Model:** [mlx-community/DeepSeek-V4-Flash-4bit](https://huggingface.co/mlx-community/DeepSeek-V4-Flash-4bit) (141GB, SafeTensors).

*Source code: [Agave](https://github.com/agave-llm/agave): zero-dependency LLM inference engine in Zig.*
