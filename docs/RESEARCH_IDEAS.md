# Research Ideas for Agave DS V4 Flash Maximum Performance

**Status**: proposals unless marked **SHIPPED** with a canonical path; nothing ships until `docs/TODO.md` says so. Expected gains are paper or author estimates unless marked measured.
**Last reviewed**: 2026-10-01 (item F, DSpark, marked SHIPPED as `--spec-mode dspark` / `dsparkTrimDraft` in `src/spec/spec_decode.zig`; all other items remain proposals).

## Priority 1: IMPLEMENT NOW

### A. Pre-packed AMX SGEMM for Attention (arXiv 2606.25426)
**Paper:** "Exceeding Accelerate at LLM Prefill GEMM on M1 AMX"
**Key finding:** Custom AMX SGEMM beats Apple Accelerate by 1.58-2.04x.
- Load-time weight pre-packing amortizes packing cost; Accelerate re-packs every call (~40% overhead).
- Fine multi-thread panels (N_c=64) engage both AMX blocks; Accelerate leaves the E-cluster AMX block idle (2× wasted hardware).
- M4 uses SME, not AMX; referenced MpGEMM showed 1.23× on M4 Pro. End-to-end: 1.44× in llama.cpp (128-token prefill).
**Agave application:** Pre-pack Q8_0 attention weights to F32 at load (~15GB non-expert; stable every token under SSD streaming) and run Accelerate SGEMM for attention GEMVs. Expected: ~30% per-forward speedup (1.0 → 1.3 baseline, 1.5 → 2.0 prose).

### B. SP-MoE Expert Prediction During Drafting (arXiv 2510.10302)
**Paper:** "SP-MoE: Speculative Decoding and Prefetching for MoE Inference"
**Key finding:** Predict target experts from draft attention output (cross-model predictor: draft attention → target gating, 88.94% top-1 accuracy) and async-prefetch during drafting's idle I/O window via a worker thread with an async CUDA stream. Cutoff-layer policy avoids over-prefetching (U-shaped perf vs cutoff depth). 1.07-3.5× TPOT speedup across models.
**Agave application:** After a suffix match, run target gate GEMV on the matched text's hidden state to get routing, then pre-madvise predicted experts for all draft positions (9+ positions at once vs 1 currently). Expected: ~50% lower verification SSD wait time.

### C. PreScope Layer-Aware Expert Prediction (arXiv 2509.23638)
**Paper:** "PreScope: Unleashing Prefetching for MoE Inference"
**Key finding:** Layer-group-aware predictor (LLaPor) reaches 94% accuracy by exploiting distinct expert activation patterns per layer group (input/middle/output), beating LRU. Adds global cross-layer prefetch gain/loss scheduling and fine-grained async I/O with triple CUDA streams. Up to 141% throughput gain over baselines.
**Agave application:** Replace LRU expert cache with offline-trained per-layer-group predictors (calibration data), cross-layer prefetch scheduling, and triple-stream async madvise for gate/up/down concurrently. Expected: cache hit rate 73% → 90%+ (fewer SSD reads).

## Priority 2: INVESTIGATE

### D. xHC: Expanded Hyper-Connections (arXiv 2607.14530)
**Paper:** "xHC: Expanded Hyper-Connections"
DS V4 uses HC with N=4 streams; xHC scales to N=16 with sparse updates. Architectural change (not directly applicable to inference), useful only to inform HC understanding.

### E. Cross-Model KV Cache Transfer (arXiv 2608.03893)
**Paper:** "Cross-Model KV Cache Transfer in LLM Families"
Ridge mapper transfers KV cache across model sizes (main model KV → MTP KV space). Blocked: needs clean wkv weights for ridge computation.

### F. DSpark Paper (arXiv 2607.05147)
**Paper:** "DSpark: Confidence-Scheduled Speculative Decoding"
Semi-autoregressive generation with Markov head and confidence-scheduled verification length trimming. **SHIPPED** (not a proposal): `--spec-mode dspark` (`dsparkTrimDraft` in `src/spec/spec_decode.zig`), tracked as Working in `docs/TODO.md`.

### G. FlashMemory-DeepSeek-V4 (arXiv 2606.09079)
**Paper:** "Lightning Index Ultra-Long Context via Lookahead Sparse Attention"
Lookahead sparse attention cuts attention compute on long sequences. Not critical at 512-token context; useful for scaling.

## Priority 3: FUTURE

### H. Custom SME Kernel for M4 Pro
MpGEMM showed 1.23× over Accelerate on M4 Pro. Custom SME microkernels for MXFP4 dequant + GEMM require reverse-engineering M4 SME instruction encoding (~1000 lines, high effort) for a potential 2× compute speedup.

### I. Batched Verification with GEMM
Verify multiple draft tokens in one forward pass. Blocked for quantized weights (CPU GEMM = N×GEMV); viable with idea A (pre-packed F32 weights + AMX SGEMM → batched verify).

## From Colibri (github.com/JustVugg/colibri)

### J. CFSE Nibble Entropy Compression (Priority: HIGH)
INT4 weights have measured entropy H=2.924 bits/weight (vs 4 bits stored); order-0 rANS on nibbles yields 1.37× compression (155GB MXFP4 → ~113GB, 42GB fewer SSD reads/pass) at ~1 cycle/nibble decompression (negligible vs SSD latency). "No context model can do better, it's a theorem" (white nibble statistics). ~200 lines pure C in fse_coli.h, no dependencies.

### K. pread + O_DIRECT Expert Loading (Priority: HIGH)
Bypass the OS page cache for expert weights (direct SSD → RAM, no page cache pollution; eliminates Metal mmap page fault issue). Colibri measured 6.2 → 4.9 s/token on the same hardware (21% faster). Requires O_DIRECT, aligned buffers, and pread; ~100 lines replacing mmap in expert dispatch.

### L. Batch Expert Union for Verification (Priority: MEDIUM)
Colibri's v4_moe_batch_union routes all tokens, loads the union of needed experts once, and processes all tokens needing each expert. Combines with MoE-Spec (union of top-4 experts across batch). ~200 lines in ffnLayer.

### M. Route Trace for Learned Expert Placement (Priority: LOW)
.coli_usage persists expert activation frequencies across sessions to build a routing histogram: pin hot experts in RAM, keep cold experts on SSD, replacing LRU.
