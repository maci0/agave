# Supported Models

Download models directly from Hugging Face Hub:

```bash
agave pull unsloth/Qwen3.5-0.8B-GGUF --quant Q4_K_M  # download specific quant
agave pull google/gemma-4-4b-it-gguf --list          # list available files
```

## Overview

| Model | Arch ID | Attention | FFN | Special |
|-------|---------|-----------|-----|---------|
| **Qwen 3.5/3.6/3.8** | `qwen35` | GQA (every 4th layer) | SiLU + SwiGLU | DeltaNet SSM hybrid, MoE (3.5-35B, 3.6-35B, Nex-N2-Pro 512-expert), dense 3.8-27B, MTP heads, attn_output_gate, 3.8 native vision |
| **Qwen 3.8 Flash-Next GGUF** | `qwen4exp` | QSA GQA every 4th layer (indexer top-k) | SiLU SwiGLU MoE | llama.cpp GGUF; 125B MoE (512 experts, top-10 + shared), 4-stream HC, GDN sigmoid output gate, n-gram PLE (mmap, no GPU upload) |
| **Gemma 4** | `gemma4` | GQA + QK norm + post-norms | GELU + SwiGLU | MoE (top-8) or dense, PLE (E2B/E4B), vision (SigLIP-2), Q4_K/Q5_K/Q6_K GEMM |
| **DiffusionGemma** | `diffusion_gemma` | GQA + bidirectional canvas | SiLU + SwiGLU | Block diffusion: 256-token canvas, 128 MoE experts top-8, BF16 SafeTensors only |
| **DeepSeek V4 Flash** | `deepseek4` | MLA (K=V compressed) | SiLU + SwiGLU | 4-stream HC, CSA/HCA compressors, LID, hash+sqrt_softplus routing, 256 experts top-6, output LoRA |
| **Qwen4-Exp** | `qwen4_exp` | Gated DeltaNet + full attention (runs the `qwen35` implementation) | SiLU + SwiGLU | 512 experts top-10, NVFP4. PLE ngram, HC and the QSA indexer are **not** implemented on this path |
| **Llama 4** | `llama4` | iRoPE (local+global, chunked) | SiLU + SwiGLU | MoE (top-1) + shared expert, temperature scaling, 10M context |

## Speculative Decoding Support

| Model | DDTree | Self-Spec | EAGLE/EAGLE-3 | MTP | N-gram | Suffix | Lookahead | PFlash | DSpark | Notes |
|-------|--------|-----------|---------------|-----|--------|--------|-----------|--------|--------|-------|
| Gemma 4 | ❌ | ✅ | ❌/✅ | ❌ | ✅ | ✅ | ✅ | ✅ | ✅ | KV export/import for cross-instance sharing |
| Qwen 3.5 | ❌ | ✅ | ✅/❌ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | SSM state save/restore for rollback |
| Qwen 3.8 Flash-Next | ❌ | ❌ | ❌/❌ | ❌ | ✅ | ✅ | ✅ | ✅ | ✅ | GGUF `qwen4exp`: no MTP/megakernel; auto `--mmap`; IQ expert GEMV native on Metal, CPU elsewhere |
| DeepSeek V4 | ⚠️ causal `forwardTree` | ✅ `setLayerSkip` | ❌/❌ | ✅ `--mtp-model` | ✅ | ✅ | ✅ | ✅ | ✅ | `forwardTree` ignores ancestor masks (no HC); dedicated MTP weights (`ds4_mtp.zig`) |
| Llama 4 | ❌ | ✅ | ✅/❌ | ❌ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| Qwen4-Exp | ❌ | ✅ | ✅/❌ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | Runs the `qwen35` implementation |
| DiffusionGemma | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | Block diffusion (not autoregressive) |

All autoregressive models support standard draft-verify, n-gram, suffix, lookahead, PFlash, and DSpark. Ancestor-masked DDTree (`be.sdpaTree`) is unimplemented (Gemma 3, its only user, was removed). DeepSeek V4 `forwardTree`/`treeLogits` uses standard causal attention (ancestor mask unused). EAGLE-3 requires `hidden_pre_norm` (Gemma 4, DiffusionGemma); MTP requires dedicated MTP weights.

**DFlash2** (`arch` `dflash2`, `-Denable-dflash2`) is a block-diffusion *drafter*, not a chat model: load with `--draft-model` and `--spec-mode dflash2` (alias `dflash`). Has no embeddings or LM head; binds both from target at runtime (`src/models/dflash2.zig`).

## Model Parameters

| Model | n_embd | n_heads | n_kv_heads | head_dim | ff_dim | n_layers | theta | rope_dim |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Qwen3.5 0.8B | 1536 | 16 | 4 | 128 | 4096 | 64 | 10M | 64 |
| Qwen3.8 27B | 5120 | 24 | 4 | 256 | 17408 | 64 | 10M | 64 |
| Qwen3.6 35B-A3B | 2048 | 16 | 2 | 256 | 512 (MoE×256) | 40 | 10M | 64 |
| Qwen3.8 Flash-Next | 2560 | 24 | 2 | 256 | 640 (MoE×512, top-10) | 48 | 10M | 64 |
| Gemma4 E2B | 2304 | 8 | 4 | 256 | 9216 | 35 | 10K | 256 |
| Gemma4 E4B | 2816 | 16 | 8 | 256 | 11264 | 42 | 10K | 256 |
| Gemma4 12B | 2304 | 8 | 8/1 (sl/gl) | 256/512 (sl/gl) | 9216 | 48 | 10K | 256/128 (sl/gl) |
| Gemma4 26B-A4B | 2816 | 16 | 8/2 (sl/gl) | 256/512 (sl/gl) | 2816 + 704/expert (MoE) | 30 | 10K/1M (sl/gl) | 256/128 (sl/gl) |
| DeepSeek V4 Flash | 4096 | 64 | 1 (MLA) | 512 (kv_lora=512 + rope=64) | 2048 (MoE, 256 experts top-6 + 1 shared) | 43 | 10K | 64 |
| Llama 4 Scout | 5120 | 40 | 8 | 128 | 14336 (MoE top-1 + shared) | 48 | 500K | 128 |

## Model-Specific Details

**Qwen 3.5/3.6/3.8**: Hybrid DeltaNet SSM + full attention (every 4th layer). DeltaNet runs causal conv1d → delta-rule recurrence with learned decay (alpha) and update strength (beta). Full-attention Q-gate is `attn * sigmoid(gate)` (HuggingFace `Qwen3_5Attention`); config `output_gate_type: "swish"` is DeltaNet RMSNormGated z-activation (SiLU), not the full-attention gate. HF RMSNorm is `(1+w)*rms(x)`; GGUF converters and MLX `sanitize()` pre-bake +1 (detected via conv1d `[C,K,1]`), so do not re-bake on those checkpoints. Qwen 3.6-35B-A3B: 40 layers, 256 experts (top-8 + shared), hidden 2048. **Qwen 3.8-27B** (`Qwen/Qwen3.8-27B`): dense (no MoE), hidden 5120, 24 Q / 4 KV heads, head_dim 256 (not n_embd/n_head), rope_dim 64, FFN 17408, 48 V / 16 K DeltaNet heads (`ssm_d_inner=6144`, conv channels 10240). Chat EOS is top-level `eos_token_id[0]` (`<|im_end|>` = 248046); `text_config.eos_token_id` is pad/EOT and must not overwrite it. MTP lives in `mtp.*` (SafeTensors: `mtp.fc`, `mtp.layers.0`, `mtp.norm`) or `blk.{n_layers}.*` (GGUF). Native vision lives in the same checkpoint (`model.visual.*` / `vision_tower.*`, ViT depth 27, hidden 1152, patch 16, spatial merge 2, Conv3d temporal_patch_size 2, image_size 768). K/Q grouping is HF/llama.cpp `repeat_interleave` (`kh = h * n_k / n_v`), not modulo. **nex-agi/Nex-N2-Pro** (`qwen35moe`): 60 layers (3 DeltaNet + 1 full_attention × 15), 512 experts (top-10), hidden 4096, `attn_output_gate`, MTP head; expert count auto-detected from weight dims. Formats: GGUF (Q4_K_M, Q8_0), SafeTensors (BF16, MLX-4bit). Supports `--megakernel` (fused FFN SiLU, true megakernel Q8/Q4K on Metal+CUDA).

**Qwen 3.8 Flash-Next GGUF** (`qwen4exp`): distinct from `qwen35` and SafeTensors `qwen4_exp` (llama.cpp split GGUF arch string). 48 layers, hidden 2560, 4-stream hyper-connections (rank 320), GDN with sigmoid output gate (not SiLU) on non-QSA layers, QSA every 4th layer (24Q/2KV, head_dim 256, indexer 4Q/1K top-k 2048), n-gram PLE on layer 1 (3-gram, 8 heads/ngram, head_dim 160, dilated conv), MoE 512 experts (top-10 + sigmoid-gated shared, ff=640). Because `per_layer_token_embd.weight` is tens of GB, Agave auto-enables `--mmap`, marks it `MADV_RANDOM`, and gathers rows on CPU (iq4_nl). Metal runs IQ2/IQ3/IQ1 GEMV and expert GEMV natively; other GPU backends keep IQ expert GEMV on the dedicated CpuBackend. No megakernel, vision, or MTP in v1. Qwen 3.5 chat template; fallback EOS 248046. Qwen4 (for example Qwen4-35B-A3B: 40 layers, hidden 2048, 256 experts top-8) shares the arch string and is told apart by `tokenizer.ggml.pre` = `qwen4` (Qwen4 chat template, banner "Qwen4").

**Qwen4-Exp Flash-Next** (`qwen4_exp`, `Qwen/Qwen3.8-Flash-Next`): SafeTensors `model_type qwen4_exp` running on `src/models/qwen35.zig` (reuses DeltaNet, full-attention, and MoE FFN via `gguf_hf_meta_map` in `src/format/safetensors.zig`; `-Denable-qwen4-exp` requires `-Denable-qwen35`). Checkpoint: 48 layers, hidden 2560, 24/2 heads, head_dim 256 (irregular: 256*24=6144≠2560, so head_dim must come from metadata, never `n_embd/n_head`), 512 experts top-10 (640) + shared (640). NVFP4 uses `modelopt` group 16 (`weight_packed/weight_scale/weight_global_scale`) via `fuseNvfp4Experts`; attention/BF16 stays in ignore-list. Qwen3.5 chat template (`im_start`/`im_end`, eos 248046). Ignored by forward pass (weights/config present, unimplemented here): PLE ngram table (20M vocab, 128 shards `model-plefp8-*.safetensors`, FP8 E4M3), Gated Residual hyper-connections (4×320), QSA sparse indexer, and MTP-1. Use split-GGUF `qwen4exp` above for PLE and hyper-connections.

**Gemma 4**: E2B, E4B, and 12B are dense; 26B-A4B uses MoE (128 experts, top-8 softmax) + dense FFN (26B MoE expert stride uses `dims[1] * dims[2]`, not `dims[0] * dims[1]`, for 3D expert tensors). All use dual attention (sliding-window + global), PLE (Per-Layer Embeddings), shared KV cache for trailing layers, channel-based chat template, SigLIP-2 vision, and `--megakernel` (fused FFN GELU for dense+MoE, true megakernel Q4K/Q8 on Metal+CUDA). 12B has 48 layers with a global layer every 6th layer starting at 5 (layers 5, 11, 17, and so on), sliding window 4096, max context 128K, and a per-layer `head_count_kv` array (unlike 26B's scalar `attention.head_count_kv`): SWA uses nkv=8, head_dim=256; global uses nkv=1, head_dim=512 and omits V projection (tied K=V: copy K to V after `k_norm`, not before). Detect global head dim from `attention.key_length_global`, falling back to `attention.key_length`.

**DeepSeek V4 Flash 0731** (GGUF, `blk.N.*`): Modified MLA with tied K=V compressed head (no separate V projection) and 4-stream hyper connections (HC) using Sinkhorn-normalized mixing at layer boundaries. Routing: hash routing on layers 0–2, sqrt_softplus with learned bias on layers 3+. Output uses grouped LoRA (8 groups × 1024 rank) instead of a dense projection. All layers attend a 128-token raw sliding window; compressed layers also attend completed compressed groups and learned per-head sinks via CSA (ratio=4, 21 layers) and HCA (ratio=128, 20 layers) with per-ratio APE. Lightning Indexer (LID) scores compressed blocks via multi-head ReLU dot-product and selects top-k when block count > `index_topk`. Default KV is Q8_0; `--kv-type nvfp4_ds_mla` packs NoPE as NVFP4 and keeps 64-d RoPE in f16. **Metal**: 1 MSL kernel (`ds4.metal`: turbo SDPA hd=512); HC mixing and other passes use dedicated `CpuBackend` (for MLX-Q SafeTensors on Metal, bit-identical to `--backend cpu` at 10.7-21.2 tok/s with suffix speculation; GPU kernels activate on GGUF models with native GPU GEMV types). **CUDA**: GEMV/MLX-Q/MXFP4 and clamped SiLU run on CUDA. Multi-node: `--pp 2` ships 4-stream HC state; `--tp 2` is expert-parallel (`eid % 2`) with NCCL `allReduceAdd` (combine with `--transport nccl --spec-mode dspark`).

**DiffusionGemma** (SafeTensors BF16 only): 26B-A4B block-autoregressive discrete text diffusion on Gemma 4 26B backbone. Generates 256-token blocks via iterative *uniform state diffusion* (random vocab tokens instead of [MASK]): each step runs bidirectional attention across the canvas, scores confidence, and locks high-confidence tokens (up to 48 steps; typically converges in 12-16). Tensor prefix `model.decoder.layers.N.` with fused `experts.gate_up_proj`. Reported up to 4x faster than autoregressive on H200 at FP8. Flags: `--diffusion-steps`, `--diffusion-canvas`, `--diffusion-confidence`.

**Llama 4** (GGUF): iRoPE alternating local RoPE (chunked attention, 8K window) and global NoPE (temperature-scaled) every 4th layer (NoPE interval = 4, starting at layer 3: 3, 7, 11, and so on). Top-1 MoE routing + optional shared expert (some dense layers). Per-head QK RMSNorm after RoPE on local layers; batched prefill with chunked GEMM.

## Performance

Canonical numbers: [BENCHMARKS.md](BENCHMARKS.md). Snapshot below may lag re-benches.

### Apple M4 Pro (48 GB)

| Model | Quant | Backend | tok/s |
|-------|-------|---------|-------|
| Qwen3.5 0.8B | Q8_0 | Metal | 125† |
| Qwen3.5 0.8B | Q4_0 | Metal | 110 |
| Qwen3.5 9B | Q4_K_M | Metal | 7.2 |
| Qwen3.5 9B | MLX-4bit | Metal | 12.7 |
| Qwen3.5 9B | Q4_0 | Metal | 34.5 |
| Gemma4 E2B | Q4_K_M | Metal | 21.8 |
| Gemma4 E4B | Q4_K_M | Metal | 14.4 |
| Gemma4 26B-A4B | Q4_K_M | Metal | 4.2 |

### NVIDIA GB10 (Blackwell, UMA)

| Model | Quant | Backend | tok/s |
|-------|-------|---------|-------|
