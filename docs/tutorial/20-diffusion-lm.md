# Chapter 20: Diffusion Language Models

**Prerequisites:** [Chapter 2: The Transformer](02-the-transformer.md) (bidirectional vs. causal attention), [Chapter 5: Memory and Caching](05-memory-and-caching.md) (canvas attends against the prompt KV cache)

**Time:** ~14 min

> After this chapter you can explain block diffusion, canvas denoising, confidence-based acceptance, and how DiffusionGemma chains 256-token blocks.

## Overview

DiffusionGemma is Google's first public **diffusion language model (dLLM)**. Instead of generating tokens left to right one at a time, it generates 256-token blocks in parallel via iterative denoising, applying image diffusion to discrete text tokens.

## The Problem with Autoregression

Standard LLMs generate tokens sequentially: token N requires a full forward pass and cannot start until token N-1 finishes. Even with speculative decoding (tutorial 17), throughput is bounded by O(output_tokens) forward passes.

## Block Diffusion

DiffusionGemma breaks this dependency by generating 256 tokens at once:

### 1. Canvas Initialization

A 256-token **canvas** starts filled with random vocabulary tokens rather than a special [MASK] token (**uniform state diffusion**).

```text
canvas = [random_tok, random_tok, ..., random_tok]  // 256 positions
```

### 2. Bidirectional Attention

During denoising, the canvas uses **bidirectional attention**: every canvas position sees all other canvas positions, unlike causal attention (where position N only sees positions 1..N-1). This allows internal consistency: deciding position 50 is "Paris" informs position 1.

### 3. Confidence-Based Acceptance

Each forward pass produces logits for every canvas position:

```text
prob = softmax(logits)[argmax(logits)]  // confidence of best token
if prob >= threshold:
    accept token (lock it)
else:
    replace with new random token (re-noise)
```

**Implementation:** [`src/main.zig`](../../src/main.zig) (`generateDiffusion`, per-position confidence check against `--diffusion-confidence`)

Accepted tokens become **anchors** for later steps. Re-noised positions receive fresh random tokens rather than the rejected guess, preventing early mistakes from biasing later passes.

### 4. Convergence

Denoising runs for up to `--diffusion-steps` iterations (default 16). Accepted tokens supply stronger context, raising confidence at neighboring positions until convergence.

### 5. Block Autoregressive Chaining

Once denoised, the 256-token canvas is committed to the KV cache and a new canvas starts conditioned on the prompt plus all prior blocks, enabling outputs past 256 tokens.

## Architecture Details

Built on the Gemma 4 26B A4B backbone:
- 30 layers: pattern of 5 sliding-window + 1 global attention (repeat 5×)
- 128 experts MoE with top-8 routing
- 2816 hidden dimension; dual attention: sliding-window heads (dim 256, 16/8 Q/KV) and global heads (dim 512, 16/8 Q/KV)
- BF16 SafeTensors only (no GGUF yet)
- Tensor prefix: `model.decoder.layers.N.*`

Differences from standard Gemma 4:
- **Fused expert weights**: `experts.gate_up_proj` concatenates gate and up into one 2D tensor `[n_experts * 2*ff, hidden]`
- **Per-layer scalar**: `layer_scalar` applied to attention output
- **Canvas attention**: bidirectional within the 256-token canvas region (no causal mask)

## Agave Implementation

Agave implements DiffusionGemma in `src/models/diffusion_gemma.zig`:

### Two Forward Modes

- **Encoder (`forward()`)**: standard causal autoregressive pass over the prompt; writes to the KV cache.
- **Canvas denoiser (`forwardCanvas(canvas, logits_out)`)**: runs bidirectional attention over a 256-token canvas against the prompt KV cache and returns logits for all 256 positions. Canvas K/V is transient and not written to the KV cache.

### Canvas Attention Kernel

`scaledDotProductAttentionCanvas()` in `src/ops/attention.zig` runs four steps per canvas query token:
1. Score against all prompt KV-cache tokens (causal, all visible)
2. Score against all 256 canvas tokens (bidirectional, no causal mask)
3. Softmax over combined scores
4. Accumulate V from prompt cache and canvas V vectors

This mirrors VLM image token attention in Gemma 4: bidirectional within the block, causal over preceding prompt context.

### Denoising Loop (in `generateDiffusion()`)

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Prefill["model.prefill(prompt)\nencode prompt into KV cache"]:::setup
    NewCanvas["canvas = 256 random tokens\nlocked = [false] × 256"]:::setup
    Forward["forwardCanvas(canvas)\nbidirectional attention over canvas\n+ causal attention over prompt KV"]:::sync
    Accept["for each unlocked position:\nconfidence >= threshold? lock : re-noise"]:::migration
    AllLocked{"all 256\nlocked?"}
    NextStep{"step < max_steps?"}
    Emit["write canvas text to stdout\nmodel.prefill(canvas) → adds block to KV cache"]:::success
    EosCheck{"canvas contains\nEOS token?"}
    LenCheck{"total_generated\n>= max_tokens?"}
    Stop(["stop generation"]):::danger
    NextBlock["start next canvas block"]:::migration

    Prefill --> NewCanvas --> Forward --> Accept --> AllLocked
    AllLocked -- "no" --> NextStep
    NextStep -- "yes" --> Forward
    NextStep -- "no (max_steps reached)" --> Emit
    AllLocked -- "yes" --> Emit
    Emit --> EosCheck
    EosCheck -- "yes" --> Stop
    EosCheck -- "no" --> LenCheck
    LenCheck -- "yes" --> Stop
    LenCheck -- "no" --> NextBlock
    NextBlock --> NewCanvas
```

```text
1. Encode prompt (model.prefill)
2. For each canvas block:
   a. canvas = [random tokens]
   b. For step in 0..max_steps:
      i.  forwardCanvas(canvas) → logits[256 * vocab_size]
      ii. For each position: if confidence >= threshold, lock; else re-noise
      iii. If all locked: break
   c. Append canvas text to output
   d. model.prefill(canvas) → adds canvas to KV cache for next block
   e. Stop if canvas contains EOS, or total_generated >= max_tokens
```

**Implementation:** [`src/main.zig`](../../src/main.zig) (`generateDiffusion` via `Model.forwardCanvas`), [`src/models/model.zig`](../../src/models/model.zig) (vtable), [`src/models/diffusion_gemma.zig`](../../src/models/diffusion_gemma.zig) (`forwardCanvas`)

## Usage

```bash
# Basic usage (download BF16 weights first)
agave pull google/diffusiongemma-26B-A4B-it
agave diffusiongemma-26B-A4B-it/ "Explain quantum computing"

# Control denoising steps (more steps = higher quality, slower)
agave diffusiongemma-26B-A4B-it/ --diffusion-steps 48 "..."

# Stricter confidence threshold (harder to lock, more refinement)
agave diffusiongemma-26B-A4B-it/ --diffusion-confidence 0.8 "..."

# Smaller canvas for shorter outputs
agave diffusiongemma-26B-A4B-it/ --diffusion-canvas 128 "..."
```

## Performance Characteristics

Theoretical advantage:
- 256 tokens per denoising step vs. 1 per autoregressive step
- Typical convergence in 12-16 steps (12-16 `forwardCanvas` passes) vs. 256 autoregressive passes

Reported throughput: ~1,288 tokens/sec on H200 (FP8), ~6× autoregressive baseline.

Agave's v1 implementation runs canvas attention serially (one token at a time through the layer loop); a batched prefill path dispatching all 256 canvas tokens at once would approach the theoretical speedup.

## Comparison: Diffusion vs Autoregressive vs Speculative

| Method | Passes per 256 tokens | Causal? | Self-correction? |
|--------|----------------------|---------|-----------------|
| Autoregressive | 256 | Yes | No |
| Speculative (DDTree) | ~64 (4× acceptance) | Yes | No |
| Block diffusion | 12-48 | No | Yes |
| Diffusion + MTP | TBD | Partial | Yes |

Self-correction is unique to diffusion: re-noising lets the model revise an early token if later context contradicts it, whereas autoregressive models commit to each token irrevocably.

## Gotchas

- **`--max-tokens` rounds up to whole canvas blocks.** Unlike AR mode, `generateDiffusion()` computes `max_blocks = ceil(max_tokens / canvas_len)`, so `--max-tokens 50` with the default 256-token canvas still runs one full block and can emit up to 256 tokens before the length check fires. Shrink `--diffusion-canvas` to cap length precisely.
- **The full canvas prints before the EOS check.** Each block writes all locked tokens to stdout, then checks for EOS to decide whether to run another block. If EOS lands at position 50 of a 256-token canvas, positions 51-255 still print before generation stops.
- **Shrinking the canvas is a granularity knob, not a free speedup.** Bidirectional attention means `forwardCanvas()` cost scales with canvas size regardless of useful length, and a smaller canvas requires more blocks (more `model.prefill()` calls) for the same output.

**In the code:** [src/models/diffusion_gemma.zig](../../src/models/diffusion_gemma.zig) (canvas forward, block diffusion), [src/ops/attention.zig](../../src/ops/attention.zig) (`scaledDotProductAttentionCanvas`), [src/main.zig](../../src/main.zig) (`generateDiffusion`)

**Next:** [Chapter 21: LoRA Adapters →](21-lora.md) | **Back:** [Chapter 19: PFlash and Block Sparse Attention ←](19-pflash-and-block-sparse.md)

---

## Glossary

**anchor token**, Accepted (locked) canvas token providing stable context for remaining positions.

**bidirectional attention**, Attention where each canvas position sees all other canvas positions (no causal mask).

**block autoregressive chaining**, Committing a denoised canvas to the KV cache and starting a new canvas conditioned on all prior context.

**canvas**, Fixed-size token buffer (default 256) initialized with random vocabulary tokens and iteratively denoised.

**confidence-based acceptance**, Locking a canvas position when its top token's softmax probability meets or exceeds the threshold.

**dLLM (diffusion language model)**, Model generating text by iteratively denoising random tokens in parallel rather than autoregressively.

**denoising step**, One canvas forward pass followed by per-position accept or re-noise decisions.

**diffusion-canvas**, CLI flag setting canvas size (default 256 tokens).

**diffusion-confidence**, CLI flag setting the probability threshold to lock a canvas position.

**diffusion-steps**, CLI flag setting max denoising iterations per canvas block (default 16).

**re-noising**, Replacing a rejected canvas token with a fresh random token.

**self-correction**, Revising an early token via re-noising when it conflicts with later context.

**uniform state diffusion**, Initializing canvas positions with arbitrary vocabulary tokens instead of a special [MASK] token.

**VLM (Vision Language Model)**, Model combining vision encoding and language generation for image understanding.
