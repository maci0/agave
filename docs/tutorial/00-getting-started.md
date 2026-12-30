# Chapter 0: Getting Started

**Time:** ~15 min

> After this chapter you can explain the path from a model file on disk to sampled text tokens.

This chapter traces the full inference pipeline once (what happens and why) as a map for later deep dives. No neural-network background is required yet.

## 1. The Model Artifact on Disk

A trained model ships as one of two **artifacts** (the file or directory Agave loads):

- A single **GGUF** file (llama.cpp binary format): tensors (weight matrices) and metadata (architecture name, tokenizer vocabulary, hyperparameters) in one file, laid out for **memory-mapping** (`mmap`: the OS maps file bytes directly into process address space rather than copying to a heap buffer), avoiding 30 GB of upfront read time on a 30 GB model.
- A **directory** of **SafeTensors** shards plus `config.json` (HuggingFace/PyTorch format): `.safetensors` files split the weights and JSON carries the metadata.

Agave inspects the path: directories load as SafeTensors; single files open as GGUF and verify magic bytes. Both sit behind one internal `Format` interface for tokenizer loading, weight lookup, and metadata queries. They differ on tensor naming, dimension order, and numeric conventions (Chapter 14); getting those wrong produces bad output rather than a crash.

Download directly from Hugging Face Hub with `pull` (picks files by quantization preference):

```bash
agave pull unsloth/Qwen3.5-0.8B-GGUF
agave pull unsloth/Qwen3.5-0.8B-GGUF --quant Q4_K_M
agave pull unsloth/Qwen3.5-0.8B-GGUF --list    # list available files without downloading
```

Download implementation: [`src/pull.zig`](../../src/pull.zig).

## 2. Architecture Detection and Weight Load

Agave reads the metadata architecture string (`general.architecture` in GGUF, `model_type` in SafeTensors) and matches compiled-in models: Gemma4, DiffusionGemma, Qwen 3.5, Qwen4-Exp (GGUF `qwen4exp`, SafeTensors `qwen4_exp`), DeepSeek V4, Llama 4, or the DFlash2 drafter. An unrecognized string fails immediately; a *misidentified* one (overlapping metadata family) still builds and runs against the wrong tensor layout.

Agave then selects a compute **backend** (CPU, Metal, CUDA, Vulkan, ROCm, or WebGPU; Chapter 8) and loads weights into its buffers. Quantized weights (e.g., Q4_0, BF16; Chapter 4) stay compressed rather than expanding to float32: GEMV (matrix-**v**ector multiply, decode) and GEMM (matrix-**m**atrix multiply, prefill) kernels dequantize blocks on the fly, keeping RAM/VRAM close to on-disk size. On **UMA** hardware (CPU and GPU share physical RAM; Chapters 8, 11), the `mmap`'d region registers directly with the backend so the GPU reads weights without copying.

## 3. Tokenization of the Prompt

Models consume integer **token IDs**, not text. Agave applies the architecture's **chat template** (role markers such as system/user turns; Chapter 15) and runs the tokenizer (BPE or SentencePiece; Chapter 1). This is a fast, CPU-side string-to-integers pass run once per prompt before model compute.

## 4. Prefill vs. Decode

Generation has two phases sharing the same layer forward pass but with different shapes and bottlenecks:

- **Prefill** runs all prompt token IDs in one batched pass, computing attention and FFN for every position and populating the **KV cache** (per-layer stored Key/Value vectors; Chapter 5). Prefill is **compute-bound**, dominated by parallelizable GEMMs.
- **Decode** loops token by token, running `forward()` on only the most recently produced token and attending against the KV cache so earlier tokens are never reprocessed. Decode is **memory-bandwidth-bound**, dominated by GEMVs limited by weight reads rather than arithmetic.

This split exists because generation is **autoregressive**: each output token feeds the next step, so unknown future tokens cannot be batched like the prompt. Prefill and decode throughput are therefore reported separately.

## 5. Sampling and Detokenization

Each `forward()` ends with a **vocabulary projection** multiplying the final hidden state into **logits** (one raw, unnormalized score per vocabulary entry). Next-token selection is either:

- **Greedy**: highest-scoring logit (**argmax**), or
- **Sampled**: filter/scale logits (temperature, top-k, top-p, etc.) into a probability distribution and draw from it (Chapter 7).

GPU backends write logits asynchronously, so the CPU must **synchronize** (block until GPU writes are visible) before argmax or sampling (see Gotchas). Each chosen ID is appended and checked against end-of-sequence markers; on stop (EOS or max-token limit), all generated IDs are **detokenized** back to text in one pass.

## 6. Timings and Tokens as Pipeline Artifacts

Output such as `5 tok, 10.4 tok/s, prefill 200ms, gen 480ms` reflects the two phases directly:

- **Prefill time**: scales with prompt length; measures GEMM throughput across the prompt.
- **Decode time / tok/s**: measures per-step GEMV throughput; memory-bound, roughly weight size divided by memory bandwidth.
- **Time-to-first-token (TTFT)**: effectively prefill time, the delay before the first generated token appears.

Separate timings isolate bottlenecks: slow prefill on long prompts points to compute throughput and batching (Chapters 9, 13); slow decode points to memory bandwidth, quantization, and kernel efficiency (Chapters 4, 8, 11).

## 7. Where the Rest of This Tutorial Fits

Chapters 1–8 cover the pipeline stages in order: tokenization and embeddings (Ch 1), transformer layers (Ch 2), feed-forward blocks (Ch 3), quantized weights (Ch 4), KV cache layout (Ch 5), state-space alternatives to attention (Ch 6), sampling (Ch 7), and backend dispatch (Ch 8). Chapters 9+ cover performance (SIMD, Metal internals, parallelism, fusion), model mechanics (formats, chat templates, recipes, speculative decoding, diffusion), and surrounding systems (Ch 21 LoRA, Ch 22 distributed inference, Ch 23 HTTP server).

### Code Flow

```mermaid
flowchart TD
  classDef setup fill:#e2e5e8,stroke:#5f7480,color:#25333a
  classDef sync fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
  classDef danger fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
  classDef success fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18

  Open["open artifact\ndetect GGUF vs SafeTensors"]:::setup --> Construct["detect architecture\nload weights into backend buffers"]:::setup
  Construct --> Tok["tokenize prompt"]:::sync
  Tok --> Prefill["prefill(ids)\nbatched forward, fills KV cache"]:::sync

  subgraph DecodeLoop["decode loop: one iteration per token"]
    direction TB
    Fwd["forward(last_id)"]:::sync
    Sync["sync\n(GPU logits must land before CPU reads them)"]:::danger
    Sample["sample or argmax logits"]:::sync
    Check{{"stop?\nEOS or max_tokens"}}
    Fwd --> Sync --> Sample --> Check
    Check -->|"no: append token"| Fwd
  end

  Prefill --> DecodeLoop
  Check -->|"yes"| Text["detokenize generated ids"]:::success
```

## Gotchas

- **Stale logits from missing sync.** GPU backends write vocabulary-projection logits asynchronously. Every model's `forward()` calls `be.sync()` right after the final GEMV and before `math_ops.argmax()` (see `self.be.sync()` before `argmax` in `src/models/qwen35.zig`). Skipping it reads stale buffer contents; on UMA (Unified Memory Architecture: CPU and GPU share physical RAM), the read silently returns garbage instead of faulting.
- **Format or architecture mismatch is silent, not a crash.** Unrecognized architecture strings fail immediately, but a *misdetected* architecture or mismatched tensor-naming convention (GGUF llama.cpp vs. SafeTensors HuggingFace) builds and runs with nonsensical output ("silent correctness failure" in Chapter 14). Check format and architecture detection first when output is garbage.

**In the code:** [`main` generation path](../../src/main.zig), [Model interface](../../src/models/model.zig)

```text
open artifact
detect format and architecture
load weights into backend buffers
ids = tokenize(prompt)
prefill(ids)                    # fill KV for the prompt
loop:
  logits = forward(last_id)
  be.sync()                       # called unconditionally; no-op on CPU, flushes pending work on GPU backends
  next = sample(logits)
  append next; break on stop
text = detokenize(generated_ids)
```

**Next:** [Chapter 1: Tokens and Text →](01-tokens-and-text.md) | **Product docs:** [README](../../README.md)

---

## Glossary

**artifact**: Model file or directory Agave loads: a single GGUF file, or a SafeTensors shard directory plus `config.json`.

**argmax**: Index of the highest-scoring logit; used for greedy (non-random) token selection.

**autoregressive**: Generation where each output token feeds back as input for the next step, producing one token at a time.

**backend**: Compute target executing kernels: CPU, Metal, CUDA, Vulkan, ROCm, or WebGPU.

**decode**: Token-by-token generation loop after prefill, running one `forward()` call per new token.

**detokenize**: Convert token IDs back into a text string.

**GGUF**: Single-file binary model format from llama.cpp, designed for `mmap` and quantized inference.

**KV cache**: Per-layer storage of past Key/Value vectors so decode attends to prior context without recomputing it.

**logits**: Raw, unnormalized vocabulary-projection scores, one per vocabulary token, before sampling.

**mmap (memory-mapped file)**: Mapping file bytes directly into process address space instead of copying into a heap buffer.

**prefill**: Batched forward pass over all prompt tokens that populates the KV cache before decode.

**quantized**: Compressed to a lower-precision format (e.g., Q4_0, BF16) to save memory; dequantized on the fly inside kernels.

**SafeTensors**: Multi-file HuggingFace/PyTorch model format paired with `config.json` for metadata.

**sync (synchronize)**: Blocking until a GPU backend completes pending work and its writes are visible to the CPU.

**TTFT (time to first token)**: Latency before the first generated token appears, dominated by prefill time.

**UMA (Unified Memory Architecture)**: Hardware where CPU and GPU share physical memory (e.g., Apple Silicon).
