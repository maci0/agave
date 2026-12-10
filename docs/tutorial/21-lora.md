# Chapter 21: LoRA Adapters

**Prerequisites:** [Chapter 4: Quantization](04-quantization.md), [Chapter 14: Format Conventions](14-format-conventions.md)

**Time:** ~12 min

> After this chapter you can explain how LoRA adapters merge into base weights at load time.

## 1. Why Adapters

Standard fine-tuning updates every weight tensor and saves a full copy of the model (tens of gigabytes past a few billion parameters). **LoRA** (Low-Rank Adaptation) freezes the base weights and trains a small correction on top.

For a target weight matrix `W` of shape `[n, k]`, LoRA adds `A` (`[rank, k]`) and `B` (`[n, rank]`), where `rank` (`r`, typically 8, 16, or 64) is far smaller than `n` and `k`. `B @ A` reconstructs an `[n, k]` delta using `rank * (n + k)` parameters instead of `n * k`, keeping adapters megabytes instead of gigabytes and swappable on the same frozen base model.

Agave does not train adapters. It loads GGUF adapters (produced by `llama.cpp`'s `convert_lora_to_gguf.py`) and merges them into base weights once at load time.

## 2. GGUF Adapter Layout

An adapter GGUF is a separate file with its own metadata and tensors:

- `adapter.type` (string): must be `"lora"` (Agave also checks `general.type`).
- `adapter.lora.alpha` (f32): scaling factor; defaults to `1.0` if absent.
- `blk.{i}.{name}.lora_a`: `[rank, in_features]`, the `A` matrix.
- `blk.{i}.{name}.lora_b`: `[out_features, rank]`, the paired `B` matrix.

Stripping `.lora_a` / `.lora_b` yields the **base suffix** (`blk.{i}.{name}`). Agave looks up that bare name in the base model first, then appends `.weight` (most base tensors carry `.weight`; a few, per Chapter 14, omit it).

## 3. Load-Time Merge

Agave scans adapter tensors ending in `.lora_a`, looks up the matching `.lora_b` and base tensor, and computes:

```text
scale = alpha / rank
merged[n, k] = dequant(base[n, k]) + scale * (lora_b[n, rank] @ lora_a[rank, k])
```

`dequant(base[n, k])` expands the base tensor to F32 regardless of its on-disk quantization (Q4_0, BF16, etc.) because the delta is dense F32 and no quantized-plus-dense addition kernel exists. The dense `lora_b @ lora_a` matmul (`[n, rank] × [rank, k] → [n, k]`) uses Accelerate's AMX-accelerated SGEMM on macOS with Metal enabled, and a scalar triple loop elsewhere, accumulating `merged += scale * (lora_b @ lora_a)` one tensor at a time. Merging runs once during model load (typically covering every layer's attention and FFN projections) and never during generation.

```mermaid
flowchart TD
  classDef setup fill:#e2e5e8,stroke:#5f7480,color:#25333a
  classDef sync fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
  classDef danger fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
  classDef success fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18

  Open["open adapter GGUF\ncheck adapter.type == 'lora'"]:::setup
  FindA["iterate tensors\nfind each *.lora_a"]:::sync
  PairB["look up matching *.lora_b\nsame base suffix"]:::sync
  RankCheck{{"lora_b present?\nrank_a == rank_b?\nrank, k, n > 0?"}}
  Skip["skip this pair\n(no error, no log)"]:::danger
  Locate["locate base tensor\nbare name, then name + '.weight'"]:::sync
  ShapeCheck{{"base dims match\nn and k?"}}
  DequantAB["dequant lora_a, lora_b → F32"]:::sync
  Dequant["dequant(base) → F32 buffer"]:::sync
  Merge["merged = base + (alpha/rank) · lora_b @ lora_a"]:::sync
  Install["install merged F32 buffer\ninto lora_overrides[base_name]"]:::success

  Open --> FindA --> PairB --> RankCheck
  RankCheck -->|"no"| Skip
  RankCheck -->|"yes"| Locate --> ShapeCheck
  ShapeCheck -->|"no"| Skip
  ShapeCheck -->|"yes"| DequantAB --> Dequant --> Merge --> Install
  Skip --> FindA
```

## 4. Override Map and Hot-Path Transparency

Merged F32 tensors go into `lora_overrides`, a hash map on `GGUFFile` keyed by canonical base tensor name; the original mmap'd bytes remain untouched on disk.

During layer construction, models resolve weights via `fmt.getTensor(name)` (Chapter 14). `getTensor()` checks `lora_overrides` first and returns a normal `TensorInfo` pointing at the merged F32 buffer on a hit, so model code never checks for adapters or sees `lora_overrides` directly. Because lookup happens at init rather than inside `forward()`, LoRA adds zero overhead to token generation.

## 5. Memory Limits

That transparency costs RAM: each adapted tensor expands to F32 (~7x footprint for a Q4_0 weight at ~4.5 bits/weight), while the unused quantized copy stays mapped. Adapting every projection across all layers can add several gigabytes of resident memory on large models. This cost is fixed at load time and does not scale with context or generation length like the KV cache.

## Invocation

Single CLI flag; see the [README](../../README.md) for all flags.

```bash
agave model.gguf --lora adapter.gguf "prompt"
```

## Gotchas

- **Wrong adapter type aborts the entire load.** `applyLoraGguf()` checks `adapter.type` (or `general.type`) before merging any tensor and returns `error.NotALoraAdapter` if it is not `"lora"` (hard error, no partial apply).
- **Bad pairs are silently skipped.** A missing `lora_b`, rank mismatch between `lora_a` and `lora_b`, or shape mismatch against the base tensor executes `continue` with no error or log, only reducing the final `lora_overrides` count printed after load.
- **Every merged tensor expands to F32 unconditionally.** No quantized-merge kernel exists; expect section 5's memory increase for every modified projection.

**In the code:** [`lora` merge path](../../src/lora.zig)

```text
open adapter → match base tensors → dequant → merge → override map
```

**Next:** [Chapter 22: Distributed Inference →](22-distributed-inference.md) | **Back:** [Chapter 20: Diffusion Language Models ←](20-diffusion-lm.md)

---

## Glossary

**adapter (LoRA adapter)**: Small GGUF file holding `lora_a`/`lora_b` pairs and a scale factor, merged into a base model at load time.

**alpha**: `adapter.lora.alpha` metadata value; combined with `rank` to form `alpha / rank`.

**base suffix**: Tensor name shared by a `lora_a`/`lora_b` pair after stripping `.lora_a`/`.lora_b`, used to locate the base tensor.

**lora_overrides**: `GGUFFile` hash map keyed by base tensor name holding merged F32 weight buffers returned by `getTensor()` instead of mmap'd data.

**rank**: Shared inner dimension (`r`) of `A` (`[rank, k]`) and `B` (`[n, rank]`), kept small relative to `n` and `k`.

**scale**: Merge coefficient `alpha / rank` applied to `lora_b @ lora_a` before adding to the dequantized base weight.
