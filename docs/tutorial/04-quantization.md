# Chapter 4: Quantization

**Prerequisites:** [Chapter 2: The Transformer](02-the-transformer.md)

**Time:** ~25 min

> After this chapter you can explain block quantization, choose a format for your model, and understand why dequantization happens inside the kernel.

Model weights train in float32 (32 bits/value) but ship compressed for inference. **Quantization** maps floats to lower-precision (fewer-bit) representations, trading small accuracy loss for large memory and speed gains.

## Why Quantize?

A 7B-parameter model (7 billion weights, as in "Qwen3.5-7B") takes 28 GB in float32 (`7 × 10⁹ × 4 bytes = 28 GB`) vs ~3.5 GB in 4-bit quantization (`7 × 10⁹ × 0.5 bytes = 3.5 GB`), fitting in laptop GPU memory.

Because inference is usually **memory-bandwidth bound** (limited by reading weights from RAM/VRAM rather than arithmetic), halving bit width halves bytes read and roughly doubles throughput.

## Block Quantization

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    W["Weight Matrix\n(billions of f32 values)"]:::setup
    Split["Split into\nBlocks of 32"]:::migration
    B1["Block 0\n32 integers"]:::migration
    B2["Block 1\n32 integers"]:::migration
    BN["Block N\n32 integers"]:::migration
    S1["scale₀\n(f16, 2 bytes)"]:::setup
    S2["scale₁\n(f16, 2 bytes)"]:::setup
    SN["scaleₙ\n(f16, 2 bytes)"]:::setup
    Dequant["On-the-fly dequant\nfloat = int × scale"]:::sync
    GEMV["GEMV kernel\n(inside the dot product)"]:::success

    W --> Split

    Split --> B1
    Split --> B2
    Split --> BN

    B1 --> S1
    B2 --> S2
    BN --> SN

    subgraph Stored["Stored on disk (Q4_0 example)"]
        S1
        B1
        S2
        B2
        SN
        BN
    end

    Stored --> Dequant
    Dequant --> GEMV
```

**Q4_0, Q8_0** (GGUF-style): Each group of 32 values shares one **scale factor** (multiplier converting stored integers back to approximate floats), dequantized on the fly:

```
float_value = integer_value * scale
```

**Super-block formats** (Q4_K, Q5_K, Q6_K): Groups of 256 values using **hierarchical scales**: a coarse block scale plus fine-grained per-sub-block adjustments.

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    SB["Super-block: 256 values"]:::setup
    Meta["Super-block metadata\n(d: f16 coarse scale\ndmin: f16 minimum)"]:::setup
    Sub0["Sub-block 0\n32 values"]:::migration
    Sub1["Sub-block 1\n32 values"]:::migration
    SubDots["..."]:::migration
    Sub7["Sub-block 7\n32 values"]:::migration
    SC0["scale₀ + min₀\n(6-bit each, packed)"]:::setup
    SC1["scale₁ + min₁"]:::setup
    SC7["scale₇ + min₇"]:::setup
    DQ0["dequant₀ = d×scale₀×q - dmin×min₀"]:::success
    DQ1["dequant₁ = d×scale₁×q - dmin×min₁"]:::success

    SB --> Meta
    SB --> Sub0
    SB --> Sub1
    SB --> SubDots
    SB --> Sub7

    Sub0 --> SC0
    Sub1 --> SC1
    Sub7 --> SC7

    SC0 --> DQ0
    SC1 --> DQ1

    subgraph Hierarchy["Two-level scale hierarchy"]
        Meta
        SC0
        SC1
        SC7
    end
```

## MLX Affine Quantization

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    WT["weight tensor\n(packed u32 nibbles)"]:::setup
    Unpack["Unpack nibble\nuint_value ∈ [0..15]"]:::migration
    ScaleTensor["weight.scales\n(bf16 per group)"]:::setup
    BiasTensor["weight.biases\n(bf16 per group)"]:::setup
    Affine["Affine transform\nfloat = scale × uint + bias"]:::sync
    Out["Dequantized f32\n(used in dot product)"]:::success

    WT --> Unpack

    ScaleTensor --> Affine
    BiasTensor --> Affine

    Unpack --> Affine
    Affine --> Out

    subgraph CompanionTensors["Companion tensors (stored separately)"]
        ScaleTensor
        BiasTensor
    end

    subgraph PerGroup["Per group of 64 elements"]
        Unpack
        Affine
    end
```

Used by Apple MLX models (Gemma QAT 4-bit, GLM-4 6-bit). Each 64-value group has a scale and bias:

```
float_value = scale * uint_value + bias
```

Scales and biases live in bf16 **companion tensors** (`weight.scales`, `weight.biases`).

### MLX Memory Layout

**Quantized weights:** Packed into `u32` words (8 nibbles per word for 4-bit, 12 words per group for 6-bit):

```
4-bit: 64 elements × 4 bits = 256 bits = 8 u32 words
6-bit: 64 elements × 6 bits = 384 bits = 12 u32 words
8-bit: 64 elements × 8 bits = 512 bits = 16 u32 words
```

**Example:** 4-bit group `[0, 1, 2, ..., 63]` is packed as:

```
word[0] = elem[0..7]   (8 nibbles, low-to-high)
word[1] = elem[8..15]
...
word[7] = elem[56..63]
```

Nibble extraction:

```text
word_idx   = elem_idx / 8
bit_offset = (elem_idx % 8) * 4
nibble     = (words[word_idx] >> bit_offset) & 0xF
```

**Implementation:** [`src/ops/mlx.zig`](../../src/ops/mlx.zig) (`unpackU4`)

**Scales and biases:** Separate bf16 arrays (2 bytes per value):

```
scales[group] → bf16 scale for group
biases[group] → bf16 bias for group
```

### Factored Dequantization

**Naive approach:** Dequantize each element before multiplying:

```text
for j in 0..64:                 # each element in the group
    q  = unpack(quant, j)
    dq = scale * q + bias        # dequantize
    acc += dq * x[j]             # multiply by input
```

**Cost:** 64 multiplies (scale × q) + 64 adds (+ bias) + 64 FMAs (dq × x) = **192 operations per group**.

**Optimized approach:** Because scale and bias are constant across all 64 elements in a group, factor them out via the **distributive property**:

```
sum(x[j] * (scale * q[j] + bias)) = scale * sum(x[j] * q[j]) + bias * sum(x[j])
```

Compute `sum(q × x)` and `sum(x)` separately, then apply scale and bias once:

```text
q_dot = 0   # dot(quantized, input)
x_sum = 0   # sum(input)

for j in 0..64:
    q = unpack(quant, j)
    q_dot += q * x[j]      # accumulate q·x
    x_sum += x[j]           # accumulate sum(x)

acc += scale * q_dot + bias * x_sum   # apply scale/bias ONCE
```

**Cost:** 64 FMAs (q × x, fused multiply-add) + 64 adds (sum x) + **2 final ops** = **130 operations per group**.

**Implementation:** [`src/ops/mlx.zig`](../../src/ops/mlx.zig) (`mlxGemvQ4Rows`, factored `q_dot`/`x_sum` accumulation)

**Savings:** 192 → 130 ops (**32% fewer arithmetic ops**). Expect a decode speedup, though `docs/BENCHMARKS.md` has no dedicated row for it (expected gain, not a cited measurement).

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph Naive["Naive: 192 ops per group"]
        direction TB
        NI["for j in 0..64"]:::migration
        NU["unpack q[j]\n(64 ops)"]:::migration
        ND["scale × q[j] + bias\n(64 muls + 64 adds)"]:::migration
        NA["acc += dq × x[j]\n(64 FMAs)"]:::migration
        NI --> NU --> ND --> NA
        NT["Total: 192 ops"]:::danger
        NA --> NT
    end

    subgraph Factored["Factored: 130 ops per group"]
        direction TB
        FI["for j in 0..64"]:::sync
        FQ["q_dot += q[j] × x[j]\n(64 FMAs)"]:::sync
        FX["x_sum += x[j]\n(64 adds)"]:::sync
        FF["acc += scale×q_dot\n       + bias×x_sum\n(2 final ops)"]:::sync
        FI --> FQ
        FI --> FX
        FQ --> FF
        FX --> FF
        FT["Total: 130 ops"]:::success
        FF --> FT
    end

    Naive -->|"32% fewer ops\nexpected wall-clock gain"| Factored
```

**SIMD implementation** (vectorized pseudocode):

```text
q_dot_acc, x_sum_acc = vector8(0.0), vector8(0.0)

for j in 0..64 step 8:
    qv = unpack_8_nibbles(quant, j)     # V8 of quantized values
    xv = load_8(x, base + j)            # V8 of input values
    q_dot_acc = fma(qv, xv, q_dot_acc)   # vector fused multiply-add
    x_sum_acc += xv

q_dot = horizontal_sum(q_dot_acc)
x_sum = horizontal_sum(x_sum_acc)
acc += scale * q_dot + bias * x_sum      # apply scale/bias once
```

**Additional optimization:** `@mulAdd` maps to NEON `vfma` (1 instruction instead of separate multiply + add).

**Implementation:** [`src/ops/mlx.zig`](../../src/ops/mlx.zig) (`mlxGemvQ4Rows`, `@Vector`/`@mulAdd`/`@reduce` SIMD path)

### When to Use MLX Quantization

**Advantages:**
- Higher quality than integer quant at the same bit width (affine transform vs simple scaling, less error than Q4_0).
- Native Apple Silicon / Metal support without conversion (e.g., Gemma 4 MLX 4-bit).
- Flexible 4-, 6-, and 8-bit widths (GGUF typically offers 4- or 8-bit).

**Tradeoffs:**
- Supported only by MLX and Agave, not llama.cpp or vLLM (use GGUF Q4_K for cross-platform deployment).
- 2× metadata overhead vs scale-only (4 bytes vs 2 bytes per group); Q2_K and IQ4_XS beat it for extreme compression.
- 6-bit GPU kernel exists on Metal, not on all backends.

## Ternary Quantization (TQ1_0, TQ2_0)

BitNet models use **ternary weights** in {-1, 0, +1}. Multiplication reduces to negation, zeroing, or identity (no multiply), enabling fast CPU matrix ops without SIMD FMAs.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Byte["1 byte (8 bits)"]:::setup
    P0["bits 0-1\nvalue for elem 0\n00=−1  01=0  10=+1"]:::migration
    P1["bits 2-3\nvalue for elem 1"]:::migration
    P2["bits 4-5\nvalue for elem 2"]:::migration
    P3["bits 6-7\nvalue for elem 3"]:::migration
    DQ0["(encoded − 1) × scale"]:::success
    DQ1["(encoded − 1) × scale"]:::success
    DQ2["(encoded − 1) × scale"]:::success
    DQ3["(encoded − 1) × scale"]:::success

    Byte --> P0
    Byte --> P1
    Byte --> P2
    Byte --> P3

    P0 --> DQ0
    P1 --> DQ1
    P2 --> DQ2
    P3 --> DQ3

    subgraph TQ2_0["TQ2_0: 4 ternary values per byte"]
        P0
        P1
        P2
        P3
    end
```

**TQ1_0** (1.58 bits/weight): Base-3 packing of 256 values/block, 5 trits/byte (3^5=243 valid codes, 13 unused); 54 bytes/block (`tq1_0_block_bytes = 54` in `backend.zig`).

**TQ2_0** (2 bits/weight): Binary packing of 4 values/byte at 2 bits each (`00`=−1, `01`=0, `10`=+1, `11`=unused); 2 bytes f16 scale + 64 bytes packed = 66 bytes per 256-element block.

Both dequantize via:

```
w = (encoded_value - 1) * scale
```

This maps encoded values in {0, 1, 2} to {-1, 0, +1} × scale.

### Choosing TQ1_0 vs TQ2_0

| | TQ1_0 | TQ2_0 |
|---|---|---|
| Bits per weight | 1.58 | 2.0 |
| Bytes per 256-elem block | 54 | 66 |
| Decode complexity | Base-3 lookup table | Bitshift only |
| CPU throughput | Slightly lower (table) | Highest (bitshift) |

Pick **TQ1_0** for minimum size, or **TQ2_0** for decode speed: bitshift extraction (`(byte >> (2*i)) & 0x3`) avoids a lookup table.

## GPTQ and AWQ: Calibration-Based INT4

GPTQ and AWQ store INT4 weights like GGUF Q4_K, but keep scales and zero-points in separate SafeTensors **companion tensors** (`.scales`, `.qzeros`) rather than block headers, with GPU-oriented nibble layouts.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    U32["u32 word\n(32 bits)"]:::setup
    N0["nibble 0\nbits 0-3\nelem 0"]:::migration
    N1["nibble 1\nbits 4-7\nelem 1"]:::migration
    N2["nibble 2\nbits 8-11\nelem 2"]:::migration
    Dots["..."]:::migration
    N7["nibble 7\nbits 28-31\nelem 7"]:::migration
    DQ["(nibble − zero) × scale\n(group_size=128)"]:::success
    SC[".scales  (f16 per group)"]:::setup
    ZR[".qzeros  (INT4 per group)"]:::setup

    U32 --> N0
    U32 --> N1
    U32 --> N2
    U32 --> Dots
    U32 --> N7

    N0 --> DQ
    N7 --> DQ

    subgraph Companions["Companion tensors"]
        SC
        ZR
    end

    SC --> DQ
    ZR --> DQ

    subgraph Layout["8 nibbles packed into 1 u32, GPTQ row-major"]
        N0
        N1
        N2
        Dots
        N7
    end
```

**GPTQ** (row-major): Packs 8 nibbles per u32 along each row, with packed INT4 `qzeros` and f16 scales per group. Uses second-order Hessian calibration on a small dataset to minimize quantization error.

**AWQ** (column-major): Packs 8 output channels per u32 at the same input position, interleaving nibbles as `[0, 2, 4, 6, 1, 3, 5, 7]` for GPU GEMM access. Searches per-channel activation scales to protect salient weights.

Both dequantize via:

```
w = (nibble - zero) * scale      # group_size=128, typically
```

### AutoRound W4A16

AutoRound (Intel) calibrates via sign gradient descent instead of second-order Hessian updates, producing 4-bit weights with f16 activations in the identical GPTQ SafeTensors layout (`.qweight`, `.scales`, `.qzeros`). Agave loads it through `DType.gptq`; the calibration difference is invisible at inference:

```bash
# AutoRound models export as GPTQ format; load identically
./agave model-autoround-dir/ "prompt"
# config.json may say quant_method="auto-round" or "gptq" -- both load fine
```

## HQQ: Half-Quadratic Quantization

HQQ needs **no calibration data** or forward passes: half-quadratic optimization iteratively reweights an L1-like loss to find INT4 weights.

**4-bit HQQ layout:**
- `W_q`: uint8 `[n_out, k_in/2]`, 2 nibbles/byte, low nibble first (`k` at `byte[k/2] & 0xF`, `k+1` at `byte[k/2] >> 4`).
- `meta.scale`: bf16 `[n_out, k_in/group_size]`, per-group scale.
- `meta.zero`: bf16 `[n_out, k_in/group_size]`, per-group zero (full bf16 rather than packed INT4 like GPTQ, avoiding zero-unpacking).

Dequantization (subtract and multiply):

```
w = (nibble - zero) * scale
```

**Loading:**

```bash
# HQQ-quantized models load automatically when config.json has quant_method="hqq"
./agave model-hqq-dir/ "prompt"
```

All GPU backends (Metal, Vulkan, WebGPU, CUDA, ROCm) implement native HQQ GEMV kernels (`gemvHqq`).

## Floating-Point Quantization

Unlike integer formats (Q4_0, Q8_0), floating-point quantization retains an exponent and mantissa with fewer bits.

### FP8 E4M3 (4-bit exponent, 3-bit mantissa)

**Bit layout:** `[sign:1][exponent:4][mantissa:3]`. **Range:** ~2×10⁻³ to 448 (with subnormals).

```
Example: 7.0 in FP8 E4M3
Binary:  0 1001 110
         │  │    └─ mantissa (0.75)
         │  └────── exponent (bias-adjusted = 2)
         └───────── sign (positive)

Value = (-1)^0 × 1.75 × 2^2 = 7.0
(mantissa 110 = 0.5 + 0.25 + 0.0 = 0.75; 1 + 0.75 = 1.75)
```

**Why E4M3 for weights:** 3 mantissa bits give 8 distinct values per power-of-2 bin (high precision near zero for small training gradients), and ±448 covers most normalized weights. Compared to FP16 (E5M10: ±65,504 range, 1024× finer precision), E4M3 halves memory.

### FP8 E5M2 (5-bit exponent, 2-bit mantissa)

**Bit layout:** `[sign:1][exponent:5][mantissa:2]`. **Range:** ~2×10⁻⁵ to 57,344 (128× wider max than E4M3).

**Why E5M2 suits activations/KV caches:** Attention activations have large outliers where dynamic range matters more than mantissa precision, and small K/V errors do not compound across every operation the way weight errors do.

**Practical usage in Agave:**
- **FP8 E4M3:** weight quantization, gradient accumulation, and FP8 KV cache (`--kv-type fp8_e4m3`; KV default is f16, `turbo` preset uses q8_0-K/turbo4-V).
- **int8:** simpler, slightly less accurate KV cache alternative to FP8.

### Why FP8 instead of int8?

- **int8 with scale** (`float_value = int8_value × scale`): One-multiply dequantization with 256 uniform levels; fits roughly uniform distributions (such as normalized weights).
- **FP8 (`[sign][exponent][mantissa]`):** Adaptive precision (finer near zero, coarser at large magnitudes) across orders of magnitude (e.g., 0.001 to 1000), with hardware acceleration on H100, A100, and MI300 GPUs. Use **E4M3** for weights and small-delta gradients, **E5M2** for wide-dynamic-range activations.

**NVFP4, MXFP4:** 4-bit microscaled floating-point, hardware-native on NVIDIA Blackwell and newer. NVFP4 uses 16-element blocks (9 bytes) with FP8 E4M3 scales; MXFP4 uses 32-element blocks (17 bytes) with E8M0 (power-of-2) scales.

**`nvfp4_ds_mla`** (DeepSeek V4 MLA KV, `--kv-type nvfp4_ds_mla`, `kv_lora_rank=512`, `rope_dim=64`): Packs each 512-d compressed latent as NVFP4 on the 448 NoPE dims and f16 on the 64 RoPE dims (380 bytes/token), keeping RoPE unquantized so position geometry is not rounded to E2M1. Decode uses CPU `kvDot`/`kvMulAccum` on every backend (no GPU SDPA kernel).

## TurboQuant: KV Cache Quantization

TurboQuant ([Zandieh et al., 2025](https://arxiv.org/abs/2504.19874)) quantizes the KV cache at runtime (unlike weight formats such as Q4_0/Q8_0), reaching 3.6-6.4x compression vs f16 with minimal quality loss.

### How It Works

Instead of per-block scaling alone (q8_0, fp8), TurboQuant applies a **Walsh-Hadamard Transform (WHT)** before scalar quantization with a fixed **Lloyd-Max codebook**:

```
Quantize:  normalize → WHT → codebook lookup → pack
Dequantize: unpack → codebook → inverse WHT → rescale
```

WHT is a deterministic add/subtract-only rotation (like a Fourier transform) that makes coordinates approximately N(0,1) regardless of the input distribution, so one fixed codebook works without per-model calibration.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    KV["KV vector\n(128-dim, f16)"]:::setup
    OUT["Restored KV vector\n(approx, f16)"]:::success

    subgraph Quantize["Quantize path"]
        direction LR
        N1["1. Normalize\ndivide by RMS norm\n→ unit vector"]:::sync
        W1["2. WHT\n5-stage butterfly\n~640 add/sub ops\n→ N(0,1) coords"]:::sync
        CB1["3. Codebook lookup\nLloyd-Max optimal\nbins per bit-width"]:::sync
        PK["4. Pack\nf16 norm + indices\n(2B + n×bits)"]:::migration
    end

    subgraph Dequantize["Dequantize path"]
        direction RL
        UPK["1. Unpack\nread norm + indices"]:::migration
        CB2["2. Codebook decode\nindex → centroid value"]:::sync
        IW["3. Inverse WHT\nrestore original basis"]:::sync
        RS["4. Rescale\nmultiply by norm"]:::sync
    end

    KV --> N1 --> W1 --> CB1 --> PK
    PK -->|"stored in KV cache"| UPK
    UPK --> CB2 --> IW --> RS
    RS --> OUT
```

### Format Family

| Format | Bits/elem | Compression vs f16 | PPL impact |
|--------|-----------|-------------------|-----------|
| turbo4 | 4.5 | 3.6x | +0.23% |
| turbo3 | 3.5 | 4.6x | +1.06% |
| turbo2 | 2.5 | 6.4x | +6.48% |

### Asymmetric K/V

As shown in [KIVI (Liu et al., 2024)](https://arxiv.org/abs/2402.02750), **V compression is nearly free** while quality loss comes from K compression. Agave sets K and V cache types independently:

```bash
# Best quality: high-precision K + compressed V
./agave model.gguf --kv-type-k q8_0 --kv-type-v turbo4 "prompt"

# Maximum compression
./agave model.gguf --kv-type-k turbo3 --kv-type-v turbo2 "prompt"

# Symmetric (shorthand via --kv-type)
./agave model.gguf --kv-type turbo4 "prompt"
```

### Block Layout

Each 32-element block stores: `[f16 norm (2B)] [packed codebook indices]`

```
turbo4: 2B norm + 16B nibbles = 18B per 32 elements
turbo3: 2B norm + 12B packed 3-bit = 14B per 32 elements
turbo2: 2B norm + 8B packed 2-bit = 10B per 32 elements
```

### When to Use TurboQuant

**Use for:** long contexts (32K+ tokens) where KV dominates memory, concurrent multi-request serving (KV cache × batch size), and memory-constrained devices (laptops, phones).

**Avoid for:** short prompts (KV small vs weights) and latency-critical runs (WHT adds ~7-10% decode overhead).

**Stacking with KV eviction:** TurboQuant shrinks *bits per entry* while `--kv-eviction` shrinks *entry count*, combining for up to ~40x KV memory reduction vs f16 ([Chapter 5: Memory and Caching](05-memory-and-caching.md#kv-cache-eviction)).

## TurboQuant+: The `turbo` Preset

`--kv-type turbo` combines three KV optimizations:

```bash
./agave model.gguf --kv-type turbo "prompt"
# Equivalent to: --kv-type-k q8_0 --kv-type-v turbo4
# Plus: boundary V protection (first/last 2 layers at f16)
```

### Why K Precision Matters More Than V

Keys (K) drive **attention routing** through softmax; small K errors shift softmax weights onto the wrong tokens. Values (V) are weighted-summed after softmax, so small errors average out. Compressing K below q8_0 measurably raises perplexity, whereas turbo4 V (4.5 bits) shows no measurable quality loss. The `turbo` preset pairs q8_0 K (8.5 bits) with turbo4 V (4.5 bits).

### Boundary V Protection

The `turbo` preset keeps V at f16 in the first and last 2 layers (which set initial representations and final output distributions) while middle layers use turbo4:

```text
layerVType(layer_index):
    if kv_boundary_v == 0: return kv_type_v            # boundary protection off
    if layer_index < boundary or layer_index >= n_layers - boundary:
        return f16                                      # protected boundary layer
    return kv_type_v                                    # middle layers use the compressed type
```

**Implementation:** [`src/models/gemma4.zig`](../../src/models/gemma4.zig) (`layerVType`)

On a 42-layer model: layers 0-1 and 40-41 use f16 V, layers 2-39 use turbo4 V, and all layers use q8_0 K.

### Sparse V Dequantization

Most softmax weights are near zero. Sparse V skips V dequantization and multiply-accumulate when the softmax weight is below 1e-6 (<0.0001% contribution):

```text
sparse_v_threshold = 1e-6

for wi in 0..win_len:
    score = scores[score_offset + wi]
    if score < sparse_v_threshold: continue      # skip negligible positions
    kvMulAccum(attn_out, score, kv_values[window position], head_dim, kv_type_v)
```

**Implementation:** [`src/ops/attention.zig`](../../src/ops/attention.zig) (`sparse_v_threshold`)

At 32K context, skipping these positions speeds decode with zero measured perplexity impact (see the comment on `sparse_v_threshold` in `src/ops/attention.zig`), avoiding both dequantization math and cache-unfriendly reads for quantized V (turbo4, turbo3).

## Geometric KV Cache Quantization

TurboQuant's WHT runs a 5-stage O(n log n) butterfly per 32-element block (~160 add/sub ops, no multiplies; ~640 ops for a 128-dim head of 4 blocks). **Geometric** methods replace WHT with low-dimensional rotations for comparable or better quality with fewer FMAs. All three reuse TurboQuant's storage layout (f16 norm + Lloyd-Max packed indices) and 2/3/4-bit widths.

### PlanarQuant

Applies a **Givens 2D rotation** (2x2 orthogonal matrix) to consecutive coordinate pairs:

```
[x'_0]   [cos(theta)  -sin(theta)] [x_0]
[x'_1] = [sin(theta)   cos(theta)] [x_1]
```

A 128-dim head rotates 64 pairs independently at **256 FMAs** (4 per pair x 64, 2.5x fewer than WHT). Per-pair angles optimized offline for typical KV distributions give the **best 3-bit perplexity** among geometric methods.

```bash
# PlanarQuant 3-bit KV cache
./agave model.gguf --kv-type pq3 "prompt"

# Asymmetric: high-precision K + PlanarQuant V
./agave model.gguf --kv-type-k q8_0 --kv-type-v pq3 "prompt"
```

### IsoQuant

**Quaternion 3D rotation** decorrelates 4-element groups (3 rotated, 1 passed through) via unit quaternion q = a + bi + cj + dk and sandwich product q v q* on pure imaginary vectors:

```
x' = q x q*    (quaternion sandwich product on 3D vector)
```

A 128-dim head rotates 32 groups at **512 FMAs** (16 per group x 32), removing correlations across all 4 coordinates simultaneously rather than pairwise like PlanarQuant.

```bash
# IsoQuant 3-bit KV cache
./agave model.gguf --kv-type iq3 "prompt"
```

### RotorQuant

**Clifford algebra Cl(3,0) rotor** applies a structure-preserving 3D rotation (RxR-tilde) using an even-subalgebra rotor parameterized by 3 bivector components:

```
R = cos(theta/2) + sin(theta/2)(e12 B12 + e23 B23 + e31 B31)
x' = R x R~    (rotor sandwich product)
```

Coordinates group into triples (padded 128 -> 129) at **~2400 FMAs** (more expensive than WHT or the other geometric methods), preserving lengths and angles exactly for models that encode positional information in KV geometry.

```bash
# RotorQuant 3-bit KV cache
./agave model.gguf --kv-type rq3 "prompt"
```

### Comparison

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    IN["KV vector\n128-dim, f16"]:::setup
    OUT["f16 norm + packed indices\n(shared storage layout)"]:::success

    subgraph PQ["PlanarQuant  --kv-type pq3"]
        direction TB
        PG["Givens 2D rotation\n64 coordinate pairs\ncos/sin per pair"]:::sync
        PF["256 FMAs total\n(4 per pair × 64 pairs)"]:::migration
        PP["Best 3-bit PPL\nFastest encode/decode"]:::success
        PG --> PF --> PP
    end

    subgraph IQ["IsoQuant  --kv-type iq3"]
        direction TB
        IG["Quaternion 3D rotation\n32 groups of 4 elems\nq v q* sandwich"]:::sync
        IF["512 FMAs total\n(16 per group × 32 groups)"]:::migration
        IP["Balanced speed/quality\nDeeper decorrelation"]:::success
        IG --> IF --> IP
    end

    subgraph RQ["RotorQuant  --kv-type rq3"]
        direction TB
        RG["Clifford Cl(3,0) rotor\ntriple bivector rotation\nR x R~ sandwich"]:::sync
        RF["~2400 FMAs total\n(~75 per triple × 32)"]:::migration
        RP["Structure-preserving\nGeometric fidelity"]:::optional
        RG --> RF --> RP
    end

    IN -->|"2D pairs"| PQ
    IN -->|"4-elem groups"| IQ
    IN -->|"3-elem triples"| RQ

    PQ --> OUT
    IQ --> OUT
    RQ --> OUT
```

| Method | Transform | Group Size | FMAs (128-dim) | Best Use Case |
|--------|-----------|-----------|----------------|---------------|
| TurboQuant | Walsh-Hadamard | 32 (block) | ~640 | Maximum decorrelation, any distribution |
| PlanarQuant | Givens 2D rotation | 2 | 256 | Fastest encode/decode, best 3-bit PPL |
| IsoQuant | Quaternion 3D rotation | 4 | 512 | Balanced speed/quality |
| RotorQuant | Clifford Cl(3,0) rotor | 3 | ~2400 | Structure-preserving, geometric models |

CLI pattern: `--kv-type <prefix><bits>` with prefix `pq` (PlanarQuant), `iq` (IsoQuant), or `rq` (RotorQuant) and bits 2, 3, or 4; full names (`planar3`, `iso3`, `rotor3`) also work.

## Key Principle

Dequantization happens *inside* the GEMV kernel, not before it. This avoids materializing the full-precision weight matrix.

### Code Flow

```text
load quantized block → dequant inside GEMV → accumulate
```

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    QW["Quantized weights\n(Q4: 0.5 bytes/elem)"]:::setup
    BadPath["BAD: pre-dequantize\nentire matrix to f32"]:::danger
    BigBuf["f32 buffer\n(4 bytes/elem)\n7B model = 28 GB"]:::danger
    MatMul["Matrix multiply\n(reads 28 GB)"]:::danger
    GoodPath["GOOD: dequantize\nper-block inside kernel"]:::success
    Block["Load one block\n(32 nibbles + 1 scale)"]:::sync
    DQ["Dequant on register\n(no memory write)"]:::sync
    Dot["Accumulate dot product"]:::success
    NextBlock["Next block"]:::sync

    QW --> BadPath
    BadPath --> BigBuf
    BigBuf --> MatMul

    QW --> GoodPath
    GoodPath --> Block
    Block --> DQ
    DQ --> Dot
    Dot --> NextBlock
    NextBlock --> Block
```

```
// BAD: dequantize entire matrix, then multiply
f32_weights = dequantize(q4_weights)    // allocates vocab_size × n_embd × 4 bytes
y = f32_weights @ x

// GOOD: dequantize per-block inside the dot product loop
for each row i:
    for each block b:
        scale = weights.scale[b]
        for j in block:
            y[i] += (weights.quant[j] * scale) * x[j]
```

## GEMV (General Matrix-Vector Multiply)

GEMV (`y[i] = sum_j(W[i][j] * x[j])`) accounts for ~95% of inference compute. A 2560×2560 projection takes 6.5M multiply-accumulates, and a typical model runs ~210 GEMVs/token. Agave compiles separate kernels per dtype (f32, bf16, q4_0, etc.) for each format's bit layout. See [Math Reference: GEMV](appendix-math.md#matrix-vector-multiply-gemv).

### Performance (from BENCHMARKS.md)

Smaller quant formats read fewer bytes per GEMV. Measured 2026-03-24 to 2026-05-18 on Apple M4 Pro (14-core CPU, 20-core GPU, 48 GB unified memory) vs llama.cpp with Metal enabled ([BENCHMARKS.md](../BENCHMARKS.md)).

| Claim | Source |
|-------|--------|
| Metal decode vs llama.cpp ~1.2–1.7× on supported quants | BENCHMARKS Decode Throughput, M4 Pro |
| Megakernel Tier 1 up to +7% decode on Qwen3.5 0.8B Q8_0 | BENCHMARKS Megakernel Tier 1 |

## Choosing a Format

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    START["What are you quantizing?"]:::setup
    KV["KV cache path"]:::setup
    WQ["Weight quant path"]:::setup
    KVF16["f16 / FP8 E4M3\n--kv-type f16"]:::success
    KVT["turbo preset\n--kv-type turbo\nq8_0-K + turbo4-V"]:::success
    KVT2["turbo2 / turbo3\n--kv-type turbo3\n4.6x vs f16"]:::migration
    KVP["PlanarQuant pq3\n256 FMAs, fastest"]:::sync
    WPlatform["Target platform?"]:::setup
    WCPU["IQ4_NL / Q4_0 / Q5_K\nOptimized SIMD kernels"]:::success
    WAPPLE["MLX 4-bit\nNative Metal, affine quant"]:::success
    WGPU["Q4_K / FP8 E4M3\nGood quality/size ratio"]:::success
    WBIT["TQ1_0 / TQ2_0\nTernary weights"]:::optional
    WCAL["Calibration available?"]:::setup
    WGPTQ["GPTQ / AWQ\nHessian / activation scale"]:::sync
    WHQQ["HQQ\nNo calibration needed"]:::sync
    WREF["f32 / bf16\nFull precision"]:::optional

    START -->|"KV cache at runtime"| KV
    START -->|"Model weights"| WQ

    subgraph KVPath["KV Cache"]
        KV --> KVQ["Quality priority?"]
        KVQ -->|"max quality"| KVF16
        KVQ -->|"balanced"| KVT
        KVQ -->|"max compression"| KVT2
        KVQ -->|"CPU-bound decode"| KVP
    end

    subgraph WPath["Model Weights"]
        WQ --> WPlatform

        WPlatform -->|"CPU"| WCPU
        WPlatform -->|"Apple Silicon"| WAPPLE
        WPlatform -->|"GPU (limited VRAM)"| WGPU
        WPlatform -->|"BitNet model"| WBIT

        WPlatform -->|"Need calibration-free"| WCAL
        WCAL -->|"yes"| WGPTQ
        WCAL -->|"no"| WHQQ

        WPlatform -->|"Reference / debug"| WREF
    end
```

| Use Case | Recommended | Rationale |
|----------|-------------|-----------|
| Balanced quality/speed | bf16, Q4_K | Industry standard, wide support |
| Maximum compression | Q2_K, IQ4_XS | Smallest memory footprint |
| CPU inference | IQ4_NL, Q4_0, Q5_K | Optimized SIMD kernels |
| GPU with limited VRAM | Q4_K, FP8 E4M3 | Good quality/size tradeoff |
| BitNet models | TQ1_0, TQ2_0 | Extreme compression with {-1,0,+1} weights |
| Calibration-based INT4 | GPTQ, AWQ | Calibration-based, good quality, GPU-optimized layout |
| No calibration available | HQQ | No calibration needed, good quality, CPU inference |
| KV cache (default) | q8_0-K + turbo4-V | Zero quality loss, 2x compression |
| KV cache (max compress) | turbo3, turbo4 | 3.6-4.6x compression, ~1% PPL |
| KV cache (max quality) | f16, FP8 E4M3 | Fast decode, no transform overhead |
| Reference accuracy | f32 | Full precision |

**Quality hierarchy:** `f32 > bf16 > FP8 > Q6_K > Q5_K > Q4_K > Q4_0 > IQ4_NL > Q3_K > Q2_K`

---

## Gotchas

**Never pre-dequant full tensors on the hot path:** Dequantizing a whole matrix to f32 before GEMV allocates 4-8x the model's footprint ([Key Principle](#key-principle)) on every forward call (weights are not cached across calls). Dequantize per block in registers inside the GEMV loop.

**`numElements()` on packed weights:** MLX weights pack into u32 words, so `numElements()` returns word count, not element count. Check dtype before interpreting dimensions.

**SafeTensors U32 ambiguity:** Both MLX and NVFP4 use U32; distinguish them via the `.biases` companion tensor (present in MLX, absent in NVFP4).

**HQQ companion tensor naming:** HQQ stores parameters in `meta.zero` and `meta.scale`, not `.biases` and `.scales`. Check `quant_method` in `config.json` before dispatching; reading HQQ with MLX names silently corrupts output.

**TQ2_0 byte ordering:** Each byte packs **4** 2-bit ternary values: element `k` is in byte `k / 4`, slot `s` (`s = k % 4`), extracted via `(byte >> (s * 2)) & 0x3`. Using 4-bit nibble extraction silently misreads every weight.

**V cache inverse rotation:** Rotation-based KV formats (TurboQuant, PlanarQuant, IsoQuant, RotorQuant) **must** invert the rotation when dequantizing V (K can rotate the query instead by orthogonality). Omitting V's inverse rotation produces garbage.

**MLX expert scale format ambiguity (DS4 case study):** MLX-community MoE files mix two formats: attention weights use MLX affine (bf16 scales + biases, group_size=64), while experts use MXFP4-style E2M1 with uint8 E8M0 scales (`2^(val-127)`), **no biases**, and group_size=32 (not 16). Treating E8M0 as FP8 E4M3 causes 32,000× scale error (uint8 120: E4M3 = 256.0 vs E8M0 = 0.0078). SafeTensors also parses `U8` as `.nvfp4`, so `st.dtype == .unknown` misses them. All three must be handled together or output garbles; see `Mxfp4ScaleFormat` in `mlx.zig` and `mlxExpertIsMxfp4()` / `doGemvExpert()` in `deepseek4.zig`.

**In the code:** [src/ops/quant.zig](../../src/ops/quant.zig) (dequantization helpers), [src/ops/mlx.zig](../../src/ops/mlx.zig) (MLX format, `Mxfp4ScaleFormat`), [src/ops/kv_quant.zig](../../src/ops/kv_quant.zig) (KV cache quantization: TurboQuant/PlanarQuant/IsoQuant/RotorQuant), [src/backend/kernels/cpu/](../../src/backend/kernels/cpu/) (per-format GEMV kernels)

```text
for each output row:
    acc = 0
    for each block in row:                 # e.g. 32 elements for Q4_0/Q8_0
        scale = block.scale                 # read alongside the packed data
        for j in block:
            acc += dequant(block.quant[j], scale) * x[j]   # dequant happens here, once, in-register
    y[row] = acc
```

**Next:** [Chapter 5: Memory and Caching →](05-memory-and-caching.md) | **Back:** [Chapter 3: Feed-Forward Networks ←](03-feed-forward-networks.md) | **Product docs:** [Architecture](../ARCHITECTURE.md)

---

## Glossary

**affine quantization**: Dequantization with scale and bias: float = scale × int + bias.

**AWQ (Activation-aware Weight Quantization)**: Calibration-based INT4 using per-channel activation scales to protect salient weights.

**block quantization**: Grouping values (typically 32) under one shared scale factor.

**companion tensors**: Separate tensors (`.scales`, `.biases`) storing per-group quantization parameters alongside packed weights.

**exponent**: Floating-point bits controlling magnitude range.

**FMA (Fused Multiply-Add)**: Single hardware instruction computing a×b+c.

**FP8 E4M3**: 8-bit float (4 exponent, 3 mantissa bits); used for weights.

**FP8 E5M2**: 8-bit float (5 exponent, 2 mantissa bits); wider range, used for activations.

**GGUF**: Single-file binary format (llama.cpp) embedding quantization metadata in weight blocks with mmap loading.

**Givens rotation**: Orthogonal 2D coordinate-pair rotation used in PlanarQuant KV quantization.

**GPTQ (GPT Quantization)**: Calibration-based INT4 using Hessian weight updates to minimize quantization error.

**Hessian**: Matrix of second-order derivatives used by GPTQ for weight rounding.

**HQQ (Half-Quadratic Quantization)**: Calibration-free INT4 using iterative optimization and full-precision zero-points.

**Lloyd-Max codebook**: Optimal quantization bins and centroids for Gaussian scalar quantization.

**mantissa**: Fractional precision bits of a float; more bits give finer precision.

**memory-bandwidth bound**: Performance limited by memory read rate rather than compute.

**MXFP4**: 4-bit microscaled float with 32-element blocks and E8M0 (power-of-2) scales.

**nibble**: 4-bit value (half a byte); two pack per byte.

**NVFP4**: NVIDIA 4-bit microscaled float with 16-element blocks and FP8 E4M3 scales.

**perplexity (PPL)**: Text prediction quality metric; lower is better.

**QAT (Quantization-Aware Training)**: Simulating quantization during training to optimize low-bit weights.

**quaternion**: 4-component number representing 3D rotations without gimbal lock.

**SafeTensors**: Multi-file HuggingFace weight format (no pickle) with JSON metadata headers.

**scale factor**: Per-block multiplier converting stored integers back to approximate floats.

**subnormal**: Very small float below the normal range with reduced precision.

**super-block**: Larger quantization group (typically 256 values) with two-level hierarchical scales.

**ternary quantization**: Weights encoded as {−1, 0, +1} for multiplication-free inference.

**W4A16**: 4-bit weights with 16-bit activations.

**Walsh-Hadamard Transform (WHT)**: Deterministic add/subtract-only orthogonal rotation that decorrelates distributions before quantization.
