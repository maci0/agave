# Chapter 9: CPU SIMD Optimization

**Prerequisites:** [Chapter 8: Backends](08-backends.md) (SIMD vs SIMT, CPU as a dispatch target)

**Time:** ~19 min

> After this chapter you can explain `@Vector` SIMD, multi-row GEMV batching, and quantized kernel structure.

Without a GPU, CPU inference relies on **SIMD** (Single Instruction Multiple Data) units that process 4-8 values per instruction. Zig's `@Vector` is portable: the same code compiles to **NEON** on ARM (Apple Silicon, Raspberry Pi) and **AVX2/AVX-512** on x86_64 (Intel, AMD).

## Code Flow

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18

    X["x, w\n(k floats each)"]:::setup
    Load["load 8-wide chunk\n@Vector(8, f32)"]:::sync
    FMA["@mulAdd(V8, xv, wv, acc)\nSIMD accumulate"]:::sync
    More{"i + 8 <= k?"}
    Reduce["@reduce(.Add, acc)\nhorizontal sum"]:::migration
    Tail["scalar tail loop\nfor k % 8 remainder"]:::migration
    Y["y[row]"]:::success

    X --> Load --> FMA --> More
    More -- "yes" --> Load
    More -- "no" --> Reduce --> Tail --> Y
```

One GEMV row: load 8 floats from `x` and `w`, accumulate via FMA until fewer than 8 elements remain, reduce the accumulator to a scalar, and finish the remainder one element at a time.

## The @Vector Type

One SIMD instruction operates on an entire register at once, replacing N sequential operations with 1.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph Scalar["Scalar (8 instructions)"]
        direction TB
        s1["a[0]+b[0]"]:::sync --> r1["c[0]"]:::success
        s2["a[1]+b[1]"]:::sync --> r2["c[1]"]:::success
        s3["a[2]+b[2]"]:::sync --> r3["c[2]"]:::success
        s4["..."]:::sync --> r4["..."]:::success
    end

    subgraph SIMD["SIMD @Vector(8, f32) (1 instruction)"]
        direction TB
        reg_a["AVX2 register\n1.0 | 2.0 | 3.0 | 4.0 | 5.0 | 6.0 | 7.0 | 8.0"]:::setup
        reg_b["AVX2 register\n2.0 | 2.0 | 2.0 | 2.0 | 2.0 | 2.0 | 2.0 | 2.0"]:::setup
        op["vaddps (1 cycle)"]:::sync
        reg_c["AVX2 register\n3.0 | 4.0 | 5.0 | 6.0 | 7.0 | 8.0 | 9.0 | 10.0"]:::success
        reg_a --> op
        reg_b --> op
        op --> reg_c
    end

    Scalar -- "8x slower" --- SIMD
```

A `@Vector` is a fixed-size array mapped to hardware SIMD registers:

```text
V8 = Vector(8 x f32)   # 256 bits: AVX2 register, or 2 NEON registers

a = {1, 2, 3, 4, 5, 6, 7, 8}
b = {2, 2, 2, 2, 2, 2, 2, 2}
c = a + b              # compiles to 1 instruction: vadd / vaddps
c = {3, 4, 5, 6, 7, 8, 9, 10}
```

**Implementation:** [`src/backend/kernels/cpu/gemv_f32.zig`](../../src/backend/kernels/cpu/gemv_f32.zig) (`V8`)

**Why 8 elements?** AVX2 (Intel/AMD) has 256-bit registers (8 f32s); NEON (ARM) has 128-bit registers (4 f32s), so the compiler uses 2 registers.

### Loading from Memory

Load vectors from slices with array syntax:

```text
i = 0
while i + 8 <= n:
    xv = load8(x[i..i+8])   # xv = {x[i], x[i+1], ..., x[i+7]}
    i += 8
```

**Implementation:** [`src/backend/kernels/cpu/gemv_f32.zig`](../../src/backend/kernels/cpu/gemv_f32.zig) (`gemvF32`)

**Alignment:** SIMD loads are fastest at 32-byte (AVX2) or 16-byte (NEON) alignment. Agave relies on the allocator for this; `std.heap.page_allocator` guarantees it for large allocations.

## Core SIMD Operations

### @splat: Broadcast a Scalar

```text
v = splat(2.5)   # v = {2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5}, all 8 lanes
```

Initializes accumulators to zero:

```text
v8zero = splat(0.0)
acc = v8zero
```

**Implementation:** [`src/backend/kernels/cpu/gemv_f32.zig`](../../src/backend/kernels/cpu/gemv_f32.zig) (`v8zero`)

### @reduce: Horizontal Sum

```text
v = {1, 2, 3, 4, 5, 6, 7, 8}
sum = reduce(Add, v)   # sum = 36.0 (1+2+3+4+5+6+7+8)
```

**Implementation:** [`src/backend/kernels/cpu/gemv_f32.zig`](../../src/backend/kernels/cpu/gemv_f32.zig) (`gemvF32`, uses `@reduce(.Add, ...)`)

Compiles to a **reduction tree** (pairwise adds preserve precision better than sequential accumulation):

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph Input["Input vector (8 lanes)"]
        direction LR
        v1["1"]:::setup --- v2["2"]:::setup --- v3["3"]:::setup --- v4["4"]:::setup --- v5["5"]:::setup --- v6["6"]:::setup --- v7["7"]:::setup --- v8["8"]:::setup
    end
    p1["1+2 = 3"]:::sync
    p2["3+4 = 7"]:::sync
    p3["5+6 = 11"]:::sync
    p4["7+8 = 15"]:::sync
    q1["3+7 = 10"]:::migration
    q2["11+15 = 26"]:::migration
    total["10+26 = 36"]:::success

    v1 & v2 --> p1
    v3 & v4 --> p2
    v5 & v6 --> p3
    v7 & v8 --> p4
    p1 & p2 --> q1
    p3 & p4 --> q2
    q1 & q2 --> total
```

```
{1,2,3,4,5,6,7,8}
→ {1+2, 3+4, 5+6, 7+8} = {3, 7, 11, 15}
→ {3+7, 11+15}          = {10, 26}
→ 10+26                 = 36
```

On NEON: `vaddvq_f32` (horizontal add). On AVX2: `vhaddps` + scalar extract.

### @mulAdd: Fused Multiply-Add (FMA)

FMA merges a multiply and add into one instruction on a dedicated hardware unit that dispatches alongside regular ALUs.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph Unfused["Without FMA (2 instructions, 2 cycles min)"]
        direction TB
        u_a["a (weight)"]:::setup
        u_b["b (input)"]:::setup
        u_acc["acc"]:::setup
        mul["vmulps\n1 cycle"]:::sync
        tmp["tmp = a * b\n(intermediate, rounded)"]:::migration
        add["vaddps\n1 cycle"]:::sync
        u_out["acc + tmp"]:::success
        u_a --> mul
        u_b --> mul
        mul --> tmp
        tmp --> add
        u_acc --> add
        add --> u_out
    end

    subgraph Fused["With FMA, @mulAdd (1 instruction, 1 cycle)"]
        direction TB
        f_a["a (weight)"]:::setup
        f_b["b (input)"]:::setup
        f_acc["acc"]:::setup
        fma["vfmadd231ps\n1 cycle, dedicated FMA unit"]:::sync
        f_out["acc + a*b\n(no intermediate rounding)"]:::success
        f_a --> fma
        f_b --> fma
        f_acc --> fma
        fma --> f_out
    end
```

```text
acc = mulAdd(a, b, acc)   # acc += a * b, but 1 instruction instead of 2
```

**Implementation:** [`src/backend/kernels/cpu/gemv_f32.zig`](../../src/backend/kernels/cpu/gemv_f32.zig) (`gemvF32`, uses `@mulAdd`)

Hardware FMA targets: **NEON** uses `vfma` or `vmlaq_f32` (1-cycle latency, 2× throughput); **AVX2** uses `vfmadd231ps` (1 instruction vs separate `vmulps` + `vaddps`). Compared to separate ops, FMA halves instruction fetches, avoids intermediate rounding in `a*b+c`, and runs on FMA units separate from regular ALUs.

f32 GEMV dot product:

```text
acc = v8zero
i = 0
while i + 8 <= k:
    xv = load8(x[i..i+8])
    wv = load8(w[row*k + i .. row*k + i + 8])
    acc = mulAdd(xv, wv, acc)   # acc += xv * wv
    i += 8
dot = reduce(Add, acc)
```

**Implementation:** [`src/backend/kernels/cpu/gemv_f32.zig`](../../src/backend/kernels/cpu/gemv_f32.zig) (`gemvF32`)

**Performance:** Achieves **~70% of peak memory bandwidth** on Apple M4; loading `x` and `w` is the bottleneck, not arithmetic.

## Multi-Row GEMV Batching

Loading `x` from memory is expensive, and every matrix row needs it. Multi-row batching loads `x` once and reuses it across multiple rows before cache eviction.

### 4-Row Batching Pattern

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    x_mem["x vector\n(k floats in L1/L2 cache)"]:::setup

    subgraph Weight["Weight matrix W (4 rows)"]
        w0["row 0: w[0..k]"]:::setup
        w1["row 1: w[k..2k]"]:::setup
        w2["row 2: w[2k..3k]"]:::setup
        w3["row 3: w[3k..4k]"]:::setup
    end

    subgraph FMA["FMA units (4 independent accumulators)"]
        acc0["acc0 += xv * w0[i..i+8]"]:::sync
        acc1["acc1 += xv * w1[i..i+8]"]:::sync
        acc2["acc2 += xv * w2[i..i+8]"]:::sync
        acc3["acc3 += xv * w3[i..i+8]"]:::sync
    end

    subgraph Output["y (4 output values)"]
        y0["y[row]"]:::success
        y1["y[row+1]"]:::success
        y2["y[row+2]"]:::success
        y3["y[row+3]"]:::success
    end

    x_mem -- "load ONCE\nreuse 4x" --> acc0
    x_mem --> acc1
    x_mem --> acc2
    x_mem --> acc3

    w0 --> acc0
    w1 --> acc1
    w2 --> acc2
    w3 --> acc3

    acc0 -- "@reduce(.Add)" --> y0
    acc1 -- "@reduce(.Add)" --> y1
    acc2 -- "@reduce(.Add)" --> y2
    acc3 -- "@reduce(.Add)" --> y3
```

```text
gemvF32(x, w, y, n, k):
    row = 0
    while row + 4 <= n:                      # 4-row batch
        acc0, acc1, acc2, acc3 = v8zero x 4
        r0, r1, r2, r3 = row*k, row*k+k, row*k+2k, row*k+3k

        i = 0
        while i + 8 <= k:
            xv = load8(x[i..i+8])             # load x ONCE
            acc0 = mulAdd(xv, load8(w[r0+i..r0+i+8]), acc0)   # reuse xv
            acc1 = mulAdd(xv, load8(w[r1+i..r1+i+8]), acc1)   # for all 4 rows
            acc2 = mulAdd(xv, load8(w[r2+i..r2+i+8]), acc2)
            acc3 = mulAdd(xv, load8(w[r3+i..r3+i+8]), acc3)
            i += 8

        t0, t1, t2, t3 = 0.0 x 4               # scalar tail (k % 8 remainder)
        while i < k:
            t0 = mulAdd(x[i], w[r0+i], t0)
            t1 = mulAdd(x[i], w[r1+i], t1)
            t2 = mulAdd(x[i], w[r2+i], t2)
            t3 = mulAdd(x[i], w[r3+i], t3)
            i += 1

        y[row..row+4] = reduce(Add, acc0) + t0, reduce(Add, acc1) + t1,
                         reduce(Add, acc2) + t2, reduce(Add, acc3) + t3
        row += 4

    while row < n:                            # remainder rows (n % 4)
        acc, tail = v8zero, 0.0
        i = 0
        while i + 8 <= k:
            acc = mulAdd(load8(x[i..i+8]), load8(w[row*k+i..row*k+i+8]), acc)
            i += 8
        while i < k:
            tail = mulAdd(x[i], w[row*k+i], tail)
            i += 1
        y[row] = reduce(Add, acc) + tail
        row += 1
```

**Implementation:** [`src/backend/kernels/cpu/gemv_f32.zig`](../../src/backend/kernels/cpu/gemv_f32.zig) (`gemvF32`)

Loading `xv` once for 4 rows amortizes memory latency, and 4 independent accumulators let the CPU pipeline FMAs in parallel. The tail loop handles `k` not divisible by 8 (common with quantized blocks), and the remainder loop handles `n` not divisible by 4. This runs 2-3× faster than 1-row-at-a-time on bandwidth-bound GEMV.

**Why not 8 rows?** Register pressure: 8 accumulators + 8 row-weight vectors + `xv` need ~17 SIMD registers, exceeding AVX2's 16 YMM registers and spilling to the stack.

**NR=2 for K-quant formats:** Q4_K, Q5_K, and Q6_K use **NR=2** because of heavier per-block dequantization; Q4_0, Q8_0, BF16, F16, and f32 use **NR=4**. Metal, CUDA, and ROCm apply the same multi-row pattern with NR tuned per format and hardware.

### Performance (from BENCHMARKS.md)

Measured 2026-03-24 on Apple M4 Pro (14-core CPU); full methodology in [BENCHMARKS.md](../BENCHMARKS.md).

| Claim | Source |
|-------|--------|
| Qwen3.5 9B Q8_0 CPU decode: 11.3 tok/s | BENCHMARKS Decode Throughput, M4 Pro |
| Gemma 3 12B Q8_0 CPU decode: 6.3 tok/s | BENCHMARKS Decode Throughput, M4 Pro |
| CPU numbers use all 14 threads (Agave) vs 10 threads (llama.cpp default) | BENCHMARKS Notes |

## Handling Quantized Data

Quantized GEMV must **dequantize inside the loop** to avoid materializing the full f32 matrix.

### Q4_0 Block Memory Layout

Each Q4_0 block encodes 32 elements into 18 bytes: a 2-byte f16 scale followed by 16 bytes of packed nibbles (two 4-bit values per byte).

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph Block["Q4_0 block, 18 bytes total\nencode 32 elements"]
        direction LR
        scale["bytes 0-1\nf16 scale\napplied to all 32 elements"]:::setup
        nibbles["bytes 2-17\n16 packed bytes\n= 32 nibbles (4 bits each)"]:::setup
        scale --- nibbles
    end

    subgraph Byte["Single nibble byte (byte j)"]
        direction TB
        lo["low nibble [3:0]\nelement j\nvalue = (byte & 0xF) - 8"]:::migration
        hi["high nibble [7:4]\nelement j+16\nvalue = (byte >> 4) - 8"]:::migration
    end

    subgraph Decode["Dequantize element"]
        direction TB
        d1["q = nibble - 8\n(center at zero)"]:::sync
        d2["f32 = scale * q\n(apply block scale once)"]:::success
        d1 --> d2
    end

    nibbles -- "byte j" --> Byte
    Byte -- "q0, q1" --> Decode
    scale -- "scale" --> Decode
```

### Example: Q4_0 GEMV (4-bit with f16 scale)

```text
gemvQ4_0(x, w, y, n, k):
    block_size = 32
    nb = ceil(k / block_size)                 # blocks per row

    for row in 0..n:
        sum = 0.0
        row_offset = row * nb * 18            # 18 bytes per Q4_0 block

        for ib in 0..nb:
            block_offset = row_offset + ib * 18
            scale = f16_to_f32(w[block_offset..block_offset+2])   # 2-byte f16 scale
            quant_data = w[block_offset+2 ..]
            x_offset = ib * block_size

            block_sum = 0.0
            for j in 0..16:                   # 16 bytes = 32 nibbles (2 per byte)
                byte = quant_data[j]
                q0 = (byte & 0xF) - 8          # low nibble -> element j
                q1 = (byte >> 4) - 8           # high nibble -> element j + 16
                block_sum += q0 * x[x_offset + j]
                block_sum += q1 * x[x_offset + j + 16]

            sum += scale * block_sum          # scale applied once per block
        y[row] = sum
```

**Implementation:** [`src/backend/kernels/cpu/gemv_q4_0.zig`](../../src/backend/kernels/cpu/gemv_q4_0.zig) (`gemvQ4_0`)

The scalar loop above is simplified; the real kernel processes each 32-element block with V8 SIMD. Applying the scale once per block cuts multiplies by 32x, bit shifts extract nibbles without lookup tables, and the `-8` offset centers values at zero.

## Common Patterns

### Zeroing an Accumulator

```text
v8zero = splat(0.0)
acc = v8zero
```

**Implementation:** [`src/backend/kernels/cpu/gemv_f32.zig`](../../src/backend/kernels/cpu/gemv_f32.zig) (`v8zero`)

### Element-wise Operations

```text
c      = a * b               # c[i] = a[i] * b[i]
sum    = a + b                # element-wise add
scaled = a * splat(2.0)       # multiply by scalar (broadcast)
```

**Implementation:** [`src/backend/kernels/cpu/elementwise.zig`](../../src/backend/kernels/cpu/elementwise.zig) (`add`, `mul`)

### Conditional Operations (Masking)

```text
mask   = a > splat(0.0)                # boolean vector
result = select(mask, a, v8zero)       # result[i] = mask[i] ? a[i] : 0.0
```

Used in ReLU-family activations (max(0, x)):

```text
reluSquared(x):
    zero = splat(0.0)
    i = 0
    while i + 8 <= len(x):
        v = load8(x[i..i+8])
        r = max(v, zero)               # element-wise max
        x[i..i+8] = r * r              # squared for ReLU^2
        i += 8
    while i < len(x):
        v = max(x[i], 0.0)
        x[i] = v * v
        i += 1
```

**Implementation:** [`src/ops/math.zig`](../../src/ops/math.zig) (`applyGelu` uses branch-free `@min`/`@max` clamping; Metal megakernels use `mega_relu_squared` in [`src/backend/kernels/metal/mega_common.metal`](../../src/backend/kernels/metal/mega_common.metal))

### Transcendental Functions

Vectorized math builtins:

```text
exp_v  = exp(v)     # element-wise e^x
sqrt_v = sqrt(v)    # element-wise sqrt(x)
log_v  = log(v)     # element-wise ln(x)
```

Used in Softplus activation (`log(1 + e^x)`):

```text
softplus(x) = log(1.0 + exp(x))     # scalar

softplusVec(x, n):                  # vectorized
    v8one = splat(1.0)
    i = 0
    while i + 8 <= n:
        xv = load8(x[i..i+8])
        x[i..i+8] = log(v8one + exp(xv))
        i += 8
    while i < n:
        x[i] = softplus(x[i])
        i += 1
```

**Implementation:** [`src/ops/math.zig`](../../src/ops/math.zig) (`softplus`)

**Note:** Avoid `@exp` in CUDA/Metal kernels, where it lowers to a slow `libcall`; use native intrinsics (MSL `exp()`, CUDA `__expf()`).

## Performance Considerations

### Cache Locality

Walk memory in layout order (rows then columns for row-major matrices). Sequential loads stay in L1/L2 cache; column-major traversal on a row-major matrix strides by `n_cols` bytes per load, thrashing cache lines.

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph Matrix["Row-major matrix in memory\n(4 cols × 3 rows = 12 floats, 48 bytes)"]
        direction LR
        m00["[0,0]"]:::setup --- m01["[0,1]"]:::setup --- m02["[0,2]"]:::setup --- m03["[0,3]"]:::setup --- m10["[1,0]"]:::setup --- m11["[1,1]"]:::setup --- m12["[1,2]"]:::setup --- m13["[1,3]"]:::setup --- m20["[2,0]"]:::setup --- m21["[2,1]"]:::setup --- m22["[2,2]"]:::setup --- m23["[2,3]"]:::setup
    end

    subgraph Good["Row-major iteration (sequential)"]
        direction LR
        g1["[0,0] [0,1] [0,2] [0,3]"]:::success -- "cache line hit" --> g2["[1,0] [1,1] [1,2] [1,3]"]:::success -- "cache line hit" --> g3["[2,0] [2,1] [2,2] [2,3]"]:::success
    end

    subgraph Bad["Column-major iteration (strided)"]
        direction LR
        b1["[0,0]"]:::danger -- "stride 4 floats\ncache miss" --> b2["[1,0]"]:::danger -- "stride 4 floats\ncache miss" --> b3["[2,0]"]:::danger -- "stride 4 floats\ncache miss" --> b4["..."]:::danger
    end

    Matrix --> Good
    Matrix --> Bad
```

```text
# GOOD: sequential memory access
for row in 0..n_rows:
    for col in 0..n_cols:
        process(matrix[row * n_cols + col])

# BAD: strided access (cache misses)
for col in 0..n_cols:
    for row in 0..n_rows:
        process(matrix[row * n_cols + col])
```

**Implementation:** [`src/backend/kernels/cpu/gemv_f32.zig`](../../src/backend/kernels/cpu/gemv_f32.zig) (`gemvF32` iterates row-major)

### Alignment

Aligned loads are faster (1 cycle vs 2-3 cycles for unaligned on some CPUs):

```text
data = allocator.alloc(f32, n)             # typically 16-byte aligned
data = allocator.alignedAlloc(f32, 32, n)  # force 32-byte alignment
```

**Implementation:** [`src/backend/metal.zig`](../../src/backend/metal.zig) (page-aligned KV cache allocation for zero-copy GPU access)

### Prefetching

For large sequential scans, `@prefetch(ptr, .{ .rw = .read, .locality = 3, .cache = .data })` hints the CPU to prefetch. Agave skips explicit prefetching because the hardware prefetcher already handles sequential GEMV access.

### Avoid Branching in Inner Loops

Branches inside SIMD loops can **serialize** execution. Use `@select`, `@max`, or `@min` instead:

```text
# BAD: branch per element (serializes)
for i in 0..n:
    y[i] = x[i] if x[i] > 0 else 0

# GOOD: SIMD-friendly (no branches)
v8zero = splat(0.0)
i = 0
while i + 8 <= n:
    xv = load8(x[i..i+8])
    y[i..i+8] = max(xv, v8zero)
    i += 8
```

**Implementation:** [`src/ops/math.zig`](../../src/ops/math.zig) (`applyGelu`, branch-free `@min`/`@max`)

## Real-World Example: RMSNorm

RMSNorm is a two-pass reduction: compute RMS, then normalize.

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    input["input[0..n]\n(n f32 values)"]:::setup
    weight["weight[0..n]\n(learned gain per element)"]:::setup

    subgraph Pass1["Pass 1, sum of squares"]
        direction LR
        p1a["@mulAdd(V8, xv, xv, acc)\nfor each 8-element chunk"]:::sync --> p1b["@reduce(.Add, acc)\nhorizontal sum"]:::sync --> p1c["sum_sq\n= Σ input[i]²"]:::migration
    end

    subgraph Scalar["Scalar normalization"]
        direction LR
        s1["rms = sqrt(sum_sq / n + eps)"]:::migration --> s2["scale = 1.0 / rms"]:::migration
    end

    subgraph Pass2["Pass 2, normalize + weight"]
        direction LR
        p2a["@splat(scale)\nbroadcast scalar"]:::sync --> p2b["xv * scale_v\nnormalize chunk"]:::sync --> p2c["normalized * wv\napply weight"]:::sync --> p2d["output[i..i+8]"]:::success
    end

    input --> Pass1
    Pass1 --> Scalar
    Scalar --> Pass2
    input --> Pass2
    weight --> Pass2
```

Simplified below; `norm.zig` uses 4-accumulator unrolling with a stride-32 inner loop to hide FMA latency.

```text
rmsNorm(input, weight, output, n, eps):
    # Pass 1: mean of squares
    acc = splat(0.0)
    i = 0
    while i + 8 <= n:
        xv = load8(input[i..i+8])
        acc = mulAdd(xv, xv, acc)      # acc += xv * xv
        i += 8
    sum_sq = reduce(Add, acc)
    while i < n:
        sum_sq = mulAdd(input[i], input[i], sum_sq)
        i += 1

    rms = sqrt(sum_sq / n + eps)
    scale = 1.0 / rms

    # Pass 2: normalize and apply weight
    scale_v = splat(scale)
    i = 0
    while i + 8 <= n:
        xv = load8(input[i..i+8])
        wv = load8(weight[i..i+8])
        output[i..i+8] = xv * scale_v * wv
        i += 8
    while i < n:
        output[i] = input[i] * scale * weight[i]
        i += 1
```

**Implementation:** [`src/backend/kernels/cpu/norm.zig`](../../src/backend/kernels/cpu/norm.zig) (`rmsNorm`)

This combines 1-instruction `@mulAdd(V8, xv, xv, acc)` squaring, `@reduce(.Add, acc)` for the horizontal sum, a single `@splat(scale)` broadcast, and a fused normalize+weight pass for cache locality. GPU backends can fuse both passes into one kernel via **threadgroup reductions** (parallel sum across threads).

## Activation Sparsity (Sparse GEMV)

After SiLU in FFN layers, ~40% of outputs are near-zero (magnitude < 0.005), wasting ~40% of down-projection GEMV work. Sparse GEMV skips those blocks:

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    gate["gate_proj output\n(n values)"]:::setup
    up["up_proj output\n(n values)"]:::setup

    subgraph SiLU["SiLU activation\nx * sigmoid(x)"]
        direction LR
        act["gate * sigmoid(gate)\nelement-wise"]:::sync
    end

    subgraph Sparsity["~40% near-zero after SiLU\n(magnitude < threshold)"]
        direction LR
        sparse["block 0: |max| = 0.001\nSKIP"]:::danger -.- dense1["block 1: |max| = 0.83\ncompute"]:::success -.- sparse2["block 2: |max| = 0.002\nSKIP"]:::danger -.- dense2["block 3: |max| = 1.2\ncompute"]:::success
    end

    subgraph Check["isBlockSparse (SIMD max-abs)"]
        direction LR
        c1["@reduce(.Max, @abs(xv))\n~1 cycle per 8 elements"]:::sync --> c2{"< threshold?"}
        c2 -- "yes" --> skip["continue\n(skip dequant + dot)"]:::danger
        c2 -- "no" --> compute["normal GEMV block\n(dequant + FMA)"]:::success
    end

    gate --> SiLU
    up --> SiLU
    SiLU -- "element-wise product" --> Sparsity
    Sparsity --> Check
```

```text
for b in 0..nb:                                        # before each weight block
    if isBlockSparse(x, b * block_size, block_size):
        continue                                        # skip dequant + dot entirely
    # ... normal dequant + MAC ...
```

**Implementation:** [`src/backend/kernels/cpu/gemv.zig`](../../src/backend/kernels/cpu/gemv.zig) (`isBlockSparse`, `sparse_threshold`)

`isBlockSparse` runs a SIMD max-abs reduction (~1 cycle per 8 elements); if every input in the block falls below threshold, it skips both dequantization and the dot product.

**Expected effect:** Cuts CPU GEMV work on SiLU models (~40% sparse) with identical output, since the threshold only skips blocks rather than altering values. Exact Qwen3.5 CPU decode deltas are not recorded in `docs/BENCHMARKS.md`; Metal decode figures mentioning sparse GEMV are there instead. Based on [PowerInfer](https://github.com/Tiiny-AI/PowerInfer) and [TurboSparse](https://arxiv.org/abs/2406.05955) (90%+ sparsity on ReLU models; SiLU is lower but still benefits).

**Why CPU only?** GPU kernels are bandwidth-bound, and branch checks cause thread divergence. CPU GEMV is compute-bound (sequential dot products), so skipping blocks saves work directly.

## Gotchas

- **The tail loop is required, not optional cleanup.** If `k` (or `n`) is not a multiple of 8, omitting the scalar tail after the `@Vector(8, f32)` loop does not crash; it silently drops trailing elements. Round test sizes (256, 4096) hide this until an odd hidden dimension or non-multiple-of-8 quantized block boundary runs.
- **`@reduce(.Add)` changes floating-point rounding.** Its pairwise tree sums in a different order than a sequential `for` loop, producing different rounding error. Compare SIMD kernels against scalar references with a tolerance, not bit-for-bit.
- **Thread pool grain can outweigh kernel speed (DS4 case study).** At `parallel_grain=16`, a 32768-row GEMV spawns 2048 tasks; across hundreds of GEMVs per forward pass in SSD-streamed MoE inference, that creates hundreds of thousands of dispatches per token. Raising `parallel_grain` from 16 to 128 on an M4 Pro (14 threads) improved throughput 6-10% across all workloads with no kernel changes. Too low adds dispatch overhead, too high leaves threads idle; sweep `{16, 64, 128, 256, 512}` for your core count (see `parallel_grain` in `cpu.zig`).

---

**In the code:** [src/backend/kernels/cpu/gemv.zig](../../src/backend/kernels/cpu/gemv.zig) (`isBlockSparse`, `sparse_threshold`), [src/backend/kernels/cpu/gemv_f32.zig](../../src/backend/kernels/cpu/gemv_f32.zig), [src/backend/kernels/cpu/gemv_bf16.zig](../../src/backend/kernels/cpu/gemv_bf16.zig), [src/backend/kernels/cpu/norm.zig](../../src/backend/kernels/cpu/norm.zig), [src/ops/mlx.zig](../../src/ops/mlx.zig) (MLX GEMV with factored dequant)

**Next:** [Chapter 10: Memory Safety →](10-memory-safety.md) | **Back:** [Chapter 8: Backends ←](08-backends.md) | **Product docs:** [Architecture](../ARCHITECTURE.md) · [Models](../MODELS.md)

---

## Glossary

**@mulAdd (FMA)**: Single instruction computing a×b+c with no intermediate rounding on hardware FMA units.

**@reduce**: Zig builtin collapsing a SIMD vector to a scalar (e.g., `.Add` for horizontal sum).

**@splat**: Zig builtin broadcasting a scalar to all lanes of a SIMD vector.

**@Vector**: Zig's portable SIMD type mapped to hardware vector registers (e.g., `@Vector(8, f32)` packs 8 f32s).

**activation sparsity**: Near-zero (~40%) post-SiLU activations whose GEMV blocks can be skipped.

**AVX2 (Advanced Vector Extensions 2)**: Intel/AMD 256-bit SIMD instruction set for 8-wide f32 operations.

**cache locality**: Sequential memory access that maximizes CPU cache hits.

**isBlockSparse**: SIMD max-abs check that skips a weight block when all its inputs fall below threshold.

**multi-row GEMV batching**: Computing multiple output rows per batch (NR=2 or NR=4) to amortize loading the input vector.

**NEON**: ARM's 128-bit SIMD instruction set on aarch64 processors.

**NR (Number of Rows)**: Output rows computed per batch in a multi-row GEMV kernel (e.g., NR=4 for Q8_0 on CPU).

**register pressure**: Running out of hardware SIMD registers, forcing spills to slower stack memory.

**tail loop**: Scalar cleanup loop for trailing elements when length is not a multiple of SIMD vector width.
