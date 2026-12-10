# Chapter 13: Batched Dispatch and Fusion

**Prerequisites:** [Chapter 8: Backends](08-backends.md), [Chapter 11: Metal Backend Internals](11-metal-backend-internals.md) (both helpful, not required)

**Time:** ~22 min

> After this chapter you can explain `gemvMulti`, fused ops, and the three-tier megakernel system.

Every GPU kernel dispatch incurs setup overhead: pipeline state, buffer bindings, threadgroup launch, and memory barriers. When operations share an input vector or can run in one pass, **batching** and **fusion** cut redundant dispatches.

## Code Flow

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    X["x (input vector)"]:::setup
    Batch{"ops share x?\n(Q/K/V projections)"}
    Multi["gemvMulti(x, ops, k)\none dispatch per op,\nsame encoder, one barrier"]:::sync
    Single["gemv(x, w, y)\none dispatch, one barrier"]:::migration
    FFN{"gate/up feed\nan activation?"}
    Fused["fused FFN kernel\ngate + up + activation\nin ONE dispatch"]:::success
    Unfused["3 dispatches\ngate, up, siluMul/geluMul"]:::danger

    X --> Batch
    Batch -- "yes" --> Multi
    Batch -- "no" --> Single
    Multi --> FFN
    Single --> FFN
    FFN -- "yes, quant supported\n+ @hasDecl finds kernel" --> Fused
    FFN -- "no" --> Unfused
```

`gemvMulti` groups N shared-input dispatches under one barrier; the fused FFN kernel collapses gate GEMV, up GEMV, and activation into one dispatch with no intermediate VRAM writes.

## The Dispatch Overhead Problem

Each GPU dispatch costs ~5-10 µs of CPU setup before compute starts. Three separate projections pay that cost three times and reload the same input vector from VRAM three times.

```mermaid
sequenceDiagram
    participant CPU
    participant GPU

    note over CPU,GPU: Sequential (unfused), 3 dispatches, 3 barriers

    CPU->>GPU: dispatch Q projection
    GPU->>GPU: load x from VRAM, compute Q
    GPU-->>CPU: barrier (Q done)

    CPU->>GPU: dispatch K projection
    GPU->>GPU: load x from VRAM again, compute K
    GPU-->>CPU: barrier (K done)

    CPU->>GPU: dispatch V projection
    GPU->>GPU: load x from VRAM again, compute V
    GPU-->>CPU: barrier (V done)

    note over CPU,GPU: Batched (gemvMulti), 1 dispatch, 1 barrier

    CPU->>GPU: dispatch Q + K + V together
    GPU->>GPU: load x once, compute Q then K then V
    GPU-->>CPU: barrier (all done)
```

A typical attention layer does:

```text
be.gemv(x, w_q, q, n_q, k)      # Q projection: 1 dispatch + 1 barrier
be.gemv(x, w_k, k_buf, n_k, k)  # K projection: 1 dispatch + 1 barrier
be.gemv(x, w_v, v, n_v, k)      # V projection: 1 dispatch + 1 barrier
# Total: 3 dispatches, 3 barriers
```

**Implementation:** [src/backend/backend.zig](../../src/backend/backend.zig) (`gemv` dispatcher).

**Sequential Dispatch Visualization:**

```
Timeline (unfused):

CPU:   [dispatch Q] [wait] [dispatch K] [wait] [dispatch V] [wait]
                       ▲                   ▲                   ▲
                    barrier             barrier             barrier
GPU:        [Q GEMV]   │   [K GEMV]       │   [V GEMV]       │
                       │                  │                  │
            load x ────┘   load x ────────┘   load x ────────┘
            (3× redundant memory loads, x loaded from VRAM 3 times)

Timeline (batched via gemvMulti):

CPU:   [dispatch Q,K,V together]           [wait once]
                                              ▲
                                           barrier
GPU:        [Q GEMV] [K GEMV] [V GEMV]      │
             ▲        ▲        ▲             │
             └────────┴────────┘─────────────┘
            x loaded from VRAM by each sub-kernel; overhead reduced by batching barriers

Overhead saved: 2 dispatches, 2 barriers
```

**Problem:** All three GEMVs share `x`, loading it from memory three times instead of reusing it. On Apple M4 Metal, each dispatch costs ~5-10 µs (pipeline setup ~5-10 µs, memory barrier ~0 µs because Apple Silicon overlaps work). Across ~210 GEMVs per token on a large model, that is **1-2 ms of pure overhead** per token.

## Batched GEMV: gemvMulti

**Idea:** Dispatch all GEMVs sharing input `x` together. Each GEMV still loads `x` from VRAM, but removing N-1 intermediate barriers cuts CPU overhead and command buffer size.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    X["Input vector x\n(n_embd floats, loaded once)"]:::setup
    GQ["GEMV: W_q @ x\n→ Q buffer"]:::sync
    GK["GEMV: W_k @ x\n→ K buffer"]:::sync
    GV["GEMV: W_v @ x\n→ V buffer"]:::sync
    Bar["Single barrier\n(all ops complete)"]:::migration
    Attn["Attention\ncomputation"]:::success

    X --> GQ
    X --> GK
    X --> GV

    GQ --> Bar
    GK --> Bar
    GV --> Bar

    Bar --> Attn

    subgraph OneDispatch["Single gemvMulti dispatch"]
        GQ
        GK
        GV
    end
```

### GemvOp Structure

```text
GemvOp:
  w: TensorData          # weight matrix (quantized)
  y: [*]f32              # output buffer
  n: usize               # number of output rows
  mlx_scales: ?[*]const u8 = null   # optional MLX companions
  mlx_biases: ?[*]const u8 = null
  mlx_bits: u32 = 0
  mlx_group_size: u32 = 64          # elements per scale/bias pair
```

**Implementation:** [src/backend/backend.zig](../../src/backend/backend.zig) (`GemvOp`).

### Backend Interface

```text
gemvMulti(self: Backend, x, ops, k):
  switch self:
    inline else => |be|: be.gemvMulti(x, ops, k)   # zero vtable overhead
```

**Implementation:** [src/backend/backend.zig](../../src/backend/backend.zig) (`Backend.gemvMulti` dispatcher).

### Usage Example

```text
# attention Q/K/V projection (all share input x)
ops = [
  GemvOp{ w_q, q_buf, n_q * nh },
  GemvOp{ w_k, k_buf, n_kv * nh },
  GemvOp{ w_v, v_buf, n_kv * nh },
]
be.gemvMulti(x, ops, n_embd)   # 1 dispatch instead of 3
```

### Metal Implementation

```text
gemvMulti(self: MetalBackend, x, ops, k):
  for op in ops:
    pipeline = pick pipeline from op.w.dtype (or op.mlx_bits if MLX companions present)
    self.encode(pipeline, buffers = [x, op.w.data, op.y, ...mlx companions], grid)
    # reuses the active command encoder, no barrier per op
  # single barrier inserted once, after the loop
```

**Implementation:** [src/backend/metal.zig](../../src/backend/metal.zig) (`MetalBackend.gemvMulti`).

**Key insight:** All dispatches share one command encoder, letting the GPU overlap them with **one trailing barrier**.

### CPU Implementation

```text
gemvMulti(self: CpuBackend, x, ops, k):
  if pool exists and ops share dtype and n >= 32:
    parallelFor across combined rows of all ops
  else:
    for op in ops: self.gemv(x, op.w, op.y, op.n, k)   # sequential fallback
```

**Implementation:** [src/backend/cpu.zig](../../src/backend/cpu.zig) (`CpuBackend.gemvMulti`).

CPU parallelizes rows across the thread pool when ops share a dtype, falling back to sequential otherwise.

### Performance Impact

**Illustrative `--profile` counters** (large Qwen3.5-class MLX model on Apple Silicon; not a `BENCHMARKS.md` row): `gemvMulti` cuts barriers/token by grouping independent GEMVs under one barrier. Throughput change on Apple Silicon is often near zero because barriers are cheap, whereas on discrete GPUs (NVIDIA, AMD) barriers can flush PCIe, making batching a larger win.

## Fused Operations

**Fusion** combines sequential ops into one kernel to eliminate intermediate VRAM writes.

### Why Fusion Matters

```text
# Unfused: 2 dispatches, 2 memory round-trips
be.add(residual, ffn_out, temp, n_embd)       # write temp to VRAM
be.rmsNorm(temp, norm_w, normalized, n_embd)  # read temp from VRAM

# memory traffic: residual (read) + ffn_out (read) + temp (write+read) + normalized (write) = 4 ops
```

```text
# Fused: 1 dispatch, 1 memory round-trip
be.addRmsNorm(residual, ffn_out, norm_w, normalized, n_embd)

# memory traffic: residual (read) + ffn_out (read) + normalized (write) = 3 ops (25% fewer)
```

**Implementation:** [src/backend/backend.zig](../../src/backend/backend.zig) (`addRmsNorm` interface).

**Savings:** Computing `temp` in registers eliminates its VRAM write and read (2× intermediate memory bandwidth saved).

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph Unfused["Unfused: 2 dispatches, 4 memory ops"]
        direction TB
        R1["residual\n(VRAM read)"]:::setup
        F1["ffn_out\n(VRAM read)"]:::setup
        T1["temp\n(VRAM write)"]:::migration
        T2["temp\n(VRAM read)"]:::migration
        N1["normalized\n(VRAM write)"]:::success

        R1 -->|"Dispatch 1: add"| T1
        F1 -->|"Dispatch 1: add"| T1
        T1 -->|"barrier"| T2
        T2 -->|"Dispatch 2: rmsNorm"| N1
    end

    subgraph Fused["Fused: 1 dispatch, 3 memory ops"]
        direction TB
        R2["residual\n(VRAM read)"]:::setup
        F2["ffn_out\n(VRAM read)"]:::setup
        Reg["sum in registers\n(never touches VRAM)"]:::sync
        N2["normalized\n(VRAM write)"]:::success

        R2 -->|"addRmsNorm\nkernel"| Reg
        F2 -->|"addRmsNorm\nkernel"| Reg
        Reg -->|"norm + scale\nin registers"| N2
    end

    Unfused -. "25% fewer\nmemory ops" .-> Fused
```

### Common Fused Operations in Agave

#### addRmsNorm: Residual + Normalization

```text
addRmsNorm(self: Backend, a, b, weight, output, n, eps)
  a: [*]f32              # residual, modified in-place
  b: [*]const f32         # input to add
  weight: [*]const f32    # norm weight
  output: [*]f32          # normalized output
```

**Implementation:** [src/backend/backend.zig](../../src/backend/backend.zig) (`addRmsNorm` interface).

**Metal kernel:**

```metal
kernel void add_rms_norm_fused(
    device float* a [[buffer(0)]],
    const device float* b [[buffer(1)]],
    const device float* weight [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    // Phase 1: Add (in-place)
    if (tid < n) {
        a[tid] += b[tid];
    }
    threadgroup_barrier(mem_flags::mem_device);  // Ensure all adds complete

    // Phase 2: RMSNorm (reads from a, writes to output)
    // ... (same as standalone rmsNorm)
}
```

**Usage:** After every FFN sub-block:

```text
# Before: residual += ffn(x); x = rmsNorm(residual)
be.add(residual, ffn_out, residual, n_embd)
be.rmsNorm(residual, norm_w, x_normed, n_embd, eps)

# After: fused
be.addRmsNorm(residual, ffn_out, norm_w, x_normed, n_embd, eps)
```

**Impact:** Qwen3.5 saves **64 dispatches/token** (32 layers × 2 residual+norm per layer).

#### siluMul: SwiGLU Activation

```text
siluMul(self: Backend, a, b, out, n)
  a: [*]const f32   # gate input
  b: [*]const f32   # up input
  out: [*]f32       # output
```

**Implementation:** [src/backend/backend.zig](../../src/backend/backend.zig) (`siluMul` interface).

**Formula:** `out[i] = silu(a[i]) * b[i]` where `silu(x) = x * sigmoid(x)`

**Metal kernel:**

```metal
kernel void silu_mul(
    const device float* a [[buffer(0)]],
    const device float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    const float x = a[tid];
    const float silu_x = x / (1.0 + exp(-x));  // SiLU in-register
    out[tid] = silu_x * b[tid];                 // Multiply without storing silu_x
}
```

**Unfused equivalent:**

```text
be.silu(gate, temp, n)    # write temp
be.mul(temp, up, out, n)  # read temp, write out
```

**Fused:** Eliminates `temp`, saving 1 allocation and 2 memory transfers.

**Usage:** SwiGLU FFN:

```text
# gate_out = silu(gate_proj(x)); up_out = up_proj(x); ffn_out = gate_out * up_out
be.gemv(x, w_gate, gate_buf, ff_dim, n_embd)
be.gemv(x, w_up, up_buf, ff_dim, n_embd)
be.siluMul(gate_buf, up_buf, ffn_out, ff_dim)   # fused activation + multiply
```

#### splitQGate: Q+Gate Deinterleaving (GPU Kernel)

**Problem:** DeltaNet (Qwen3.5) stores Q and gate block-interleaved per head:

```
[Q0..Q_{hd-1}, G0..G_{hd-1}] × nh heads
```

Needs to split into:
```
Q: [Q0..Q_{hd-1}] × nh heads
G: [G0..G_{hd-1}] × nh heads
```

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph Input["Input buffer: qg (interleaved, nh heads)"]
        direction LR
        H0["Head 0\nQ0 .. Q_hd-1 | G0 .. G_hd-1\n(stride = hd*2 per head)"]:::setup
        H1["Head 1\nQ0 .. Q_hd-1 | G0 .. G_hd-1"]:::setup
        H2["Head nh-1\nQ0 .. Q_hd-1 | G0 .. G_hd-1"]:::setup
        H0 ~~~ H1 ~~~ H2
    end

    subgraph Kernel["GPU kernel: split_qgate\n(1 thread per element, no sync)"]
        K["tid = h * hd + i\nsrc = h * hd * 2 + i\nq_out[dst] = qg[src]\ng_out[dst] = qg[src + hd]"]:::sync
    end

    subgraph QOut["Output: q_buf (contiguous Q)"]
        direction LR
        Q0["Head 0: Q0..Q_hd-1"]:::success
        Q1["Head 1: Q0..Q_hd-1"]:::success
        Q2["Head nh-1: Q0..Q_hd-1"]:::success
        Q0 ~~~ Q1 ~~~ Q2
    end

    subgraph GOut["Output: g_buf (contiguous Gate)"]
        direction LR
        G0["Head 0: G0..G_hd-1"]:::success
        G1["Head 1: G0..G_hd-1"]:::success
        G2["Head nh-1: G0..G_hd-1"]:::success
        G0 ~~~ G1 ~~~ G2
    end

    Input -->|"read interleaved\nper-head block"| Kernel
    Kernel -->|"write first hd\nelements"| QOut
    Kernel -->|"write second hd\nelements (offset +hd)"| GOut
```

**Naive CPU implementation:**

```text
# CPU: requires be.sync() round-trip (GPU -> CPU -> GPU)
be.sync()   # flush GPU writes to qg_buf
for h in 0..nh:
  src = h * hd * 2
  dst = h * hd
  memcpy(q_out[dst..dst+hd], qg[src..src+hd])
  memcpy(g_out[dst..dst+hd], qg[src+hd..src+2*hd])
# q_out and g_out now hold CPU-copied data
# the next GPU op must re-upload them: 2 more syncs
```

**Cost:** 24 syncs/token (one per DeltaNet layer) × ~200 µs/sync = **4.8 ms/token**.

**Fused GPU kernel:**

```metal
kernel void split_qgate(
    const device float* qg [[buffer(0)]],
    device float* q_out [[buffer(1)]],
    device float* g_out [[buffer(2)]],
    constant uint& hd [[buffer(3)]],
    constant uint& nh [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    const uint h = tid / hd;           // Head index
    const uint i = tid % hd;           // Element within head
    const uint src = h * hd * 2 + i;   // Interleaved source
    const uint dst = h * hd + i;       // Contiguous dest

    q_out[dst] = qg[src];              // First half
    g_out[dst] = qg[src + hd];         // Second half
}
```

**Dispatch:** `be.splitQGate(qg_buf, q_buf, g_buf, hd, nh)` (1 dispatch, 0 syncs).

**Implementation:** [src/backend/backend.zig](../../src/backend/backend.zig) (`splitQGate` interface), [src/backend/kernels/metal/mega_common.metal](../../src/backend/kernels/metal/mega_common.metal) (kernel).

**Impact:** Removes one CPU↔GPU sync per DeltaNet layer, giving a measurable decode gain on large hybrid Qwen3.5-class models (see `--profile` / `BENCHMARKS.md` for exact tok/s deltas). Even a trivial copy warrants a GPU kernel when it avoids a round-trip sync.

#### addScaled: MoE Expert Accumulation

```text
addScaled(self: Backend, src, dst, scale, n)
  src: [*]const f32   # expert output
  dst: [*]f32         # accumulator, modified in-place
  scale: f32          # expert weight
```

**Implementation:** [src/backend/backend.zig](../../src/backend/backend.zig) (`addScaled` interface).

**Formula:** `dst[i] += src[i] * scale`

**Usage:** Mixture of Experts:

```text
memset(moe_out, 0.0)                        # zero accumulator

for expert_id, i in active_experts:
  be.gemv(x, expert_weights[expert_id], expert_out, ff_dim, n_embd)
  be.addScaled(expert_out, moe_out, expert_weights[i], ff_dim)   # accumulate

# no sync needed, moe_out stays on GPU throughout
```

**Alternative (unfused):**

```text
for expert_id, i in active_experts:
  be.gemv(x, expert_weights[expert_id], expert_out, ff_dim, n_embd)
  be.sync()                       # BAD: forces GPU -> CPU
  for j in 0..ff_dim:
    moe_out[j] += expert_out[j] * expert_weights[i]   # CPU accumulation
```

**Cost:** `n_experts` syncs per MoE layer (8 experts × 20 MoE layers = **160 syncs/token**). Fused: zero syncs; accumulation stays on GPU.

## Megakernel System (Three-Tier Architecture)

Enabled via `--megakernel`, the megakernel system cuts dispatch overhead at three tiers, each subsuming the one below: Tier 3 auto-generates a Tier 2 megakernel at runtime from model metadata without hand-written shaders.

```mermaid
graph TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Meta["Model metadata\n(GGUF / SafeTensors)"]:::setup
    T3["Tier 3: Composed megakernel\nmega_compose.zig generates MSL at runtime\nfrom ModelDesc, no hand-written shaders"]:::optional
    T2["Tier 2: True megakernel\nEntire transformer layer in ONE dispatch\n(norm + QKV + RoPE + KV cache + SDPA + FFN)"]:::sync
    T1["Tier 1: Fused FFN\n3 FFN dispatches → 1 dispatch\n(gate GEMV + up GEMV + activation)"]:::migration
    Base["Baseline: gemvMulti + addRmsNorm\nBatched projections, fused residual+norm"]:::success

    Meta --> T3
    T3 -->|"generates"| T2
    T2 -->|"builds on"| T1
    T1 -->|"builds on"| Base

    T3 -. "eliminates\nper-model shader files" .-> T3
    T2 -. "eliminates\nper-layer dispatch overhead" .-> T2
    T1 -. "eliminates\nintermediate VRAM writes" .-> T1

    subgraph Scope["Overhead eliminated at each tier"]
        T1
        T2
        T3
    end
```

### Tier 1: Fused FFN

Combines **gate GEMV + up GEMV + activation** into one dispatch (3→1 per FFN layer). Each threadgroup computes one output element, loads `x` once, runs both dot products in parallel, and applies the activation in registers so intermediate gate and up values never touch VRAM.

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph Before["Before: 3 dispatches per FFN layer"]
        direction LR
        X1["x (input)"]:::setup
        D1["Dispatch 1\ngate_buf = W_gate @ x"]:::migration
        D2["Dispatch 2\nup_buf = W_up @ x"]:::migration
        D3["Dispatch 3\nout = silu(gate_buf) * up_buf"]:::migration

        X1 --> D1
        X1 --> D2
        D1 --> D3
        D2 --> D3
        D1 -. "write gate_buf\nto VRAM" .-> D3
        D2 -. "write up_buf\nto VRAM" .-> D3
    end

    subgraph After["After: 1 dispatch (Tier 1 megakernel)"]
        direction LR
        X2["x (input)"]:::setup
        MK["Single kernel\nload x once per threadgroup\ncompute gate dot product\ncompute up dot product\napply silu in registers\nwrite output"]:::sync
        Out["out (result)"]:::success

        X2 --> MK
        MK --> Out
    end

    Before -. "3 → 1\nfusion" .-> After
```

**Standard FFN:**
```
Dispatch 1: gate_buf = W_gate @ x     (GEMV)
Dispatch 2: up_buf = W_up @ x         (GEMV)
Dispatch 3: out = silu(gate_buf) * up_buf  (siluMul)
```

**Fused:**
```
Dispatch 1: out = silu(W_gate @ x) * (W_up @ x)  (single kernel)
```

**Activation variants:**

- **SiLU** (Qwen 3.5, GLM-4): `out[i] = silu(gate[i]) * up[i]`
- **GELU** (Gemma 3/4): `out[i] = gelu(gate[i]) * up[i]`

**Quantization coverage:**

11 Metal MSL kernels in `megakernel.metal`:
- SiLU: Q8_0, Q4_K, Q5_K, Q6_K, Q4_0, MLX_Q4
- GELU: Q8_0, Q4_K, Q5_K, Q6_K, Q4_0

5 CUDA kernels: SiLU × {Q8_0, Q4_K, Q5_K, Q6_K} + GELU × {Q8_0} (compiled to PTX).

**Performance:**

On small models (0.8-2B), dispatch overhead is a large share of per-token time. Fusing gate+up+activation (3→1) saves ~2 dispatches per FFN layer (totals also include fixed per-token overhead); on 4B+ models, per-dispatch compute dominates and relative gains shrink:

- Qwen 3.5 0.8B Q8_0: 380 -> 332 dispatches/token, +4-7% decode (BENCHMARKS Megakernel Tier 1)
- Gemma 4 E2B Q4_K_M: +93% short decode, -23% prefill (BENCHMARKS Megakernel Tier 1)

### Performance (from BENCHMARKS.md)

Measured 2026-03-24 on Apple M4 Pro ([BENCHMARKS.md](../BENCHMARKS.md)). Tier 1 fused-FFN deltas (`--megakernel`, standard vs. fused, same model and quant):

| Claim | Source |
|-------|--------|
| Qwen3.5 0.8B Q8_0, short decode: 111.7 -> 116.3 tok/s (+4%) | BENCHMARKS Megakernel System, Tier 1 |
| Qwen3.5 0.8B Q8_0, profiled decode: 23.8 -> 25.5 tok/s (+7%) | BENCHMARKS Megakernel System, Tier 1 |
| Largest gains come from mixed-quant models (Q4_K_M) where fused kernels cover every layer type | BENCHMARKS Megakernel System, Tier 1 |

**Supported models:** Qwen 3.5 and Gemma 4 (dense+MoE) on Metal, Qwen 3.5 on CUDA. The `--megakernel` gate in `src/main.zig` rejects other arch/backend pairs.

### Tier 2: True Megakernels

Executes an **entire transformer layer** (norm, Q/K/V projection, RoPE, KV cache append, SDPA, output projection, FFN) in one GPU dispatch, eliminating all per-layer dispatches and barriers.

**Composable building blocks** (`mega_common.metal`, 730 lines, 18 primitives):

```
Primitive categories:
  Sync:        mega_grid_sync (atomic counter barrier)
  Norm:        mega_rms_norm, mega_add_rms_norm
  GEMV:        mega_gemv_q8, mega_gemv_q4k, mega_gemv_q4_0, mega_gemv_q5k, mega_gemv_q6k
  Activation:  mega_silu_mul, mega_gelu_mul, mega_relu_squared, mega_silu_mul_clamp
  Transform:   mega_rope, mega_add
  Sync:        mega_sync_reset (reset atomic counter between stages)
  KV Cache:    mega_kv_append_f32, mega_kv_append_tq (TurboQuant encoding)
  Attention:   mega_sdpa_inline (TQ+ dequant, sparse V, online softmax, GQA)
```

**Grid sync:** All threadgroups launch together and synchronize between phases (e.g., norm to GEMV). Because Metal lacks a grid-level barrier, `mega_grid_sync` increments an atomic counter (`memory_order_relaxed`) and spins until all threadgroups arrive.

**Execution flow (simplified Qwen Q8 example):**

```
Single GPU dispatch:
  1. mega_rms_norm(x, w_norm)          // All TGs cooperate on norm
  2. mega_grid_sync()                   // Barrier
  3. mega_gemv_q8(x, w_qkv, qkv_buf)  // Q/K/V projection
  4. mega_grid_sync()
  5. mega_rope(q, k, pos, theta)       // RoPE on Q and K
  6. mega_kv_append_tq(k, v, cache)    // Append to KV with TurboQuant
  7. mega_grid_sync()
  8. mega_sdpa_inline(q, cache, out)   // SDPA with TQ+ dequant + sparse V
  9. mega_grid_sync()
  10. mega_gemv_q8(attn_out, w_o, proj) // Output projection
  11. mega_add(residual, proj)           // Residual connection
  12. mega_add_rms_norm(...)             // FFN pre-norm
  13. mega_grid_sync()
  14. mega_gemv_q8(x, w_gate, gate)     // FFN gate
  15. mega_gemv_q8(x, w_up, up)         // FFN up
  16. mega_silu_mul(gate, up, ffn_out)   // Activation
  17. mega_grid_sync()
  18. mega_gemv_q8(ffn_out, w_down, out) // FFN down
  19. mega_add(residual, out)            // Final residual
```

**Implementations:**

| Megakernel | Metal | CUDA | ROCm |
|------------|:-----:|:----:|:----:|
| Qwen 3.5 Q8_0 | Yes | Yes | Yes |
| Qwen 3.5 Q4_K | Yes | No | No |
| Gemma 4 Q4_K | Yes | Yes | No |
| Gemma 4 Q8_0 | Yes | Yes | No |

The table lists kernel files on disk; `src/main.zig` gates `--megakernel` to Qwen 3.5 and Gemma 4 on Metal and Qwen 3.5 on CUDA, so ROCm is unreachable from the CLI.

**TurboQuant+ in megakernels:** `mega_kv_append_tq` quantizes KV values inline during append; `mega_sdpa_inline` dequantizes on-the-fly and skips V dequantization where softmax weight is below 1e-6 (sparse V).

**Total megakernel code:** ~4,440 lines across 11 files (6 hand-written Metal per-model kernels, `mega_common.metal`, 3 CUDA, 1 ROCm) plus ~1,050 lines in `mega_compose.zig` (auto-generator).

### Tier 3: Composed Megakernels (Auto-Generated)

`src/backend/mega_compose.zig` generates model-specific MSL at runtime from a `ModelDesc` populated from model metadata, removing the need for hand-written per-model shaders.

**Pipeline:**

```
Model Metadata (GGUF) → ModelDesc → composeMSL() → MSL source → Metal runtime compile
```

**How it works:**

1. Populate `ModelDesc` at model init from GGUF/SafeTensors metadata (dimensions, quant, activation, layer types).
2. Call `mega_compose.composeMSL(&buf, desc)` to emit MSL into a stack buffer.
3. Concatenate the 18 primitives from `mega_common.metal` ahead of the generated MSL.
4. Compile via `compileComposedMegakernel()` (`newLibraryWithSource`).
5. Dispatch via `dispatchMegakernelAuto()` (one GPU dispatch for all layers).

**Handled automatically:**

- Quant dispatch: Q8_0, Q4_K, Q5_K, Q6_K, Q4_0 (selects the matching `mega_gemv_*`)
- Activation: SiLU, GELU, ReLU-squared
- Layer types: SDPA on attention layers; skipped on DeltaNet/MoE/FFN-only layers
- Residual pattern: fused (Qwen `addRmsNorm`) or separate (Gemma `add` + `norm`), plus optional fused post-attention `addRmsNorm`
- Inline SDPA (KV cache append, online softmax, sparse V, GQA) and TurboQuant+ (`mega_kv_append_tq`, `mega_sdpa_inline`)

**Adding a new model** only requires defining a `ModelDesc`:

```text
desc = ModelDesc{
  name: "new_model", n_layers: 32, n_embd: 4096, n_ff: 11008,
  n_head: 32, n_kv: 8, head_dim: 128, rope_dim: 128, rope_theta: 10000.0,
  rms_eps: 1e-6, max_seq_len: 4096, activation: silu, quant: q4_k,
  layer_types: ModelDesc.uniform(32, attention),
}
msl = mega_compose.composeMSL(buf, desc)
metal_be.compileComposedMegakernel(msl)
```

**Implementation:** [src/backend/mega_compose.zig](../../src/backend/mega_compose.zig) (`ModelDesc`, `composeMSL`).

### CLI

```bash
agave model.gguf --megakernel "prompt"     # Use megakernel (Tier 1, 2, or 3)
agave model.gguf "prompt"                  # Standard (default)
```

## When to Fuse vs When to Keep Separate

### Fuse when:

- **Sequential dependency:** A's output feeds B.
- **Temporary intermediate:** No other op consumes it.
- **Memory-bound:** Eliminating the intermediate VRAM round-trip relieves the bottleneck.
- **Simple logic:** Fusion does not create an unwieldy kernel.

Examples: `addRmsNorm` (residual + norm), `siluMul` (activation + multiply).

### Don't fuse when:

- **Reused intermediate:** Other ops read it.
- **Complex control flow:** Fusion hurts readability and debugging.
- **Compute-bound:** Arithmetic, not memory, is the bottleneck.
- **Mismatched thread counts:** e.g., A needs 256 threads/block and B needs 1024.

Example: keep GEMV and RoPE separate; RoPE touches only a subset of GEMV output and uses a different grid size.

## Batched Independent Operations

Batch independent ops (no data dependency) to suppress intermediate barriers.

### beginBatch / endBatch Pattern

```text
# normalize Q and K (independent, can run in parallel)
be.beginBatch()
  be.rmsNormMulti(q_buf, norm_w, nh_q, hd, eps)    # no barrier after
  be.rmsNormMulti(k_buf, norm_w, nh_kv, hd, eps)   # no barrier after
be.endBatch()                                      # single barrier here
```

**Implementation:** [src/backend/backend.zig](../../src/backend/backend.zig) (`beginBatch`, `endBatch` interfaces).

**Metal implementation:**

```text
beginBatch(self: MetalBackend):
  self.batch_mode = true

endBatch(self: MetalBackend):
  self.batch_mode = false
  if active_enc exists: insert memoryBarrier(scope: Buffers)

encode(...):
  ... dispatch kernel ...
  if not batch_mode: insert memoryBarrier(...)   # suppressed while batching
```

**Implementation:** [src/backend/metal.zig](../../src/backend/metal.zig) (`MetalBackend.beginBatch`, `endBatch`, `encode`).

```mermaid
sequenceDiagram
    participant CPU as CPU (Zig)
    participant Enc as Metal Command Encoder
    participant GPU as GPU

    note over CPU,GPU: Without batch mode, N barriers for N independent ops

    CPU->>Enc: encode rmsNormMulti(q_buf)
    Enc->>GPU: dispatch kernel
    Enc->>GPU: memoryBarrier (suppress GPU overlap)
    CPU->>Enc: encode rmsNormMulti(k_buf)
    Enc->>GPU: dispatch kernel
    Enc->>GPU: memoryBarrier

    note over CPU,GPU: With beginBatch / endBatch, 1 barrier for N ops

    CPU->>CPU: beginBatch(), set batch_mode = true
    CPU->>Enc: encode rmsNormMulti(q_buf)
    Enc->>GPU: dispatch kernel
    note right of Enc: barrier suppressed (batch_mode)
    CPU->>Enc: encode rmsNormMulti(k_buf)
    Enc->>GPU: dispatch kernel
    note right of Enc: barrier suppressed (batch_mode)
    CPU->>CPU: endBatch(), set batch_mode = false
    CPU->>Enc: memoryBarrier (single, covers all batched ops)
    Enc->>GPU: barrier
    GPU-->>CPU: all ops visible
```

**When to use:** independent normalizations on separate buffers, RoPE on Q and K (saved ~64 barriers/token in Qwen3.5), or parallel GEMVs when `gemvMulti` does not apply.

## Worked Example: Qwen3.5-Class Optimization Journey

Walkthrough for a large hybrid Qwen3.5-class MLX model (many DeltaNet layers). Counter shapes illustrate `--profile` gains, not a cited `BENCHMARKS.md` measurement or an in-tree "Qwen3.5 27B" checkpoint.

**Initial (naive):** per-DeltaNet-layer CPU↔GPU sync for Q/gate split, separate Q/K/V dispatches (no `gemvMulti`), separate residual+norm dispatches (no `addRmsNorm`), and high dispatch/barrier/sync counts.

**Optimizations applied:**

1. `splitQGate` GPU kernel: removes per-layer Q/gate syncs.
2. `gemvMulti` for Q/K/V: cuts dispatches and barriers for shared-input projections.
3. `addRmsNorm`: fuses residual+norm dispatches.
4. `beginBatch`/`endBatch`: cuts barriers on independent norms and RoPE.

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Start["Baseline: naive dispatch\nhigh syncs/token\nhigh barriers/token\nhigh dispatches/token"]:::danger
    Step1["splitQGate on GPU\nsyncs collapse"]:::migration
    Step2["gemvMulti Q+K+V\nfewer barriers + dispatches"]:::migration
    Step3["addRmsNorm fusion\nfewer residual/norm dispatches"]:::sync
    Final["Batch RoPE/norms\n1 sync for final argmax\nlower CPU encode cost"]:::success

    Start -->|"(1) splitQGate"| Step1
    Step1 -->|"(2) gemvMulti"| Step2
    Step2 -->|"(3) addRmsNorm"| Step3
    Step3 -->|"(4) beginBatch/endBatch"| Final
```

**Final shape:** ~1 sync/token (final argmax), fewer barriers and dispatches, and higher decode throughput from lower CPU encode overhead and command buffer size, even where Metal barriers are cheap.

## Best Practices

### API Design

1. **Batched variants:** `gemvMulti`, `rmsNormMulti`, `ropeBatched`.
2. **Fused ops:** `addRmsNorm`, `siluMul`.
3. **CPU parity:** batched CPU must match sequential execution.

### Implementation

1. **Profile first:** inspect dispatch/barrier/sync counts with `--profile`.
2. **Measure impact:** some changes yield no gain (e.g., barriers on Apple Silicon).
3. **Keep unfused fallbacks** for debugging.

### Supported Models

| Model | Backend | Quant Types | Enable |
|-------|---------|-------------|--------|
| Qwen 3.5 | Metal, CUDA | Q8_0, Q4_K, Q5_K, Q6_K, Q4_0 | `--megakernel` |
| Gemma 4 | Metal | Q8_0, Q4_K, Q5_K, Q6_K, Q4_0 | `--megakernel` |

### Debugging

1. **Validate output:** fused kernels must match unfused output exactly.
2. **Test edge cases:** single element, non-multiple-of-8 sizes.
3. **Check all backends:** Metal-only fusion bugs usually point to missing threadgroup barriers.

## Gotchas

**Missing fused FFN methods fail at compile time, not runtime.** `metal.zig` defines `fusedFfnGateUpSiluQ8` and siblings, while CPU, CUDA, ROCm, and the Linux Metal stub lack some or all of them. Because `Backend` dispatches via `inline else => |be|`, Zig instantiates every branch for every backend variant, so an unguarded `be.fusedFfnGateUpSiluQ8(...)` breaks `zig build` on any backend without it. `mlpLayer()` in [src/models/qwen35.zig](../../src/models/qwen35.zig) (and `gemma4.zig`) guards each call with `if (comptime @hasDecl(@TypeOf(be.*), "fusedFfnGateUpSiluQ8")) { ... }` so only implementing backends compile the fused path.

---

**In the code:** [src/backend/backend.zig](../../src/backend/backend.zig) (gemvMulti, siluMul, addRmsNorm interfaces), [src/backend/metal.zig](../../src/backend/metal.zig) (Metal implementations, `compileComposedMegakernel`, `dispatchMegakernelAuto`), [src/backend/mega_compose.zig](../../src/backend/mega_compose.zig) (Tier 3 composable generator: `ModelDesc`, `composeMSL`), [src/backend/kernels/metal/megakernel.metal](../../src/backend/kernels/metal/megakernel.metal) (Tier 1 fused FFN), [src/backend/kernels/metal/mega_common.metal](../../src/backend/kernels/metal/mega_common.metal) (Tier 2/3 building blocks), [src/backend/kernels/metal/mega_qwen35_q8.metal](../../src/backend/kernels/metal/mega_qwen35_q8.metal) (example true megakernel), [src/models/qwen35.zig](../../src/models/qwen35.zig) (usage examples)

**Related:** [Chapter 11: Metal Backend Internals](11-metal-backend-internals.md#batch-mode-suppressing-intermediate-barriers)

**Next:** [Chapter 14: Format Conventions →](14-format-conventions.md) | **Back:** [Chapter 12: CPU Parallelism ←](12-cpu-parallelism.md) | **Product docs:** [Architecture](../ARCHITECTURE.md)

---

## Glossary

**addRmsNorm**, A fused operation performing residual addition and RMS normalization in a single kernel dispatch.

**addScaled**, A fused operation computing `dst += src * scale` on GPU, used for MoE expert accumulation.

**dispatch overhead**, CPU-side cost (~5-10 µs) of pipeline setup, buffer binding, and kernel launch.

**fusion**, Combining sequential GPU operations into a single kernel so intermediate results stay in registers.

**gemvMulti**, A batched GEMV interface dispatching multiple matrix-vector multiplies sharing the same input vector in a single command.

**GemvOp**, A struct describing one GEMV operation within a gemvMulti batch: weight data, output buffer, and row count.

**mega_grid_sync**, An atomic-counter-based grid-level barrier synchronizing all threadgroups within a megakernel dispatch.

**siluMul**, A fused operation computing `silu(a) * b` in one kernel, eliminating the intermediate activation buffer.

**splitQGate**, A GPU kernel deinterleaving Q and gate values from an interleaved buffer into separate contiguous buffers.

**Tier 1 (Fused FFN)**, Megakernel level combining gate + up + activation into a single dispatch (3→1 per FFN).

**Tier 2 (True Megakernel)**, Megakernel level executing an entire transformer layer in one dispatch using composable building blocks.

**Tier 3 (Composed Megakernel)**, Auto-generated model-specific MSL from a ModelDesc struct; no hand-written shader code needed.
