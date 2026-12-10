# Chapter 6: State Space Models

**Prerequisites:** [Chapter 2: The Transformer](02-the-transformer.md), [Chapter 5: Memory and Caching](05-memory-and-caching.md) (both helpful, not required)

**Time:** ~20 min

> After this chapter you can explain DeltaNet and Mamba-2 recurrences, how hybrid attention/SSM models work, and why SSMs are O(1) per step.

SSMs process sequences in **O(1) time per step with respect to sequence length** (rather than O(n²) across a sequence) by updating a fixed-size **state matrix** instead of re-reading past tokens. [Mamba (Gu & Dao, 2023)](https://arxiv.org/abs/2312.00752) introduced **selective** (input-dependent) parameters for content-aware reasoning:

```
state[t] = decay * state[t-1] + input[t]    (simplified)
output[t] = state[t] @ query[t]
```

The **decay** factor controls how fast old information fades (a leaky bucket). Think of the state matrix as a fixed-size compressed key-to-value table: after "The capital of France is Paris", `state @ query` for "What is the capital of France?" retrieves an approximation of "Paris" because associations overlap and older ones decay. Attention instead stores every K/V explicitly for exact recall.

Example with a 2×2 state matrix tracking two tokens:

```
State starts empty:     S = [[0, 0],
                              [0, 0]]

Token 1: k=[1, 0], v=[0.8, 0.2], decay=0.9
  After decay:          S = 0.9 * S = [[0, 0], [0, 0]]   (nothing to decay)
  Error:                delta = v - S^T @ k = [0.8, 0.2] - [0, 0] = [0.8, 0.2]
  Update:               S += outer(delta, k) = [[0.8, 0], [0.2, 0]]
  Retrieve with q=[1,0]: output = S @ q = [0.8, 0.2]  ✓ recovers v₁

Token 2: k=[0, 1], v=[0.3, 0.9], decay=0.9
  After decay:          S = 0.9 * S = [[0.72, 0], [0.18, 0]]
  Error:                delta = v - S^T @ k = [0.3, 0.9] - [0, 0] = [0.3, 0.9]
  Update:               S += outer(delta, k) = [[0.72, 0.3], [0.18, 0.9]]
  Retrieve with q=[1,0]: output = S @ q = [0.72, 0.18]  ≈ decayed v₁
  Retrieve with q=[0,1]: output = S @ q = [0.3, 0.9]    ✓ recovers v₂

Token 1's information has decayed by 10%. After 100 more tokens, it would
be multiplied by 0.9^100 ≈ 0.00003, effectively gone. This is the
fundamental tradeoff: constant memory, but lossy recall.
```

**Hybrid models** interleave attention every N layers (for exact global recall) with SSM layers (for speed).

### Code Flow

```text
attention step: score(q, every cached k) -> softmax -> weighted sum over all v    # O(n) per token
ssm step:       state = decay(state) + write(k, v); out = read(state, q)         # O(1) per token
```

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph Attention["Transformer Attention (O(n) per token)"]
        direction TB
        KVCache["KV Cache\n(all past tokens)"]:::setup
        QVec["Query vector\n(current token)"]:::setup
        Scores["Dot products\nwith every key"]:::sync
        AttnOut["Weighted sum\nof all values"]:::success
        KVCache --> Scores
        QVec --> Scores
        Scores --> AttnOut
    end

    subgraph SSM["SSM Recurrence (O(1) per token)"]
        direction TB
        State["State matrix S\n(fixed size, ~1,024 KB)"]:::setup
        NewTok["New token\nx[t]"]:::setup
        Decay["Decay old state\nS *= exp(a * dt)"]:::migration
        Update["Write new info\nS += outer(v, k)"]:::sync
        Read["Read via query\nout = S @ q"]:::success
        State --> Decay
        NewTok --> Decay
        Decay --> Update
        Update --> Read
    end

    Past100K["100K past tokens"]:::setup --> KVCache
    Past100K -. "compressed into" .-> State

    AttnOut -.->|"O(n) work / token"| Compare["Same past information,\ndifferent access strategy"]:::optional
    Read -.->|"O(1) work / token"| Compare
```

## Causal Convolution

DeltaNet and Mamba-2 preprocess inputs with **causal convolution**: a sliding window with learned weights that reads only past positions (never future tokens):

```
conv_out[t] = sum(conv_weight[k] * input[t-k] for k in 0..d_conv)
```

With `d_conv=4`, each output combines the current token and the 3 prior ones, held in a fixed-size circular **ring buffer** (overwriting the oldest slot for zero hot-path allocation):

```
Ring buffer: [input[t-3], input[t-2], input[t-1]]
New input:   input[t]
Output:      w[0]*buf[0] + w[1]*buf[1] + w[2]*buf[2] + w[3]*input[t]
Shift left:  buffer becomes [input[t-2], input[t-1], input[t]]
```

Agave fuses the convolution with SiLU in one pass.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph Weights["Learned conv weights (d_conv = 4)"]
        direction LR
        W0["w[0]\noldest"]:::setup --- W1["w[1]"]:::setup --- W2["w[2]"]:::setup --- W3["w[3]\nnewest"]:::setup
    end

    subgraph RingBuf["Ring buffer, circular, fixed allocation"]
        direction LR
        B0["buf[t-3]\nslot 0"]:::setup --- B1["buf[t-2]\nslot 1"]:::setup --- B2["buf[t-1]\nslot 2"]:::setup --- B3["x[t]\nslot 3 (new)"]:::setup
    end

    subgraph Multiply["Element-wise multiply and sum"]
        direction LR
        P0["w[0] × buf[t-3]"]:::sync --> Sum["Σ = conv_out[t]"]:::migration
        P1["w[1] × buf[t-2]"]:::sync --> Sum
        P2["w[2] × buf[t-1]"]:::sync --> Sum
        P3["w[3] × x[t]"]:::sync --> Sum
    end

    subgraph Advance["Next step, oldest slot overwritten"]
        direction LR
        A0["buf[t-2]\nslot 0"]:::migration --- A1["buf[t-1]\nslot 1"]:::migration --- A2["x[t]\nslot 2"]:::migration --- A3["x[t+1]\nslot 3 (new)"]:::migration
    end

    Weights --> Multiply
    RingBuf --> Multiply
    Sum -->|"SiLU(conv_out[t])"| Out["fused output"]:::success
    RingBuf -->|"head pointer\nadvances by 1"| Advance
```

## DeltaNet (Qwen3.5)

DeltaNet applies the delta rule for associative memory ([Schlag et al., 2021](https://arxiv.org/abs/2102.11174); [Yang et al., 2024](https://arxiv.org/abs/2406.06484)), replacing O(n²) attention (10 billion pairwise comparisons at 100K tokens) with a **linear-complexity recurrence** where each step updates only the previous state.

Each V-head maintains `S[v_dim, k_dim]` updated via self-correcting **outer-product** (column × row) writes proportional to the error `(v - S^T * k)`: information in `v` missing from the state is added with high weight.

**Per-timestep algorithm for each V-head `h`:**

```
1. Decay: S[h] *= exp(ssm_a[h] * softplus(alpha[h] + dt_bias[h]))
   - ssm_a is negative → decay < 1 → state exponentially forgets

2. Delta update:
   sk[vi] = sum_ki(S[h, vi, ki] * k[ki])    // project state onto current key
   delta[vi] = beta[h] * (v[vi] - sk[vi])    // error signal
   S[h, vi, ki] += k[ki] * delta[vi]         // outer product update

3. Output:
   out[vi] = sum_ki(S[h, vi, ki] * q[ki]) / sqrt(head_k_dim)
```

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Input["Input token x[t]"]:::setup --> QKV["Q / K / V projections"]:::sync
    QKV --> Q["Query q\n(what to retrieve)"]:::setup
    QKV --> K["Key k\n(what to write)"]:::setup
    QKV --> V["Value v\n(what to store)"]:::setup

    State["State matrix S\n(accumulated memory)"]:::setup --> Decay["Step 1: Decay\nS *= exp(a * softplus(alpha))"]:::migration
    Decay --> SK["sk = S^T @ k\n(what state already knows about k)"]:::sync
    V --> Delta["Step 2: Error signal\ndelta = beta * (v - sk)"]:::migration
    SK --> Delta
    Delta --> Update["Step 3: Outer product update\nS += outer(delta, k)\n(correct the state)"]:::sync
    Update --> State
    Update --> Output["Step 4: Output\nout = S @ q / sqrt(k_dim)"]:::success
    Q --> Output
    Output --> Gate["Multiply by SiLU(z) gate"]:::optional
```

- **GQA:** Tiled head mapping (`kh = h % num_k_heads`) for GGUF and SafeTensors (`kqv_order` is always false for Qwen3.5).
- **Split order:** Post-conv1d output splits as `[Q | K | V]` (llama.cpp convention).
- **Gating:** Recurrence output passes through per-head RMS norm, then multiplies by `SiLU(z)` from a separate gate projection.

## Mamba-2 (Nemotron-H)

[Mamba-2 (Dao & Gu, 2024)](https://arxiv.org/abs/2405.21060) computes an input-dependent timestep `dt` (**discretization**), letting the model selectively remember or forget.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Input["Input x[t]"]:::setup --> DT["dt projection\n(learned, per-head)"]:::setup
    Input --> B["B projection\n(what to write)"]:::setup
    Input --> C["C projection\n(what to read)"]:::setup
    Input --> D["D skip\n(direct passthrough)"]:::optional

    DT --> Decay["decay = exp(ssm_a * dt)\n(input-dependent forget rate)"]:::migration
    State["State S[h]\n(fixed-size memory)"]:::setup --> DecayState["Decay: S *= decay"]:::migration
    Decay --> DecayState
    B --> WriteIn["Write: S += x * dt * B^T\n(add new info)"]:::sync
    DecayState --> WriteIn
    WriteIn --> State

    C --> ReadOut["Read: y = S @ C\n(query the state)"]:::sync
    WriteIn --> ReadOut
    D --> Skip["y += D * x\n(skip connection)"]:::optional
    ReadOut --> Skip
    Skip --> Output["Output y[t]"]:::success
```

**Per-head recurrence:**

```
dt_h = softplus(dt_raw[h] + dt_bias[h])     // input-dependent timestep
decay = exp(ssm_a[h] * dt_h)                // decay < 1

For each state element [i, j]:
  S[h][i][j] = decay * S[h][i][j] + x[i] * dt_h * B[j]   // state update
  y[i]       = sum_j(S[h][i][j] * C[j]) + D[h] * x[i]    // output + skip
```

Differences from DeltaNet:
- Input-dependent **B/C projections** (**selectivity** from the current input, beyond fixed decay)
- **D skip connection** directly from input to output
- **Group structure**: B and C shared within head groups, with **group RMS norm** on output (not per-head)

## Why SSMs are Faster

Attention re-reads every prior token each step; SSMs update a fixed-size state.

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph TransformerMem["Transformer memory, grows with context"]
        direction LR
        T1K["Token 1\nK, V stored"]:::setup --- T2K["Token 2\nK, V stored"]:::setup --- TdotK["..."] --- T32KK["Token 32,000\nK, V stored"]:::setup
        QNew1["Query (new token)"]:::setup --> ScanAll["Scan ALL 32,000 entries\n= 2M multiply-adds / head"]:::sync
    end

    subgraph SSMMem["SSM memory, always the same size"]
        direction LR
        SMatrix["State matrix S\n128 × 128 = 16,384 floats\n(1,024 KB for 16 heads)"]:::setup
        QNew2["New token"]:::setup --> UpdateS["One state update\n~32,768 multiply-adds / head"]:::sync
        UpdateS --> SMatrix
        SMatrix --> UpdateS
    end

    Past["100K past tokens"]:::setup --> TransformerMem
    Past -. "compressed into fixed box" .-> SSMMem
```

| Aspect | Transformer Attention | SSM Recurrence |
|--------|----------------------|----------------|
| Memory per token | O(n), stores all K/V vectors | O(1), fixed state matrix |
| Compute per token | O(n), dot product with all keys | O(d²), state update (constant) |
| At 100K tokens | 100K dot products per head | Same as at 100 tokens |
| Long-range memory | Exact, every past token accessible | Lossy, old information decays |

Cost comparison for token 32,001 (16 heads, head_dim=64):

```
Attention layer:
  Per head: Q (64 floats) dot-product with 32,000 cached K vectors
  = 32,000 × 64 = 2,048,000 multiply-adds per head
  × 16 heads = 32.8M multiply-adds
  KV cache read: 32,000 × 128 × 16 × 2 bytes ≈ 125 MB scanned

SSM layer:
  Per head: decay state (128×128 = 16,384 muls), outer product update (16,384 muls)
  = ~32,768 multiply-adds per head
  × 16 heads = 524K multiply-adds
  State read: 128 × 128 × 16 × 4 bytes = 1,024 KB

Ratio: attention does 250× more work at 32K context.
         At 128K context, it's 1000× more.
```

The tradeoff is lossy long-range recall: a fixed 128×128 state (16,384 floats/head, 1,024 KB total) compresses 125 MB of history, so a fact 10,000 tokens back scales by decay^10,000 and fades. Attention keeps exact lookup by scanning every cached K/V.

Hybrid models combine both: SSM layers for speed, periodic attention layers as exact-recall checkpoints. Published Qwen3.5 places full attention every 4th layer (48 SSM, 16 attention across 64 layers); Agave auto-detects the pattern per layer via `layer_is_deltanet[i] = f.layerTensor(i, "attn_qkv.weight") != null`, so other layer counts and ratios work automatically.

## State Matrix Visualization

For DeltaNet with `head_v_dim=128` and `head_k_dim=128`:

```
State S[h]: 128×128 matrix = 16,384 floats per head
           ┌─────────────────────────┐
    v_dim  │ Accumulated K→V mapping │ 128 rows
     ↓     │ via outer product       │
           │ updates with decay      │
           └─────────────────────────┘
                   k_dim → 128 cols

Each timestep:
  1. Decay entire matrix by exp(a * softplus(alpha))
  2. Compute error: delta = beta * (v - S^T @ k)
  3. Update: S += outer(delta, k)
  4. Output: o = S @ q / sqrt(k_dim)
```

State per layer: `num_v_heads × v_dim × k_dim × 4 bytes`. For Qwen3.5 0.8B: 16 × 128 × 128 × 4 = 1,024 KB per SSM layer, negligible next to a KV cache.

## Hardware Considerations

SSM recurrence is **sequential** across tokens because each step depends on the prior state:
- **Prefill**: SSM layers step token-by-token instead of batching via GEMM like attention.
- **Decode**: one state update per token shifts the bottleneck to attention layers.
- **GPU dispatch**: Metal, Vulkan, WebGPU, and ROCm run full DeltaNet recurrence on GPU. CUDA uses `deltanet_recurrence_kernel` when present in PTX (`zig build ptx`), else `CudaBackend.deltaNet` falls back to CPU (`src/backend/cuda.zig`); conv1d and gate/beta prep stay on CPU in both CUDA paths. The recurrence parallelizes across v-heads (one head per thread) and is compute-bound.

## Hybrid Layer Patterns

In the 64-layer Qwen3.5 stack, every 4th layer is full attention (16 total) and the other 48 are DeltaNet SSM layers; variants with different counts are auto-detected from the model file:

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Input["Token embedding"]:::setup

    subgraph Block0["Layers 0–3"]
        direction TB
        L0["Layer 0\nDeltaNet SSM"]:::setup --> L1["Layer 1\nDeltaNet SSM"]:::setup --> L2["Layer 2\nDeltaNet SSM"]:::setup --> L3["Layer 3\nFull Attention ✦"]:::migration
    end

    subgraph Block1["Layers 4–7"]
        direction TB
        L4["Layer 4\nDeltaNet SSM"]:::setup --> L5["Layer 5\nDeltaNet SSM"]:::setup --> L6["Layer 6\nDeltaNet SSM"]:::setup --> L7["Layer 7\nFull Attention ✦"]:::migration
    end

    subgraph BlockMid["Layers 8–59  (pattern repeats × 13)"]
        direction TB
        LM["SSM → SSM → SSM → Attention ✦\nevery 4th layer is attention"]:::setup
    end

    subgraph Block60["Layers 60–63"]
        direction TB
        L60["Layer 60\nDeltaNet SSM"]:::setup --> L61["Layer 61\nDeltaNet SSM"]:::setup --> L62["Layer 62\nDeltaNet SSM"]:::setup --> L63["Layer 63\nFull Attention ✦"]:::migration
    end

    Input --> Block0 --> Block1 --> BlockMid --> Block60

    LegSSM["DeltaNet SSM, O(d²) per token\n48 layers, fast state update"]:::setup
    LegATN["Full Attention ✦, O(n) per token\n16 layers, exact recall checkpoint"]:::migration
```

| Model | Pattern | Rule |
| :--- | :--- | :--- |
| Qwen3.5 | DeltaNet + Attention | Attention every 4th layer |

Layer types load from model header **metadata** at init and dispatch inside `forward()`.

**Mamba-2 vs. DeltaNet:** DeltaNet uses delta-rule outer-product updates; Mamba-2 uses selective-state-space recurrence with causal conv1d and discretized dt gating. Agave previously supported Mamba-2 via Nemotron-H and Nemotron-Nano (both removed), leaving DeltaNet in [`src/models/qwen35.zig`](../../src/models/qwen35.zig) as the sole in-tree recurrence, built on shared primitives in [`src/ops/ssm.zig`](../../src/ops/ssm.zig).

## Gotchas

- **Lossy recall is inherent, not a decay-tuning bug.** Treating SSM state like a KV cache for facts thousands of tokens back yields plausible wrong answers (not errors) once associations decay below the fixed matrix's noise floor. Exact long-range recall requires hybrid attention checkpoints, not a smaller decay constant.
- **Recurrence cannot parallelize across tokens.** Because each step depends on the prior state, prefill cannot run one sequence-wide GEMM for SSM layers. Parallelizing the recurrence across tokens instead of heads skips intermediate state accumulation and produces wrong results, not just slower code.

---

**In the code:** [src/ops/ssm.zig](../../src/ops/ssm.zig) (causalConv1dSilu, mamba2Recurrence, groupRmsNormSiluGate), [src/backend/kernels/cpu/deltanet.zig](../../src/backend/kernels/cpu/deltanet.zig) (DeltaNet recurrence), [src/models/qwen35.zig](../../src/models/qwen35.zig) (hybrid dispatch)

**Math reference:** [Convolution (1D Causal)](appendix-math.md#convolution-1d-causal), [Outer Product](appendix-math.md#outer-product), [Softplus](appendix-math.md#softplus)

**Next:** [Chapter 7: Sampling →](07-sampling.md) | **Back:** [Chapter 5: Memory and Caching ←](05-memory-and-caching.md) | **Product docs:** [Architecture](../ARCHITECTURE.md)

---

## Glossary

- **causal convolution**: Sliding-window weighted sum over past positions only.
- **d_conv**: Width of the causal convolution window (e.g., 4 = current + 3 past inputs).
- **decay factor**: Per-step multiplier < 1 on the state matrix so older entries fade exponentially.
- **DeltaNet**: Linear-complexity recurrence using delta-rule outer-product updates for associative memory.
- **delta rule**: Update proportional to the error between target value and current state prediction.
- **discretization (dt)**: Input-dependent timestep controlling state decay and write strength.
- **hybrid model**: Architecture interleaving attention layers (exact recall) with SSM layers (speed).
- **linear-complexity recurrence**: Step running in O(d²) (constant in sequence length), unlike O(n) attention.
- **Mamba-2**: SSM using input-dependent discretization (dt) for selective retention.
- **outer product**: Column vector times row vector, writing key-value associations into the state matrix.
- **recurrence**: Sequential computation where each step depends on the prior state.
- **ring buffer**: Fixed-size circular array overwriting the oldest entry to avoid reallocation.
- **SSM (State Space Model)**: Sequence model summarizing past tokens in a fixed-size state matrix in O(1) per step.
- **state matrix**: Fixed-size per-head matrix (e.g., 128×128) storing decayed key-value associations.
