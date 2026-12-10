# Chapter 3: Feed-Forward Networks

**Prerequisites:** [Chapter 2: The Transformer](02-the-transformer.md)

**Time:** ~15 min

> After this chapter you can explain SwiGLU, activation functions, Mixture-of-Experts routing, and megakernel fusion.

The **FFN (Feed-Forward Network)** is the second sublayer in each transformer layer. "Feed-forward" means data flows one way (input → hidden layer → output) with no loops or recurrence (unlike **RNNs**, Recurrent Neural Networks, which feed outputs back as inputs). While attention mixes information across tokens, the FFN processes each token position **independently**.

**Why the FFN stores "knowledge":** The FFN expands the hidden state to a larger intermediate dimension (for example, 2304 → 9,216 in Gemma4 E2B), applies a nonlinear activation, and compresses back. [Geva et al. (2021)](https://arxiv.org/abs/2012.14913) showed that up-projection rows act as **pattern detectors** firing on specific input patterns ("capital of [country]", "past tense verb", "python function definition"), while corresponding down-projection rows add the associated output (such as the capital's embedding direction) and the gate controls which patterns fire. Its 9,216 intermediate neurons act as independent "if pattern X, then add Y" slots where factual associations live: attention routes information between positions, and the FFN transforms it at each position.

## SwiGLU

The standard FFN structure in modern transformers:

### Code Flow

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Input["Hidden State\n(e.g. 2304 floats)"]:::setup
    Gate["gate_proj\n(2304 → 9216)"]:::sync
    Up["up_proj\n(2304 → 9216)"]:::sync
    Act["SiLU activation\nx * sigmoid(x)"]:::migration
    Mul["Element-wise\nmultiply ⊗"]:::migration
    Down["down_proj\n(9216 → 2304)"]:::sync
    Output["FFN Output\n(2304 floats)"]:::success

    Input --> Gate
    Input --> Up
    Gate --> Act
    Act --> Mul
    Up --> Mul
    Mul --> Down
    Down --> Output

    subgraph Gate Mechanism
        Act
        Mul
    end
```

```text
silu(xW_g) ⊙ (xW_u) → W_d
```

```
FFN(x) = down_proj(activation(gate_proj(x)) * up_proj(x))
```

Each FFN call runs three matrix multiplies, expanding to an **intermediate dimension** (typically 4-8× the hidden size) and projecting back. In `activation(gate_proj(x)) * up_proj(x)`, an **activation function** (such as SiLU or GELU) applies an element-wise nonlinear transform to `gate_proj`, which multiplies element-wise with `up_proj` to gate how much passes through. This gating structure is a **GLU** (Gated Linear Unit). **SwiGLU** ([GLU Variants Improve Transformer, Shazeer 2020](https://arxiv.org/abs/2002.05202)) uses **SiLU** (Sigmoid Linear Unit, or Swish) as the activation (**Swi**sh + **GLU**).

## Activation Functions

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Input["Input value x"]:::setup
    SiLU["SiLU / Swish\nx · sigmoid(x)\n\nSmooth, passes positive,\ndampens negative"]:::migration
    GELU["GELU\n≈ 0.5x(1 + tanh(...))\n\nSimilar to SiLU,\nGaussian-weighted"]:::migration
    ReLU2["ReLU²\nmax(0, x)²\n\nHard zero cutoff,\nsquared positives"]:::migration
    Sigmoid["Sigmoid\n1 / (1 + e^-x)\n\nOutput in (0, 1)\nUsed for gates/routing"]:::migration
    FFN["FFN gate\n(most models)"]:::success
    FFN2["FFN gate\n(Gemma 3)"]:::success
    FFN3["FFN gate\n(Nemotron-Nano MoE)"]:::success
    Router["MoE router\n(GLM-4)"]:::success

    Input --> SiLU
    Input --> GELU
    Input --> ReLU2
    Input --> Sigmoid
    SiLU --> FFN
    GELU --> FFN2
    ReLU2 --> FFN3
    Sigmoid --> Router
```

| Function | Formula | Used by |
| :--- | :--- | :--- |
| **SiLU/Swish** | `x * sigmoid(x)` = `x / (1 + exp(-x))` | Most FFN layers, conv1d, SSM gating |
| **GELU** | `0.5x(1 + tanh(sqrt(2/pi)(x + 0.044715x³)))` (tanh approx.) | Gemma3 FFN |
| **Softplus** | `log(1 + exp(x))`, linear for x>20 | SSM dt computation |
| **Sigmoid** | `1 / (1 + exp(-x))` | DeltaNet beta, attention gate, MoE routing |
| **ReLU²** | `max(0, x)²` | Nemotron-Nano MoE FFN |

**Clamped SwiGLU** (GPT-OSS MoE): Clamps values to `[-7.0, +7.0]` to prevent overflow during mixed-precision (e.g., 16-bit and 32-bit) expert computation.

## Mixture of Experts (MoE)

Standard transformers apply the same FFN weights to every token. MoE models maintain multiple FFN experts and a learned **router** that scores and selects a subset per token:

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Token["Token hidden state\n(e.g. 4096 floats)"]:::setup
    Router["Router\nhidden @ gate_weight\n→ 128 scores"]:::sync
    Norm["Softmax normalize\nselected scores\n→ weights [0.19, 0.18, ...]"]:::migration
    E3["Expert 3\n'programming'\nFFN(hidden)"]:::sync
    E1["Expert 1\n'syntax'\nFFN(hidden)"]:::sync
    E87["Expert 87\n'nouns'\nFFN(hidden)"]:::sync
    Edots["... 3 more\nexperts ..."]:::sync
    Shared["Shared Expert\n(always active)\nFFN(hidden)"]:::optional
    Sum["Weighted sum\nΣ weight_i · expert_i(x)"]:::migration
    Output["FFN Output"]:::success

    Token --> Router
    Router -->|"top-6\nscores"| Norm
    Norm --> E3
    Norm --> E1
    Norm --> E87
    Norm --> Edots
    Token --> Shared
    E3 -->|"× 0.193"| Sum
    E1 -->|"× 0.182"| Sum
    E87 -->|"× 0.169"| Sum
    Edots -->|"× ..."| Sum
    Shared -->|"+ 1.0"| Sum
    Sum --> Output
```

```
1. Router: scores = softmax(hidden @ gate_weight)     # score each expert (Qwen 3.5 MoE: softmax+top-8; GPT-OSS: top-4 then softmax)
2. Select: top_k = top-8 experts by score             # pick best K
3. Normalize: weights = softmax(top_k_scores)         # normalize selected
4. Compute: output = Σ weight[i] * expert_i(hidden)   # weighted sum (each expert's output multiplied by its weight, then added together)
5. Shared: output += shared_expert(hidden)             # always-active (if present)
```

**Route note:** Selection and weighting can use different scores. Nemotron-Nano and GLM-4 add a per-expert **bias** to raw router scores before `topKExperts` (`src/ops/math.zig`) to steer selection toward under-used experts (a training-time load-balancing signal), while still weighting each selected expert's output by its unbiased score so the bias does not distort output magnitude. `topKExperts` breaks ties by lowest index, so routing is not symmetric under expert reordering.

MoE delivers large-model capacity (30B total parameters) at small-model compute cost (3B active per token).

**Worked example** (Nemotron-Nano: 128 experts, top-6 routing, 1 shared expert):

```
Input: hidden state for the word "Python" (after attention)

1. Router scores = sigmoid(hidden @ gate_weight)   # 128 scores
   Expert scores: [0.02, 0.85, 0.11, 0.91, 0.03, ..., 0.78, ..., 0.44]
                          ↑exp1        ↑exp3                ↑exp87

2. Top-6 by score: experts [3, 1, 87, 120, 15, 42]
   Raw scores:     [0.91, 0.85, 0.78, 0.72, 0.68, 0.55]

3. Normalize + scale: weights = [s/Σs] × 2.5 (L1 norm, then routed_scaling_factor)
              Σs = 0.91+0.85+0.78+0.72+0.68+0.55 = 4.49
              weights = [0.507, 0.473, 0.434, 0.401, 0.379, 0.306]

4. Run each expert's FFN:
   out = 0.193 × expert_3(hidden) + 0.182 × expert_1(hidden) + ...

5. Add shared expert (always active):
   out += shared_expert(hidden)

Result: 7 FFN evaluations (6 routed + 1 shared) instead of 128.
        Expert 3 might specialize in "programming", expert 87 in "nouns".
```

Expert selection uses stack-allocated arrays, keeping zero heap allocations on the hot path.

| Model | Routed Experts | Top-K | Shared Expert | Routing |
| :--- | :--- | :--- | :--- | :--- |
| Qwen 3.5/3.6 MoE | 256 | 8 | Yes (1) | Softmax |
| GPT-OSS | 32 | 4 | No | Softmax |
| GLM-4 | varies | varies | Yes (1) | Sigmoid (independent gates) |
| Nemotron-Nano | 128 | 6 | Yes (1, 2x routed FFN dim) | Sigmoid |
| Gemma 4 26B-A4B | 128 | 8 | No (dual path: dense + MoE per layer) | Softmax |

**Sigmoid routing** (GLM-4): Expert gates are evaluated independently rather than competing for softmax probability mass, so multiple experts can activate strongly together.

**Shared expert** (Nemotron-Nano): Always active regardless of router output, providing a consistent baseline contribution for every token.

### MoE Sparse Activation: Dense vs. MoE Compute

MoE relies on **sparse activation**: only K of N experts run per token.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph Dense["Dense 30B, every weight active"]
        D_in["Token\nhidden state"]:::setup
        D_FFN["Single FFN\n30B parameters\nALL active"]:::sync
        D_out["Output\n30B multiplies\nper token"]:::success

        D_in --> D_FFN
        D_FFN --> D_out
    end

    subgraph MoE["MoE 30B, sparse activation"]
        M_in["Token\nhidden state"]:::setup
        M_Router["Router\n(tiny: ~0.01B)"]:::sync
        M_E1["Expert A\n~0.23B active"]:::sync
        M_E2["Expert B\n~0.23B active"]:::sync
        M_Idle["Experts 3–128\n~29.5B weights\nidle in memory"]:::optional
        M_out["Output\n~0.5B multiplies\nper token"]:::success

        M_in --> M_Router
        M_Router -->|"top-2 selected\nout of 128"| M_E1
        M_Router -->|"top-2 selected\nout of 128"| M_E2
        M_Router -.->|"126 experts\nNOT activated"| M_Idle
        M_E1 --> M_out
        M_E2 --> M_out
    end

    Dense ---|"same\noutput quality"| MoE
```

```
Dense 30B model:       30B multiplies per token   (all weights active)
MoE 30B (top-2/128):  ~0.5B multiplies per token  (2 experts active)
                        ↑ 60x fewer operations, similar quality
Tradeoff: 30B weights still occupy memory, only the compute is sparse.
```

| | Weights resident in memory | Compute active per token |
| :--- | :--- | :--- |
| Dense 30B | 30B (100%) | 30B (100%) |
| MoE 30B (top-2/128) | 30B (100%) | ~0.5B (~1.7%) |

Memory footprint stays identical; only the multiply count drops. All expert weights must remain resident in memory even while idle: a 128-expert MoE stores 128× one expert's FFN weights while activating only 2× per token.

### Expert Weight Layout

Expert weights are stored as 3D tensors `[n_experts, rows, cols]`, separated by an **expert stride** (byte offset between consecutive experts):

```
expert_stride = dims[1] * dims[2]    (for 3D [n_experts, rows, cols]: per-expert = rows × cols, element count only)
expert_data = base_ptr + expert_id * stride
```

> **Note:** That formula yields element count per expert (valid for float/packed formats). For quantized formats (Q4_K, Q8_0, etc.), block headers mean the raw `dims[0] * dims[1]` product is not the byte stride; a format-aware function computes it.

Some models fuse `gate_up_exps` (gate and up concatenated per expert) to reduce tensor count; GEMV dispatch slices it into gate and up halves.

### Batched Expert Dispatch

When experts share an input vector (typical in decode), Agave batches their gate+up GEMVs into one `gemvMulti` call, parallelizing all output rows in a single thread-pool dispatch:

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph Sequential["Sequential dispatch, 2 thread pool calls"]
        S_in["Input vector x\n(shared by all experts)"]:::setup
        S_D1["Dispatch 1\ngate_proj expert A\nthread pool: serialize"]:::migration
        S_W1["Wait for completion"]:::danger
        S_D2["Dispatch 2\nup_proj expert A\nthread pool: serialize"]:::migration
        S_W2["Wait for completion"]:::danger
        S_D3["Dispatch 3..N\nrepeat for expert B, C...\n2 calls per expert"]:::migration

        S_in --> S_D1
        S_D1 --> S_W1
        S_W1 --> S_D2
        S_D2 --> S_W2
        S_W2 --> S_D3
    end

    subgraph Batched["gemvMulti, 1 thread pool call"]
        B_in["Input vector x\n(shared by all experts)"]:::setup
        B_ops["Build GemvOp array\nop[0]: gate expert A\nop[1]: up expert A\nop[2]: gate expert B\nop[3]: up expert B\n..."]:::migration
        B_dispatch["gemvMulti dispatch\nall output rows\nin parallel"]:::sync
        B_gate_A["gate buf A\n(parallel)"]:::sync
        B_up_A["up buf A\n(parallel)"]:::sync
        B_gate_B["gate buf B\n(parallel)"]:::sync
        B_up_B["up buf B\n(parallel)"]:::sync
        B_out["Results ready\n(single barrier)"]:::success

        B_in --> B_ops
        B_ops --> B_dispatch
        B_dispatch --> B_gate_A
        B_dispatch --> B_up_A
        B_dispatch --> B_gate_B
        B_dispatch --> B_up_B
        B_gate_A --> B_out
        B_up_A --> B_out
        B_gate_B --> B_out
        B_up_B --> B_out
    end
```

```text
ops = [ {w: gate_data, dtype: gate.dtype, y: gate_buf, n: ff},
        {w: up_data,   dtype: up.dtype,   y: up_buf,   n: ff} ]
be.gemvMulti(input, ops, k)        # one thread-pool dispatch, both rows in parallel
```

**Implementation:** [`src/backend/backend.zig`](../../src/backend/backend.zig) (`GemvOp`, `gemvMulti`), [`src/models/qwen35.zig`](../../src/models/qwen35.zig) (batched expert gate+up dispatch)

## Megakernel Fusion

On Metal GPU, the **megakernel** system fuses the three FFN GEMVs (gate, up, down) and activation into one launch: one kernel reads input once and writes the final output, removing inter-kernel memory round-trips and dispatch overhead.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph Unfused["3 separate GPU dispatches (standard)"]
        U_in["Input\n(GPU memory)"]:::setup
        U_gate["Dispatch 1\ngate_proj GEMV"]:::migration
        U_up["Dispatch 2\nup_proj GEMV"]:::migration
        U_act["Dispatch 3\nSiLU + multiply\n+ down_proj GEMV"]:::migration
        U_out["Output\n(GPU memory)"]:::danger
        U_rt1["round-trip\nto GPU memory"]:::danger
        U_rt2["round-trip\nto GPU memory"]:::danger

        U_in -->|"read"| U_gate
        U_gate -->|"write → read"| U_up
        U_up -->|"write → read"| U_act
        U_act -->|"write"| U_out
        U_rt1 -.-> U_gate
        U_rt2 -.-> U_up
    end

    subgraph Fused["1 fused megakernel dispatch"]
        F_in["Input\n(GPU memory)"]:::setup
        F_kern["Single kernel\ngate_proj\n+ up_proj\n+ SiLU * gate\n+ down_proj\n(all in registers/threadgroup)"]:::sync
        F_out["Output\n(GPU memory)"]:::success

        F_in -->|"read ONCE"| F_kern
        F_kern -->|"write ONCE"| F_out
    end

    Unfused -->|"--megakernel\neliminates\nmemory round-trips"| Fused
```

Enable with `--megakernel`. See [Chapter 13](13-batched-dispatch-and-fusion.md) for details.

## Gotchas

**Quantized expert stride is not an element count:** `expert_stride = dims[1] * dims[2]` ([Expert Weight Layout](#expert-weight-layout)) gives elements per expert, not bytes. Always use `expertWeightStride()` (`src/models/model.zig`), which accounts for Q4_K/Q8_0 block headers and NVFP4 packed nibbles; multiplying raw dimensions silently misreads every expert after the first.

**Clamp before mixed-precision expert compute:** GPT-OSS clamped SwiGLU bounds `silu(gate) * up` to `[-7.0, +7.0]` after activation. Omitting this clamp in mixed-precision MoE paths risks accumulation overflow and input-dependent NaNs.

**`gemvMulti` requires a shared input vector:** `gemvMulti` parallelizes gate+up GEMVs against one shared `x`. Mixing ops from different tokens or hidden states into one call silently corrupts outputs for ops that do not share `x`.

---

**In the code:** [src/backend/kernels/cpu/activation.zig](../../src/backend/kernels/cpu/activation.zig) (SiLU, GELU), [src/ops/math.zig](../../src/ops/math.zig) (softplus, sigmoid, topKExperts), [src/models/qwen35.zig](../../src/models/qwen35.zig) (MoE implementation)

```text
gate = silu(x @ W_gate)              # src/backend/kernels/cpu/activation.zig
up   = x @ W_up
h    = gate ⊙ up                     # element-wise
y    = h @ W_down
# MoE: y = Σ weight_i * FFN_i(x) for top-k routed experts, + shared_expert(x) if present
```

**Math reference:** [SiLU](appendix-math.md#silu-swish), [GELU](appendix-math.md#gelu-gaussian-error-linear-unit), [Sigmoid](appendix-math.md#sigmoid), [Softplus](appendix-math.md#softplus)

**Next:** [Chapter 4: Quantization →](04-quantization.md) | **Back:** [Chapter 2: The Transformer ←](02-the-transformer.md) | **Product docs:** [Architecture](../ARCHITECTURE.md)

---

## Glossary

**activation function**: Nonlinear element-wise transformation.

**FFN (Feed-Forward Network)**: Second sublayer in each transformer layer; expands, activates, and compresses each token independently.

**gate projection**: Linear projection passed through an activation to gate another projection.

**GELU (Gaussian Error Linear Unit)**: Gaussian-weighted smooth activation similar to SiLU.

**GLU (Gated Linear Unit)**: One projection's activated output gates another via element-wise multiplication.

**megakernel fusion**: Combining multiple GPU dispatches (e.g., gate + up + down) into one kernel to eliminate memory round-trips.

**MoE (Mixture of Experts)**: Multiple FFN experts with a router activating a subset per token for high capacity at sparse compute cost.

**ReLU (Rectified Linear Unit)**: max(0, x) (zeros negatives). ReLU² squares the result.

**router**: Small learned network that scores and selects experts per token.

**shared expert**: Expert always active regardless of router output, supplying a baseline contribution.

**sigmoid**: 1/(1 + e^(−x)), mapping any value to (0, 1); used for gates and routing.

**SiLU / Swish**: x × sigmoid(x); smooth, passes positives, dampens negatives.

**Softplus**: log(1 + exp(x)); smooth positive function used for SSM timestep computation.

**sparse activation**: Running only a small subset of parameters per token while the rest stay idle.

**SwiGLU (Swish-Gated Linear Unit)**: Gated FFN using SiLU on a gate projection multiplied element-wise with an up-projection.

**top-K routing**: Selecting the K highest-scoring experts per token in an MoE layer.
