# Chapter 2: The Transformer

**Prerequisites:** [Chapter 1: Tokens and Text](01-tokens-and-text.md)

**Time:** ~18 min

> After this chapter you can trace a single token through attention, RoPE, normalization, and residual connections.

The forward pass is the core computation: given a token, predict the next one.

```
Token ID → Embedding → N Transformer Layers → Final Norm → Logits → Argmax → Next Token
```

Concrete example (Gemma4 E2B, 2.6B parameters):

```
Token 15496     → embed → [2304 floats]  → 35 layers → [2304 floats]  → norm → [2304 floats]
("Hello")          lookup    hidden state     attention+FFN    hidden state            
                                                              → vocab proj → [262144 floats] → argmax → Token 11
                                                                 logits (one per vocab entry)            (",")
```

The **hidden state** (fixed-size internal vector, 2304 floats = 9 KB) flows through N stacked **transformer layers** (e.g., 35 for Gemma4 E2B, 64 for Qwen3.5 0.8B). Each layer has independent weight matrices (~180 MB total for this model) and two sublayers:
1. **Attention**: attends to previous tokens
2. **FFN** (Feed-Forward Network): processes each position independently

Early layers capture basic features (syntax, word relationships); later layers capture abstract ones (reasoning, facts). Both sublayers use **residual connections** (`output = input + sublayer(input)`) so information flows unchanged and gradients do not shrink exponentially during training (**vanishing gradient problem**).

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    In["Residual stream x\n(hidden state in)"]:::setup
    AN["RMSNorm"]:::migration
    Attn["Attention"]:::sync
    AttnAdd["+ x"]:::migration
    FN["RMSNorm"]:::migration
    FFN["Feed-Forward\nNetwork"]:::sync
    FFNAdd["+ x"]:::migration
    Out["Residual stream x'\n(hidden state out)"]:::success

    subgraph AttnBlock["Attention sublayer (with residual)"]
        direction LR
        AN --> Attn
        Attn --> AttnAdd
    end

    subgraph FFNBlock["FFN sublayer (with residual)"]
        direction LR
        FN --> FFN
        FFN --> FFNAdd
    end

    In --> AN
    In -->|"skip connection\n(unchanged)"| AttnAdd
    AttnAdd --> FN
    AttnAdd -->|"skip connection\n(unchanged)"| FFNAdd
    FFNAdd --> Out
```

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    TokenID["Token ID\n(e.g. 15496)"]:::setup
    EmbedLookup["Embedding Lookup\n(vocab × n_embd matrix)"]:::sync
    H0["Hidden State\n[2304 floats]"]:::migration
    PreNorm1["RMSNorm"]:::migration
    Attn["Attention\n(Q/K/V + SDPA)"]:::sync
    Add1("+")
    PreNorm2["RMSNorm"]:::migration
    FFN["Feed-Forward\nNetwork"]:::sync
    Add2("+")
    HN["Hidden State\n[2304 floats]"]:::migration
    FinalNorm["Final RMSNorm"]:::migration
    VocabProj["Vocab Projection\n(n_embd → vocab_size)"]:::sync
    Logits["Logits\n[262144 floats]"]:::migration
    Argmax["Argmax / Sample"]:::sync
    NextToken["Next Token ID"]:::success

    TokenID --> EmbedLookup
    EmbedLookup --> H0

    H0 --> Layer0

    subgraph Layer0["Transformer Layer (repeated N times)"]
        direction LR
        PreNorm1 --> Attn
        Attn --> Add1
        PreNorm2 --> FFN
        FFN --> Add2
    end

    H0 --> Add1
    Add1 --> PreNorm2
    Add1 --> Add2
    Add2 --> HN

    HN --> FinalNorm
    FinalNorm --> VocabProj
    VocabProj --> Logits
    Logits --> Argmax
    Argmax --> NextToken
```


## Attention

Attention answers: "which previous tokens should I pay attention to?"

### Code Flow

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    X["Hidden State x\n[n_embd floats]"]:::setup
    Q["Query Q\n'What am I looking for?'"]:::migration
    K["Key K\n'What do I contain?'"]:::migration
    V["Value V\n'What info do I carry?'"]:::migration
    PastK["Past Keys"]:::setup
    PastV["Past Values"]:::setup
    Scores["Dot Products\nQ · K / √d"]:::sync
    Mask["Causal Mask\n(future = -∞)"]:::danger
    Softmax["Softmax\n→ attention weights"]:::sync
    WeightedSum["Weighted Sum\n× V vectors\n(per head)"]:::sync
    Concat["Concat heads\n[n_embd floats]"]:::migration
    Wo["Output Projection\nW_o @ concat"]:::sync
    Out["Attention Output\n[n_embd floats]\n(added to residual)"]:::success

    X -->|"W_q @"| Q
    X -->|"W_k @"| K
    X -->|"W_v @"| V

    subgraph KVCache["KV Cache (past tokens)"]
        PastK
        PastV
    end

    K --> PastK
    V --> PastV

    Q --> Scores
    PastK --> Scores
    Scores --> Mask
    Mask --> Softmax
    Softmax --> WeightedSum
    PastV --> WeightedSum
    WeightedSum --> Concat --> Wo --> Out
```

**Q, K, V** are three **linear projections** (matrix-vector multiplies) of the same hidden state `x` using separate learned weight matrices:

```
Q = W_q @ x    (Query: "What am I looking for?")
K = W_k @ x    (Key: "What do I contain?")
V = W_v @ x    (Value: "What information do I carry?")
```

Introduced in [Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762), attention computes `Q_i · K_j / sqrt(d)` between positions `i` and `j`, normalizes scores via **softmax** (probabilities summing to 1.0), and weights the V vectors:

```
output = softmax(Q @ K^T / sqrt(d)) @ V
       where K^T = transpose of K (flip rows and columns)
             sqrt(d) = scale factor = 1/sqrt(head_dim, the number of floats per attention head)
```

Complexity is **O(n²)** in sequence length (1M score computations per head at 1K tokens; 1B at 32K), making long contexts expensive.

**Worked example**, 3 tokens, head_dim=4, 1 head:

```
Tokens: "The cat sat"
After Q/K/V projection (each token × its weight matrix):

  Q₁ = [1.0, 0.2, -0.5, 0.3]    K₁ = [0.8, 0.1, -0.3, 0.5]    V₁ = [0.1, 0.9, 0.2, 0.4]
  Q₂ = [0.3, 0.7,  0.1, 0.8]    K₂ = [0.2, 0.6,  0.0, 0.7]    V₂ = [0.5, 0.3, 0.8, 0.1]
  Q₃ = [0.5, 0.4,  0.2, 0.1]    K₃ = [0.4, 0.3,  0.1, 0.2]    V₃ = [0.7, 0.1, 0.4, 0.6]

Step 1: Compute attention scores for token 3 ("sat")
  Q₃ · K₁ = 0.5×0.8 + 0.4×0.1 + 0.2×(-0.3) + 0.1×0.5 = 0.43
  Q₃ · K₂ = 0.5×0.2 + 0.4×0.6 + 0.2×0.0   + 0.1×0.7 = 0.41
  Q₃ · K₃ = 0.5×0.4 + 0.4×0.3 + 0.2×0.1   + 0.1×0.2 = 0.36

Step 2: Scale by 1/√d = 1/√4 = 0.5
  scores = [0.215, 0.205, 0.180]

Step 3: Softmax (convert to probabilities summing to 1.0)
  exp(scores) = [1.240, 1.228, 1.197]   sum = 3.665
  weights     = [0.338, 0.335, 0.327]   ← nearly uniform (scores were close)

Step 4: Weighted sum of V vectors
  output = 0.338×V₁ + 0.335×V₂ + 0.327×V₃
         = [0.430, 0.437, 0.466, 0.365]

This output is what token 3 "learned" from attending to all previous tokens.
With 20 heads, 20 independent versions of this run in parallel, each
learning different relationships (syntax, semantics, position, etc.)
```

**Causal masking:** Position `i` attends only to positions `≤ i` by setting future scores to `-∞` before softmax (zeroing them), forming a lower-triangular **causal mask**. (Models like GPT-OSS add a sliding window on even layers, attending only to the most recent 128 tokens.)

**Output projection:** Concatenated head outputs (`[n_embd]`) multiply a learned matrix `W_o` (`attn_output.weight` in GGUF) before entering the residual stream, mixing information across heads.

### GQA (Grouped Query Attention)

Multiple **heads** run **in parallel**, each focusing on different input aspects. [GQA (Ainslie et al., 2023)](https://arxiv.org/abs/2305.13245) shares K/V heads across Q heads: with 16 Q heads and 4 KV heads (Qwen3.5), each KV head serves 4 Q heads, cutting KV cache memory by 4×.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Q0["Q0"]:::migration
    Q1["Q1"]:::migration
    Q2["Q2"]:::migration
    Q3["Q3"]:::migration
    Q4["Q4"]:::migration
    Q5["Q5"]:::migration
    Q6["Q6"]:::migration
    Q7["Q7"]:::migration
    Q8["Q8"]:::migration
    Q9["Q9"]:::migration
    Q10["Q10"]:::migration
    Q11["Q11"]:::migration
    Q12["Q12"]:::migration
    Q13["Q13"]:::migration
    Q14["Q14"]:::migration
    Q15["Q15"]:::migration
    KV0["K0 / V0"]:::setup
    KV1["K1 / V1"]:::setup
    KV2["K2 / V2"]:::setup
    KV3["K3 / V3"]:::setup

    subgraph QHeads["16 Query Heads (one per attention 'channel')"]
        Q0 & Q1 & Q2 & Q3
        Q4 & Q5 & Q6 & Q7
        Q8 & Q9 & Q10 & Q11
        Q12 & Q13 & Q14 & Q15
    end

    subgraph KVHeads["4 KV Heads (shared, stored in KV cache)"]
        KV0
        KV1
        KV2
        KV3
    end

    Q0 & Q1 & Q2 & Q3 --> KV0
    Q4 & Q5 & Q6 & Q7 --> KV1
    Q8 & Q9 & Q10 & Q11 --> KV2
    Q12 & Q13 & Q14 & Q15 --> KV3
```

| Model | Q heads | KV heads | Ratio |
| :--- | :--- | :--- | :--- |
| Gemma3 1B | 4 | 1 | 4:1 |
| Qwen3.5 | 16 | 4 | 4:1 |
| GPT-OSS | 64 | 8 | 8:1 |
| Nemotron-H | 40 | 8 | 5:1 |

**GQA Head Mapping Visualization** (Qwen3.5: 16 Q heads, 4 KV heads):

```
Q heads:  [Q0] [Q1] [Q2] [Q3] [Q4] [Q5] [Q6] [Q7] [Q8] [Q9] [Q10] [Q11] [Q12] [Q13] [Q14] [Q15]
           │    │    │    │    │    │    │    │    │    │     │     │     │     │     │     │
           └────┴────┴────┘    └────┴────┴────┘    └────┴─────┘     └─────┴─────┴─────┘
                 │                   │                   │                   │
KV heads:       [K0,V0]            [K1,V1]            [K2,V2]            [K3,V3]

Each KV head is shared by 4 Q heads (16 / 4 = 4 heads per group)
Memory: 4× smaller KV cache vs full Multi-Head Attention (MHA)
```

### MLA (Multi-head Latent Attention)

[MLA (DeepSeek-AI, 2024)](https://arxiv.org/abs/2405.04434) compresses K and V through a **low-rank latent vector** before expanding per-head keys and values (used by DeepSeek V4 Flash, `src/models/deepseek4.zig`). While GQA reduces KV cache by sharing heads (4× for 16Q/4KV), it still stores full K and V vectors per head per position; MLA factors K/V through a narrow bottleneck:

1. **Compress:** Project the hidden state into a **KV latent** of dimension `kv_lora_rank` (512 in GLM-4) plus a shared rotary component `k_pe` of dimension `qk_rope_head_dim` (64):

   ```text
   kv_proj = hidden @ W_kv_a          # [n_embd] → [kv_lora_rank + rope_dim]
   kv_latent = kv_proj[0..kv_lora_rank]   # the compressed representation
   k_pe      = kv_proj[kv_lora_rank..]    # position info (shared across heads)
   ```

2. **Expand:** Project the latent into per-head `K_nope` and `V` vectors across all `n_head` heads:

   ```text
   K_nope[h] = kv_latent @ W_embed_q[h]      # [kv_lora_rank] → [nope_dim] per head
   V[h]      = kv_latent @ W_unembed_out[h]   # [kv_lora_rank] → [v_head_dim] per head
   K[h]      = concat(K_nope[h], k_pe)         # [nope_dim + rope_dim] per head
   ```

3. **Low-rank Q:** Q uses its own compress/expand path (`q_a_proj` → layernorm → `q_b_proj`), cutting Q projection parameters.

4. **Partial RoPE:** RoPE applies only to the `rope_dim` slice (`qk_rope_head_dim = 64`) of Q and K; `nope_dim` (192) carries position-independent features.

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Hidden["Hidden state\n[n_embd = 2048]"]:::setup

    subgraph Q_Path["Q path (low-rank)"]
        QA["q_a_proj\n2048 → 768"]:::sync
        QNorm["RMSNorm"]:::migration
        QB["q_b_proj\n768 → 20×256"]:::sync
        QA --> QNorm --> QB
    end

    subgraph KV_Path["KV path (compressed)"]
        KVA["kv_a_proj\n2048 → 576\n(512 latent + 64 rope)"]:::sync
        Split{"split"}:::migration
        Latent["kv_latent\n[512]"]:::migration
        KPE["k_pe\n[64]\n(shared across heads)"]:::optional
        KVNorm["RMSNorm"]:::migration
        EmbedQ["embed_q\n512 → 192 × 20 heads\n(K_nope per head)"]:::sync
        UnembedOut["unembed_out\n512 → 256 × 20 heads\n(V per head)"]:::sync
        KVA --> Split
        Split --> Latent
        Split --> KPE
        Latent --> KVNorm
        KVNorm --> EmbedQ
        KVNorm --> UnembedOut
    end

    Concat["K[h] = concat(K_nope[h], k_pe)\n+ RoPE on rope portion"]:::sync
    SDPA_MLA["SDPA\nQ @ Kᵀ / √d → softmax → @ V"]:::success
    Out["o_proj → residual"]:::success

    Hidden --> Q_Path
    Hidden --> KV_Path
    QB --> Concat
    EmbedQ --> Concat
    KPE --> Concat
    Concat --> SDPA_MLA
    UnembedOut --> SDPA_MLA
    SDPA_MLA --> Out
```

**KV cache trade-off:** Fully absorbed MLA caches only the shared latent (`kv_lora_rank + rope_dim = 576` floats/position). Agave currently caches expanded per-head K and V (`n_head × (nope_dim + rope_dim) + n_head × v_head_dim = 20×256 + 20×256 = 10,240` floats/position) so standard GQA SDPA kernels run unchanged. An absorbed-KV path would cut cache memory by ~18× at the cost of re-expanding cached positions during attention.

**Implementation:** [`src/models/deepseek4.zig`](../../src/models/deepseek4.zig) (MLA with compressed KV).

### SDPA (Scaled Dot-Product Attention)

SDPA is the shared attention **kernel** (`src/ops/attention.zig`):

```
SDPA(Q, K, V, scale) = softmax(Q @ K^T * scale) @ V
```

It handles KV cache append, GQA head mapping, sliding window, attention sinks, and KV cache quantization across backends.

**[FlashAttention (Dao et al., 2022)](https://arxiv.org/abs/2205.14135)** computes attention in **tiles** using **online softmax** (updating softmax incrementally per tile), avoiding **materializing** the full score matrix. Metal and CUDA implement [FlashAttention-2 (Dao, 2023)](https://arxiv.org/abs/2307.08691); CPU uses a **SIMD-vectorized** fallback.

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    NQ["Q\n[n × d]"]:::setup
    NK["K\n[n × d]"]:::setup
    NV["V\n[n × d]"]:::setup
    NS["S = Q @ Kᵀ\n[n × n], full matrix\nwritten to HBM"]:::danger
    NP["P = softmax(S)\n[n × n], full matrix\nwritten to HBM"]:::danger
    NO["O = P @ V\n[n × d]"]:::migration
    NMem["HBM reads/writes:\nn² scores + n² softmax\n→ 2n² elements to/from DRAM"]:::danger
    FQ["Q tile\n[Br × d]\n(fits in SRAM)"]:::setup
    FK["K/V tiles\n[Bc × d]\nstreamed block by block"]:::setup
    FTile["Tile loop:\nload K/V block → Br×Bc scores\nonline softmax update → accum O"]:::sync
    FO["O\n[n × d]\nwritten once to HBM"]:::success
    FMem["HBM reads/writes:\nO(n), scores never\nleave on-chip SRAM\n→ 5-20× less DRAM traffic"]:::success

    subgraph Naive["Naive attention, O(n²) HBM traffic"]
        direction LR
        NQ --> NS
        NK --> NS
        NS --> NP
        NP --> NO
        NV --> NO
        NMem
    end

    subgraph Flash["FlashAttention, tiled, O(n) HBM traffic"]
        direction LR
        FQ --> FTile
        FK --> FTile
        FTile --> FO
        FMem
    end

    Naive -->|"replace with"| Flash
```

### Attention Variants

| Variant | Models | Where | What it does |
|---------|--------|-------|-------------|
| Per-Head QK Norm | Gemma3, Qwen3.5 | Before SDPA | RMS-normalizes Q and K per head |
| Sliding Window | GPT-OSS | Even layers | Attend only to most recent 128 tokens |
| Attention Sinks | GPT-OSS | Before softmax | Learned sink absorbs excess attention |
| Sigmoid Gate | Qwen3.5 | After SDPA | Element-wise gate on attention output |
| Logit Softcapping | Gemma3 | After logits | Smooth clamp to [−cap, +cap] |
| iRoPE | Llama 4 | Q/K rotation | Interleaved RoPE (local) and NoPE (global) layers |
| Chunked Attention | Llama 4 | SDPA | Local layers attend within fixed-size chunks |

**iRoPE (interleaved RoPE)** (Llama 4): Alternates local RoPE layers with global NoPE layers (skipping rotation when `(layer_id + 1) % nope_interval == 0`; default interval 4, so layers 3, 7, 11, and every fourth layer are global). Local layers use **chunked attention** (fixed-size chunks, O(chunk²) instead of O(n²)); global NoPE layers attend to the full sequence with learned Q **temperature scaling** for position-independent global context. See [`src/models/llama4.zig`](../../src/models/llama4.zig). Llama 4 also uses MoE routing (top-1 with an optional shared expert; layers without a router tensor use dense FFN, see [Chapter 3](03-feed-forward-networks.md)).

**Per-Head QK Normalization** (Gemma3, Qwen3.5): RMS-normalizes Q and K per head before scoring, stabilizing attention across embedding magnitudes.

**Sliding Window** (GPT-OSS): Even layers attend only to the last 128 tokens; odd layers attend globally, halving KV cache cost while keeping global context through alternation.

**Attention Sinks** (GPT-OSS): A learned per-head **scalar** logit prepended to scores absorbs excess probability, preventing over-concentration on early positions.

**Sigmoid Gate** (Qwen3.5): Multiplies SDPA output **element-wise** by `sigmoid(gate)`, controlling how much attention output enters the **residual stream** (`output = input + sublayer(input)`).

**Logit Softcapping** (Gemma3): `tanh(logits / cap) * cap` smoothly bounds final logits to `[-cap, +cap]`, preventing extremes while preserving rank order.

## RoPE (Rotary Position Encoding)

Transformers are **position-agnostic** by default: without position data, "the cat sat" and "sat the cat" look identical. Rather than adding absolute position embeddings, [RoPE (Su et al., 2021)](https://arxiv.org/abs/2104.09864) encodes position by **rotation**, so the angle difference between two rotated vectors depends only on relative distance, not absolute position.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    D01["dims 0-1"]:::setup
    D23["dims 2-3"]:::setup
    D45["dims 4-5"]:::setup
    D67["dims 6-7"]:::setup
    F0["freq₀ = 1.0\n(fast)"]:::optional
    F1["freq₁ = 0.1\n(medium)"]:::optional
    F2["freq₂ = 0.01\n(slow)"]:::optional
    F3["freq₃ = 0.001\n(very slow)"]:::optional
    Pos["Token Position\n(e.g. pos = 7)"]:::setup
    Angle0["angle = pos × freq₀"]:::migration
    Angle1["angle = pos × freq₁"]:::migration
    Angle2["angle = pos × freq₂"]:::migration
    Angle3["angle = pos × freq₃"]:::migration
    R0["Rotate 2D\n[cos θ, -sin θ]\n[sin θ,  cos θ]"]:::sync
    R1["Rotate 2D"]:::sync
    R2["Rotate 2D"]:::sync
    R3["Rotate 2D"]:::sync
    Out["Rotated Q or K\n(position encoded)"]:::success

    subgraph Input["Q or K vector (8 dims shown)"]
        D01
        D23
        D45
        D67
    end

    subgraph Freqs["Rotation Frequency per plane\n(lower dim = faster rotation)"]
        F0
        F1
        F2
        F3
    end

    Pos --> Angle0
    Pos --> Angle1
    Pos --> Angle2
    Pos --> Angle3

    D01 & F0 & Angle0 --> R0
    D23 & F1 & Angle1 --> R1
    D45 & F2 & Angle2 --> R2
    D67 & F3 & Angle3 --> R3

    R0 & R1 & R2 & R3 --> Out
```

Rotating Q at position `i` by `θ_i` and K at position `j` by `θ_j` puts `cos(θ_i - θ_j)` into their dot product. With `θ = pos × freq`, `θ_i - θ_j = (i - j) × freq` encodes *relative* distance `(i - j)`, so "the cat" attends identically anywhere in a sentence.

RoPE rotates Q and K in 2D planes without changing vector length:

```
freq[i] = 1 / (theta ^ (2i / rope_dim))
angle   = pos * freq[i]

x'[i]        = x[i] * cos(angle) - x[i + half] * sin(angle)
x'[i + half] = x[i] * sin(angle) + x[i + half] * cos(angle)
```

Each pair `[i, i+rope_dim/2]` forms a 2D plane rotated by `angle`. Lower dimensions rotate faster and higher dimensions slower, providing multiple wavelengths to detect patterns across distances.

**RoPE Rotation Visualization:**

```
Original vector:      [x0, x1, x2, x3, x4, x5, x6, x7]
                       └──┬──┘ └──┬──┘ └──┬──┘ └──┬──┘
                       plane0  plane1  plane2  plane3
                       (fast)  (med)   (med)   (slow)

Position i=0 (θ=0):   [x0, x1, x2, x3, x4, x5, x6, x7]   (no rotation)

Position i=1:         [x0', x1', x2', x3', x4', x5', x6', x7']
                       └───┬───┘  rotation by θ*freq[0] (large angle)
                              └───┬───┘  rotation by θ*freq[1] (medium angle)
                                     └───┬───┘  rotation by θ*freq[2] (small angle)

Position i=2:         [x0'', x1'', x2'', x3'', x4'', x5'', x6'', x7'']
                       └────┬────┘  rotation by 2θ*freq[0] (2× plane0 angle)

Dot product Q₁ · K₂ includes cos(θ₁ - θ₂) terms → relative distance (1-2) = -1 encoded
Key insight: Attention score depends on distance between positions, not absolute positions
```

Higher theta produces slower rotations for better long-range discrimination:

| Model | theta | Effect |
| :--- | :--- | :--- |
| Nemotron-H | 10,000 | Standard range |
| GPT-OSS | 150,000 | Extended **context** (context = maximum sequence length the model can process) |
| Gemma3 | 1,000,000 | Very long context |
| Qwen3.5 | 10,000,000 | Ultra-long context |

**Partial RoPE**: Some models (Qwen3.5, Nemotron-H) rotate only a subset of dimensions (e.g., first 78 of 128), leaving the rest for non-positional features.

## RMS Normalization

RMSNorm stabilizes the forward pass by scaling each vector to **unit RMS** (Root Mean Square, mean squared value = 1):

```
rmsNorm(x, weight, eps) = x / sqrt(mean(x²) + eps) * weight
       where eps = epsilon, a tiny constant (e.g., 1e-6) to prevent division by zero
```

Unlike **LayerNorm**, RMSNorm omits mean subtraction: simpler and empirically equivalent. Every layer applies **pre-norm** RMSNorm before attention and FFN; some models add **post-norms** (Gemma3) or per-head QK norms (Gemma3, Qwen3.5).

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    X["Input vector x\n[n_embd floats]"]:::setup
    SqMean["mean(x²)\nper element"]:::sync
    RMS["√(mean + ε)\nscalar"]:::sync
    Divide["x / RMS\n→ unit-scale vector"]:::sync
    Scale["× weight\n(learned per-dim)"]:::sync
    Out["Normalized output\n[n_embd floats]"]:::success
    PNResid["Residual stream x"]:::setup
    PNNorm["RMSNorm"]:::migration
    PNSub["Sublayer\n(Attention or FFN)"]:::sync
    PNAdd["+ x\n(residual add)"]:::migration
    PNOut["Next residual stream"]:::success
    PoResid["Residual stream x"]:::setup
    PoSub["Sublayer\n(Attention or FFN)"]:::sync
    PoAdd["+ x\n(residual add)"]:::migration
    PoNorm["RMSNorm"]:::migration
    PoOut["Next residual stream"]:::success

    subgraph Internal["RMSNorm internals"]
        direction LR
        X --> SqMean
        SqMean --> RMS
        X --> Divide
        RMS --> Divide
        Divide --> Scale
        Scale --> Out
    end

    subgraph PreNorm["Pre-norm placement (default, all models)"]
        direction TB
        PNResid --> PNNorm
        PNNorm --> PNSub
        PNSub --> PNAdd
        PNAdd --> PNOut
    end

    subgraph PostNorm["Post-norm placement (Gemma3, norm before residual add)"]
        direction TB
        PoResid --> PoSub
        PoSub --> PoNorm
        PoNorm --> PoAdd
        PoAdd --> PoOut
    end
```

**L2 Normalization** scales to unit length without learnable weights: `x[i] /= sqrt(sum(x²) + eps)`. Used by **DeltaNet** (linear-complexity attention alternative, [Chapter 6](06-state-space-models.md#deltanet-qwen35)) to normalize Q and K before its recurrence.

---

## GEMV vs GEMM (Decode vs Prefill)

During **decode** (1 token at a time), `y = W @ x` is a **GEMV** (General Matrix-Vector multiply): bandwidth-bound because each weight is loaded, used once, and discarded. A 2560×2560 Q4_0 (4-bit) matrix reads ~3.3 MB to produce 2560 floats. At 400 GB/s, that takes ~8 µs for only 6.5M multiply-adds, leaving the hardware 100× underutilized on math.

During **prefill**, batching all N prompt tokens turns GEMV into **GEMM** (General Matrix-Matrix multiply): `Y[N×out] = X[N×in] @ W[out×in]^T`. Each weight row loads once and multiplies N vectors, giving **N× bandwidth savings**.

```
GEMV (decode, 1 token):   load weight row → 1 dot product  → discard
GEMM (prefill, N tokens): load weight row → N dot products → discard
                                             ↑ N× more compute per byte loaded
```

At N=200 tokens, **arithmetic intensity** (compute-to-memory ratio) rises 200×, shifting the bottleneck from memory bandwidth to compute and accelerating long prompts.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    WA["Weight matrix W\n[out × in]\nLoaded fully from VRAM"]:::setup
    XA["Input x\n[in floats]\n1 token"]:::setup
    YA["Output y\n[out floats]"]:::migration
    NoteA["Bandwidth-bound:\neach weight byte used once\nArithmetic intensity ≈ 1 op/byte"]:::danger
    WB["Weight matrix W\n[out × in]\nLoaded once from VRAM"]:::setup
    XB["Input X\n[N × in floats]\nN tokens"]:::setup
    YB["Output Y\n[N × out floats]"]:::success
    NoteB["Compute-bound:\neach weight byte used N times\nArithmetic intensity ≈ N ops/byte"]:::success

    subgraph GEMV["GEMV, Decode (1 token at a time)"]
        direction TB
        WA -->|"1 dot product\nper row"| XA
        XA --> YA
        NoteA
    end

    subgraph GEMM["GEMM, Prefill (N tokens batched)"]
        direction TB
        WB -->|"N dot products\nper row"| XB
        XB --> YB
        NoteB
    end

    GEMV -->|"N=200 prompt tokens\n→ 200× more useful\nwork per memory load"| GEMM
```

**Chunked prefill** (`--prefill-batch-size N`, default 512) splits long prompts into fixed-size batched chunks, bounding memory overhead to chunk size rather than prompt length.

## Gotchas

- **GPU sync before argmax**: GPU writes logits asynchronously after vocab projection; CPU argmax must call `be.sync()` first or UMA platforms read stale data.
- **KV cache overflow**: Fixed context size requires calling `ensureKvBlock()` before each forward; when full, return `error.KVCacheFull` (or evict via `--kv-eviction`).
- **RoPE dim mismatch**: Some models rotate only a fraction of `head_dim` (`rope_dim` in `src/backend/kernels/cpu/rope.zig`, e.g., Gemma4 global layers: 25%). Leave non-rotated dimensions intact and do not assume `rope_dim == head_dim`.
- **GQA kv head mismatch**: Head grouping uses integer division `hpg = n_head / n_head_kv` (`src/ops/attention.zig`). `src/models/qwen35.zig` checks `n_head % n_head_kv == 0` with `std.debug.assert`, which compiles out in `ReleaseFast`; a GGUF whose `attention.head_count_kv` does not evenly divide `head_count` silently produces wrong head grouping and degraded output.

**In the code:** [src/ops/attention.zig](../../src/ops/attention.zig) (SDPA), [src/backend/kernels/cpu/rope.zig](../../src/backend/kernels/cpu/rope.zig) (RoPE), [src/backend/kernels/cpu/norm.zig](../../src/backend/kernels/cpu/norm.zig) (RMSNorm, L2Norm), [src/backend/kernels/cpu/sdpa.zig](../../src/backend/kernels/cpu/sdpa.zig) (CPU FlashAttention), [src/backend/cpu.zig](../../src/backend/cpu.zig) (CPU GEMM), [src/backend/kernels/metal/gemm.metal](../../src/backend/kernels/metal/gemm.metal) (Metal GEMM), [src/backend/kernels/cuda/gemm_q8_0.zig](../../src/backend/kernels/cuda/gemm_q8_0.zig) (CUDA GEMM)

```text
Q, K, V = Wq @ x, Wk @ x, Wv @ x        # src/ops/attention.zig
scores  = (Q @ Kᵀ) * scale               # causal mask applied here
weights = softmax(scores)
attn    = weights @ V                    # per head, KV heads shared across Q-head groups
out     = Wo @ concat(attn heads)
```

**Math reference:** [Q/K/V projections](appendix-math.md#qkv-projections), [Attention scores](appendix-math.md#attention-score-computation), [Dot product](appendix-math.md#dot-product), [Softmax](appendix-math.md#softmax), [RMSNorm](appendix-math.md#rms-normalization-rmsnorm), [L2 norm](appendix-math.md#l2-normalization)

**Next:** [Chapter 3: Feed-Forward Networks →](03-feed-forward-networks.md) | **Back:** [Chapter 1: Tokens and Text ←](01-tokens-and-text.md) | **Product docs:** [Architecture](../ARCHITECTURE.md)

---

## Glossary

**attention**: Mechanism that weights previous tokens by similarity scores.

**attention head**: One independent attention computation; multiple heads run in parallel to capture different relationships.

**attention sinks**: Learned per-head scalar logits that absorb excess attention probability, preventing over-concentration on early positions.

**causal mask**: Constraint preventing tokens from attending to future positions by setting future scores to −∞.

**chunked attention**: Variant where tokens attend only within fixed-size chunks (O(chunk²) instead of O(n²)); used in Llama 4 local layers.

**decode**: Autoregressive token-by-token generation (GEMV, sequential).

**FlashAttention**: Tiled attention using online softmax so the full score matrix is never materialized.

**GEMM (General Matrix-Matrix multiply)**: Multiplying a weight matrix by multiple vectors at once for higher compute per byte loaded.

**GQA (Grouped Query Attention)**: Sharing K/V heads across multiple Q heads to reduce KV cache memory.

**HBM (High Bandwidth Memory)**: Off-chip GPU DRAM; slower than on-chip SRAM.

**hidden state**: Fixed-size vector flowing through and refined by each transformer layer.

**iRoPE (interleaved RoPE)**: Llama 4 pattern alternating local RoPE layers with global NoPE layers.

**kernel (compute)**: Single computational function dispatched to CPU or GPU hardware.

**L2 normalization**: Scaling a vector to unit length (norm = 1) without learned weights.

**linear projection**: Matrix-vector multiply transforming a vector into another representation.

**MHA (Multi-Head Attention)**: Standard attention where every Q head has dedicated K and V heads.

**MLA (Multi-head Latent Attention)**: Projects hidden state into a shared latent vector, then expands into per-head K and V via small per-head matrices, reducing KV parameters and (when absorbed) KV cache size. Used by GLM-4 and DeepSeek V2/V3.

**NoPE (No Position Encoding)**: Attention layer skipping RoPE, attending globally with learned Q temperature scaling.

**online softmax**: Computing softmax incrementally per tile without holding all scores in memory.

**prefill**: Batched pass over all prompt tokens (GEMM).

**Q (Query) / K (Key) / V (Value)**: Linear projections of hidden state: Q = what to look for, K = what a token contains, V = information carried.

**residual connection**: Adding input directly to sublayer output (`output = input + sublayer(input)`).

**RMSNorm (Root Mean Square Normalization)**: Scales a vector to mean squared value 1, then applies learned weights.

**RoPE (Rotary Position Encoding)**: Rotates Q and K by position-dependent angles so dot products encode relative distance.

**SDPA (Scaled Dot-Product Attention)**: Core attention kernel: softmax(Q·Kᵀ/√d)·V.

**SIMD (Single Instruction Multiple Data)**: Processing multiple values simultaneously with one CPU instruction.

**sliding window attention**: Variant attending only to the most recent N tokens instead of the full sequence.

**softmax**: Converts raw scores into probabilities summing to 1.0.

**SRAM (Static RAM)**: Fast on-chip GPU memory for caches and registers.

**transformer layer**: Attention sublayer plus FFN sublayer, stacked N times.

**UMA (Unified Memory Architecture)**: System where CPU and GPU share physical memory (e.g., Apple Silicon).

**VRAM (Video RAM)**: GPU-attached memory for weights and intermediate data.
