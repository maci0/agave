# Chapter 18: Multi-Token Prediction (MTP)

**Prerequisites:** [Chapter 2: The Transformer](02-the-transformer.md), [Chapter 17: Speculative Decoding & DDTree](17-speculative-decoding.md) (draft/verify/accept mechanics MTP reuses)

**Time:** ~16 min

> After this chapter you can explain MTP heads, the +1 offset norm trick, and how MTP tokens feed speculative decoding.

Standard LLM inference is **autoregressive**: each forward pass runs every layer (attention, feed-forward networks, normalization) to emit one token, bottlenecking large models on billions of parameters per token.

**Multi-Token Prediction (MTP)** adds jointly trained draft heads inside the same checkpoint. Because they share the main model's representations and output distribution natively, they predict future tokens far more accurately than external draft models.

## How Standard Inference Works (Recap)

### 1. Embedding Lookup

The input token ID (e.g., 42) indexes into the **embedding table** (`[vocab_size, n_embd]`), producing a dense vector of `n_embd` floats: the **hidden state**.

### 2. Transformer Layers (The Layer Loop)

The hidden state passes through N **transformer layers** (e.g., 64 for a 0.8B model, 32 for a 3B model), each with two sub-blocks:

**Attention block** (attends to previous tokens):
- **Q/K/V projections**: Three **GEMV** (General Matrix-Vector multiply) projections map the hidden state to **Query** ("what am I looking for?"), **Key** ("what do I contain?"), and **Value** ("what information do I provide?").
- **Heads**: Q/K/V split into independent **attention heads** (e.g., 32 heads of `head_dim` elements) so the model tracks syntax, semantics, and position in parallel.
- **RoPE** (Rotary Position Embedding): Rotates Q and K by position-dependent angles so token order is distinguishable ("the cat sat on the mat" vs "mat the on sat cat the").
- **SDPA** (Scaled Dot-Product Attention): `softmax(Q·K^T / √d) · V` scores the current token against all previous tokens in the **KV cache** and sums their values; `/ √d` keeps dot products bounded.
- **Gate** (Qwen3.5): Multiplies attention output by `sigmoid(gate)` in [0,1] to modulate how much attention flows through.
- **Output projection**: A GEMV maps the attention output back to `n_embd`.

**Feed-forward network (FFN)** (transforms each token independently after attention gathers context):
- **SwiGLU**: Parallel **gate** and **up** GEMVs expand `n_embd` to `n_ff` (typically 4× `n_embd`); the gate path applies **SiLU** (`x * sigmoid(x)`) and multiplies element-wise with up; a **down** GEMV projects back to `n_embd`.

**Residual connections**: Each sub-block adds its output to its input (`hidden = hidden + block_output`), preventing vanishing gradients and letting information pass through unchanged.

**RMSNorm** (Root Mean Square Normalization): Applied before each sub-block to keep activations bounded across layers: `output = weight * x / rms(x)` where `rms(x) = sqrt(mean(x²) + ε)`.

### 3. Output Projection

A final RMSNorm and GEMV map `n_embd` to `vocab_size` **logits** (one score per token), from which the next token is chosen via **argmax** (greedy) or temperature sampling.

## What MTP Changes

After all N layers finish, Agave saves the **pre-norm hidden state** (the residual stream after the last attention block, before the final FFN residual and output norm).

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Input["Token t"]:::setup

    Input --> MainModel

    subgraph MainModel["Main Model (N layers)"]
        direction TB
        Layers["N Transformer Layers"]:::sync
        PreNorm["Pre-norm Hidden State\n(saved for MTP)"]:::migration
        OutNorm["Final RMSNorm + Projection"]:::sync
        Layers --> PreNorm --> OutNorm
    end

    OutNorm --> TokenT1["Token t+1\n(main prediction)"]:::success
    PreNorm -- "hidden state\n(cheap shortcut)" --> MTPHead

    subgraph MTPHead["MTP Head (1 layer, ~5% cost)"]
        direction TB
        EmbedT1["Embed(token t+1)"]:::setup
        Fuse["Fuse + Project"]:::migration
        SingleLayer["1 Transformer Layer"]:::sync
        EmbedT1 --> Fuse --> SingleLayer
    end

    MTPHead --> TokenT2["Token t+2\n(draft prediction)"]:::success
```

An MTP head consumes that hidden state and predicts an extra token in **one transformer layer** (~5-10% of a full forward cost): once the main model predicts token `t`, the head drafts token `t+1` before the main model has seen `t`.

The main model then verifies the draft in speculative decoding: accepted tokens (70-85% of the time) are free, rejections fall back to the main model's prediction, and output stays lossless.

## MTP Head Architecture

Each MTP head fuses the main model's pre-norm hidden state with the embedding of the just-predicted token, then runs one transformer layer to produce the next draft token:

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    HiddenState["Pre-norm Hidden State\n(from main model, n_embd floats)"]:::setup
    TokenEmbed["Token Embedding\n(of token t, n_embd floats)"]:::setup
    HNorm["RMSNorm + 1\n(hnorm weights)"]:::sync
    ENorm["RMSNorm + 1\n(enorm weights)"]:::sync
    Concat["Concatenate\n[embed ; hidden]\n2×n_embd floats"]:::migration
    EHProj["eh_proj GEMV\n2×n_embd → n_embd"]:::sync
    AttnBlock["Attention Block\n(Q/K/V + RoPE + SDPA)"]:::sync
    FFNBlock["FFN Block\n(SwiGLU gate + up + down)"]:::sync
    HeadNorm["RMSNorm\n(shared_head_norm)"]:::sync
    HeadProj["Output GEMV\n(shared_head_head)\nn_embd → vocab_size"]:::sync
    Logits["Logits [vocab_size]"]:::migration
    ArgMax["argmax → draft token t+2"]:::success

    HiddenState --> HNorm
    TokenEmbed --> ENorm
    HNorm --> Concat
    ENorm --> Concat
    Concat --> EHProj
    EHProj --> AttnBlock
    AttnBlock --> FFNBlock
    FFNBlock --> HeadNorm
    HeadNorm --> HeadProj
    HeadProj --> Logits
    Logits --> ArgMax
```

### Step by Step

1. **Input preparation**: Gather the main model's **pre-norm hidden state** and the **embedding** of the token just predicted.
2. **+1 Offset RMSNorm**: Normalize each vector with `output = (1 + w) * x / rms(x)` rather than `w * x / rms(x)`. GGUF stores `w` (`enorm` for embedding, `hnorm` for hidden state) and the `+1` offset is applied at runtime (from DeepSeek V3 for training stability).
3. **Concatenation + Projection**: Concatenate the two normalized vectors as `[embed; hidden]` (`2×n_embd` floats; embedding first to match the reference) and project back to `n_embd` via **eh_proj** (`[n_embd, 2×n_embd]` GEMV).
4. **Transformer block**: Run one standard layer: pre-attention RMSNorm, Q/K/V + RoPE + SDPA (with its own KV cache), optional attention gate, output projection + residual, pre-FFN RMSNorm, and SwiGLU FFN (gate + up + SiLU×mul + down) + residual.
5. **Output head**: Apply **shared_head_norm** (MTP-specific RMSNorm) and **shared_head_head** GEMV (falling back to the main model's output projection if no per-depth tensor exists in the GGUF), then argmax over logits.

### Offset RMSNorm: +1 vs Standard

**Offset RMSNorm** (+1 norm, from DeepSeek V3) stabilizes training when fusing two distinct vector spaces:

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph Standard["Standard RMSNorm\n(main model layers)"]
        direction TB
        SX["Input x\n[n_embd floats]"]:::setup
        SRMS["rms(x) = sqrt( mean(x²) + ε )"]:::sync
        SScale["x_norm = x / rms(x)"]:::sync
        SWeight["w  (learned weight, init ≈ 1.0)\nstored in GGUF as-is"]:::setup
        SOut["output = w * x_norm"]:::success
        SX --> SRMS --> SScale --> SOut
        SWeight --> SOut
    end

    subgraph Offset["Offset RMSNorm +1\n(MTP enorm / hnorm weights)"]
        direction TB
        OX["Input x\n[n_embd floats]"]:::setup
        ORMS["rms(x) = sqrt( mean(x²) + ε )"]:::sync
        OScale["x_norm = x / rms(x)"]:::sync
        OWeight["w  (learned weight, stored in GGUF)\napplied as (1 + w) at runtime"]:::setup
        OOut["output = (1 + w) * x_norm"]:::success
        OX --> ORMS --> OScale --> OOut
        OWeight --> OOut
    end

    Diff["Key difference:\nStandard can zero-gate (w→0 ⟹ output=0)\nOffset cannot (w→0 ⟹ output=x_norm)\nProvides a residual identity path\nthrough the normalization step"]:::optional

    Standard --- Diff
    Offset --- Diff
```

With `+1`, even if `w` decays toward zero during training, the normalized input still passes through unchanged, acting as a residual path inside normalization.

**In code:** `rmsNormPlusOne` in `src/models/qwen35.zig` (same as `rmsNorm`, multiplying by `(1.0 + w[i])` instead of `w[i]`).

### GGUF Tensor Names

MTP tensors sit at layer indices above the main layer count (e.g., `blk.64.*` for a 64-layer model with 1 MTP head):

| Tensor | Shape | Purpose |
|--------|-------|---------|
| `blk.64.nextn.eh_proj` | `[n_embd, 2×n_embd]` | Concatenation projection |
| `blk.64.nextn.embed_tokens` | `[vocab, n_embd]` | MTP embedding table |
| `blk.64.nextn.enorm` | `[n_embd]` | Embedding branch norm (+1 offset) |
| `blk.64.nextn.hnorm` | `[n_embd]` | Hidden state branch norm (+1 offset) |
| `blk.64.nextn.shared_head_head` | `[vocab, n_embd]` | Output projection |
| `blk.64.nextn.shared_head_norm` | `[n_embd]` | Pre-output norm |

Plus standard transformer block tensors (`attn_q.weight`, `ffn_gate.weight`, etc.) at the same layer index.

### GGUF File Layout: MTP Tensors Above Main Layers

Loaders detect MTP heads via `{arch}.nextn_predict_layers` metadata (typically 1) or by finding `blk.N.*` tensors with N >= the declared layer count:

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph GGUF["GGUF File (e.g. Qwen3.5-0.8B-MTP-Q4_K_M.gguf)"]
        direction TB
        Meta["GGUF Header + Metadata\nqwen3_5.nextn_predict_layers = 1\nqwen3_5.block_count = 64"]:::setup

        subgraph Main["Main Model Tensors  blk.0 … blk.63"]
            direction TB
            B0["blk.0.attn_q.weight\nblk.0.attn_k.weight\nblk.0.ffn_gate.weight\n..."]:::setup
            Bdots["blk.1 … blk.62\n(62 more layers)"]:::setup
            B63["blk.63.attn_q.weight\nblk.63.ffn_gate.weight\n..."]:::setup
            B0 -..- Bdots -..- B63
        end

        subgraph MTP["MTP Head Tensors  blk.64.*"]
            direction TB
            EHProj["blk.64.nextn.eh_proj\n[n_embd, 2×n_embd] , fusion projection"]:::migration
            Embed["blk.64.nextn.embed_tokens\n[vocab, n_embd] , MTP embedding table"]:::migration
            ENorm["blk.64.nextn.enorm\n[n_embd] , embedding branch +1 norm"]:::migration
            HNorm["blk.64.nextn.hnorm\n[n_embd] , hidden state branch +1 norm"]:::migration
            SHH["blk.64.nextn.shared_head_head\n[vocab, n_embd] , output projection"]:::migration
            SHN["blk.64.nextn.shared_head_norm\n[n_embd] , pre-output norm"]:::migration
            AttnW["blk.64.attn_q/k/v/o.weight\nblk.64.ffn_gate/up/down.weight\n(standard transformer weights)"]:::setup
        end

        Meta --> Main --> MTP
    end

    Note["Loader detects MTP depth:\nReads nextn_predict_layers from GGUF metadata,\nor probes for blk.{n_layers}.nextn.eh_proj.\n(max_blk_idx + 1) - block_count = 65 - 64 = 1 MTP head"]:::optional
    GGUF --> Note
```

## Draft/Verify Loop

MTP plugs into Agave's speculative decoding loop: drafts are generated cheaply and verified by the main model in one pass.

```mermaid
sequenceDiagram
    participant Main as Main Model (N layers)
    participant MTP as MTP Head (1 layer)
    participant KV as KV Cache

    Note over Main,KV: Forward pass, generate token t+1
    Main->>KV: Write K/V for token t
    Main->>Main: Save pre-norm hidden state
    Main-->>Main: Predict token t+1

    Note over MTP,KV: Draft pass, predict token t+2 cheaply
    MTP->>KV: Write K/V for token t+1 (MTP cache)
    MTP->>MTP: Fuse hidden(t) + embed(t+1)
    MTP-->>MTP: Draft token t+2

    Note over Main,KV: Verify pass, main model checks the draft
    Main->>KV: Write K/V for token t+1
    Main-->>Main: Predict token t+2 (independently)

    alt Draft accepted (70-85% of the time)
        Main-->>Main: Emit token t+1 AND token t+2 (free!)
    else Draft rejected
        Main-->>KV: Roll back MTP KV cache
        Main-->>Main: Emit token t+1 only, use main model's t+2
    end
```

Greedy decoding (temperature=0) is **lossless** (byte-identical to standard decoding); sampling (temperature>0) preserves the target distribution via rejection sampling.

## SSM State Checkpoint/Restore (Qwen 3.5)

Qwen 3.5's hybrid **DeltaNet SSM** layers mutate a **recurrent state** buffer in-place each pass, unlike pure attention (where rejection only rolls back KV pointers). Multi-step speculation therefore requires checkpointing SSM state before drafting and restoring it on rejection:

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    MainFwd["Main model forward\n(token t)\nSSM state updated in-place"]:::sync
    Checkpoint["Checkpoint SSM state\n~50 MiB memcpy\n(all SSM layers)"]:::migration
    MTPDraft["MTP head forward\n(token t+1 draft)\nSSM state updated again"]:::sync
    Verify["Main model verify\n(token t+1)\nCompares main prediction\nvs MTP draft token"]:::sync
    Accept["Draft accepted\nDiscard checkpoint\n(SSM state from draft pass is correct)"]:::success
    Reject["Draft rejected\nRestore SSM state\nfrom checkpoint\n(undo draft SSM mutations)"]:::danger
    NextToken["Continue from\naccepted SSM state"]:::success
    NextToken2["Continue from\nrestored SSM state\n(as if draft never ran)"]:::migration

    MainFwd --> Checkpoint
    Checkpoint --> MTPDraft
    MTPDraft --> Verify
    Verify -->|"main agrees\n(70-85%)"| Accept
    Verify -->|"main disagrees"| Reject
    Accept --> NextToken
    Reject --> NextToken2

    subgraph Cost["Why this hurts performance for Qwen 3.5"]
        direction LR
        C1["50 MiB checkpoint\n= ~100 μs memcpy\nevery token"]:::danger
        C2["50 MiB restore\non each rejection\n= additional latency"]:::danger
        C3["Net negative vs\nno speculation\nfor SSM-heavy models"]:::danger
        C1 --> C2 --> C3
    end

    Checkpoint -.->|"overhead"| Cost
```

Pure attention models (Qwen 3.6, Gemma 4) have no recurrent state, so rejection only resets KV pointers (essentially free). On Qwen 3.5, copying ~50 MiB of SSM state per token makes MTP a net negative unless acceptance is extremely high.

> **Note:** `saveSsmState`/`restoreSsmState` matters only for multi-depth MTP (depth > 1), where multiple draft steps mutate recurrent state. At depth=1 (the only depth used in practice), the single draft step's state is simply kept or discarded; the checkpoint/restore path is not currently exercised in the codebase.

## Performance Characteristics

Sharing the main model's checkpoint and representations gives MTP higher acceptance at lower memory cost than a separate draft model:

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph MTPArch["MTP (built-in heads)"]
        direction TB
        SharedEmbed["Shared Embedding Table"]:::setup
        MainLayers["Main Model Layers\n(all N layers)"]:::sync
        MTPHead1["MTP Head 0\n(1 layer)"]:::sync
        MTPHead2["MTP Head 1\n(1 layer, depth 1)"]:::sync
        Draft1["Draft token t+2"]:::success
        Draft2["Draft token t+3"]:::success
        SharedEmbed --> MainLayers
        MainLayers -- "pre-norm hidden\n(shared repr)" --> MTPHead1
        MainLayers -- "pre-norm hidden\n(shared repr)" --> MTPHead2
        MTPHead1 --> Draft1
        MTPHead2 --> Draft2
    end

    subgraph SeparateArch["Separate Draft Model"]
        direction TB
        TargetModel["Target Model\n(e.g. 27B, all N layers)"]:::setup
        DraftModel["Draft Model\n(e.g. 1.5B, M layers)"]:::setup
        TTarget["Token t+1"]:::success
        TDraft["Draft token t+2\n(independent distribution)"]:::migration
        TargetModel --> TTarget
        DraftModel --> TDraft
    end

    MTPArch -. "higher acceptance rate\nlower memory overhead" .- SeparateArch
```

| Metric | MTP | Separate Draft Model | N-gram |
|--------|-----|---------------------|--------|
| Acceptance rate | 70-85% | ~50% | Variable |
| Draft cost | ~5% of full forward | 100% of draft model | Zero |
| Memory overhead | ~2-10% | Full draft model weights | 8 KB history buffer |
| Model support | MTP-trained only | Any model pair | Any model |

### SSM Caveat (Qwen 3.5)

Qwen 3.5's hybrid DeltaNet SSM layers carry ~50 MiB of recurrent state (0.8B model), making checkpoint/restore overhead a net negative compared to pure-attention models (Qwen 3.6, Gemma 4); see [SSM State Checkpoint/Restore](#ssm-state-checkpointrestore-qwen-35) above.

## Models With MTP Support

| Model | MTP Depth | Status |
|-------|-----------|--------|
| Qwen 3.5 (0.8B, 9B; MoE variants) | 1 | Supported (SSM overhead caveat) |
| Qwen 3.6 (35B-A3B) | 1-3 | Architecture supported |
| DeepSeek V3/R1 | 1 | Not implemented |
| Gemma 4 | Separate assistant checkpoint | Future |

## Usage

```bash
# MTP speculative decoding
agave model-mtp.gguf --spec-mode mtp "What is quantum computing?"

# With custom draft depth
agave model-mtp.gguf --spec-mode mtp --spec-tokens 1 "Hello"

# Server mode has no speculative decoding: `--serve` warns and discards
# --spec-mode/--draft-model (single-token scheduled generation only).
```

MTP GGUFs must include `nextn` tensors ("-MTP" in filename, e.g., `Qwen3.5-9B-MTP-Q4_K_M.gguf`). Standard GGUFs without them report `n_mtp_layers=0` and fall back to single-token decode.

## Comparison With Other Spec Decode Modes

| Mode | `--spec-mode` | Draft Source | Best For |
|------|--------------|-------------|----------|
| DDTree | `ddtree` | Separate draft model | Best speedup with good draft model |
| Self-spec | `self` | Target model (skip layers) | No extra model needed |
| N-gram | `ngram` | Output history | Code, structured output, templates |
| Suffix | `suffix` | Cross-request cache | Server mode with shared context |
| Lookahead | `lookahead` | Jacobi parallel branches | Novel tokens, diverse output |
| **MTP** | `mtp` | Built-in prediction heads | MTP-trained models, best acceptance rate |
| **Medusa** | `medusa` | Built-in MLP heads (alias for MTP) | Medusa-format GGUFs |
| EAGLE | `eagle` | Hidden-state conditioned draft | High acceptance with EAGLE models |
| MLP Speculator | `mlp` | Frozen hidden-state draft | Lighter than EAGLE |

## Gotchas

- **The `+1` offset is easy to drop silently.** GGUF stores `enorm` and `hnorm` as plain `w` with no metadata flag. Using standard `output = w * x_norm` instead of `output = (1 + w) * x_norm` compiles and runs without crashing, silently removing the residual identity path and lowering acceptance; catch it by comparing against a known-good MTP acceptance rate.
- **Concatenation order must be `[embed; hidden]`, not `[hidden; embed]`.** Both orders produce a `2×n_embd` vector so nothing errors, but `eh_proj` weights expect embeddings first and silently produce garbage drafts if swapped.
- **MTP keeps its own KV cache.** Pure-attention models roll back only the MTP KV cache on rejection; Qwen 3.5's hybrid DeltaNet layers must also restore recurrent SSM state from checkpoint (see SSM State Checkpoint/Restore) or rejected draft passes contaminate subsequent tokens.

---

**In the code:** [src/models/qwen35.zig](../../src/models/qwen35.zig) (`mtpForward`, `rmsNormPlusOne`, MTP buffer allocation), [src/models/model.zig](../../src/models/model.zig) (`mtpForward`, `getMtpDepth`, `getMtpLogits`, `resetMtpCache` VTable methods), [src/spec/spec_decode.zig](../../src/spec/spec_decode.zig) (`draftMtp` function)

**Related:** [Chapter 2: The Transformer](02-the-transformer.md) (attention, RoPE, normalization), [Chapter 3: FFN](03-feed-forward-networks.md) (SwiGLU, MoE), [Chapter 7: Sampling](07-sampling.md) (argmax, temperature), [Chapter 17: Speculative Decoding](17-speculative-decoding.md) (DDTree, n-gram, verification)

**Next:** [Chapter 19: PFlash and Block Sparse Attention →](19-pflash-and-block-sparse.md) | **Back:** [Chapter 17: Speculative Decoding ←](17-speculative-decoding.md)

---

## Glossary

- **eh_proj**: GEMV projecting concatenated `[embed; hidden]` from `2×n_embd` back to `n_embd`.
- **enorm**: Offset RMSNorm weight tensor for the token embedding branch in an MTP head.
- **hnorm**: Offset RMSNorm weight tensor for the hidden-state branch in an MTP head.
- **MTP head**: Single transformer layer plus fusion plumbing that drafts a token from the pre-norm hidden state and current token embedding at ~5% of full forward cost.
- **nextn tensors**: GGUF tensors prefixed `blk.N.nextn.*` storing MTP head weights.
- **nextn_predict_layers**: GGUF metadata field giving the number of MTP depths in a checkpoint.
- **offset RMSNorm (+1 norm)**: RMSNorm applying `(1 + w) * x_norm` instead of `w * x_norm` so normalized input passes through even if `w` decays to zero.
- **pre-norm hidden state**: Residual stream after the last attention block, before the final FFN residual and output norm.
- **shared_head_head**: MTP output GEMV weight matrix (`n_embd` → `vocab_size`).
- **shared_head_norm**: RMSNorm weight before the MTP head's output projection.
- **SSM state checkpoint/restore**: Saving recurrent state before speculation and restoring it on rejection for hybrid models with in-place state mutation.
