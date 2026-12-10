# Chapter 19: PFlash and Block Sparse Attention

**Prerequisites:** [Chapter 2: The Transformer](02-the-transformer.md), [Chapter 5: Memory and Caching](05-memory-and-caching.md), [Chapter 17: Speculative Decoding](17-speculative-decoding.md)

**Time:** ~16 min

> After this chapter you can explain block sparsity masks, PFlash speculative prefill, alpha tuning, and PFlash+DDTree composition.

A 128K-token prompt with full causal attention takes 128K × 128K / 2 = 8 billion dot products per layer, yet output depends on a small fraction of the input (relevant passages, key constraints, core system instructions). Two techniques in `src/ops/sparse_attn.zig` and `src/spec/pflash.zig` cut this waste:

1. **Block sparse attention**: skip dot products for non-interacting block pairs.
2. **PFlash**: score blocks with a cheap model, then prefill only the kept blocks through the target model.

---

## Block Sparse Attention

Standard attention is O(n²) in sequence length and dominates long-context runtime. Block sparse attention groups tokens into blocks and restricts which pairs interact.

### The Sparsity Pattern

Agave's `sparse_attn.zig` uses BigBird-style block sparsity with global blocks and a causal sliding window, skipping all other pairs:

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Q["Query Block\n(any position)"]:::setup
    G["Global Blocks\n(first G blocks)"]:::sync
    W["Window Blocks\n(±W blocks, causal-bounded)"]:::sync
    S["All Other Blocks\n(skipped)"]:::danger
    KV_G["KV Vectors\nDot products computed"]:::success
    KV_W["KV Vectors\nDot products computed"]:::success
    SKIP["No dot products\ninner loop never executes"]:::danger

    Q --> G
    Q --> W
    Q --> S
    G --> KV_G
    W --> KV_W
    S --> SKIP

    subgraph Always["Always attended"]
        G
    end

    subgraph Local["Local context"]
        W
    end

    subgraph Masked["Masked out (~85-98% of pairs)"]
        S
        SKIP
    end
```

- **Global blocks**: The first G blocks attend to and are attended by every block (typically BOS, system prompt, and task prefix).
- **Sliding window**: Each block attends ±W blocks within the causal mask, preserving local sequential context.

### Block Attention Matrix Layout

Query blocks (rows) vs KV blocks (columns) for an 8-block sequence with G=2, W=2 (`BlockSparsePattern` defaults to `n_global = 2`, `window = 1`; W=2 makes the local band clearer). G = global, W = sliding window, unmarked = masked out:

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    K0["KV 0\n(global)"]:::success
    K1["KV 1\n(global)"]:::success
    K2["KV 2"]:::sync
    K3["KV 3"]:::sync
    K4["KV 4"]:::sync
    K5["KV 5"]:::sync
    K6["KV 6"]:::sync
    K7["KV 7"]:::sync
    Q0n["Q0: attends G0"]:::setup
    Q3n["Q3: attends G0, G1, W1, W2, W3"]:::setup
    Q5n["Q5: attends G0, G1, W3, W4, W5"]:::setup
    Q7n["Q7: attends G0, G1, W5, W6, W7"]:::setup
    LG["G = global (always)"]:::optional
    LW["W = window (local)"]:::optional
    LD["unmarked = masked, skipped"]:::optional

    subgraph KV["KV blocks (columns)"]
        direction LR
        K0
        K1
        K2
        K3
        K4
        K5
        K6
        K7
    end

    subgraph Q0["Query 0"]
        Q0n
    end
    subgraph Q3["Query 3"]
        Q3n
    end
    subgraph Q5["Query 5"]
        Q5n
    end
    subgraph Q7["Query 7"]
        Q7n
    end

    Q0n -->|"G"| K0
    Q3n -->|"G"| K0
    Q3n -->|"G"| K1
    Q3n -->|"W"| K2
    Q3n -->|"W"| K3
    Q5n -->|"G"| K0
    Q5n -->|"G"| K1
    Q5n -->|"W"| K3
    Q5n -->|"W"| K4
    Q5n -->|"W"| K5
    Q7n -->|"G"| K0
    Q7n -->|"G"| K1
    Q7n -->|"W"| K5
    Q7n -->|"W"| K6
    Q7n -->|"W"| K7

    subgraph Legend["Legend"]
        LG
        LW
        LD
    end
```

Each query block computes scores only for the G global blocks and W+1 causal window blocks around itself; all other pairs are skipped so the inner loop never runs. At 2048 blocks (128K tokens) with G=2, W=2, under ~1% of pairs are attended (~0.5% by the dot-product table below).

### Implementation

Block-level CPU kernel in `sparse_attn.zig`:

```text
for each query_block qb:
    accumulate attention over:
        global_blocks[0..G]            // always attend
        window_blocks[qb-W .. qb+1]    // W+1 blocks including self
    skip all other kv_blocks           // no dot products computed
```

**Implementation:** [`src/ops/sparse_attn.zig`](../../src/ops/sparse_attn.zig) (`buildMask`, `sdpaHeadSparse`)

Used only during PFlash's scorer pass, not target prefill (which receives the compressed prompt) or single-token decode.

### Complexity

| Sequence length | Full attention | Block sparse (G=2, W=2 illustration; default W=1, B=64) |
|-----------------|---------------|-------------------------------|
| 8K tokens (128 blocks) | 64M dot products / layer | ~5M dot products / layer |
| 32K tokens (512 blocks) | 1B dot products / layer | ~20M dot products / layer |
| 128K tokens (2048 blocks) | 16B dot products / layer | ~80M dot products / layer |

Savings scale with sequence length: roughly 200x cheaper per layer at 128K tokens.

---

## PFlash: Speculative Prefill

Block sparse attention keeps scoring cheap; PFlash uses that scorer to select which blocks the target model prefills.

### The Core Algorithm

Four sequential stages: sparse scoring over the full prompt, adaptive block selection, compressed target prefill, and speculative decode:

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Prompt["Full Prompt\n(e.g. 128K tokens)"]:::setup
    Scorer["Scorer Model\n(small, 0.5-3B)"]:::setup
    Sparse["Block Sparse\nAttention"]:::sync
    BlockScores["Per-block\nimportance scores"]:::migration
    Threshold["alpha * mean(scores)"]:::migration
    Kept["Selected blocks\n(5-15% of total)"]:::migration
    Compress["Compress to\nselected spans only"]:::migration
    Target["Target Model\n(large, 8-70B)"]:::setup
    KVCache["Populated KV Cache\n(compressed context)"]:::success
    DDTree["DDTree Speculative\nDecode"]:::sync
    Tokens["Output Tokens"]:::success

    Prompt --> Score

    subgraph Score["Stage 1: Score (fast)"]
        Scorer --> Sparse --> BlockScores
    end

    BlockScores --> Select

    subgraph Select["Stage 2: Select"]
        Threshold --> Kept
    end

    Kept --> Prefill

    subgraph Prefill["Stage 3: Prefill (expensive)"]
        Compress --> Target --> KVCache
    end

    KVCache --> Decode

    subgraph Decode["Stage 4: Decode"]
        DDTree --> Tokens
    end
```

**1. Score:** Run the scorer over the full prompt with block sparse attention. Currently, blocks are scored by sequence position (recency heuristic) because attention-weight extraction is not wired into the pipeline yet.

**2. Select:** Keep blocks above the adaptive threshold:

```text
mean_score = mean(all block scores)
selected = {block b : score[b] > alpha * mean_score}
```

**Implementation:** [`src/spec/pflash.zig`](../../src/spec/pflash.zig) (`selectBlocks`)

At `alpha=0.85`, typical prompts keep 5-15% of blocks.

**3. Prefill:** Concatenate selected spans and run standard target prefill over only those tokens.

**4. Decode:** Run DDTree speculative decode against the compressed KV cache.

### Adaptive Threshold vs Fixed Top-K

The threshold `alpha * mean(scores)` adapts to prompt density: a dense reference has a high mean and keeps more blocks, while a padded narrative has a low mean and drops boilerplate.

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Scores["Block Importance Scores"]:::setup
    Mean["Compute mean(scores)"]:::sync
    Threshold["threshold = alpha * mean"]:::migration
    Keep["Keep block\n(sent to target model)"]:::success
    Drop["Drop block\n(never reaches target)"]:::danger
    D1["block: 0.80 -- KEEP"]:::success
    D2["block: 0.60 -- DROP"]:::danger
    D3["block: 0.90 -- KEEP"]:::success
    P1["block: 0.90 -- KEEP"]:::success
    P2["block: 0.05 -- DROP"]:::danger
    P3["block: 0.03 -- DROP"]:::danger

    Scores --> Mean
    Mean --> Threshold
    Threshold --> Compare{"score > threshold?"}
    Compare -->|yes| Keep
    Compare -->|no| Drop

    subgraph Dense["Dense prompt (API docs)\nmean=0.78, threshold=0.66"]
        D1
        D2
        D3
    end

    subgraph Padded["Padded prompt (novel + boilerplate)\nmean=0.14, threshold=0.12"]
        P1
        P2
        P3
    end

    Keep -.->|"~70% kept\n(dense case)"| Dense
    Drop -.->|"~92% dropped\n(padded case)"| Padded
```

Two 128K-token prompts at alpha=0.85:

```text
Dense technical reference (API docs, 128K tokens):
  scores:  [0.8, 0.9, 0.7, 0.85, 0.6, 0.9, 0.8, ...]
  mean:    0.78
  threshold: 0.66
  selected: ~70% of blocks (doc is uniformly dense)

Padded narrative with boilerplate (novel + copyright headers, 128K tokens):
  scores:  [0.9, 0.1, 0.05, 0.08, 0.02, 0.85, 0.03, ...]
  mean:    0.14
  threshold: 0.12
  selected: ~8% of blocks (most content is irrelevant)
```

Fixed top-K=50 would over-compress the dense prompt and under-compress the padded one; the adaptive threshold handles both.

### Step-by-Step Walkthrough

**Setup:**
```bash
agave target-14B.gguf \
  --draft-model draft-1.5B.gguf \
  --spec-mode pflash \
  --pflash-alpha 0.85 \
  --pflash-block-size 64 \
  "You are a code reviewer. [... 60K tokens of context ...] What does this function do?"
```

**Internal steps:**

1. Scorer (`draft-1.5B`) runs block sparse attention over 60K tokens (~200ms vs ~4000ms for full attention).
2. Each of the ~940 blocks is scored from the scorer's key vectors at that position.
3. Alpha selection keeps ~120 blocks (13%, ~7700 tokens) covering the function definition, call sites, and relevant types.
4. Target (`target-14B`) prefills those 7700 tokens (TTFT comparable to a 7700-token prompt, not 60K).
5. DDTree decode runs at full target-model quality.

### Choosing Alpha

Lower alpha compresses more aggressively (faster prefill, higher quality risk):

| Alpha | Typical selection rate | Use when |
|-------|----------------------|----------|
| 0.95 | 15-20% | Output quality is critical, modest TTFT improvement acceptable |
| 0.85 | 10-20% | Good balance for most tasks (default) |
| 0.70 | 5-10% | Aggressive; prompts with large irrelevant sections |
| 0.50 | 2-5% | Very aggressive; only well-structured retrieval prompts |

Retention is also capped by `max_kept_ratio` (default 0.20); exceeding 20% requires raising that cap.

Tuning: start at 0.85 on representative prompts, lower toward 0.75 if quality holds, or raise to 0.90-0.95 if quality degrades. The right value depends on prompt compressibility and task sensitivity.

### Using a Separate Scorer Model

By default, `--draft-model` also scores blocks, though draft models are sized for token prediction rather than lightweight block ranking:

```bash
# Default: draft model is also the scorer
agave target.gguf --draft-model draft-3B.gguf --spec-mode pflash "prompt"

# Separate scorer: use a tiny model just for block importance ranking
agave target.gguf \
  --draft-model draft-3B.gguf \
  --pflash-scorer scorer-0.5B.gguf \
  --spec-mode pflash \
  "prompt"
```

A dedicated scorer stays in memory alongside the draft model, runs once at prefill, then sits idle while the draft runs DDTree decode. Use one when the draft model is large (3B+), you have a tiny scorer (0.5B or less) adequate for block ranking, or you want minimum scorer latency for TTFT.

### PFlash + DDTree: Full Pipeline

PFlash shrinks prefill (TTFT) and DDTree accelerates decode; because they target separate bottlenecks, their gains multiply:

```mermaid
sequenceDiagram
    participant User
    participant Scorer as Scorer Model (small)
    participant Target as Target Model (large)
    participant Draft as Draft Model (small)

    User->>Scorer: Full prompt (128K tokens)
    Note over Scorer: Block sparse attention pass (~200ms)
    Scorer-->>Target: Selected blocks only (~8K tokens)
    Note over Target: Compressed prefill (~500ms vs 6000ms)
    Target-->>Draft: KV cache ready, begin decode

    loop DDTree decode (per generation step)
        Draft->>Draft: Propose 5-token tree (~8ms)
        Draft->>Target: Tree of candidates
        Target->>Target: Verify batch in 1 pass (~65ms)
        Target-->>User: Accept ~3 tokens on average
    end
```

Combined invocation:

```bash
agave target-14B.gguf \
  --draft-model draft-1.5B.gguf \
  --spec-mode pflash \
  --pflash-alpha 0.85 \
  --spec-tokens 5 \
  --tree-budget 64 \
  "prompt"
```

**Combined pipeline:**

```text
[PREFILL PHASE]
Scorer: block sparse pass over 128K tokens  (~200ms)
  -> select 8K tokens (alpha threshold)
Target: prefill 8K compressed tokens         (~500ms)
  vs. target: prefill 128K tokens            (~6000ms without PFlash)

[DECODE PHASE]
Draft (1.5B): 5-token proposal               (~8ms)
DDTree build: heap + tree compile            (~0.1ms)
Target verify: 1 batched tree pass           (~65ms)
Accept ~3 tokens average

Effective decode: ~35 tok/s (same as without PFlash -- TTFT improved, not tok/s)
```

Latency breakdown for a 128K-token prompt generating 500 tokens:

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    B_TTFT["TTFT: 6000ms\n(full 128K prefill)"]:::danger
    B_DEC["Decode: 33000ms\n(500 tokens, 1 per step)"]:::danger
    P_TTFT["TTFT: 700ms\n(8K compressed prefill)"]:::success
    P_DEC["Decode: 33000ms\n(500 tokens, 1 per step)"]:::danger
    D_TTFT["TTFT: 6000ms\n(full 128K prefill)"]:::danger
    D_DEC["Decode: 14000ms\n(~3 tokens accepted/step)"]:::success
    C_TTFT["TTFT: 700ms\n(8K compressed prefill)"]:::success
    C_DEC["Decode: 14000ms\n(~3 tokens accepted/step)"]:::success

    subgraph Baseline["No features\n39s total"]
        B_TTFT --> B_DEC
    end

    subgraph PFlashOnly["PFlash only\n34s total"]
        P_TTFT --> P_DEC
    end

    subgraph DDTreeOnly["DDTree only\n20s total"]
        D_TTFT --> D_DEC
    end

    subgraph Both["PFlash + DDTree\n15s total"]
        C_TTFT --> C_DEC
    end
```

### Block Size Tuning

`--pflash-block-size` sets selection granularity (default 64 tokens):

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    FA["tok 0-15\nKEPT"]:::success
    FB["tok 16-31\ndropped"]:::danger
    FC["tok 32-47\nKEPT"]:::success
    FD["tok 48-63\ndropped"]:::danger
    FE["tok 64-79\nKEPT"]:::success
    FF["tok 80-95\ndropped"]:::danger
    FG["tok 96-111\nKEPT"]:::success
    FH["tok 112-127\ndropped"]:::danger
    CA["tok 0-63\nKEPT (contains important lines)"]:::success
    CB["tok 64-127\ndropped (all or nothing)"]:::danger
    T1["Fine: precise selection\nmore overhead per span\nbetter for code/JSON/tables"]:::optional
    T2["Coarse: fast scoring\nfewer discontinuous spans\nbetter for long-form text"]:::optional

    subgraph Fine["Fine blocks (16-32 tokens)\nBlock size = 16 tokens"]
        direction LR
        FA
        FB
        FC
        FD
        FE
        FF
        FG
        FH
    end

    subgraph Coarse["Coarse blocks (64-128 tokens)\nBlock size = 64 tokens"]
        direction LR
        CA
        CB
    end

    subgraph Tradeoff["Tradeoff"]
        T1
        T2
    end
```

- **Smaller blocks (16-32 tokens)**: finer selection (isolate single sentences), but more blocks to score and more discontinuous prefill spans; try 32 for code, JSON, or tables.
- **Larger blocks (64-128 tokens)**: faster scoring and fewer discontinuous spans, but whole-paragraph keep/drop decisions; try 128 for long-form text.

---

## When to Use Each Feature

### Block Sparse Attention (used automatically by PFlash scorer)

Runs automatically inside the PFlash scorer (not invoked directly). Global blocks (first G) see everything, window blocks preserve local coherence, and blocks outside the window are invisible to non-global queries during scoring. Keep critical late-prompt details within a global block's window or increase G (not yet exposed as a CLI flag).

### PFlash

- **Use when**: TTFT matters, prompts are 32K+ tokens, and much of the context is irrelevant (RAG chunks, long documents, conversation history).
- **Avoid when**: prompts are short (< 8K tokens), every span is critical (adversarial robustness testing, legal analysis), or output must match non-PFlash deterministically (PFlash is approximate).

### DDTree

- **Use when**: decode throughput matters (hundreds of output tokens), a same-family draft model is available, and the target is large (8B+).
- **Avoid when**: outputs are short (< 20 tokens), or no draft model exists and self-spec quality is poor.

---

## Summary

Block sparse attention cuts scoring from O(n²) to O(n) via global plus sliding-window masks. PFlash uses that scorer to shrink a 128K-token prefill to 5-15K tokens before DDTree accelerates decode, combining independent TTFT and throughput gains.

## Gotchas

- **Aggressive alpha degrades quality silently.** Lowering `--pflash-alpha` (e.g., 0.85 toward 0.50) never errors; dropped load-bearing constraints or definitions cause wrong or hallucinated answers with no in-band signal. Re-validate output quality on representative prompts after lowering alpha.
- **`max_kept_ratio` (default 0.20) is a hard cap.** Even dense prompts where the adaptive threshold would keep 70-90% of blocks (API references, technical specs) are capped at 20% unless you raise `max_kept_ratio` separately from alpha.
- **Block size interacts with alpha.** Coarser blocks (128 tokens) force paragraph-level keep/drop decisions, letting boilerplate dilute an important sentence below threshold or letting one sentence pull boilerplate above it. Tune `--pflash-block-size` alongside `--pflash-alpha` for the prompt's structure.

---

**In the code:** [src/ops/sparse_attn.zig](../../src/ops/sparse_attn.zig) (block sparse CPU SDPA kernel), [src/spec/pflash.zig](../../src/spec/pflash.zig) (block scoring, adaptive threshold, compressed prefill)

**Next:** [Chapter 20: Diffusion Language Models →](20-diffusion-lm.md) | **Back:** [Chapter 18: Multi-Token Prediction ←](18-multi-token-prediction.md) | **Related:** [Chapter 17: Speculative Decoding ←](17-speculative-decoding.md)

---

## Glossary

- **adaptive threshold (alpha)**: Selection criterion `alpha × mean(block_scores)` determining which blocks survive PFlash compression.
- **block importance score**: Per-block value indicating relevance to the model's output.
- **block sparse attention**: Attention approximation restricting interacting block pairs, cutting complexity from O(n²) to O(n).
- **compressed prefill**: Standard target prefill run over only PFlash-selected tokens.
- **global block**: One of the first G blocks attended by every query block (typically the system prompt).
- **max_kept_ratio**: Cap (default 0.20) on the fraction of blocks PFlash can retain.
- **pflash-alpha**: Tunable compression threshold multiplier (default 0.85); lower is more aggressive.
- **pflash-block-size**: Block selection granularity in PFlash (default 64 tokens).
- **PFlash**: Speculative prefill using a cheap scorer to select and prefill only important KV blocks.
- **scorer model**: Small model running block sparse attention over the full prompt to produce per-block importance scores.
- **sliding window (block sparse)**: Pattern where each query block attends to ±W neighboring blocks for local context.
- **sparsity pattern**: Combination of global blocks and sliding window determining which block pairs compute attention.
