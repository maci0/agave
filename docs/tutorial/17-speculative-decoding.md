# Chapter 17: Speculative Decoding & DDTree

**Prerequisites:** [Chapter 5: Memory and Caching](05-memory-and-caching.md) (KV cache rollback on rejection), [Chapter 2: The Transformer](02-the-transformer.md) (target-model verification)

**Time:** ~29 min

> After this chapter you can explain draft/verify/accept, DDTree, self-speculative, EAGLE, MTP overview, and every `--spec-mode` value.

Standard autoregressive decoding generates one token per forward pass. On large models, each pass takes tens of milliseconds, so generation rate is bottlenecked by model size rather than memory bandwidth. Speculative decoding avoids this by proposing multiple tokens with a cheap draft model and verifying them against the target model.

## The Core Idea

1. **Draft**: A small, fast model generates K candidate tokens autoregressively.
2. **Verify**: The target model checks each draft token.
3. **Accept**: Matching tokens are free (no extra target compute).
4. **Correct**: At the first mismatch, the target's prediction replaces the draft's.

```mermaid
sequenceDiagram
    participant Draft as Draft Model<br/>(small, fast)
    participant Target as Target Model<br/>(large, accurate)
    participant Output as Output Stream

    Draft->>Draft: generate K=5 candidate tokens<br/>["the", "cat", "sat", "on", "a"]
    Draft->>Target: proposed tokens + draft logits

    loop for each draft token
        Target->>Target: verify token at position i
        alt target agrees (accept)
            Target->>Output: emit accepted token
        else target disagrees (reject)
            Target->>Output: emit target's correction token
            Note over Target,Output: stop here, discard remaining drafts
        end
    end

    Target->>Draft: rollback KV cache to accepted prefix
    Note over Draft,Target: next round starts from accepted position
```

At 70-80% acceptance, speculative decoding delivers 2-3x higher tok/s with **no quality loss**: greedy decoding (temperature=0) is byte-identical to the target model alone, and sampling (temperature>0) preserves the target distribution via rejection sampling.

## Modes in Agave

### Separate Draft Model (`--draft-model`)

Loads a small model alongside the target; speedup is highest when both share a model family (e.g., Qwen3-1.5B drafting for Qwen3-8B):

```bash
agave Qwen3-8B.gguf --draft-model Qwen3-1.5B.gguf "What is quantum computing?"
```

The draft shares the GPU/CPU backend and thread pool, adding only its weights and a small KV cache to memory.

### DDTree Mode (`--spec-mode ddtree`)

DDTree (Ringel & Romano, 2026) builds a **tree** of candidate continuations instead of one path, using a best-first heap over the draft model's per-position distributions to pick the highest-probability prefixes.

```bash
agave model.gguf --draft-model draft.gguf --spec-mode ddtree --spec-tokens 5 --tree-budget 64 "prompt"
```

```mermaid
graph LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Root["[prefix]\nshared KV cache"]:::setup

    D0A["the\n(p=0.60)"]:::sync
    D0B["a\n(p=0.25)"]:::sync
    D0C["an\n(p=0.10)"]:::sync
    D1A["cat\n(p=0.55)"]:::migration
    D1B["dog\n(p=0.30)"]:::migration
    D1C["cat\n(p=0.60)"]:::migration
    D2A["sat\n(p=0.70)"]:::success
    D2B["ran\n(p=0.20)"]:::success
    D2C["sat\n(p=0.45)"]:::success

    Root --> D0A
    Root --> D0B
    Root --> D0C

    D0A --> D1A
    D0A --> D1B
    D0B --> D1C

    D1A --> D2A
    D1A --> D2B
    D1B --> D2C

    subgraph Depth0["Depth 0, top tokens at position 1"]
        D0A
        D0B
        D0C
    end

    subgraph Depth1["Depth 1, top tokens at position 2"]
        D1A
        D1B
        D1C
    end

    subgraph Depth2["Depth 2, top tokens at position 3"]
        D2A
        D2B
        D2C
    end
```

**How it works:**

1. Draft runs K forward passes, saving the full logit distribution at each step.
2. Partial selection extracts the top-B tokens at each depth.
3. A max-heap explores continuations by cumulative log-probability.
4. Each pop adds a node and pushes its sibling (same depth, next rank) and child (next depth, rank 0).
5. The tree compiles into flat arrays with ancestor bitmasks for tree attention.
6. Verification walks the tree, accepting any child whose token matches the target's argmax at that depth.

Exploring multiple branches yields longer accepted prefixes than single-path speculation.

**Key parameters:**
- `--spec-tokens K`: draft depth (default: 5); higher values deepen the tree but add draft compute.
- `--tree-budget B`: maximum tree nodes (default: 64); higher values widen the tree but add verification compute.

### Self-Speculative Mode (`--spec-mode self`)

Uses the target model as its own draft by skipping layers during drafting (no extra model, trading draft quality for speed):

```bash
agave model.gguf --spec-mode self "prompt"
agave model.gguf --spec-mode self --draft-layers 9 "prompt"  # skip 9 layers
```

`--draft-layers` sets how many middle layers to skip (default: 50% of total layers). Skipping fewer layers raises acceptance at the cost of slower drafts.

### N-gram Mode (`--spec-mode ngram`)

Drafts from output history with no draft model or extra forward passes. It scans the last 2048 generated tokens for n-gram matches (n=3..10) of the current tail and proposes the tokens that followed.

```bash
agave model.gguf --spec-mode ngram "Write a Python function to sort a list"
agave model.gguf --spec-mode ngram --spec-tokens 8 "Generate a JSON schema"
```

**How it works:** If earlier output contained "```python\ndef sort_list" and the current tail ends with "```python\ndef", the matcher proposes "sort_list" as draft tokens for target verification; accepted tokens skip forward passes.

**Best for:** code (repeated patterns, imports, boilerplate), structured output (JSON, XML), templates, and repetitive lists. **Not useful for:** creative writing, conversation, or reasoning (low repetition).

**Worked example** (generating a list):

```text
Generated so far: "1. Apple\n2. Banana\n3. Cherry\n4. "
Last 3 tokens: ["\n", "4", ". "]

N-gram search finds "\n" + "2" + ". " earlier in history
-> proposes continuation: ["B", "anana", "\n", "3"]

Target model verifies:
  - "D" (reject -- target wants "Date" not "Banana")
  - 0 tokens accepted, correction token = "D"

Next attempt after "Date\n5. ":
  N-gram finds "\n" + "5" + ". " -- no earlier match with "5"
  Falls back to single-token decode
```

Zero draft-weight memory overhead; the per-request history buffer is 8 KB (2,048 tokens). `SharedNgramPool` (~32 KB / 8,192 tokens, spinlock-guarded) exists for cross-request sharing, but no server slot speculates today: the server only clears `global_pool`, and the CLI speculative loop runs with `global_pool == null` (`src/spec/ngram.zig`). Treat cross-request warm starts as unbuilt.

### Suffix Decoding (`--spec-mode suffix`)

Like n-gram, with a larger per-request cache (10,000 tokens; `SuffixState.cache_capacity` in `src/spec/ngram.zig`), **exact suffix matching**, and **dynamic speculation depth** (longer matches propose more tokens).

```bash
agave model.gguf --spec-mode suffix "Complete this function:"
```

A k-token suffix match proposes the following tokens, scaling draft depth from k=1 at minimum match to k=max_k at maximum match.

**Best for:** shared-context chat, code completion with common library patterns, and long structured outputs. Exact suffix matching outperforms fixed-length n-grams on diverse token patterns.

### Lookahead Decoding (`--spec-mode lookahead`)

Jacobi-style parallel decoding with no draft model or history matching. It maintains W=5 branches of N=7 candidate tokens, advancing each via `target.forward()` on its last token, then scanning branches for n-gram matches against the current context.

```bash
agave model.gguf --spec-mode lookahead "Write code to parse JSON:"
```

```mermaid
graph LR
    classDef setup fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync  fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef success fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18

    Ctx["Current context\n[token₁, token₂, ...]"]:::setup
    B0["Branch 0\n[tok_a, tok_b, tok_c...]"]:::sync
    B1["Branch 1\n[tok_d, tok_e, tok_f...]"]:::sync
    B2["Branch 2\n[tok_g, tok_h, tok_i...]"]:::sync
    M["N-gram match found\nin Branch 1"]:::success
    Out["Propose B1 continuation\nas draft tokens"]:::success

    Ctx --> B0
    Ctx --> B1
    Ctx --> B2
    B1 --> M --> Out
```

**Tradeoff vs n-gram:** generates *novel* tokens from the start of generation, but runs W extra `target.forward()` calls per step, paying off only at high acceptance rates.

### EAGLE (`--spec-mode eagle`)

EAGLE (Efficient Acceleration via Greedily-Embedded Token Entropy) conditions the draft model on the **target model's hidden state** rather than only the previous token:

1. `target.forward(tok)` runs normally; Agave extracts `target.getHiddenState()`.
2. `draft.eagleForward(tok, target_hidden)` combines the token embedding with that hidden state.
3. The draft's own hidden state chains into subsequent draft steps (EAGLE-1 autoregressive).

```bash
agave target.gguf --draft-model eagle-draft.gguf --spec-mode eagle "prompt"
```

**Why it works:** the target hidden state encodes full context semantics, giving higher acceptance than token-only drafts of the same size. Community EAGLE checkpoints (e.g., `EAGLE-LLaMA3-Instruct-8B`) use `eagleForward()`; standard draft models fall back to `forward()` (same as `--spec-mode standard`).

### EAGLE-3 (`--spec-mode eagle3`)

Refines EAGLE-1 by conditioning on the **pre-output-norm** hidden state, saving the raw residual stream before final `rmsNorm(hidden, output_norm)`. Output normalization forces unit magnitude and discards scale cues that can signal confidence or domain shifts.

```bash
agave target.gguf --draft-model eagle-draft.gguf --spec-mode eagle3 "prompt"
```

Gemma 4 and DiffusionGemma save `hidden_pre_norm`; any model exposing that field gets EAGLE-3 support via generic vtable dispatch. Other models fall back to post-norm hidden states (same as `--spec-mode eagle`). Draft models trained on pre-norm states benefit most.

### MLP Speculator (`--spec-mode mlp`)

Single-step conditioning: all K draft steps reuse the **frozen** pre-draft target hidden state instead of an autoregressive chain. Cheaper than EAGLE (no draft KV growth) with slightly lower acceptance.

```bash
agave target.gguf --draft-model mlp-speculator.gguf --spec-mode mlp "prompt"
```

|Mode|Draft conditioning|KV growth|Acceptance|
|-----|-----|-----|-----|
|`standard`|Previous token only|Yes|Low-Medium|
|`eagle`|Target hidden (chained)|Yes|High|
|`mlp`|Target hidden (frozen)|No|Medium-High|

### DSpark (`--spec-mode dspark`)

DSpark (Cheng et al., 2026, DeepSeek-AI) pairs parallel drafting with load-aware verification to counter **suffix decay** (later positions lose correlation and acceptance) and **verification waste** (verifying every draft token under load hurts throughput).

```bash
agave target.gguf --draft-model draft.gguf --spec-mode dspark "prompt"
```

**Two components:**

1. **Semi-autoregressive generation**: a parallel backbone produces all `γ` draft logits in one pass, and a lightweight sequential head adds intra-block dependency:
   - **Markov head**: first-order transition bias `B(x_{k-1}, ·) = W1[x_{k-1}] W2` (low-rank `V×V`, rank 256) that boosts coherent continuations and suppresses cross-mode collisions (e.g., "of course" vs "no problem" → avoids "of problem").
   - **RNN head**: gated recurrent state accumulating full intra-block prefix history at slightly higher sequential cost.
2. **Confidence-scheduled verification**: a confidence head predicts per-position acceptance `c_k = σ(w^T [h_k; W1[x_{k-1}]])`, giving cumulative prefix survival `a_{r,j} = Π_{i≤j} c_i`. The **Hardware-Aware Prefix Scheduler** (Algorithm 1) maximizes system throughput `Θ = τ × SPS(B)` (with measured steps-per-second `SPS(B)` at batch size `B`) by sorting `(request, position)` candidates by descending survival, admitting tokens while throughput rises, and stopping at the first drop (preserving the non-anticipating property required for lossless verification).

**Performance** (DeepSeek paper results, DeepSeek-V4 serving):
- 60–85% faster per-user generation vs. MTP-1 baseline at matched throughput
- Outperforms Eagle3 (autoregressive) by 27–31% accepted length across math/code/chat
- Outperforms DFlash (parallel) by 16–18% accepted length

**Current Agave implementation:** `--spec-mode dspark` drafts via the existing draft model (any mode), then runs `dsparkTrimDraft()`, dropping tokens whose prefix survival (estimated from long-run per-position acceptance history) falls below 0.15 before verification.

**Training** (requires DeepSpec): loss `α_ce × L_ce + α_tv × L_tv + α_conf × L_conf` with position weights `exp(-(k-1)/γ)`. TV loss (`‖p_draft − p_target‖₁`) directly maximizes expected acceptance; confidence loss trains `c_k` against analytical acceptance `1 − ½‖p_d − p_t‖₁`.

### DFlash2 (`--spec-mode dflash2`)

Block-diffusion drafter: one parallel forward predicts a whole block of draft tokens instead of autoregressive stepping. Slot 0 holds the last verified token; remaining slots start as mask embeddings. Attention is bidirectional within the block over injected target hidden features plus ephemeral block keys. Checkpoints omit embeddings and LM head, binding both from the target at load (`bindTarget`). Alias: `dflash`.

```bash
agave target.gguf --draft-model draft.gguf --spec-mode dflash2 "prompt"
```

Without `--draft-model`, `--spec-mode dflash2` waits for the draft provider (same as EAGLE/PFlash). Kernels live in `src/spec/dflash2.zig`; the model wrapper is `src/models/dflash2.zig`.

### Medusa (`--spec-mode medusa`)

Parallel MLP prediction heads trained atop the base model predict positions +1 through +N simultaneously from one hidden state, reusing MTP's `mtpForward(token, depth)` path.

```bash
agave model-medusa.gguf --spec-mode medusa "prompt"
```

Load a Medusa GGUF directly (it bundles base weights and prediction heads); `--spec-mode medusa` aliases the MTP path.

### FR-Spec: Frequency-Ranked Vocabulary (`--spec-token-map`)

Restricts the draft LM head to high-frequency tokens via a pre-computed token ID file (one per line, or whitespace/comma separated):

```bash
agave target.gguf --draft-model draft.gguf --spec-token-map freq.txt "prompt"
```

Format (plain text token IDs):

```text
532 4096 1024 258 99 ...
```

**How it works:** After the draft forward pass, logits for unmapped tokens are set to -∞ before argmax/sampling, limiting proposals to high-frequency tokens the target is more likely to accept (inspired by SGLang's FR-Spec, arxiv 2502.14856, ACL 2025). Build maps from the target's training corpus or top-K tokenizer frequencies.

## Architecture

```text
src/spec/
├── spec_decode.zig  , orchestrator: draft, verify, generation loop
│                       draftEagle, draftMlpSpeculator, draftLookahead,
│                       buildTokenMask (FR-Spec), dsparkTrimDraft
├── caps.zig         , per-mode provider table (named wait if unsatisfied)
├── ddtree.zig       , DDTree: heap, tree build, compile, acceptance walk
├── pflash.zig       , PFlash: block scoring, adaptive selection, compressed prefill
├── dflash2.zig      , DFlash2 block-diffusion draft kernels + path selector
└── ngram.zig        , N-gram history + SharedNgramPool (cross-request type; unused by server slots)
                        SuffixState (10k per-request cache, dynamic k)
                        LookaheadState (Jacobi branches)

src/backend/kernels/cpu/
└── sdpa_tree.zig    , tree-masked SDPA kernel (ancestor bitmask attention)

src/models/model.zig
└── VTable: get_hidden_state, eagle_forward , EAGLE hidden-state conditioning
```

The CLI accepts 17 `--spec-mode` values. `SpecMode` (`src/spec/caps.zig`) has 14 variants: `auto`, `medusa`, and `dflash` normalize at parse time in `src/main.zig` (`medusa` → `mtp`, `dflash` → `dflash2`, `auto` → `ddtree` with `--draft-model` else `ngram`), and `none` disables speculation. The table lists the 15 non-`none` values:

| Mode | Flag | Draft source | Draft model needed? |
|------|------|------|------|
| Auto | `--spec-mode auto` | DDTree with draft, N-gram without | Conditional |
| Standard | `--spec-mode standard` | Draft model, greedy | Yes |
| DDTree | `--spec-mode ddtree` | Draft model, tree | Yes |
| Self | `--spec-mode self` | Layer-skipped target | No |
| N-gram | `--spec-mode ngram` | History buffer (2048 tokens) | No |
| Suffix | `--spec-mode suffix` | Per-request exact match (10k-token history) | No |
| Lookahead | `--spec-mode lookahead` | Jacobi parallel branches | No |
| MTP | `--spec-mode mtp` | Built-in MTP heads | No (in model) |
| Medusa | `--spec-mode medusa` | Built-in MLP heads | No (in model) |
| EAGLE | `--spec-mode eagle` | Post-norm hidden-state conditioned | Yes |
| EAGLE-3 | `--spec-mode eagle3` | Pre-output-norm hidden-state | Yes |
| MLP Speculator | `--spec-mode mlp` | Frozen hidden-state | Yes |
| PFlash | `--spec-mode pflash` | Draft model + block scoring | Yes |
| DSpark | `--spec-mode dspark` | Draft model + confidence trim | Optional |
| DFlash2 | `--spec-mode dflash2` | Block-diffusion parallel drafter (`dflash` alias) | Yes |

### Data Flow

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph Draft["Draft Phase"]
        DM["Draft Model\n(small / layer-skipped / n-gram)"]:::setup
        TB["DDTree Builder\nbest-first heap\nO(B log B)"]:::migration
        DM -->|"K tokens + per-position\nlogit distributions"| TB
    end

    subgraph Verify["Verify Phase"]
        TM["Target Model\ntree-masked SDPA\nforwardTree()"]:::sync
        AW["Acceptance Walk\nfind longest\nmatching path"]:::migration
        TB -->|"tree: B nodes\nancestor bitmasks"| TM
        TM -->|"argmax at each\ntree node"| AW
    end

    subgraph Output["Output"]
        OS["Output Stream\n/ SSE"]:::success
        AW -->|"accepted tokens\n(1..K)"| OS
        AW -->|"correction token\n(on rejection)"| OS
        AW -->|"rollback KV to\naccepted position"| DM
    end
```

### KV Cache Management

- **Separate models**: Independent KV caches; draft rolls back to the accepted prefix on rejection.
- **Self-draft**: Shared KV cache; target rollback before re-verification overwrites draft entries (safe since the same model produces identical KV).
- **Rollback**: `Model.setKvSeqLen(pos)` trims sequence length while keeping paged blocks allocated for reuse.

### KV Cache Rollback on Rejection

```mermaid
sequenceDiagram
    participant DraftKV as Draft KV Cache
    participant TargetKV as Target KV Cache
    participant Verifier as Acceptance Walk

    Note over DraftKV,TargetKV: State before draft round (prefix len = P)

    DraftKV->>DraftKV: forward passes x K<br/>KV grows: P -> P+K
    TargetKV->>TargetKV: forwardTree() over draft tree<br/>KV grows: P -> P+K (tree nodes)

    Verifier->>Verifier: walk tree, find first mismatch<br/>accepted = A tokens (0 <= A < K)

    alt A = K (all accepted)
        Note over DraftKV,TargetKV: both caches already at P+K, consistent
    else A < K (partial or zero acceptance)
        Verifier->>TargetKV: setKvSeqLen(P + A + 1)<br/>trim to accepted prefix + correction
        Verifier->>DraftKV: setKvSeqLen(P + A + 1)<br/>trim to same position

        Note over DraftKV,TargetKV: Separate-model mode: two independent trims
    end

    Note over DraftKV,TargetKV: Self-draft mode: single shared KV cache<br/>one setKvSeqLen() call covers both
```

### DDTree Heap Algorithm

Tree construction is O(B log B) for node budget B:

```text
Initialize: push (depth=0, rank=0) with log_prob = log q0[best_token]

While tree_size < B:
    Pop node with highest cumulative log-probability
    Add to tree

    Push sibling: (same depth, rank + 1)
        cum_log_prob = parent_cum + log q[depth][rank+1]

    Push child: (depth + 1, rank 0)
        cum_log_prob = current_cum + log q[depth+1][best_token]
```

**Implementation:** [`src/spec/ddtree.zig`](../../src/spec/ddtree.zig) (`DDTreeBuilder.buildTree`, min-heap `HeapEntry` push/pop, `presort`)

This yields the optimal prefix-closed tree under the draft model's factorized distribution.

### Tree Attention and Ancestor Bitmask

Each tree node attends to all prefix KV entries (unconditional) and only its tree ancestors via a `[8]u64` (512-bit) ancestor bitmask, supporting up to 512 nodes. The CPU kernel (`sdpa_tree.zig`) iterates over attended positions; GPU kernels mask in the inner loop.

```mermaid
graph TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph Prefix["Shared Prefix KV (positions 0..P-1)\nAll tree nodes attend to all prefix positions"]
        P0["pos 0"]:::setup
        P1["pos 1"]:::setup
        P2["..."]:::setup
        PP["pos P-1"]:::setup
        P0 --- P1 --- P2 --- PP
    end

    subgraph Tree["Draft Tree (positions P..P+B-1)"]
        N0["Node 0\n'the'\nindex=0\nmask=0b...001"]:::sync
        N1["Node 1\n'cat'\nindex=1\nmask=0b...011"]:::sync
        N2["Node 2\n'sat'\nindex=2\nmask=0b...111"]:::sync
        N3["Node 3\n'dog'\nindex=3\nmask=0b...011"]:::sync
        N4["Node 4\n'a'\nindex=4\nmask=0b...001\n(sibling of N0)"]:::sync
        N5["Node 5\n'cat'\nindex=5\nmask=0b10001"]:::sync

        N0 --> N1
        N1 --> N2
        N0 --> N3
        N4 --> N5
    end

    subgraph Legend["Attention rule per node"]
        L1["attends to: ALL prefix positions"]:::optional
        L2["attends to: ancestors in tree\n(bit i set = attend to node i)"]:::optional
        L3["does NOT attend to: siblings\nor non-ancestor tree nodes"]:::optional
    end

    Prefix -.->|"unconditional\nfor all nodes"| N0
    Prefix -.-> N1
    Prefix -.-> N2
    Prefix -.-> N3
    Prefix -.-> N4
    Prefix -.-> N5
```

## Correctness Guarantee

Greedy decoding (temperature=0) is **byte-identical** to non-speculative decoding (verified in Agave's test suite). Sampling (temperature > 0) preserves the target distribution via rejection sampling (Leviathan et al. 2023): each draft token is accepted with probability min(1, p_target/p_draft); on rejection, a correction is sampled from the residual distribution max(0, p_target - p_draft).

### Rejection Sampling Correctness

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Start["For each draft token x_i\nproposed by draft model"]:::setup
    ReadProbs["Read probabilities\np_draft(x_i) from draft logits\np_target(x_i) from target logits"]:::setup
    Ratio["Compute acceptance ratio\nr = p_target(x_i) / p_draft(x_i)"]:::migration
    Sample["Sample u ~ Uniform(0, 1)"]:::migration
    Accept["Accept x_i\nmove to next position\nno extra compute needed"]:::success
    Residual["Compute residual distribution\np_residual(x) = max(0, p_target(x) - p_draft(x))\nnormalized over full vocabulary"]:::danger
    Correct["Sample correction token x_i'\nfrom p_residual\nreplace x_i with x_i'"]:::danger
    Stop["Stop -- discard all\nremaining draft tokens\nafter position i"]:::danger
    BonusToken["Sample bonus token\nfrom p_target at position K+1\n(always done after full acceptance)"]:::success

    Start --> ReadProbs
    ReadProbs --> Ratio
    Ratio --> Sample
    Sample --> Decision{"u <= min(1, r)?"}
    Decision -->|"yes: accept\n(draft token is good enough)"| Accept
    Decision -->|"no: reject\n(draft overestimates probability)"| Residual
    Residual --> Correct
    Correct --> Stop
    Accept --> More{"more draft\ntokens?"}
    More -->|yes| Start
    More -->|"no (all K accepted)"| BonusToken

    subgraph Guarantee["Distribution Guarantee"]
        G1["At every accepted position:\nE[output] = p_target(x)\nregardless of draft distribution"]:::optional
        G2["Output is i.i.d. identical\nto sampling from target alone"]:::optional
    end
```

## Adaptive K (Profile-Guided)

Agave tracks per-K acceptance statistics during generation; `optimalK()` in `spec_decode.zig` picks the K with the highest expected throughput:

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Start["start of step\nwhich K to use?"]:::setup
    DefaultK["use default K=5"]:::setup
    Compute["compute expected_tokens(K)\nfor K = 1..configured_K"]:::migration
    BestK["use best K\n(argmax expected_tokens)"]:::migration
    Draft["run draft model\nK forward passes"]:::sync
    Verify["verify with target model"]:::sync
    RecordStats["record: how many\ntokens were accepted"]:::success

    Start --> Check{"enough stats\n(>= 10 rounds)?"}
    Check -- "no (warmup)" --> DefaultK
    Check -- "yes" --> Compute
    Compute --> BestK
    BestK --> Draft
    DefaultK --> Draft
    Draft --> Verify
    Verify --> RecordStats
    RecordStats --> Start
```

```text
expected_tokens(K) = sum(i=1..K) i x P(accept exactly i)
optimal_K = argmax over K of expected_tokens(K) / cost(K)
```

**Implementation:** [`src/spec/spec_decode.zig`](../../src/spec/spec_decode.zig) (`SpecState.optimalK`)

Adaptive K is enabled automatically whenever a draft model is active (`spec_state.adaptive_k_enabled = true` in `src/main.zig`; no CLI flag). It uses the default K for the first 10 verification rounds, then selects the highest expected-value K per step.

### Cooldown

**Note:** Cooldown (bypassing speculation on low acceptance) is planned but not yet implemented. Adaptive K currently uses `adaptive_k_min_rounds = 10` (warmup) and `adaptive_k_min_samples = 3` (minimum per-K observations) in `optimalK()`.

## Self-Speculative Layer Skipping

Drafts with the target model by skipping middle transformer layers while keeping the embedding and final output layers:

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph DraftPhase["Draft Phase (--draft-layers 9 skipped, model has 32 layers)"]
        direction TB
        DE["Embedding\nlayer 0"]:::setup
        D1["Layer 1"]:::sync
        D2["Layer 2"]:::sync
        D3["Layer 3"]:::sync
        DSKIP["... layers 4-12\nSKIPPED\n(no compute, no KV write)"]:::danger
        D13["Layer 13"]:::sync
        D14["..."]:::sync
        D32["Layer 32\n(output head)"]:::sync
        DraftOut["Draft\nProposals"]:::migration
        DE --> D1 --> D2 --> D3 --> DSKIP --> D13 --> D14 --> D32
        D32 -->|"K candidate\ntokens + logits"| DraftOut
    end

    subgraph VerifyPhase["Verify Phase (all 32 layers, full model)"]
        direction TB
        VE["Embedding\nlayer 0"]:::setup
        V1["Layer 1"]:::sync
        V2["...all layers..."]:::sync
        V32["Layer 32\n(output head)"]:::sync
        VerifyOut["Acceptance\nWalk"]:::success
        VE --> V1 --> V2 --> V32
        V32 -->|"target logits\nat each position"| VerifyOut
    end

    DraftOut -->|"proposed tokens\nfor verification"| VerifyPhase

    subgraph Memory["KV Cache (shared between phases)"]
        KV["Single KV store\nDraft writes partial activations\nVerify overwrites with full activations\nsetKvSeqLen() rolls back on reject"]:::optional
    end
```

## N-gram History Buffer Matching

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph RingBuffer["History buffer (last 2048 generated tokens, 8 KB)"]
        RB["append until capacity\nwhen full: shift newest half forward\n(amortized compaction, no head pointer)"]:::setup
    end

    subgraph Query["Query Construction"]
        QT["Current output tail\n(last N tokens, N = 3..10)"]:::setup
        Gram["Query: ['\n', '4', '. ']"]:::migration
        QT -->|"build query gram\n[t-2, t-1, t0]"| Gram
    end

    Search["N-gram Search\nO(window) linear scan\nstop at first length-N match"]:::sync
    Proposal["Proposal: tokens at j+1..j+K\nfrom history buffer\n(up to spec-tokens K tokens)"]:::migration
    Fallback["Fallback:\nsingle-token decode\n(no speculation this step)"]:::danger
    Verify["Target Model Verification\nstandard accept/reject loop"]:::sync
    Emit["Emit to output"]:::success

    Gram -->|"scan history buffer\nfor matching prefix"| Search
    Search --> Found{"match\nfound?"}
    Found -->|"yes\n(found at position j)"| Proposal
    Found -->|"no match\n(novel context)"| Fallback
    Proposal -->|"proposed draft tokens"| Verify
    Verify -->|"accepted tokens"| Emit
    Verify -->|"correction token"| Emit
    Emit -->|"append new token\n(compact if full)"| RingBuffer

    subgraph Performance["Performance Profile"]
        P1["Zero draft model weight memory"]:::optional
        P2["O(window) lookup per step"]:::optional
        P3["Best on: code, JSON, repeated lists"]:::optional
        P4["Useless on: novel creative text"]:::optional
    end
```

## Performance Tuning

| Parameter | Effect | Recommendation |
|-----------|--------|----------------|
| `--spec-tokens` | Draft depth K | 3-8 for most models |
| `--tree-budget` | Tree width B | 32-128 (diminishing returns beyond 256) |
| `--draft-layers` | Layers skipped (self-spec) | 25-50% of total layers |
| Adaptive K | Auto-tunes K at runtime (always on with draft model) | Longer generations benefit most |
| Draft model size | Acceptance rate vs speed | 1/4 to 1/8 of target size |

### Batch Tree Verification

Ancestor-masked `sdpaTree` has no model caller today (its sole user, Gemma 3, was removed). DeepSeek V4 implements `forwardTree()`/`treeLogits()` with standard causal attention (ancestor masks unused, no hyper connections), not the tree-masked path.

The `sdpaTree` kernel exists on CPU (`src/backend/kernels/cpu/sdpa_tree.zig`) and in GPU backend wrappers (Metal, CUDA, Vulkan, ROCm, WebGPU implement or delegate it, falling back to CPU for unsupported KV types), but no shipped model dispatches it. Models without `forwardTree()` (such as Qwen 3.5 and Gemma 4) use sequential verification instead of a batched tree pass.

### Example Speedup

```text
Without spec dec:  1 forward pass per token  -> 15 tok/s (Qwen 3.5 8B, Metal)
With DDTree:       ~3 tokens per verify pass -> ~35 tok/s (2.3x speedup)

Breakdown per step:
  Draft (5 tokens):      2 ms  (small model, fast)
  Tree build (64 nodes): 0.1 ms  (CPU, O(B log B))
  Verify (1 pass):       65 ms  (full model, tree attention)
  Accepted:             ~3 tokens average
  Effective:            3 tokens / 67 ms ~= 45 tok/s theoretical
  Overhead:             Draft prefill, KV rollback -> ~35 tok/s actual
```

**When to use speculative decoding:**
- Long generations (100+ tokens) to amortize dual-model overhead
- Large target models (8B+) where speedup headroom is larger
- Same-family draft/target pairs for higher acceptance rates

**When NOT to use:**
- Very short outputs (< 10 tokens)
- Small target models (< 3B), where draft overhead dominates
- No suitable draft model (aggressive self-spec layer skipping can hurt quality)

## Background: DFlash and Block Diffusion

DDTree builds on **DFlash** (Block Diffusion Flash), which uses a **block diffusion model** to denoise an entire block of L draft tokens in one forward pass rather than autoregressively.

- **DFlash** (baseline): Run the drafter once for L per-position distributions, sample one sequence, verify against the target, and accept up to the first mismatch.
- **DDTree**: Take the same L distributions, build an **optimal tree** of high-probability branches at each depth, verify the tree, and accept the longest matching path. Using full per-position distributions instead of collapsing to one path yields 35-62% speedup over DFlash in the paper.

Agave's DDTree uses autoregressive drafting: K sequential draft-model passes supply the per-position logit distributions, and the tree builder runs identically regardless of how those distributions are produced.

## MTP (Multi-Token Prediction)

MTP uses prediction heads trained jointly with the main model, requiring no separate draft model. Each single-layer head takes the main hidden state plus current token embedding to predict the next token at ~5% of a full forward cost, reaching 70-85% acceptance (vs ~50% for separate draft models).

```bash
agave model-mtp.gguf --spec-mode mtp "prompt"
```

Requires GGUF files with nextn tensors ("-MTP" in filename). See [Chapter 18: Multi-Token Prediction](18-multi-token-prediction.md) for the +1 offset norm, concatenation projection, and model support.

## PFlash: Speculative Prefill for Long Contexts

Decode modes accelerate token generation, whereas **prefill** bottlenecks long contexts (e.g., a 128K prompt requires full attention before the first token). **PFlash** (`--spec-mode pflash`) scores prompt KV blocks with a cheap model, prefills the target on only high-importance blocks, and composes with DDTree decode:

```bash
agave target.gguf --draft-model draft.gguf --spec-mode pflash "prompt"
agave target.gguf --draft-model draft.gguf --spec-mode pflash --pflash-alpha 0.7 "prompt"
```

**When to use PFlash:** prompts > 32K tokens, RAG pipelines with many irrelevant chunks, long system prompts or documents, and TTFT-sensitive workloads where compressed context is acceptable.

**When not to use PFlash:** short prompts (< 8K tokens, where overhead exceeds savings), tasks where every sentence is load-bearing (legal analysis, full-repo code review), or when quality degrades even at high `--pflash-alpha`.

See [Chapter 19: PFlash and Block Sparse Attention](19-pflash-and-block-sparse.md) for block sparse attention internals, alpha tuning, scorer selection, and expected TTFT gains.

## Server Mode

Speculative decoding is CLI-only. `--serve` routes every request through the continuous-batching scheduler with single-token generation, so `--draft-model`, `--spec-mode`, and `--pflash-scorer` have no effect there: startup warns and discards them, and no draft or scorer model loads (`src/main.zig`). Do not pass them with `--serve` expecting server-side speculation.

```bash
curl http://localhost:49453/v1/chat/completions \
  -d '{"messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

Server requests stream one scheduled token at a time via SSE; there is no draft prefill or batched acceptance.

### References

- [DDTree: Accelerating Speculative Decoding with Block Diffusion Draft Trees (Ringel & Romano, 2026)](https://arxiv.org/abs/2604.12989)
- [Fast Inference from Transformers via Speculative Decoding (Leviathan et al., 2023)](https://arxiv.org/abs/2211.17192)
- [SpecInfer: Accelerating LLM Serving with Tree-based Speculative Inference (Miao et al., 2024)](https://arxiv.org/abs/2305.09781)
- [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty (Li et al., 2024)](https://arxiv.org/abs/2401.15077)
- [Lookahead Decoding: Break the Sequential Dependency of LLM Inference (Fu et al., 2024)](https://arxiv.org/abs/2402.02057)
- [FR-Spec: Frequency-Ranked Speculative Decoding (arxiv 2502.14856, ACL 2025)](https://arxiv.org/abs/2502.14856)
- [Medusa: Simple Framework for Accelerating LLM Generation (Cai et al., 2024)](https://arxiv.org/abs/2401.10774)

## Gotchas

- **Roll back the draft KV cache as well as the target's.** On partial acceptance (`A < K`), `setKvSeqLen(P + A + 1)` must trim both caches in separate-model mode. Skipping the draft trim leaves it at `P + K` attending to rejected tokens, silently lowering acceptance rate without crashing.
- **Self-draft mode takes one rollback call, not two.** Because draft and verify share one KV cache, a second `setKvSeqLen()` truncates past `P + A + 1`.
- **Skip rollback on full acceptance (`A = K`).** Both caches are already consistent at `P + K`; calling `setKvSeqLen()` anyway risks an off-by-one (`P + K + 1`) bonus-token corruption that surfaces only after many full-acceptance rounds.
- **Suffix mode uses `is_self_draft` (DS4 case study).** Without `--draft-model`, `target.ptr == draft_model.ptr` routes through `is_self_draft`, accepting all drafts without verification and running one `forward()` for the bonus token. DS4 requires this because `forwardTree` (no Hyper Connections, shared experts only) gets 0% acceptance against the full model.
- **Expert budget during fallback is the top lever for SSD-streamed MoE.** In suffix mode, ~75% of rounds are zero-draft fallbacks running a full `forward()` over routed experts. Cutting the fallback expert budget from 6→3 halves SSD reads on those rounds (+66% decode throughput on DS4, 141GB MLX 4-bit on NVMe). Keep a higher budget (4) for the bonus forward after successful suffix rounds, since its output drives subsequent matches.
- **Filter special tokens from suffix history.** Chat template tokens (`<｜Assistant｜>`, `</think>`) in suffix history cause formatting echoes. Filter by membership in the tokenizer's loaded special-token table (`tok.isSpecialId(tid)` in `src/main.zig`), not by ID range: specials are not always at the top of the ID range (Gemma's `<start_of_turn>` sits at 105).

---

**In the code:** [src/spec/spec_decode.zig](../../src/spec/spec_decode.zig) (orchestrator, adaptive K, EAGLE/MLP/Lookahead drafting, FR-Spec mask), [src/spec/ddtree.zig](../../src/spec/ddtree.zig) (DDTree construction), [src/spec/ngram.zig](../../src/spec/ngram.zig) (n-gram, SharedNgramPool, SuffixState, LookaheadState), [src/spec/pflash.zig](../../src/spec/pflash.zig) (PFlash block scoring and compressed prefill), [src/models/model.zig](../../src/models/model.zig) (get_hidden_state/eagle_forward vtable), [src/ops/sparse_attn.zig](../../src/ops/sparse_attn.zig) (block sparse SDPA), [src/backend/kernels/cpu/sdpa_tree.zig](../../src/backend/kernels/cpu/sdpa_tree.zig) (tree-masked attention)

**Next:** [Chapter 18: Multi-Token Prediction →](18-multi-token-prediction.md) | **Back:** [Chapter 16: Recipe System ←](16-recipe-system.md)

---

## Glossary

- **acceptance rate**: Fraction of draft tokens accepted by the target model, governing speedup.
- **adaptive K**: Runtime auto-tuning of draft depth K from per-K acceptance statistics.
- **ancestor bitmask**: Per-node `[8]u64` (512-bit) mask encoding a tree node's ancestors.
- **bonus token**: Extra token sampled from the target at position K+1 after all K drafts are accepted.
- **DDTree (Draft Distribution Tree)**: Tree-structured speculation building an optimal candidate tree from draft distributions via a best-first heap.
- **draft model**: Small, fast model proposing candidate tokens during speculation.
- **EAGLE**: Speculation conditioning the draft model on the target's hidden state rather than only the previous token.
- **FR-Spec (Frequency-Ranked Speculative Decoding)**: Restricts draft vocabulary to high-frequency tokens to raise acceptance.
- **KV cache rollback**: Resetting KV sequence length to the accepted prefix after rejection.
- **LM head (Language Model head)**: Final linear projection from hidden states to vocabulary logits.
- **MLP Speculator**: Single-step speculation reusing a frozen target hidden state across all draft steps (no autoregressive chain).
- **MTP (Multi-Token Prediction)**: Jointly trained draft heads built into the model to predict future tokens.
- **n-gram mode**: Draft-free speculation matching recent token history to propose continuations.
- **PFlash (speculative prefill)**: Scores prompt blocks with a cheap model and prefills the target on only the important blocks.
- **RAG (Retrieval-Augmented Generation)**: Pipeline that retrieves documents into the prompt for grounded generation.
- **rejection sampling**: Accepts drafts with probability min(1, p_target/p_draft) to preserve the target distribution during stochastic decoding.
- **self-speculative decoding**: Drafting with the target model itself by skipping middle layers.
- **SharedNgramPool**: Thread-safe ~32 KB pool type for cross-request n-gram drafts; server slots do not push to it today (they only clear it), so cross-request warm starts are unbuilt.
- **speculative decoding**: Using a cheap draft to propose multiple tokens verified by a larger target model.
- **suffix decoding**: Exact suffix matching over a 10,000-token per-request cache with dynamic depth.
- **target model**: Full model that verifies drafts and produces the final output.
- **tree attention**: Modified SDPA where each tree node attends only to prefix tokens and its tree ancestors.
- **TTFT (Time To First Token)**: Latency from request arrival to first emitted token.
