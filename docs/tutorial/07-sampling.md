# Chapter 7: Sampling

**Prerequisites:** [Chapter 2: The Transformer](02-the-transformer.md) (produces the logits this chapter filters and samples from)

**Time:** ~12 min

> After this chapter you can configure temperature, top-k, top-p, min-p, XTC, DRY, Mirostat, logit bias, and grammar constraints.

The forward pass outputs **logits** (one unnormalized score per vocabulary token). **Greedy decoding** picks the highest score, producing **deterministic** (identical per input) but often repetitive text. Sampling adds controlled randomness.

### Code Flow

```text
logits -> filters (bias, penalties, grammar mask, min-p, XTC, temperature, top-k, top-p) -> sample
```

## Temperature

Controls randomness by scaling logits before sampling:

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Logits["Raw Logits\n[3.2, 1.1, 0.4, ...]"]:::setup
    Divide["Divide by Temperature\nlogit / T"]:::sync
    Adjusted["Adjusted Logits"]:::migration
    Softmax["Softmax\ne^x / Σe^x"]:::sync
    Probs["Probabilities\n[0.72, 0.19, 0.09, ...]"]:::migration
    Sample["Weighted Random Pick"]:::sync
    Token["Next Token"]:::success
    T_low["T=0.3 → peaky\ntop token dominates"]:::optional
    T_mid["T=1.0 → balanced\nraw model probs"]:::optional
    T_high["T=1.5 → flat\nmany tokens compete"]:::optional

    Logits --> Divide
    Divide --> Adjusted
    Adjusted --> Softmax
    Softmax --> Probs
    Probs --> Sample
    Sample --> Token

    subgraph Effect["Temperature Effect"]
        T_low
        T_mid
        T_high
    end
```

```text
adjusted_logits[i] = logits[i] / temperature
probabilities = softmax(adjusted_logits)
next_token = sample(probabilities)
```

| Value | Effect | Use case |
|-------|--------|----------|
| `0` | **Greedy**, always pick highest (argmax) | Factual Q&A, code, math |
| `0.1-0.5` | Low randomness | Reliable but slightly varied |
| `0.7-0.9` | Balanced | General conversation, writing |
| `1.0` | Raw model probabilities | Default behavior |
| `1.5-2.0` | High randomness | Creative writing, brainstorming |

Smaller temperatures sharpen softmax (top token dominates); larger ones flatten it (more candidates compete). At temperature=0, Agave uses deterministic argmax.

## Top-K

Keeps only the K highest-scoring tokens:

```
--top-k 40    Only consider the top 40 tokens
--top-k 0     Disabled (consider all tokens), default
```

Sorts by score, keeps the top K, **renormalizes** probabilities to sum to 1.0, and samples. Prevents extreme tail picks at high temperature.

## Top-P (Nucleus Sampling)

From [The Curious Case of Neural Text Degeneration (Holtzman et al., 2019)](https://arxiv.org/abs/1904.09751): keeps the smallest sorted token set whose **cumulative probability** exceeds P:

```
--top-p 0.9    Keep tokens until cumulative probability reaches 90%
--top-p 1.0    Disabled, default
```

Unlike top-k (fixed K), top-p adapts to confidence: a 95% top token at top-p=0.9 keeps 1-2 candidates; a flat distribution keeps dozens. Both can be combined.

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Start["Sorted Token Probabilities\n[0.40, 0.25, 0.15, 0.10, 0.06, 0.04]"]:::setup
    TopK["Top-K Filter\nkeep only top K tokens"]:::sync
    TopP["Top-P Filter\ncumulate until sum >= P"]:::sync
    K_out["Fixed K candidates\ne.g. top-3: [0.40, 0.25, 0.15]"]:::migration
    P_out["Variable candidates\ne.g. P=0.9: [0.40, 0.25, 0.15, 0.10]\n(cumsum = 0.90)"]:::migration
    Renorm_K["Renormalize to 1.0"]:::sync
    Renorm_P["Renormalize to 1.0"]:::sync
    Combined["Both applied? Intersection wins\n(whichever is more restrictive)"]:::migration
    Sample["Sample from remaining tokens"]:::success
    Certain["Confident model\ntop-p=0.9 → 1-2 tokens"]:::optional
    Uncertain["Uncertain model\ntop-p=0.9 → 20+ tokens"]:::optional

    Start --> TopK
    Start --> TopP
    TopK --> K_out
    TopP --> P_out
    K_out --> Renorm_K
    P_out --> Renorm_P
    Renorm_K --> Combined
    Renorm_P --> Combined
    Combined --> Sample

    subgraph Confidence["Model confidence drives top-p size"]
        Certain
        Uncertain
    end
```

## Repeat Penalty

Discourages repeating previously generated tokens:

```
if token was previously generated:
    logits[token] /= repeat_penalty    (if logit > 0)
    logits[token] *= repeat_penalty    (if logit < 0)
```

Prevents repetitive loops like "the the the the". Default 1.0 (disabled).

## Min-P

Keeps tokens with probability at least min_p × the top token's probability:

```
log_threshold = max(logits) + log(min_p)
keep tokens where logit >= log_threshold (set others to -inf)
```

```
--min-p 0.05    Keep tokens with prob >= 5% of best token's prob
--min-p 0       Disabled, default
```

Sets a quality floor relative to the top candidate: fewer tokens pass when confident, more when uncertain, without tuning cumulative probabilities.

## Frequency and Presence Penalties

OpenAI-style additive penalties applied before sampling:

```
logits[token] -= frequency_penalty * count(token in output)
logits[token] -= presence_penalty * (1 if token appeared, 0 otherwise)
```

| Parameter | Range | Effect |
|-----------|-------|--------|
| `frequency_penalty` | `[-2, 2]` | Per-occurrence penalty, penalizes repeated tokens proportionally |
| `presence_penalty` | `[-2, 2]` | One-time penalty, discourages any reuse of generated tokens |

Positive values reduce repetition; negative values encourage it (e.g., rhyming, alliteration). HTTP API only; the CLI uses multiplicative `--repeat-penalty`.

## XTC (eXclude Top Choices)

With probability `xtc_probability`, XTC sets all tokens above `xtc_threshold` probability (except one) to -infinity, forcing less obvious continuations:

```json
{"xtc_probability": 0.5, "xtc_threshold": 0.1, "temperature": 0.8}
```

Counters **mode collapse** (repeating the same high-probability sequences) in creative writing and brainstorming. Unlike temperature, which rescales all probabilities, XTC removes top choices while leaving the rest intact.

## DRY (Don't Repeat Yourself)

DRY penalizes tokens that extend an earlier n-gram (e.g., repeating "the cat sat on"), scaling the penalty with match length:

```json
{"dry_multiplier": 1.5, "dry_allowed_length": 3}
```

`dry_multiplier` scales the penalty (0 = disabled); `dry_allowed_length` sets the minimum triggering n-gram length (default 2, bigrams and longer). Unlike `repeat_penalty`, DRY targets repeated **sequences**, so common tokens like "the" stay unpenalized outside repeated phrases.

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    History["Generation History\n[... the cat sat on the mat ...]"]:::setup
    Window["Sliding Window Scan\nfor each candidate token C"]:::sync
    NoPenalty["No DRY penalty\nlogit unchanged"]:::success
    Extend["Extend match backward\nhow many prior tokens also match?"]:::sync
    Length["Match length L\n(tokens in common prefix)"]:::migration
    Penalty["Apply penalty\nlogit -= dry_multiplier × L"]:::danger
    Ex1["token 'sat' after 'cat'\nL=1 (just 'sat') → no penalty"]:::optional
    Ex2["token 'on' after 'cat sat'\nL=2 (bigram) → penalty 1.5×2=3.0"]:::optional
    Ex3["token 'mat' after 'cat sat on'\nL=3 → penalty 1.5×3=4.5"]:::optional
    RP["repeat_penalty: penalizes\neach token individually\n'the' always penalized"]:::optional
    DRY2["DRY: penalizes token only\nwhen it continues a phrase\n'the' fine alone, penalized in repeated phrase"]:::optional

    History --> Window
    Window --> Match{"Does token C appear\nearlier in history?"}
    Match -->|No match| NoPenalty
    Match -->|Match found| Extend
    Extend --> Length
    Length --> Allowed{"L >= dry_allowed_length?"}
    Allowed -->|No, sequence too short| NoPenalty
    Allowed -->|Yes, repeated phrase| Penalty

    subgraph Example["Example: dry_multiplier=1.5, dry_allowed_length=2"]
        Ex1
        Ex2
        Ex3
    end

    subgraph Contrast["vs repeat_penalty"]
        RP
        DRY2
    end
```

## Mirostat

Mirostat holds **perplexity** (unpredictability) steady by targeting an entropy level (tau) and adapting the truncation threshold at learning rate (eta):

```json
{"mirostat": 2, "mirostat_tau": 5.0, "mirostat_eta": 0.1, "temperature": 0.8}
```

| Parameter | Default | Effect |
|-----------|---------|--------|
| `mirostat` | 0 | Mode: 0=disabled, 2=Mirostat 2.0 |
| `mirostat_tau` | 5.0 | Target entropy, lower = more focused, higher = more creative |
| `mirostat_eta` | 0.1 | Learning rate, how fast to adapt |

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Logits["Raw Logits\none score per vocab token"]:::setup
    Trunc["Truncate to top-k candidates\n(Mirostat controls k dynamically)"]:::sync
    Softmax["Softmax\ncompute probabilities"]:::sync
    Sample["Weighted Random Sample\npick next token"]:::sync
    Surprise["Measure Surprise\n-log2(prob of sampled token)"]:::migration
    Error["Error = surprise - tau\ntau = target entropy"]:::migration
    Update["Update mu\nmu -= eta * error"]:::migration
    NextK["Set next k\nbased on updated mu"]:::migration
    Tau["tau (target entropy)\nlower = focused\nhigher = creative"]:::optional
    Eta["eta (learning rate)\nhow fast mu adapts"]:::optional
    Mu["mu\ncurrent entropy estimate\nstarts at 2 * tau"]:::optional

    Logits --> Trunc
    Trunc --> Softmax
    Softmax --> Sample
    Sample --> Surprise
    Surprise --> Error
    Error --> Update
    Update --> NextK
    NextK -->|next token| Logits

    subgraph Params["Control Parameters"]
        Tau
        Eta
    end

    subgraph State["Running State"]
        Mu
    end

    Update -.->|adjusts| Mu
    Mu -.->|drives| NextK
    Tau -.->|anchors| Error
    Eta -.->|scales| Update
```

Active Mirostat bypasses top-k and top-p, tracking a running surprise estimate to adjust candidate truncation for steadier readability across prompt types than fixed temperature.

## Logit Bias

Additive per-token logit adjustments via the API:

```json
{"logit_bias": {"123": 5.0, "456": -100.0}}
```

Positive biases boost a token; large negative ones ban it. Applied first in the pipeline to steer output without modifying the model (max 16 entries per request).

## Grammar-Constrained Decoding

Constrains output to a formal grammar (GBNF):

```bash
# Only "yes" or "no"
agave model.gguf --grammar-string 'root ::= "yes" | "no"' "Is the sky blue?"

# JSON object with specific fields
agave model.gguf --json-schema '{"type":"object","properties":{"name":{"type":"string"}}}' "User info"

# Any valid JSON
agave model.gguf --json-output "Generate a user profile"
```

The grammar state machine masks invalid token logits to -infinity before sampling, guaranteeing syntactically valid output under any sampling settings.

**Jump decoding**: When only one next token is grammar-valid (e.g., a colon after a JSON key or a closing brace), Agave skips the forward pass and emits it directly, avoiding GPU compute on fixed schema syntax.

```mermaid
stateDiagram-v2
    [*] --> GrammarState: parse grammar / JSON schema

    GrammarState --> ValidSet: compute valid next tokens\nfrom current state

    ValidSet --> JumpCheck: how many valid tokens?

    JumpCheck --> JumpDecode: exactly one valid token\n(e.g. colon after JSON key)
    JumpCheck --> MaskLogits: multiple valid tokens

    JumpDecode --> EmitToken: emit token directly\nno GPU forward pass needed

    MaskLogits --> MaskedLogits: set invalid tokens to -infinity\nvalid tokens unchanged

    MaskedLogits --> SamplingPipeline: temperature / top-k / top-p\napplied to masked logits

    SamplingPipeline --> Sample: weighted random pick\nfrom valid-token distribution

    Sample --> EmitToken: sampled token

    EmitToken --> AdvanceState: advance grammar state machine\nwith emitted token

    AdvanceState --> GrammarState: ready for next position

    AdvanceState --> [*]: grammar accepted\n(output complete)
```

Supported: GBNF strings, GBNF files (`--grammar`), JSON schemas (`--json-schema`), JSON mode (`--json-output`). Full repetition (`*`/`+`/`?`) and grouped expressions.

## Combining Parameters

Pick parameters with the decision tree; the pipeline below shows runtime order.

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Start["What are you generating?"]:::setup
    Greedy["temperature=0\ngreedy argmax"]:::success
    Grammar["--json-schema / --grammar\ngrammar mask handles the rest"]:::success
    LongForm["repeat_penalty=1.1\nDRY multiplier=1.5\ntemperature=0.8"]:::success
    Creative["temperature=1.2\nmin_p=0.05\nor XTC for variety"]:::success
    Mirostat["mirostat=2\ntau=5.0\n(ignores top-k/p)"]:::success
    Balanced["temperature=0.7\ntop-p=0.9"]:::success

    Start --> Q1{"Need exact,\nreproducible output?"}
    Q1 -->|Yes| Greedy
    Q1 -->|No| Q2{"Structured output\nrequired?"}
    Q2 -->|Yes - JSON/grammar| Grammar
    Q2 -->|No| Q3{"What matters most?"}
    Q3 -->|Avoid repetition in long text| LongForm
    Q3 -->|Creative + diverse| Creative
    Q3 -->|Consistent readability| Mirostat
    Q3 -->|General conversation| Balanced

    subgraph Defaults["Safe starting point"]
        Balanced
    end
```

Runtime order:

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Logits["Raw Logits\none score per vocab token"]:::setup
    Bias["Logit Bias\nper-token additive adjustments"]:::sync
    Penalties["Repetition Penalties\nrepeat / frequency / presence / DRY"]:::sync
    Grammar["Grammar Mask\nset invalid tokens to -infinity"]:::sync
    Temp["Temperature Scaling\nlogits /= temperature"]:::sync
    XTC["XTC Exclusion\nrandomly drop top tokens"]:::sync
    MinP["Min-P Filter\ndrop tokens below min_p × max_prob"]:::sync
    TopK["Top-K Filter\nkeep only K highest"]:::sync
    Softmax["Softmax\nconvert logits to probabilities"]:::migration
    TopP["Top-P Filter\nnucleus cutoff + renormalize"]:::sync
    MiroTrunc["Mirostat Truncation\nentropy-targeted cutoff"]:::optional
    FinalSample["Weighted Random Sample"]:::sync
    NextToken["Next Token ID"]:::success

    Logits --> Bias
    Bias --> Penalties
    Penalties --> Grammar
    Grammar --> Mirostat{"Mirostat\nactive?"}
    Mirostat -->|Yes - replaces top-k/p| MiroTrunc
    Mirostat -->|No| MinP
    MinP --> XTC
    XTC --> Temp
    Temp --> TopK
    TopK --> Softmax
    Softmax --> TopP
    TopP --> FinalSample
    MiroTrunc --> FinalSample
    FinalSample --> NextToken
```

```text
logits (raw scores, one per vocab token)
  │
  ├─ logit bias (per-token additive adjust)   [API steering]
  ├─ repeat/frequency/presence penalties      [per-token logit modification]
  ├─ DRY penalty (repeated n-gram sequences)  [sequence-aware penalty]
  ├─ grammar mask (set invalid tokens to -∞)  [hard constraint]
  ├─ min-p filter (drop < min_p × max)        [adaptive threshold]
  ├─ XTC exclusion (drop top tokens randomly) [diversity injection]
  ├─ temperature scaling (logits /= temp)     [control sharpness]
  ├─ top-k filter (keep only top K tokens)    [hard cutoff]
  │
  ├─ softmax → probabilities                  [logits → probabilities]
  │
  ├─ top-p filter (keep smallest set ≥ P)     [nucleus cutoff, renormalize]
  │
  ├─ Mirostat (if active, replaces top-k/p)   [entropy-targeted truncation]
  │
  └─ sample from distribution                 [weighted random pick]
       → next token ID
```

```bash
# Deterministic
agave model.gguf -t 0 "What is the capital of France?"

# Balanced
agave model.gguf -t 0.7 --top-p 0.9 "Tell me a story"

# Creative with min-p quality floor
agave model.gguf -t 1.2 --min-p 0.05 "Write a poem"

# Anti-repetition for long-form
agave model.gguf -t 0.8 --repeat-penalty 1.1 -n 1000 "Write an essay"

# Structured output
agave model.gguf --json-schema '{"type":"object","properties":{"answer":{"type":"string"}}}' "Capital of France?"
```

## Common Configurations

Starting values for common tasks:

| Use case | temperature | top_k | top_p | min_p | notes |
|----------|------------:|------:|------:|------:|-------|
| Factual / code | 0–0.2 | 40 | 0.9 | 0 | near-greedy |
| General chat | 0.7–0.9 | 0 | 0.9 | 0.05 | balanced |
| Creative writing | 1.1–1.3 | 0 | 0.95 | 0.02 | wider nucleus |
| Strict structured | 0 | 0 | 1.0 | 0 | grammar/constrained |

Treat these as starting points; models with narrower logit distributions may need lower temperatures.

## CLI Quick Reference

Sampling flags for `agave` (defaults from [`src/main.zig`](../../src/main.zig)):

| Flag | Short | Default | Description |
|------|-------|---------|-------------|
| `--temperature` | `-t` | `0` | Sampling temperature; 0 = greedy (argmax) |
| `--top-k` | | `0` | Top-k sampling; 0 = disabled (consider all tokens), max 1024 |
| `--top-p` | | `1.0` | Nucleus sampling threshold |
| `--min-p` | | `0` | Min-p threshold: keep tokens with prob ≥ min_p × max_prob |
| `--repeat-penalty` | | `1.0` | Multiplicative repetition penalty |
| `--dry-multiplier` | | `0` | DRY n-gram repetition penalty multiplier; 0 = disabled |
| `--dry-length` | | `2` | DRY minimum n-gram length to penalize, 1..16 |
| `--xtc-probability` | | `0` | XTC exclude-top-choices probability; 0 = disabled |
| `--xtc-threshold` | | `0.1` | XTC probability threshold for exclusion |
| `--mirostat-mode` | | `0` | Mirostat mode: 0 = disabled, 2 = Mirostat 2.0 |
| `--mirostat-tau` | | `5.0` | Mirostat target entropy |
| `--mirostat-eta` | | `0.1` | Mirostat learning rate |
| `--seed` | | random | Random seed for sampling |
| `--grammar` | | | GBNF grammar file for constrained decoding |
| `--grammar-string` | | | Inline GBNF grammar string |
| `--json-output` | | | Constrain generation to valid JSON via grammar |
| `--json-schema` | | | JSON schema for structured output (converts to GBNF) |

Grammar flag precedence: `--json-output` > `--json-schema` > `--grammar-string` > `--grammar`.

## Gotchas

- **Grammar and sampling interact differently across paths and token positions.** Both `main.zig` (CLI) and `src/server/server.zig` (HTTP) mask invalid tokens to `-infinity` before temperature, top-k/top-p, min-p, and XTC. CLI then runs the normal sampling pipeline when temperature is non-zero, so grammar-valid completions vary. HTTP streaming (SSE) calls `argmax` on masked logits for every token (always deterministic). Non-streaming HTTP runs the full sampling pipeline on the first token when temperature is non-zero, then calls `argmax` from the second token onward.

---

**In the code:** [src/ops/math.zig](../../src/ops/math.zig) (sampleToken, applyPenalties, applyMinP, applyRepeatPenalty, applyXtc, applyDry, sampleMirostat, applyLogitBias), [src/grammar.zig](../../src/grammar.zig) (GBNF parser, state machine, JSON schema converter)

**Math reference:** [Argmax](appendix-math.md#argmax), [Temperature Scaling](appendix-math.md#temperature-scaling), [Top-K](appendix-math.md#top-k-selection), [Top-P](appendix-math.md#top-p-nucleus-sampling)

**Next:** [Chapter 8: Backends →](08-backends.md) | **Back:** [Chapter 6: State Space Models ←](06-state-space-models.md) | **Product docs:** [Architecture](../ARCHITECTURE.md), [HTTP API](../API.md)

---

## Glossary

- **DRY (Don't Repeat Yourself)**: Penalty targeting tokens that continue repeated n-gram sequences.
- **entropy**: Measure of uncertainty in a distribution; higher means more uniform/unpredictable.
- **frequency penalty**: Additive penalty proportional to how many times a token has appeared.
- **GBNF (Generative BNF)**: Grammar format specifying valid output patterns for constrained decoding.
- **grammar-constrained decoding**: Masking logits so only tokens valid under a formal grammar can be sampled.
- **greedy decoding**: Always picking the highest-probability token (argmax); deterministic, often repetitive.
- **jump decoding**: Emitting a uniquely grammar-valid next token directly without a forward pass.
- **logit bias**: Per-token additive logit adjustment applied before sampling for API-level steering.
- **min-P**: Adaptive cutoff keeping tokens with probability at least min_p × max_prob.
- **Mirostat**: Adaptive sampler adjusting truncation dynamically to hold a target entropy.
- **mode collapse**: Repeatedly generating the same high-probability sequences due to low diversity.
- **n-gram**: Contiguous sequence of n tokens (bigram = 2, trigram = 3).
- **presence penalty**: One-time additive penalty on any token that has appeared at least once.
- **repeat penalty**: Multiplicative penalty on logits of previously generated tokens.
- **temperature**: Logit divisor before softmax; lower sharpens the distribution, higher flattens it.
- **top-K sampling**: Restricting candidates to the K highest-scoring tokens.
- **top-P / nucleus sampling**: Keeping the smallest sorted token set whose cumulative probability exceeds P, then renormalizing.
- **XTC (eXclude Top Choices)**: Randomly dropping high-probability tokens to increase diversity.
