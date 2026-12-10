# Quality Testing via NLL Scoring

Score local GGUF quality against reference model outputs via token-by-token negative log-likelihood.

## Metric

- **Mean NLL**: average `-log(P(correct_token))` over continuation tokens (lower is better).
- **Argmax accuracy**: fraction of positions where greedy prediction matches the reference token.

## Workflow

### 1. Collect Official Continuations

```bash
export API_KEY=your_key_here
python3 tools/quality-testing/collect_continuations.py \
    --endpoint https://api.deepseek.com/chat/completions \
    --model deepseek-v4-flash \
    --prompts prompts.txt \
    --out continuations.jsonl \
    --max-tokens 128
```

Results append atomically to `continuations.jsonl`. Reruns skip prompts already completed for the same model and retry records with an `error`.

### 2. Score Local Model

No `--eval` CLI flag yet. Tokenize each JSONL line and call from Zig:

```zig
const result = eval.scoreCase(model, prompt_ids, continuation_ids) orelse return error.EvalFailed;
// Compare result.mean_nll / argmax accuracy across quants
```

See [`src/eval.zig`](../../src/eval.zig) and [Chapter 24](../../docs/tutorial/24-advanced-features.md).

### 3. Compare Quantizations

Score the same `continuations.jsonl` across Q4/Q8/F16 with `scoreCase`; compare mean NLL and argmax accuracy.

## Prompt File Format

One prompt per line:
```
Explain why databases use indexes.
What is the capital of France?
Write a Python function to sort a list.
```

## Continuation File Format (JSONL)

```json
{"prompt": "What is 2+2?", "continuation": "The answer is 4."}
{"prompt": "Capital of France?", "continuation": "Paris is the capital of France."}
```

## Implementation

- `src/eval.zig`: `scoreCase()`, `EvalResult`, token-by-token NLL computation
- `tools/quality-testing/collect_continuations.py`: API continuation collector

Based on the quality testing approach from [antirez/ds4](https://github.com/antirez/ds4).
