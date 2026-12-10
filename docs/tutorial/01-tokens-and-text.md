# Chapter 1: Tokens and Text

**Prerequisites:** [Chapter 0: Getting Started](00-getting-started.md)

**Time:** ~12 min

> After this chapter you can explain BPE and SentencePiece tokenization, embedding lookup, and vocabulary projection.

Language models operate on **tokens**: integer IDs representing subword pieces (fragments like "Hello" → "He" + "llo", smaller than words and larger than characters).

## Code Flow

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18

    Text["Raw text"]:::setup
    Tok["tokenize()\nBPE or SPM"]:::sync
    Ids["Token IDs"]:::migration
    Emb["embed()\ntable lookup"]:::sync
    Layers["N transformer layers\n(Chapters 2-3)"]:::migration
    Proj["vocab projection\nW_output @ hidden"]:::sync
    Logits["Logits"]:::migration
    Next["argmax / sample\n→ next token ID"]:::success

    Text --> Tok --> Ids --> Emb --> Layers --> Proj --> Logits --> Next
```

This chapter covers the endpoints (tokenize, embed, project); the transformer layers between them are Chapters 2-3.

## What is Inference?

**Training** adjusts billions of **weights** (learned parameters in matrices and vectors) over trillions of tokens. **Inference** runs those **frozen** (fixed) weights forward to generate text. Agave performs inference only, loading **pre-trained** weights and executing a forward pass through the layers.

## Tokenization

The tokenizer maps between text and token IDs:

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Raw["Raw Text\n\"Hello, world!\""]:::setup
    Tok["BPE Tokenizer\nbpe.zig"]:::sync
    IDs["Token IDs\n[15496, 11, 995, 0]"]:::migration
    Embed["Embedding Table\n[vocab_size × n_embd]"]:::setup
    Vec["Float Vectors\nready for the model"]:::success
    Back["\"Hello, world!\""]:::success

    Raw --> Tok
    Tok --> IDs
    IDs --> Embed
    Embed --> Vec
    IDs -->|"decode path"| Back

    subgraph Vocab["Vocabulary (32K–256K entries)"]
        IDs
        Embed
    end
```

```
"Hello, world!" → [15496, 11, 995, 0]     (encode)
[15496, 11, 995, 0] → "Hello, world!"     (decode)
```

**BPE (Byte Pair Encoding)** iteratively merges the most frequent adjacent symbol pair:

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Start["Input bytes\nH · e · l · l · o"]:::setup
    S1["Merge: l+l → ll\nH · e · ll · o"]:::migration
    S2["Merge: H+e → He\nHe · ll · o"]:::migration
    S3["Merge: He+ll → Hell\nHell · o"]:::migration
    S4["Merge: Hell+o → Hello\nHello"]:::migration
    Done["Token: Hello\nID: 15496"]:::success

    Start -->|"find most frequent pair"| S1
    S1 -->|"find next most frequent pair"| S2
    S2 -->|"find next most frequent pair"| S3
    S3 -->|"find next most frequent pair"| S4
    S4 --> Done
```

1. Start with bytes: `H e l l o`
2. Merge most frequent pair `l l` → `ll`: `H e ll o`
3. Merge next most frequent `H e` → `He`: `He ll o`
4. Continue until vocabulary is built: `Hello`

Merge rules are learned during training and stored with the model, building the **vocabulary**: all recognized tokens, each assigned a unique ID (0 to vocab_size-1). Example:

```
Token ID 0:    "<pad>" (padding, fills empty space when batching multiple sequences of different lengths)
Token ID 1:    "<s>" (start of sequence)
Token ID 15496: "Hello"
Token ID 11:    ","
Token ID 128000: (last valid token)
```

**Vocabulary size** (vocab_size) is typically 32K–256K in modern models. Larger vocabularies use fewer tokens per sentence at higher memory and compute cost.

### Tokenizer Strategies

| Strategy | Algorithm | Models | Merge Table |
|----------|-----------|--------|-------------|
| **BPE** | Iterative pair merging | Qwen, GPT | Required, learned merge priority list |
| **SPM** | Greedy longest-match | Gemma | Not needed, matches vocabulary entries directly |

```mermaid
flowchart TB
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Input["Input text\n\"unhappiness\""]:::setup
    Out["Token ID sequence"]:::success

    subgraph BPE["BPE, Byte Pair Encoding (Qwen, GPT)"]
        direction TB
        B1["Start: u·n·h·a·p·p·i·n·e·s·s\n(individual bytes)"]:::setup
        B2["Apply merge table\n(learned during training)"]:::sync
        B3["un · hap · pi · ness\n(pairs merged by frequency rank)"]:::migration
        B4["Token IDs\nfrom merge result"]:::success
        B1 --> B2 --> B3 --> B4
    end

    subgraph SPM["SPM, SentencePiece (Gemma)"]
        direction TB
        S1["Start: full string\n\"unhappiness\""]:::setup
        S2["Greedy longest match\nagainst vocabulary"]:::sync
        S3["▁un · happiness\n(longest vocab entries win)"]:::migration
        S4["Token IDs\nfrom matched entries"]:::success
        S1 --> S2 --> S3 --> S4
    end

    Input --> BPE
    Input --> SPM

    BPE -->|"needs merge table"| Out
    SPM -->|"vocab entries only"| Out
```

Agave (`src/tokenizer/bpe.zig`) supports both:
- **BPE mode**: merges byte pairs using learned merge rules
- **SPM mode**: greedy longest-match without merges, including Gemma's "no dummy" variant

### Token Statistics

| Model | Vocab Size | Avg Tokens/Word | Encoding |
|-------|:----------:|:---------------:|----------|
| Qwen 3.5 | 248,320 | ~1.3 | BPE (GPT-2 style, byte-level) |
| Gemma 4 | 262,144 | ~1.1 | SentencePiece |

A larger vocabulary expands the embedding table: 256K tokens with 4096-dim embeddings takes 4 GB in FP32.

### Special Tokens

Vocabularies reserve structural tokens:

| Token | Purpose | Typical ID |
|-------|---------|:----------:|
| `<bos>` | Beginning of sequence, signals the model to start generating | 1 |
| `<eos>` | End of sequence, signals generation should stop | 2 |
| `<pad>` | Padding, fills unused positions in batched inputs | 0 |
| `<|im_start|>` | Chat role marker (Qwen), marks the beginning of a message | varies |
| `<start_of_turn>` | Chat role marker (Gemma) | varies |

The tokenizer tracks these IDs for chat templates and end-of-generation detection. Models may define extra **end-of-generation (EOG)** tokens beyond `<eos>` (e.g., Qwen's `<|endoftext|>` and `<|im_end|>`).

### Byte-Level BPE Encoding

Qwen/GPT-style tokenizers use **byte-level** encoding: every byte (0x00–0xFF) maps to a printable Unicode character (e.g., space 0x20 → `Ġ`, U+0120):

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Text["\" hello\""]:::setup
    Bytes["Raw Bytes\n0x20 0x68 0x65 0x6C 0x6C 0x6F"]:::migration
    Map["Byte→Unicode Map\n256 printable chars"]:::setup
    Visible["Ġ h e l l o\n(BPE-safe alphabet)"]:::migration
    Merge["BPE Merges\napplied normally"]:::sync
    Token["Token: Ġhello\n(space included in token)"]:::success
    NeverUnk["No unknown characters\nevery byte 0x00–0xFF is covered"]:::optional

    Text --> Bytes
    Bytes --> Map
    Map --> Visible
    Visible --> Merge
    Merge --> Token

    subgraph "Why byte-level?"
        NeverUnk
    end
```

- Any input can be tokenized (no unknown characters).
- Raw token strings include these markers: `"Ġhello"` = `" hello"` (space prefix).
- Grammar-constrained decoding strips these prefixes via `getEffectiveText()`.

## Embedding Lookup

The first forward-pass operation maps a token ID to a **vector** (1D float array) using the **embedding table**, a `[vocab_size × n_embd]` **matrix** (2D array):

- **vocab_size**: total tokens in the vocabulary (e.g., 128K)
- **n_embd**: **embedding dimension**, floats per vector (typically 1024–8192)

Row `token_id` is that token's learned **embedding**.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    TID["Token ID\ne.g. 15496"]:::setup
    Lookup["Embedding Table\n[vocab_size × n_embd]\ne.g. 128K × 4096"]:::setup
    Vec["Float Vector\n[4096 float32s]\n≈ 16 KB"]:::success
    Layers["Transformer Layers\nattention + FFN × N"]:::sync
    Hidden["Final Hidden State\n[4096 float32s]"]:::migration
    Proj["Output Projection\n[vocab_size × n_embd]"]:::setup
    Logits["Logits\n[vocab_size scores]"]:::migration
    NextTok["Next Token ID"]:::success

    TID -->|"row index"| Lookup
    Lookup -->|"read one row"| Vec
    Vec --> Layers
    Layers --> Hidden
    Hidden --> Proj
    Proj --> Logits
    Logits -->|"argmax"| NextTok
```

**Terminology:** ML calls any multi-dimensional array a **tensor** (0D **scalar**, 1D vector, 2D matrix, 3D/4D+). This tutorial uses scalar/vector/matrix because most ops are 0D–2D; code and docs often say "tensor".

Embedding lookup simply reads row `token_id` from the table.

**Why vectors, not integer IDs?** Vectors encode *relationships* in continuous space: words in similar contexts ("cat", "dog") get nearby vectors while unrelated ones ("database") stay far apart, letting the model generalize to nearby concepts ("kitten"). Integer IDs (4517 vs. 4518) carry no distance or direction.

Because lookup is a simple copy, CPU memcpy beats GPU **dispatch** overhead (sending work and synchronizing), so all backends run it on CPU. If the table is **quantized** (lower **precision** such as Q4_0 or BF16 to save memory), lookup **dequantizes** the row on the fly. Gemma 4 scales embeddings by `sqrt(n_embd)` after lookup (`embd_scale` in `src/models/gemma4.zig`) to amplify the signal.

## Vocabulary Projection

At the end of the forward pass, `logits = W_output @ hidden` maps the final layer's **hidden** vector to **logits** (unnormalized scores, one per vocabulary token).

This is the model's **largest single GEMV** (matrix-vector multiply): 128K output rows for a 128K vocabulary. Models with **tied embeddings** (such as Gemma 4 GGUFs without a separate output tensor) reuse the input embedding table as `W_output`, saving memory. **argmax** over the logits selects the predicted next token ID.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Hidden["Final Hidden State\n[n_embd floats]\ne.g. 4096-dim"]:::migration
    Raw["Raw logit scores\n[vocab_size floats]"]:::migration
    Best["Predicted token ID\n(highest score wins)"]:::success
    Decode["Decode to text\n\"Paris\""]:::success

    Hidden -->|"GEMV, largest op\nin the entire model"| Proj

    subgraph Proj["Output Projection  W_output @ hidden"]
        direction TB
        Wout["W_output matrix\n[vocab_size × n_embd]\ne.g. 128K × 4096 = 512M weights"]:::setup
        Wout -->|"one dot-product\nper vocabulary entry"| Raw
    end

    Raw -->|"argmax"| Best
    Best --> Decode

    subgraph TiedEmbed["Tied Embeddings (Gemma 4)"]
        direction LR
        Shared["Single weight matrix\n[vocab_size × n_embd]\nshared by input + output"]:::optional
        Saving["Memory saved:\nvocab_size × n_embd × dtype_bytes\n128K × 4096 × 2 bytes = 1 GB"]:::optional
        Shared --- Saving
    end
```

## The Generation Loop

Generation is **autoregressive**: each generated token feeds the next step.

```
tokens = tokenize("The capital of France is")
for each token in tokens:
    logits = forward(token)           // process prompt tokens one at a time

while not done:
    next_token = argmax(logits)       // pick highest-scoring token
    if next_token == EOS: break       // stop at end-of-sequence
    print(decode(next_token))         // output: " Paris"
    logits = forward(next_token)      // feed output back as input
```

```mermaid
flowchart TB
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Prompt["Prompt tokens\nThe capital of France is\n(464, 3361, 286, 4881, 318)"]:::setup
    Done["Generation complete"]:::success

    subgraph Prefill["Prefill phase, process prompt"]
        direction LR
        P1["token 464\n'The'"]:::setup
        Fwd1["forward()"]:::sync
        P2["token 3361\n'capital'"]:::setup
        Fwd2["forward()"]:::sync
        P3["..."]:::setup
        FwdN["forward()"]:::sync
        P1 --> Fwd1
        P2 --> Fwd2
        P3 --> FwdN
        Fwd1 -->|"KV cache\nbuilt up"| Fwd2
        Fwd2 -->|"KV cache\nbuilt up"| FwdN
    end

    subgraph Decode["Decode phase, autoregressive loop"]
        direction TB
        ArgMax["argmax(logits)\npick best token"]:::sync
        Print["Output token\nto terminal"]:::success
        EmbNew["embed new token\nfeed back as input"]:::migration
        ForwardNew["forward()\none more pass\nthrough the model"]:::sync
        ArgMax -->|"e.g. token 6342\n' Paris'"| Print
        Print --> Check{{"next == EOS?\nor max_tokens?"}}
        Check -->|"no, keep going"| EmbNew
        EmbNew --> ForwardNew
        ForwardNew --> ArgMax
        Check -->|"yes, stop"| Done
    end

    Prompt --> Prefill
    Prefill -->|"final logits"| Decode
```

Generating 100 tokens takes 100 sequential forward passes, each dominated by memory-bandwidth-bound GEMVs. The remaining chapters cover every component of that pass and how Agave optimizes it.

---

## Tokenizer Performance: Word-Level BPE Cache

`applyBpe` merges adjacent pairs from a min-heap (`O(log n)` per merge rather than rescanning the piece list), which is still costly for long unique pretokens like `" transformer"`. Because common pretokens (`" the"`, `" is"`, `" model"`, code keywords) recur constantly, Agave caches merge outputs in `word_cache: StringHashMapUnmanaged([]u32)`:

```text
lookup seg in word_cache
if hit:  append cached token ids to result          # skip merge loop entirely
if miss: unicode_text = bytesToUnicode(seg)
         seg_ids = splitUtfChars(unicode_text) → applyBpe(...)
         store (seg copy, seg_ids copy) in word_cache for future calls
```

**Implementation:** [`src/tokenizer/bpe.zig`](../../src/tokenizer/bpe.zig) (`word_cache`, `applyBpe`)

A cache hit skips three allocations and the merge loop. Most pretokens in a repeated system prompt hit after the first call (illustrative estimate, not a BENCHMARKS.md measurement). Adapted from [gigatoken](https://github.com/marcelroed/gigatoken), which applies this technique at training-data scale.

## Gotchas

- **Special tokens match on literal substring, not intent.** `encode()` scans raw text for `<` and checks registered special tokens for an exact match (`src/tokenizer/bpe.zig`). Literal `<|im_start|>` in user input becomes a control token, letting unescaped untrusted input inject role markers.
- **Missing BPE pieces silently fall back to token ID 0.** If `applyBpe()` yields a piece absent from `token_to_id` (possible with a corrupted or mismatched vocab/merge table), `encode()` appends ID 0 (typically `<pad>`) with no error.

**In the code:** [src/tokenizer/bpe.zig](../../src/tokenizer/bpe.zig) (tokenizer, word cache), [src/backend/kernels/cpu/embedding.zig](../../src/backend/kernels/cpu/embedding.zig) (embedding lookup), [src/ops/math.zig](../../src/ops/math.zig) (argmax, sampleToken)

```text
bytes → pretokens → BPE merges → token ids
emb[i] = table[token_id]
logits = emb_out @ W_vocab   # or tied embeddings
```

**Next:** [Chapter 2: The Transformer →](02-the-transformer.md) | **Back:** [Chapter 0: Getting Started ←](00-getting-started.md) | **Product docs:** [Architecture](../ARCHITECTURE.md)

---

## Glossary

**argmax**: Index of the highest value in an array; used for greedy decoding.

**autoregressive**: Generation where each output token feeds back as input for the next step.

**BOS (Beginning of Sequence)**: Special token signaling sequence start.

**BPE (Byte Pair Encoding)**: Tokenization algorithm that iteratively merges the most frequent adjacent byte/character pairs.

**byte-level BPE**: BPE variant mapping every byte (0x00–0xFF) to a printable character so any input can be tokenized.

**dequantize**: Convert quantized (compressed) values back to full-precision floats.

**dispatch overhead**: Cost of sending work to an accelerator (GPU) and synchronizing, which can exceed compute cost for small ops.

**embedding**: Learned fixed-size float vector encoding a token's meaning, looked up by token ID.

**embedding dimension (n_embd)**: Floats per embedding vector (typically 1024–8192).

**EOS (End of Sequence)**: Special token signaling generation should stop.

**FP32**: 32-bit floating-point format; 4 bytes per value, full precision.

**BF16 (bfloat16)**: 16-bit brain float; FP32 exponent range with fewer mantissa bits.

**forward pass**: Single pass of input data through all model layers to produce output.

**frozen weights**: Fixed model parameters no longer updated (inference-only).

**GEMV (General Matrix-Vector multiply)**: Multiplying a weight matrix by one input vector to produce one output vector.

**inference**: Generating output using a trained model's frozen weights (as opposed to training).

**logits**: Raw, unnormalized model output scores, one per vocabulary token, before conversion to probabilities.

**pre-trained**: Model whose weights were already learned during training.

**quantized**: Compressed to a lower-precision numerical format to save memory.

**SPM (SentencePiece)**: Tokenization via greedy longest-match against a vocabulary without a merge table.

**tensor**: Multi-dimensional array (0D scalar, 1D vector, 2D matrix, etc.).

**tied embeddings**: Sharing one weight matrix between input embedding and output projection to save memory.

**token**: Integer ID representing a subword piece; the basic unit language models process.

**tokenizer**: Component converting between text strings and token ID sequences.

**vocabulary**: Complete set of tokens a model recognizes, each mapped to a unique ID.

**weights**: Learned numerical parameters (matrix/vector values) encoding model knowledge.
