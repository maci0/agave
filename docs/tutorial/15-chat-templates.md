# Chapter 15: Chat Templates

**Prerequisites:** [Chapter 1: Tokens and Text](01-tokens-and-text.md) (tokenizer.encode(), special tokens)

**Time:** ~18 min

> After this chapter you can explain data-driven chat templates, EOG tokens, and how the server reuses template logic.

Chat models expect prompts with role-marking special tokens (user, assistant, system). Hardcoding them in model code creates **tight coupling**. **Chat templates** move role markers and end-of-generation tokens into configuration.

## Code Flow

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18

    Msgs["messages\n[system?, user, assistant, ...]"]:::setup
    Fmt["ChatTemplate.formatConversation()\nprefix/suffix per role\n+ generation_prefix"]:::migration
    Prompt["rendered prompt\n(flat string, special tokens)"]:::sync
    Tok["tokenizer.encode()"]:::sync
    Ids["token ID array"]:::success

    Msgs --> Fmt --> Prompt --> Tok --> Ids
```

One `formatConversation()` call turns a role-tagged messages array into the flat string the tokenizer expects, including special tokens.

## The Problem: Hardcoded Prompt Formatting

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Messages["Messages\n[system, user, assistant, ...]"]:::setup
    Template["ChatTemplate\n(prefix/suffix pairs)"]:::setup
    Rendered["Rendered Prompt\n(flat string with special tokens)"]:::migration
    Tokenizer["Tokenizer\n(BPE encode)"]:::sync
    TokenIDs["Token ID sequence\n[1, 428, 999, 13, ...]"]:::migration
    Model["Model forward()"]:::success
    EOGNames["EOG token names\n&lt;|im_end|&gt;, &lt;eos&gt;"]:::setup
    TokLookup["Tokenizer special\ntoken map"]:::sync
    EOGIDs["EOG token IDs\n(resolved per model vocab)"]:::migration
    GenLoop["Generation loop\n(stop check)"]:::success

    Messages --> Template
    Template --> Rendered
    Rendered --> Tokenizer
    Tokenizer --> TokenIDs
    TokenIDs --> Model

    subgraph Config["Template config (chat_template.zig)"]
        Template
    end

    subgraph Runtime["Runtime resolution"]
        EOGNames --> TokLookup
        TokLookup --> EOGIDs
        EOGIDs --> GenLoop
    end
```

**Bad pattern:**

```text
# hardcoded in qwen35.zig
formatPrompt(user_msg):
    return "<|im_start|>user\n" + user_msg + "<|im_end|>\n<|im_start|>assistant\n"

# hardcoded end-of-generation check (bad pattern: IDs are per-model)
isEOG(token_id):
    return token_id == 248046 or token_id == 248044   # <|im_end|>, <|endoftext|> in Qwen3.5
```

**Problems:**
1. **Non-portable:** Models use different markers (Qwen: `<|im_start|>`, Gemma 4: `<|turn>`).
2. **Duplicate logic:** Each model file builds its own prompts.
3. **Brittle:** EOG token IDs change across model versions.
4. **Unmaintainable:** Multi-turn chat requires editing every model.

## The Solution: Data-Driven Templates

**Template structure:**

```text
ChatTemplate:
  system_prefix: string
  system_suffix: string
  user_prefix: string
  user_suffix: string
  assistant_prefix: string
  assistant_suffix: string
  eog_tokens: string list        # token names, not IDs
  default_system: string? = null
  system_role_override: { prefix: string, suffix: string }? = null
  generation_prefix: string = ""
```

**Implementation:** [`src/chat_template.zig`](../../src/chat_template.zig) (`ChatTemplate`)

**Example template** (ChatML, used by Qwen3.5):

```text
qwen35 = ChatTemplate{
  system_prefix = "<|im_start|>system\n"
  system_suffix = "<|im_end|>\n"
  user_prefix = "<|im_start|>user\n"
  user_suffix = ""
  assistant_prefix = "<|im_end|>\n<|im_start|>assistant\n"
  assistant_suffix = "<|im_end|>\n"
  eog_tokens = ["<|im_end|>", "<|endoftext|>"]
  generation_prefix = "<think>\n\n</think>\n\n"   # suppress reasoning
}
```

**Note:** `user_suffix` is empty because `assistant_prefix` already starts with `<|im_end|>\n`, folding the end-of-user marker into the transition.

## Template Usage

Each role (system, user, assistant) wraps its content in prefix and suffix strings. Below is how a single-turn ChatML prompt assembles from template fields:

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    SysMsg["system message\n'You are helpful'"]:::setup
    SysPre["system_prefix\n&lt;|im_start|&gt;system\n"]:::setup
    SysBody["message body"]:::migration
    SysSuf["system_suffix\n&lt;|im_end|&gt;\n"]:::setup
    UserMsg["user message\n'What is 2+2?'"]:::setup
    UserPre["user_prefix\n&lt;|im_start|&gt;user\n"]:::setup
    UserBody["message body"]:::migration
    UserSuf["user_suffix\n(empty)"]:::setup
    AsstPre["assistant_prefix\n&lt;|im_end|&gt;\n&lt;|im_start|&gt;assistant\n"]:::setup
    GenPfx["generation_prefix\n&lt;think&gt;\n\n&lt;/think&gt;\n\n"]:::migration
    GenStart["--- model generates here ---"]:::success

    SysMsg --> SysPre
    SysPre --> SysBody
    SysBody --> SysSuf
    UserMsg --> UserPre
    UserPre --> UserBody
    UserBody --> UserSuf
    SysSuf --> UserPre
    UserSuf --> AsstPre
    AsstPre --> GenPfx
    GenPfx --> GenStart
```

### Single-Turn Prompt

```text
template = ChatTemplate.qwen35
prompt = template.format(
    system_msg = "You are a helpful assistant.",
    user_msg = "What is 2+2?",
)

# result:
# <|im_start|>system
# You are a helpful assistant.<|im_end|>
# <|im_start|>user
# What is 2+2?<|im_end|>
# <|im_start|>assistant
# <think>
#
# </think>
```

**Implementation:** [`src/chat_template.zig`](../../src/chat_template.zig) (`ChatTemplate.format`)

**Note:** `generation_prefix` is appended only **after the final assistant prefix** for generation, not to prior assistant messages.

### Multi-Turn Conversation

```text
messages = [
    { role: user,      content: "Hello!" },
    { role: assistant, content: "Hi there!" },
    { role: user,      content: "How are you?" },
]

prompt = template.formatConversation(system_msg = null, messages)

# result:
# <|im_start|>user
# Hello!<|im_end|>
# <|im_start|>assistant
# Hi there!<|im_end|>
# <|im_start|>user
# How are you?<|im_end|>
# <|im_start|>assistant
# <think>
#
# </think>
```

**Implementation:** [`src/chat_template.zig`](../../src/chat_template.zig) (`ChatTemplate.formatConversation`)

## Architecture-Specific Templates

Each architecture defines a template in `src/chat_template.zig`. Three main styles differ in their turn-delimiting tokens:

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph ChatML["ChatML style (Qwen3.5)"]
        direction TB
        CM1["&lt;|im_start|&gt;system\n{system}&lt;|im_end|&gt;\n"]:::setup
        CM2["&lt;|im_start|&gt;user\n{user}"]:::setup
        CM3["&lt;|im_end|&gt;\n&lt;|im_start|&gt;assistant\n{response}&lt;|im_end|&gt;\n"]:::success
        CM1 --> CM2 --> CM3
    end

    subgraph Gemma["Turn-based style (Gemma 4)"]
        direction TB
        G1["&lt;start_of_turn&gt;user\n{system}\n\n"]:::setup
        G2["&lt;start_of_turn&gt;user\n{user}"]:::setup
        G3["&lt;end_of_turn&gt;\n&lt;start_of_turn&gt;model\n{response}&lt;end_of_turn&gt;\n"]:::success
        G1 --> G2 --> G3
    end

    subgraph GPTOSS["Marker-based style (generic)"]
        direction TB
        P1["&lt;|start|&gt;system&lt;|message|&gt;{system}&lt;|end|&gt;"]:::setup
        P2["&lt;|start|&gt;user&lt;|message|&gt;{user}"]:::setup
        P3["&lt;|end|&gt;&lt;|start|&gt;assistant{response}&lt;|end|&gt;"]:::success
        P1 --> P2 --> P3
    end
```

### Gemma 4

```text
gemma4 = ChatTemplate{
  system_prefix = "<|turn>system\n"
  system_suffix = "<turn|>\n"
  user_prefix = "<|turn>user\n"
  user_suffix = "<turn|>\n"
  assistant_prefix = "<|turn>model\n"
  assistant_suffix = "<turn|>\n"
  eog_tokens = ["<turn|>", "<eos>", "<channel|>", "<|endoftext|>", "<|end|>"]
  generation_prefix = "<|channel>0\n<channel|>"
}
```

**Implementation:** [`src/chat_template.zig`](../../src/chat_template.zig) (`ChatTemplate.gemma4`)

**Note:** Gemma 4 uses channels; `generation_prefix` opens and closes channel 0 (direct answer) to suppress reasoning tokens.

## Template Selection

The `Arch` enum dispatches templates: `chatTemplate()` maps most architectures to one base `ChatTemplate`, while `chatTemplateForLayers(n_layers)` returns `ChatTemplate.gemma4_unified` for Gemma 4 when `n_layers >= 48` (thinking-channel prefix) and plain `gemma4` otherwise. DiffusionGemma shares `gemma4`.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    subgraph Archs["Arch enum variants (arch.zig)"]
        direction TB
        A2["gemma4\n(+ diffusion_gemma)"]:::setup
        A3["qwen35"]:::setup
        A6["llama4"]:::setup
        A7["dflash2\n(→ chatml)"]:::setup
        A8["deepseek4"]:::setup
    end

    subgraph Templates["ChatTemplate constants (chat_template.zig)"]
        direction TB
        T2["ChatTemplate.gemma4\nor gemma4_unified\n(n_layers &gt;= 48)"]:::migration
        T3["ChatTemplate.qwen35\nChatML + generation_prefix"]:::migration
        T6["ChatTemplate.llama4\n&lt;|header_id|&gt; style"]:::migration
        T7["ChatTemplate.chatml\nstandard ChatML"]:::migration
        T8["ChatTemplate.deepseek4\nDeepSeek V4 style"]:::migration
    end

    subgraph Downstream["Runtime usage (main.zig)"]
        direction TB
        Format["template.format()\nor formatConversation()\n-> rendered prompt string"]:::sync
        EOGRes["EOG token resolution\nfor each eog_tokens name:\n  tokenizer.special_tokens.get(name)\n  -> resolved ID set"]:::sync
        GenLoop["generation loop\n  if token_id in eog_ids:\n    stop"]:::success

        Format --> EOGRes --> GenLoop
    end

    A2 -->|"chatTemplateForLayers()"| T2
    A3 -->|"chatTemplate()"| T3
    A6 -->|"chatTemplate()"| T6
    A7 -->|"chatTemplate()"| T7
    A8 -->|"chatTemplate()"| T8

    T2 & T3 & T6 & T7 & T8 --> Format
```

**Architecture determines template:**

```text
chatTemplate(self: Arch) -> ChatTemplate:
    switch self:
        gemma4, diffusion_gemma -> ChatTemplate.gemma4
        qwen35, qwen4exp, qwen4_exp -> ChatTemplate.qwen35
        deepseek4             -> ChatTemplate.deepseek4
        llama4                -> ChatTemplate.llama4
        dflash2               -> ChatTemplate.chatml

chatTemplateForLayers(self: Arch, n_layers) -> ChatTemplate:
    if self == gemma4 and n_layers >= 48:
        return ChatTemplate.gemma4_unified   # thinking-channel prefix
    return self.chatTemplate()
```

**Implementation:** [`src/arch.zig`](../../src/arch.zig) (`Arch.chatTemplate`, `Arch.chatTemplateForLayers`)

**Layer-aware selection in the main loop:**

```text
arch = Arch.detect(fmt) orelse error UnknownArch
template = arch.chatTemplateForLayers(n_layers)

prompt = if args.system_msg:
             template.format(args.system_msg, args.user_msg)
         else:
             template.format(null, args.user_msg)
```

**Implementation:** [`src/main.zig`](../../src/main.zig) (`chatTemplateForLayers` call sites)

No model-specific code is needed; `Arch` handles selection.

## End-of-Generation Token Detection

Templates define EOG tokens by name, and the tokenizer resolves them at runtime.

```mermaid
flowchart LR
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    TmplNames["Template EOG names\n&lt;|im_end|&gt;, &lt;|endoftext|&gt;"]:::setup
    Lookup["Tokenizer special\ntoken map\n(from GGUF / tokenizer.json)"]:::sync
    EOGSet["Resolved EOG IDs\n(per model vocab)"]:::migration
    Skip["skip\n(token absent in this vocab)"]:::optional
    GenLoop["Token generation loop"]:::sync
    Emit["emit token, continue"]:::sync
    Stop["stop generation"]:::danger

    TmplNames --> Lookup
    Lookup -->|found| EOGSet
    Lookup -->|not found| Skip
    EOGSet --> GenLoop
    GenLoop -->|each token| Check{"token ID\nin EOG set?"}
    Check -->|no| Emit
    Check -->|yes| Stop
    Emit --> GenLoop
```

### Template Definition

```text
eog_tokens = ["<|im_end|>", "<|endoftext|>"]
```

### Tokenizer Lookup

At startup, the engine resolves each EOG name against the tokenizer's special-token map (from GGUF metadata or `tokenizer.json`):

```text
tmpl = arch.chatTemplate()
for eog_name in tmpl.eog_tokens:
    if id = tok.special_tokens.get(eog_name):
        if not isEogToken(id, eog) and eog.len < eog.ids.len:
            eog.ids[eog.len] = id
            eog.len += 1
```

**Implementation:** [`src/main.zig`](../../src/main.zig) (EOG token resolution)

During generation, each produced token is checked against the resolved EOG IDs to stop output. Names are used instead of IDs because IDs vary across vocab files while names remain stable.

## Special Features

### Default System Message

Some models inject a **fixed system message** before the user's system prompt:

```text
example = ChatTemplate{
  ...
  default_system = "You are a helpful assistant."
}
```

When no user system message is given, `default_system` is emitted. When one is given and `system_role_override` is set, `default_system` remains and the user message uses the override (e.g., as a "developer" instruction).

### System Role Override

Some models route user-provided system messages through a separate role (e.g., "developer"):

```text
system_role_override = {
  prefix = "<|start|>developer<|message|># Instructions\n"
  suffix = "<|end|>"
}
```

Use when a template defines `default_system` and still accepts user system text under a different role prefix.

### Generation Prefix

**Qwen3.5 reasoning suppression:** Empty `<think>` block disables reasoning (greedy decoding makes open-ended reasoning unstable).

```text
qwen35 = ChatTemplate{
  ...
  generation_prefix = "<think>\n\n</think>\n\n"
}
```

**Applied only to the final assistant turn:**

```
// Past assistant message (in conversation history)
<|im_end|>
<|im_start|>assistant
Previous response<|im_end|>

// New assistant response (generation)
<|im_end|>
<|im_start|>assistant
<think>

</think>

<-- generation starts here
```

Past assistant turns are complete and do not need reasoning suppression; only the new generation receives the empty think block.

## Implementation Details

### Format Function

```text
format(self: ChatTemplate, system_msg: string?, user_msg: string) -> string:
    return self.formatConversation(system_msg, [{ role: user, content: user_msg }])
```

**Implementation:** [`src/chat_template.zig`](../../src/chat_template.zig) (`ChatTemplate.format`)

### formatConversation() Control Flow

System messages take one of three paths, and tool-role messages have a dedicated branch:

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    Start(["formatConversation()"]):::setup
    Done(["return rendered prompt"]):::success
    EmitDefault["emit system_prefix\n+ default_system\n+ system_suffix"]:::migration
    SkipSys["skip system"]:::optional
    EmitOverride["emit override.prefix\n+ system_msg\n+ override.suffix"]:::migration
    EmitPlain["emit system_prefix\n+ system_msg\n+ system_suffix"]:::migration
    EmitUser["emit user_prefix\n+ content\n+ user_suffix"]:::sync
    EmitAsst["emit assistant_prefix\n+ content\n+ assistant_suffix"]:::sync
    EmitToolChatML["emit &lt;|im_start|&gt;tool\n+ tool_call_id\n+ content\n+ &lt;|im_end|&gt;"]:::sync
    EmitToolFallback["emit user_prefix\n+ '[Tool Result] '\n+ content\n+ user_suffix"]:::sync
    EmitAsstPrefix["emit assistant_prefix\n+ generation_prefix"]:::success

    subgraph SystemBlock["Step 1: system message handling"]
        direction TB
        HasDefault{"default_system\nset?"}
        HasUserSys{"system_msg\nprovided?"}
        HasOverride{"system_role_override\nset?"}
        HasNoDefault{"default_system\nnot set?"}

        HasDefault -->|yes| EmitDefault
        HasDefault -->|no| HasUserSys
        EmitDefault --> HasUserSys
        HasUserSys -->|yes| HasOverride
        HasUserSys -->|no| SkipSys
        HasOverride -->|yes| EmitOverride
        HasOverride -->|no| HasNoDefault
        HasNoDefault -->|yes| EmitPlain
        HasNoDefault -->|no| SkipSys
    end

    subgraph MsgLoop["Step 2: conversation messages (iterate)"]
        direction TB
        RoleCheck{"msg.role?"}
        IsChatML{"is_chatml?"}

        RoleCheck -->|user| EmitUser
        RoleCheck -->|assistant| EmitAsst
        RoleCheck -->|tool| IsChatML
        IsChatML -->|yes| EmitToolChatML
        IsChatML -->|no| EmitToolFallback
    end

    subgraph GenStep["Step 3: open final assistant turn"]
        EmitAsstPrefix
    end

    Start --> SystemBlock
    SystemBlock --> MsgLoop
    MsgLoop --> GenStep
    GenStep --> Done
```

### Multi-Turn Format Function

```text
formatConversation(self: ChatTemplate, system_msg: string?, messages: Message[]) -> string:
    result = ""

    # 1. fixed default system message
    if ds = self.default_system:
        result += self.system_prefix + ds + self.system_suffix

    # 2. user-provided system message (if no default or role override exists)
    if sys = system_msg:
        if role = self.system_role_override:
            result += role.prefix + sys + role.suffix
        else if self.default_system == null:
            result += self.system_prefix + sys + self.system_suffix

    # 3. conversation messages
    for msg in messages:
        switch msg.role:
            user:
                result += self.user_prefix + msg.content + self.user_suffix
            assistant:
                result += self.assistant_prefix + msg.content + self.assistant_suffix
            tool:
                if is_chatml:
                    result += "<|im_start|>tool\n"
                    if tcid = msg.tool_call_id:
                        result += tcid + "\n"
                    result += msg.content + "<|im_end|>\n"
                else:
                    result += self.user_prefix + "[Tool Result] " + msg.content + self.user_suffix

    # 4. final assistant prefix for generation
    result += self.assistant_prefix + self.generation_prefix

    return result
```

**Implementation:** [`src/chat_template.zig`](../../src/chat_template.zig) (`ChatTemplate.formatConversation`)

## Benefits of Data-Driven Templates

### Maintainability

- **Single source of truth:** All prompt formatting lives in `chat_template.zig`.
- **Easy model onboarding:** Define a template and map it in `arch.zig`.
- **No model edits:** Multi-turn changes do not touch model files.

### Testability

```text
test "chatml format basic":
    result = ChatTemplate.chatml.format(system_msg = null, user_msg = "Hi")
    assert result == "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
```

### Flexibility

- Different tokenizers: resolve EOG IDs at runtime.
- Different model versions: template stays unchanged.
- Custom models: define a custom template.

## Common Patterns

### ChatML-Style (Im Tags)

Used by: DFlash2 `chatml` fallback (Qwen3.5 uses the `qwen35` variant with `generation_prefix`)

```text
system_prefix = "<|im_start|>system\n"
system_suffix = "<|im_end|>\n"
user_prefix = "<|im_start|>user\n"
user_suffix = ""
assistant_prefix = "<|im_end|>\n<|im_start|>assistant\n"
assistant_suffix = "<|im_end|>\n"
```

### Turn-Based (Gemma 4)

```text
system_prefix = "<start_of_turn>user\n"
system_suffix = "\n\n"
user_prefix = "<start_of_turn>user\n"
user_suffix = ""
assistant_prefix = "<end_of_turn>\n<start_of_turn>model\n"
assistant_suffix = "<end_of_turn>\n"
```

### Marker-Based (generic)

```text
system_prefix = "<|start|>system<|message|>"
system_suffix = "<|end|>"
user_prefix = "<|start|>user<|message|>"
user_suffix = ""
assistant_prefix = "<|end|><|start|>assistant"
assistant_suffix = "<|end|>"
```

## Image Token Injection (Multimodal)

When an image is attached, placeholder tokens must be spliced into the tokenized prompt. The pipeline spans three functions across two files: `findImageInsertPos()` and `injectImageTokens()` in `chat_template.zig`, and embedding replacement in the model's `forward()`.

```mermaid
flowchart TD
    classDef setup     fill:#e2e5e8,stroke:#5f7480,color:#25333a
    classDef sync      fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
    classDef migration fill:#f9f3ea,stroke:#c4823a,color:#4a3116
    classDef success   fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18
    classDef danger    fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
    classDef optional  fill:#d2bcb6,stroke:#a97f75,color:#3d2520

    TokenArr["token array\n[sys_tok..., user_prefix_toks..., text_toks...]"]:::setup
    Scan["findImageInsertPos()\nscan for last occurrence\nof user_prefix token sequence"]:::sync
    InsertPos["insertion position\n(index after last prefix match)"]:::migration
    EmitStart["prepend start token\n(e.g. &lt;|vision_start|&gt;)"]:::migration
    EmitPads["emit pad token x N\n(N = n_visual_tokens\nfrom vision encoder)"]:::migration
    EmitEnd["append end token\n(e.g. &lt;|vision_end|&gt;)"]:::migration
    SplicedArr["spliced token array\n[..., start?, pad*N, end?, ...]"]:::success
    TokenLoop["iterate tokens in forward()"]:::sync
    NormalEmb["embLookup(token_id)\nnormal text embedding"]:::sync
    VisEmb["copy visual_embeddings[visual_token_idx]\nadvance visual_token_idx"]:::setup
    NextTok["next token"]:::sync

    subgraph Phase1["Phase 1: find insertion point (chat_template.zig)"]
        direction TB
        TokenArr --> Scan --> InsertPos
    end

    subgraph Phase2["Phase 2: splice image tokens (chat_template.zig)"]
        direction TB
        DistinctStart{"start != pad?"}
        DistinctEnd{"end != pad?"}

        DistinctStart -->|yes| EmitStart
        DistinctStart -->|no| EmitPads
        EmitStart --> EmitPads
        EmitPads --> DistinctEnd
        DistinctEnd -->|yes| EmitEnd
        DistinctEnd -->|no| SplicedArr
        EmitEnd --> SplicedArr
    end

    subgraph Phase3["Phase 3: embedding replacement (model forward())"]
        direction TB
        IsPad{"token_id ==\nimage_pad_id?"}

        TokenLoop --> IsPad
        IsPad -->|no| NormalEmb
        IsPad -->|yes| VisEmb
        NormalEmb --> NextTok
        VisEmb --> NextTok
        NextTok --> TokenLoop
    end

    InsertPos --> Phase2
    SplicedArr --> Phase3
```

### Finding the Insertion Point

`findImageInsertPos()` scans for the **last occurrence** of the user-turn prefix token sequence (e.g., `<start_of_turn>user\n`) and returns the index right after it, avoiding earlier false matches such as `\n` in the system prompt:

```text
findImageInsertPos(tokens: u32[], prefix_seq: u32[]) -> usize:
    if prefix_seq.len == 0: return 0
    last_match = 0
    if tokens.len >= prefix_seq.len:
        for i in 0..(tokens.len - prefix_seq.len + 1):
            if tokens[i..][0..prefix_seq.len] == prefix_seq:
                last_match = i + prefix_seq.len
    return last_match
```

**Implementation:** [`src/chat_template.zig`](../../src/chat_template.zig) (`findImageInsertPos`)

### Injecting the Image Sequence

`injectImageTokens()` splices `[start, pad, pad, ..., pad, end]` at the insertion point, repeating `pad` `n_visual_tokens` times (the vision encoder's output patch count). During `forward()`, each pad token ID triggers visual embedding replacement instead of a text embedding lookup.

### Architecture-Specific Image Tokens

Image placeholder tokens vary by architecture:

| Architecture | Start Token | End Token | Pad Token | Notes |
|---|---|---|---|---|
| Gemma 4 | `<\|image\|>` (258880) | `<\|image\|>` (258880) | `<\|image\|>` (258880) | Single token for all three roles |
| Qwen 3.5 | `<\|vision_start\|>` (248053) | `<\|vision_end\|>` (248054) | `<\|image_pad\|>` (248056) | Three distinct tokens |

When start equals pad (Gemma 4), `injectImageTokens()` omits start and end wrappers so the model does not consume a wrapper as a visual embedding, injecting only `pad × N`:

```text
# architecture-aware wrapping
has_distinct_start = (image_tokens.start != image_tokens.pad)
has_distinct_end = (image_tokens.end != image_tokens.pad)
prefix_len = 1 if has_distinct_start else 0
suffix_len = 1 if has_distinct_end else 0
```

**Implementation:** [`src/chat_template.zig`](../../src/chat_template.zig) (`injectImageTokens`)

### Embedding Replacement During Forward

In `forward()`, each pad token ID copies the next visual embedding vector from the vision encoder output instead of performing a text table lookup:

```text
# forward() embedding replacement
if vis_embd = self.image_embeddings:
    if token_id == self.image_pad_token_id:
        idx = self.visual_token_idx
        offset = idx * self.n_embd
        self.hidden = vis_embd[offset..][0..self.n_embd]
        self.visual_token_idx = idx + 1
        is_image_token = true

if not is_image_token:
    self.embLookup(token_id)   # normal text embedding
```

**Implementation:** [`src/models/gemma4.zig`](../../src/models/gemma4.zig) (`forward`, image embedding replacement)

Before generation, `model.setImageEmbeddings()` registers the vision encoder's output buffer and pad token ID. `visual_token_idx` advances by one per pad token so each gets the next patch embedding.

## Tool Calling

The HTTP API supports tool calling by injecting tool definitions into the system prompt and parsing model `<tool_call>` outputs into structured `tool_calls` responses. Tool results return as `role: "tool"` messages with a `tool_call_id` field:

```text
Message:
  role: Role
  content: string
  tool_call_id: string? = null
```

**Implementation:** [`src/chat_template.zig`](../../src/chat_template.zig) (`Message`)

For ChatML models (Qwen3.5 family), tool results render as:
```
<|im_start|>tool
call_123_0
{"temp": 18, "condition": "cloudy"}<|im_end|>
```

See [API.md, Tool Calling](../API.md#tool-calling) for request/response format and usage examples.

## Gotchas

- **Empty `user_suffix` is intentional.** `qwen35` folds the end-of-user marker into `assistant_prefix` (`<|im_end|>\n<|im_start|>assistant\n`). Adding a closing tag to `user_suffix` silently duplicates it because `formatConversation()` concatenates strings without validation.
- **`generation_prefix` applies only to the final assistant turn.** `formatConversation()` appends it once after the trailing `assistant_prefix`, outside the message loop. Putting it inside the loop would inject Qwen3.5's empty `<think>` block into completed history the model was never trained to see mid-conversation.

[Chapter 23: Server / HTTP API](23-server-http-api.md) passes parsed HTTP messages to the same `formatConversation()` function rather than reimplementing templating.

## Future Extensions

Not yet implemented:

- **Jinja2 templates:** Parse HuggingFace `.jinja` files directly.
- **Multi-modal:** Audio and video markers (image tokens are supported via SigLIP-2).
- **CLI templates:** `--template path/to/template.json`.

---

**In the code:** [src/chat_template.zig](../../src/chat_template.zig) (template definitions and format functions), [src/arch.zig](../../src/arch.zig) (architecture -> template mapping), [src/main.zig](../../src/main.zig) (EOG token resolution)

**Related:** [Tokenization](01-tokens-and-text.md) (how tokens are encoded/decoded)

**Next:** [Chapter 16: Recipe System →](16-recipe-system.md) | **Back:** [Chapter 14: Format Conventions ←](14-format-conventions.md) | **Product docs:** [Models](../MODELS.md)

---

## Glossary

- **chat template:** Data-driven configuration mapping roles to special-token prefix/suffix strings instead of hardcoded prompt formatting.
- **ChatML:** Formatting convention using `<|im_start|>` / `<|im_end|>` markers (Qwen and others).
- **default_system:** Fixed system message built into a template, used when the user supplies none.
- **EOG token (end-of-generation):** Special token signaling that generation should stop.
- **findImageInsertPos():** Scans a token array for the last user-prefix token sequence and returns the index after it.
- **formatConversation():** Renders a multi-turn conversation into a flat prompt string.
- **generation_prefix:** String appended after the final assistant prefix before generation to control reasoning behavior.
- **image token injection:** Splicing visual placeholder tokens into a tokenized prompt for runtime vision-embedding replacement.
- **injectImageTokens():** Splices image placeholder tokens (start + N×pad + end) at a computed insertion point.
- **pad token (image):** Placeholder token repeated once per visual patch, replaced at runtime by vision-encoder output.
- **role marker:** Special token or string identifying the speaker in a multi-turn conversation (system, user, assistant, tool).
- **system_role_override:** Template field routing user system messages through another role prefix (e.g., "developer").
- **tight coupling:** Embedding format details directly in model code, making changes fragile and non-portable.
