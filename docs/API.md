# Agave HTTP API Reference

**Tutorial:** [Server / HTTP API](tutorial/23-server-http-api.md)

Product version **0.16.1** (0.x SemVer: breaking HTTP/CLI changes may land without a
major bump; see [CHANGELOG](../CHANGELOG.md) and
[Versioning & Releases](CONTRIBUTING.md#versioning--releases)).
`system_fingerprint` and `/health` `version` report this string.

Start the server:
```bash
agave model.gguf --serve                    # default port 49453
agave model.gguf --serve --port 9090        # custom port
# Prefer AGAVE_API_KEY over --api-key (env wins if both set; avoids process-list exposure)
AGAVE_API_KEY=mysecret agave model.gguf --serve
agave model.gguf --serve --rate-limit-rpm 60 --rate-limit-tpm 100000  # token-bucket limits
agave model.gguf --serve --ctx-size auto      # auto-fit context to available memory
# Or: AGAVE_API_KEY=mysecret AGAVE_PORT=9090 agave model.gguf --serve
```

Cross-origin browser calls without an API key are rejected (`403`,
`cross_origin_forbidden`). `/v1/embeddings` returns `501` (not a stability promise).
See [Versioning & Releases](CONTRIBUTING.md#versioning--releases).

---

## Environment Variables

| Variable | Description |
|----------|-------------|
| `AGAVE_API_KEY` | API key for authentication (preferred over `--api-key` to avoid process-list exposure). Empty/whitespace is unset and does not override `--api-key`. |
| `AGAVE_HOST` | Bind address (default: `127.0.0.1`). Empty/whitespace is unset. `--host` wins when both are set. |
| `AGAVE_PORT` | Listen port (default: `49453`). Empty/whitespace is unset. `--port` wins when both are set. |
| `HF_TOKEN` | Hugging Face token for private model downloads (`agave pull`). Empty/whitespace is unset. |
| `HF_ENDPOINT` | Hugging Face API base URL for `agave pull` (default `https://huggingface.co`). Must start with `http://` or `https://`; a trailing `/` is trimmed. Use it for a mirror or an air-gapped gateway. Empty/whitespace is unset. |
| `HF_HOME` | Hugging Face cache directory (default: `<cache>/huggingface`, see `XDG_CACHE_HOME`/`HOME` below). Absolute only; a relative value is rejected at startup. |
| `GITHUB_TOKEN` | GitHub token used by `agave update` to avoid API rate limits when checking for or installing a release. Empty/whitespace is unset; `update` runs unauthenticated without it. |
| `XDG_CACHE_HOME` | Base cache directory when `HF_HOME` is not set, absolute only (a relative value is ignored). Also the conversation store location (`$XDG_CACHE_HOME/agave/conversations.json`) and the base for extracted video frames. |
| `HOME` | Fallback base directory when `XDG_CACHE_HOME` is unset or relative (`$HOME/.cache` on Linux, `$HOME/Library/Caches` on macOS). `USERPROFILE` is the fallback when `HOME` is unset (Windows-hosted shell). |
| `TMPDIR` | Base directory for extracted video frames, taking precedence over `XDG_CACHE_HOME` and `HOME`. Absolute only; a relative value is ignored. |
| `AGAVE_VISION_DEBUG` | Dump vision encoder intermediate buffers when set to `1` (`0` disables, any other value warns and stays off) |
| `AGAVE_DF2_DEBUG` | Dump DFlash2 speculation-round traces when set to `1` (`0` disables, any other value warns and stays off) |
| `TERM` | Terminal type. `dumb` disables color and decorations; every other value is auto (color on a TTY). |
| `NO_COLOR` | Disable colored terminal output (respects [no-color.org](https://no-color.org) convention). Empty/whitespace is unset, so `NO_COLOR=` keeps auto behavior. |

Every variable above resolves missing, empty, and whitespace-only values the
same way, so a sourced `.env.example` (which leaves values blank) behaves
exactly like an unset variable. Two accessors do that, with the same rule:

- `config.getenv` (`src/config.zig`), which reads the environment directly and
  applies the trim. Used by `pull` (`HF_TOKEN`, `HF_HOME`, `HF_ENDPOINT`),
  `update` (`GITHUB_TOKEN`), the conversation store, the Vulkan pipeline cache,
  and the video-frame temp root.
- The parsed environment map `main` receives at startup, read with
  `config.nonemptyEnv`, which applies the same trim inline (`src/main.zig`).
  Used by every `AGAVE_*` variable and by `TERM`/`NO_COLOR`, which go through
  `termIsDumbValue` / `noColorValue` in `src/display.zig` (both trim via
  `config.nonemptyEnv`), so both accessors agree on "unset".

### Docker Compose variables

`docker-compose.yml` substitutes these itself. Except `AGAVE_PORT` (forwarded
to the process as well), they are not read by the `agave` process and are never
forwarded into the container.

| Variable | Description |
|----------|-------------|
| `AGAVE_HOST_BIND` | Host address published to the container port (default `127.0.0.1`, loopback only) |
| `AGAVE_MODEL` | Model path inside the container (default `/models/model.gguf`) |
| `AGAVE_MODELS_DIR` | Host directory mounted read-only at `/models` (default `./models`) |
| `AGAVE_CACHE_DIR` | Host path or named volume backing `/home/agave/.cache` (default volume `agave-cache`) |
| `AGAVE_BACKUP_DIR_HOST` | Host directory mounted at `/backups` for the `backup` compose profile (default `./backups`); the script refuses a backup dir on the store's own filesystem unless `AGAVE_ALLOW_SAME_FS=1`. The container-side `AGAVE_BACKUP_DIR=/backups` is set by compose, not the host. |

---

## Endpoints

### GET /

Serves the built-in web chat UI (single-page HTML). Requires authentication when `--api-key` is set. The UI communicates with the server via `POST /v1/chat` (streaming HTML responses).

The document is gzip-compressed when `Accept-Encoding` includes `gzip` (`Vary: Accept-Encoding`). `ETag` is a content hash (`-gzip` suffix when encoded); a matching `If-None-Match` returns `304`. `Cache-Control` is `private, no-cache` so browsers revalidate instead of keeping a stale UI across binary upgrades. API JSON responses still send `Cache-Control: no-store`.

### POST /v1/chat/completions

OpenAI-compatible chat completions.

```bash
curl http://localhost:49453/v1/chat/completions -d '{
  "messages": [{"role": "user", "content": "Hello"}],
  "max_tokens": 100,
  "temperature": 0.7
}'
```

**Request fields:**

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| messages | array | required | `[{"role": "user/system/assistant", "content": "..."}]`, content can be a string or an array of content parts (see [Vision](#vision)) |
| max_tokens | int | 512 | Maximum tokens to generate, capped at 4096 (also accepts `max_completion_tokens`) |
| temperature | float | 0 | 0 = greedy, >0 = sampling |
| top_k | int | 0 | Top-k filtering, 0 = disabled |
| top_p | float | 1.0 | Nucleus sampling threshold |
| min_p | float | 0 | Min-p sampling: keep tokens with prob >= min_p * max_prob [0, 1] |
| frequency_penalty | float | 0 | Penalize by token frequency in output [-2, 2] |
| presence_penalty | float | 0 | Penalize tokens that appeared at all [-2, 2] |
| repetition_penalty | float | 1.0 | Multiplicative penalty for repeated tokens (>1 = penalize) |
| seed | int | random | PRNG seed for reproducible output. When omitted, the server draws a seed from OS entropy (or the pinned `--sim-clock-ms` virtual clock when one is set) and logs `req=N seed=S (auto; pass seed to reproduce)` so a sampled run can be replayed |
| stop | string/array | null | Stop sequence(s): `"stop": "\n"` or `"stop": ["\n", "END"]` |
| xtc_probability | float | 0 | XTC sampling: probability of excluding top tokens [0, 1] |
| xtc_threshold | float | 0.1 | XTC sampling: probability threshold for exclusion [0, 1] |
| dry_multiplier | float | 0 | DRY sampling: penalty multiplier for repeated n-grams (0=disabled) |
| dry_allowed_length | int | 2 | DRY sampling: minimum n-gram length to penalize |
| mirostat | int | 0 | Mirostat sampling mode: 0=disabled, 2=Mirostat 2.0 |
| mirostat_tau | float | 5.0 | Mirostat target entropy (surprise) |
| mirostat_eta | float | 0.1 | Mirostat learning rate |
| logit_bias | object | null | Token ID → bias mapping: `{"123": 5.0, "456": -2.0}` (max 16 entries) |
| logprobs | bool | false | Return log probabilities for output tokens (streaming only) |
| top_logprobs | int | null | Number of top token log probabilities to return per position, 0-20 (streaming only). Omitting it still returns the sampled token's own `logprob` with an empty `top_logprobs` list. The array is shorter than the requested count when fewer distinct candidates exist (for example when `min_p` or XTC masks every token but one), so read it by length, not by padding |
| n | int | 1 | Number of completions (only n=1 supported, n>1 returns 400) |
| truncation_side | string | "right" | Which side of the prompt to drop when it exceeds the context window: `"right"` drops the tail, `"left"` drops the beginning (preserves recency) |
| user | string | null | OpenAI compatibility only; accepted but ignored (not logged; often holds PII) |
| stream | bool | false | Server-Sent Events streaming |
| stream_options | object | null | `{"include_usage": true/false}`, gate usage chunk in streaming (usage included by default when omitted) |
| grammar | string | null | GBNF grammar for constrained decoding |
| json_schema | string | null | JSON schema for structured output |
| response_format | object | null | `{"type": "json_object"}` or `{"type": "json_schema", "json_schema": {"schema": {...}}}` |
| tools | array | null | Tool/function definitions (see [Tool Calling](#tool-calling)) |
| tool_choice | string | "auto" | `"auto"`, `"none"`, or `"required"` |

**Response:**
```json
{
  "id": "chatcmpl-12345",
  "object": "chat.completion",
  "created": 1700000000,
  "model": "model-name",
  "system_fingerprint": "agave-v0.16.1",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "..."},
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 10, "completion_tokens": 50, "total_tokens": 60}
}
```

`finish_reason` is `"stop"` (natural stop or stop sequence), `"length"` (max_tokens reached), or `"tool_calls"` (model invoked a tool, see [Tool Calling](#tool-calling)).

For thinking models, any `<think>...</think>` section is split out of the response and returned as a separate `reasoning_content` field on the message (`"message": {"role": "assistant", "reasoning_content": "...", "content": "..."}`); the field is omitted when the model produced no reasoning.

### POST /v1/completions

Text completions (non-chat).

```bash
curl http://localhost:49453/v1/completions -d '{
  "prompt": "The capital of France is",
  "max_tokens": 20
}'
```

Same sampling parameters as chat completions. Prompt is raw text (no chat template).
`prompt` must be a string; an array or object returns `400` (`code: invalid_value`).
`n` is accepted for compatibility; only `n=1` is supported, and `n > 1` returns
`400` (`code: n_not_supported`).

**Response:**
```json
{
  "id": "cmpl-12345",
  "object": "text_completion",
  "created": 1700000000,
  "model": "model-name",
  "system_fingerprint": "agave-v0.16.1",
  "choices": [{"text": "Paris.", "index": 0, "finish_reason": "stop"}],
  "usage": {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9}
}
```

### POST /v1/responses

OpenAI Responses API format.

```bash
curl http://localhost:49453/v1/responses -d '{
  "input": "Explain quantum computing",
  "max_output_tokens": 200
}'
```

Same sampling parameters as chat completions. Token limit accepts OpenAI
`max_output_tokens`, then `max_tokens`, then `max_completion_tokens`. `input`
must be a string; an array or object returns `400` (`code: invalid_value`).
`n` is accepted for compatibility; only `n=1` is supported, and `n > 1` returns
`400` (`code: n_not_supported`).

**Response:**
```json
{
  "id": "resp-12345",
  "object": "response",
  "created_at": 1700000000,
  "status": "completed",
  "model": "model-name",
  "stop_reason": "stop",
  "output": [{"type": "message", "id": "msg_0", "status": "completed", "role": "assistant",
    "content": [{"type": "output_text", "text": "..."}]}],
  "usage": {"input_tokens": 5, "output_tokens": 50, "total_tokens": 55}
}
```

`stop_reason` is `"stop"` (natural stop) or `"max_tokens"` (limit reached).

### POST /v1/messages

Anthropic Messages API format.

```bash
curl http://localhost:49453/v1/messages -d '{
  "system": "You are a helpful assistant.",
  "messages": [{"role": "user", "content": "Hello"}],
  "max_tokens": 100
}'
```

**Request fields:**

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| messages | array | required | `[{"role": "user/assistant", "content": "..."}]`; `content` may also be an array of content parts, and a `tool_result` part becomes a tool turn (capped at 16 KiB of text) |
| system | string or array | null | System prompt (separate from messages, per Anthropic format); an array of `{"type": "text"}` blocks is joined in order |
| max_tokens | int | 512 | Maximum tokens to generate, capped at 4096 |
| stop_sequences | array | null | Stop sequence(s) |
| stream | bool | false | Server-Sent Events streaming |
| tools | array | null | Flat Anthropic format: `[{"name", "description", "input_schema"}]` |
| tool_choice | string | auto | `auto`, `any`/`tool` (must call a tool), or `none` |

All sampling parameters from `/v1/chat/completions` (temperature, top_k, top_p, min_p, penalties, seed, etc.) are also accepted, including its `n` handling: `n` above 1 returns `400` (`code: n_not_supported`). Errors on this route use the Anthropic envelope, which has no `code` field; the status line and `error.type` carry the same meaning as elsewhere.

**Response:**
```json
{
  "id": "msg_12345",
  "type": "message",
  "role": "assistant",
  "content": [{"type": "text", "text": "..."}],
  "model": "model-name",
  "stop_reason": "end_turn",
  "stop_sequence": null,
  "usage": {"input_tokens": 10, "output_tokens": 50}
}
```

`stop_reason` is `"end_turn"` (natural stop), `"max_tokens"` (limit reached), or `"tool_use"` (the model emitted `<tool_call>` output; each parsed call becomes a `tool_use` content block). Streaming with tools emits one content block per tool call (`input_json_delta` carries the arguments); unparseable tool-call payloads degrade to plain text output.

### POST /v1/chat

Built-in web UI chat endpoint (form-encoded). Used by the web interface at `/` when the server is running. Accepts `message`, `max_tokens`, `temperature`, `top_k`, `top_p`, `stream`, `system`, and `image` fields. Successful responses are HTML fragments for the web UI. Validation failures (missing `message`, oversize message, failed image decode, image on a non-vision model) return the same JSON error envelope as `/v1/chat/completions` (`400`, `code` such as `missing_required_parameter`, `message_too_long`, `image_decode_failed`, `vision_not_supported`).

This route appends the user turn to the conversation and persists it, so it honors `X-Request-Id` as an idempotency key. See [Idempotency](#idempotency) below.

A tokenizer failure while preparing the turn rolls the user message back and
answers `500` (`type: server_error`), so the request never ends without a
response.

A non-streaming generation that fails after the turn was persisted (a forward error, an
enqueue error, a grammar failure) answers `500` rather than `200`, and the key
records that `500`. The turn is already stored, so the claim cannot be released:
a retry would append the user turn a second time. Collapsing the retry onto the
recorded `500` is what keeps it from doing either that or replaying a success
the first attempt never produced.

### POST /v1/chat/regenerate

Regenerate the last assistant response in the active conversation. Rolls back the last assistant message, resets the KV cache, and generates a new response. Supports streaming via `stream=1`.

```bash
curl -X POST http://localhost:49453/v1/chat/regenerate -d 'stream=1&max_tokens=200'
```

Uses form-encoded body. Accepts `max_tokens`, `temperature`, `top_k`, `top_p`, `stream`, and `system` fields. Always operates on the currently active conversation. Every call rolls back one assistant message, so it honors `X-Request-Id` as an idempotency key: see [Idempotency](#idempotency) below. A tokenizer failure puts the popped assistant message back and answers `500` (`type: server_error`).

A non-streaming generation that fails after the assistant message was popped answers `500`
rather than `200`, and the key records that `500`. The popped message is already
replaced in the conversation, so the claim cannot be released: a retry would
roll back a second reply. Collapsing the retry onto the recorded `500` is what
keeps it from doing either that or replaying a false success.

### GET|POST /v1/conversations

Manage conversations.

**GET**, List active conversations:

```bash
curl http://localhost:49453/v1/conversations
# [{"id":1,"title":"Chat 1","active":true,"count":4}]
```

**POST**, Create, select, or delete conversations via form-encoded `action` field.
`action` defaults to `new` when absent, so a POST with no body creates a
conversation; any other unrecognised value returns `400`
(`code: unknown_conversation_action`).

```bash
# Create a new conversation
curl -X POST http://localhost:49453/v1/conversations -d 'action=new'
# {"ok":true,"id":2}

# Select a conversation (returns its messages)
curl -X POST http://localhost:49453/v1/conversations -d 'action=select&id=1'
# {"messages":[{"role":"user","content":"Hello"},{"role":"assistant","content":"Hi!"}]}

# Delete a conversation
curl -X POST http://localhost:49453/v1/conversations -d 'action=delete&id=1'
# {"ok":true,"cleared":false}
```

Select and delete require a positive integer `id`. Missing `id` returns `400`
(`code: missing_required_parameter`); `id=0` or a non-numeric value returns
`400` (`code: invalid_value`) unless noted for delete below. Unknown `id`
returns `404` (`code: conversation_not_found`). For `delete` only, an absent
id below the next allocatable id is answered `{"ok":true,"cleared":false}`:
ids are issued monotonically and never reused, so such an id was deleted, and
a retry after a lost response converges on the first success. `cleared`
reports whether the reply to be shown belonged to the deleted conversation;
on this already-gone path it is always `false`.

A stored tool turn also carries `tool_call_id`, the same field the store writes
to disk, so a client that posts a selected conversation back keeps the pairing
between a tool result and the assistant tool call it answers.

`action=new` allocates an id and persists a row, so it honors `X-Request-Id` as
an idempotency key. `select` does not: it converges on the same id. `delete`
honors it too, and also converges without a key: an absent id below the next
allocatable id was deleted, so its retry answers the same success. See
[Idempotency](#idempotency) below.

Limits: maximum 100 concurrent conversations, 1000 messages per conversation.
Titles are opaque (`Chat {id}`), never derived from user message content. The
OpenAI `user` request field is ignored (often an email or username). Message
text is zeroed in RAM on delete/clear.

**Durability:** the web-UI conversation list is written to
`$XDG_CACHE_HOME/agave/conversations.json` when `XDG_CACHE_HOME` is absolute
(fallback `~/Library/Caches/agave/conversations.json` on macOS, `~/.cache/agave/conversations.json` elsewhere;
override with `--conv-store PATH`, disable with `--no-conv-store`). Saves use a sibling
`.tmp.<pid>` file (`.<counter>` under `--sim-clock-ms`), `fsync`, and rename, so
a crash cannot truncate the live file and a second server on the same path
cannot truncate this one's write. On startup the server loads that file;
a corrupt file is renamed to `{path}.corrupt` and the server starts empty
rather than overwriting the only copy; a file written in a newer envelope
version is left alone and persistence stays off for the run. Instance restart
RPO is the last
completed mutation (create/select/delete, user message, assistant reply, clear).
KV cache and prefix cache are not in this file: after restore, the next request
re-prefills. Docker Compose mounts `/home/agave/.cache` on a named volume
(`agave-cache`, or `AGAVE_CACHE_DIR`) so container replace does not drop the
store. `docker compose down -v` deletes that volume.

### POST /v1/embeddings

Not implemented. Returns `501` (`code: not_implemented`). Experimental stub:
not part of the supported HTTP contract until a changelog entry ships a real
implementation.

### POST /v1/systemone

Answer typed decision questions about a state. Nothing is generated: each
question is one prefill, and the answer is the softmax over the question's
label tokens in the first position's logits. `usage.output_tokens` is
therefore always `0`.

```bash
POST /v1/systemone
{
  "state": "the printer is on fire and the demo is in ten minutes",
  "questions": {
    "urgent": {"type": "noul", "instructions": "Is this urgent?"},
    "tier":   {"type": "choice", "instructions": "Pick a tier.",
               "criteria": {"low": "can wait", "high": "page someone"}},
    "mood":   {"type": "score", "criteria": ["calm", "mildly annoyed", "angry"]}
  }
}
```

```json
{
  "answers": {
    "urgent": {"type": "noul", "noul": 0.990000},
    "tier": {"type": "choice", "choice": "high", "confidence": 0.880000,
             "probabilities": {"low": 0.120000, "high": 0.880000}},
    "mood": {"type": "score", "score": 0.950000, "confidence": 0.910000,
             "legend": {"0": "calm", "1": "mildly annoyed", "2": "angry"},
             "probabilities": {"0": 0.070000, "1": 0.910000, "2": 0.020000}}
  },
  "model": "qwen3.5-0.8b",
  "usage": {"input_tokens": 391, "output_tokens": 0}
}
```

`state` is a string, object or array; an object or array is passed to the
model as raw JSON rather than flattened. `questions` is keyed by caller-chosen
names, and each key comes back as a key in `answers`.

| Type | `criteria` | Answer |
|------|-----------|--------|
| `noul` | none | `noul`: probability the answer is yes |
| `choice` | object mapping value to description, 2 to 26 entries | `choice`, `confidence`, `probabilities` per value |
| `score` | array of levels, lowest first, 2 to 10 entries. An element is a string or `{"label": ..., "description": ...}` | `score` (probability-weighted mean of the level indices), `confidence`, `legend`, `probabilities` per index |

A `score` lands between levels: a model split evenly between level 0 and
level 1 scores `0.5`, not `0` or `1`.

Limits are 1 to 64 questions, 2 to 26 choices and 2 to 10 score levels; past
any of them the request is `400` (`code: invalid_value`). So is an unknown
`type`, a repeated choice value, a `state` and question that overflow the 32
KiB prompt buffer, and a label the model's tokenizer does not render as a
single token.

Labels are `yes`/`no` for `noul`, `A`, `B`, `C`, … in request order for
`choice`, and `0`, `1`, `2`, … for `score`. Probabilities are normalised over
those labels alone, not the vocabulary, so a confidence does not move with how
talkative the model is.

Each question is a separate read that resets the KV cache, so a
`/v1/systemone` call invalidates any cached prompt prefix. There is no
streaming.

### POST /v1/tokenize

Count tokens for a text string or messages array. Accepts `text`, `content`, or `messages` (applies the model's chat template before counting). A non-string `text` or `content` returns `400` (`code: invalid_value`); when none of the three is present, `400` (`code: missing_required_parameter`).

```bash
curl http://localhost:49453/v1/tokenize -d '{"text": "Hello world"}'
# {"count": 2, "model": "model-name"}

curl http://localhost:49453/v1/tokenize -d '{"messages": [{"role": "user", "content": "Hello"}]}'
# {"count": 8, "model": "model-name"}
```

### POST /v1/detokenize

Convert token IDs back to text. `tokens` must be an array of non-negative
integers of at most 4096 entries; a missing or empty array returns `400`
(`code: missing_required_parameter`), and a non-array value, a non-integer
element, or an oversized array returns `400` (`code: invalid_value`). A
malformed array is rejected whole rather than decoded up to the bad element.

```bash
curl http://localhost:49453/v1/detokenize -d '{"tokens": [9906, 1917]}'
# {"text": "Hello world", "model": "model-name"}
```

### GET /v1/models

List available models.

```bash
curl http://localhost:49453/v1/models
```

**Response:**
```json
{"object":"list","data":[{"id":"model-name","object":"model","created":1700000000,"owned_by":"agave",
  "backend":"metal","kv_seq_len":0,"ctx_size":4096,"n_layers":64,"n_embd":4096,
  "vocab_size":248320,"vision":false,"mtp_depth":0}]}
```

Additional fields beyond OpenAI spec: `backend` (compute backend), `kv_seq_len` (current KV cache position), `ctx_size` (max context), `n_layers`/`n_embd`/`vocab_size` (model dimensions), `vision` (multimodal support), `mtp_depth` (MTP prediction depth, 0=none).

### GET /health

Liveness probe (no auth required). Returns HTTP 200 for `"ok"` and `"degraded"` states, HTTP 503 only when `"shutting_down"`. Use `/ready` instead if your load balancer should stop routing traffic on degraded state.

Returns status, uptime, active connections, KV cache utilization, and request counters. Status is `"ok"`, `"degraded"` (KV pressure or high error rate), or `"shutting_down"`. `uptime_s` is elapsed process time from a monotonic clock, not a wall-clock difference, so an NTP step cannot zero or inflate it. When `--api-key` is configured and no valid auth header is provided, returns only `{"status":"...", "reason":"..."}` (no model/version/backend details) to prevent fingerprinting.

The `sleeping` field is `true` when the server has been idle longer than `--sleep-after`; it auto-clears on the next request.

```json
{"status":"ok","reason":"none","version":"0.16.1","model":"model-name","backend":"metal",
 "uptime_s":120,"active_connections":1,"requests_total":5,"requests_completed":5,
 "requests_failed":0,"requests_cancelled":0,"queue_depth":0,
 "kv_cache_used":100,"kv_cache_total":8192,"kv_seq_len":42,"ctx_size":4096,
 "scheduler_errors":0,"kv_demotions":0,"sleeping":false}
```

### GET /ready

Readiness probe (no auth required). Returns 200 with `"status":"ready"` when healthy. Returns 503 with `"status":"degraded"` (KV cache pressure or high error rate) or `"status":"shutting_down"` during shutdown.

When `--api-key` is configured and no valid auth header is provided, returns only `{"status":"..."}` (plus `reason` when degraded), matching the minimal `/health` behavior.

```json
{"status":"ready","queue_depth":0,"kv_cache_used":100,"kv_cache_total":8192}
```

The error-rate test counts server faults (`agave_requests_failed_total`: 5xx and inference failures, with client 4xx tracked apart) over the requests that have settled **since the last healthy snapshot**, not since process start. `reason` is `"high_error_rate"` at 50% of at least 10 settled requests in that window, or `"kv_pressure"` at 90% KV cache occupancy. Because the window rebases on every healthy reading, an early burst of failures stops degrading the server once enough later requests have settled, and a fresh burst degrades it again.

Degraded response (503):
```json
{"status":"degraded","reason":"kv_pressure","queue_depth":0,"kv_cache_used":7500,"kv_cache_total":8192}
```

Shutdown response (503):
```json
{"status":"shutting_down","queue_depth":2,"kv_cache_used":100,"kv_cache_total":8192}
```

### GET /metrics

Prometheus-format metrics: request count, latency, throughput, TTFT, token counts.

`agave_up` is liveness (the process answered the scrape). `agave_ready` is 1 when `GET /ready` would return 200 and 0 when the server is degraded (KV pressure or high server-fault error rate) or shutting down.

Requires authentication when `--api-key` or `AGAVE_API_KEY` is set (returns 401 otherwise). No auth when neither is configured.

---

## Structured Output

Three ways to constrain output:

**1. JSON mode**, forces valid JSON object:
```bash
curl localhost:49453/v1/chat/completions -d '{
  "messages": [{"role": "user", "content": "Generate a user profile"}],
  "response_format": {"type": "json_object"}
}'
```

**2. JSON schema**, constrains to specific structure:
```bash
curl localhost:49453/v1/chat/completions -d '{
  "messages": [{"role": "user", "content": "User info for Alice"}],
  "json_schema": "{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"},\"age\":{\"type\":\"integer\"}}}"
}'
```

Or via OpenAI response_format:
```bash
curl localhost:49453/v1/chat/completions -d '{
  "messages": [{"role": "user", "content": "User info"}],
  "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "object", "properties": {"name": {"type": "string"}}}}}
}'
```

**3. GBNF grammar**, arbitrary format constraints:
```bash
curl localhost:49453/v1/chat/completions -d '{
  "messages": [{"role": "user", "content": "Is the sky blue?"}],
  "grammar": "root ::= \"yes\" | \"no\""
}'
```

### When constrained output is not produced

JSON mode stops generation at the first point where the braces balance. If the
model instead runs out of `max_tokens` with the object still open, or keeps
opening braces past the 64-level nesting cap, the response is returned with
`finish_reason: "length"` rather than `"stop"`. The body is still the partial
text the model produced: **a `json_object` response is not guaranteed to parse**.
Check `finish_reason` before decoding the content. JSON schema and GBNF
grammar are enforced during decoding, so a schema or grammar that compiles
cannot produce an incomplete document; use those when the caller parses the
answer.

A single turn also returns at most 32 tool calls. A model that keeps emitting
tool-call tags has the remainder dropped, and the count is logged server-side.

---

## Vision

Send images to multimodal models via base64 data URIs in the OpenAI content array format. Requires a model with vision support (Gemma 4, Qwen 3.5 vision) loaded with `--mmproj` or a model that includes a built-in vision encoder.

```bash
curl http://localhost:49453/v1/chat/completions -d '{
  "messages": [{
    "role": "user",
    "content": [
      {"type": "text", "text": "What is in this image?"},
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo..."}}
    ]
  }],
  "max_tokens": 200
}'
```

The `content` field can be either a string (text only) or an array of content parts. Text parts (`"type": "text"`) provide the prompt; image parts (`"type": "image_url"`) provide the image as a base64 data URI. Only one image per request is supported. The image is processed by the vision encoder (SigLIP-2 for Gemma 4, ViT for Qwen 3.5) and injected as visual tokens at the appropriate position in the prompt.

HTTP(S) image URLs are not fetched. A request that includes an `image_url` or Anthropic image `source` that is not a base64 data URI returns `400` (`code: image_decode_failed`). A request that includes an image when the loaded model has no vision encoder returns `400` (`code: vision_not_supported`) rather than dropping the image.

Supported image formats over HTTP: PNG only (JPEG is rejected; convert to PNG first). The CLI `--image` path also accepts PPM P6. Maximum resolution depends on the model (Gemma 4 E2B/E4B: 224×224, Gemma 4 26B: 768×768, Qwen 3.5 vision: model metadata / native).

---

## Tool Calling

OpenAI-compatible function/tool calling. Tools are injected into the system prompt; the model decides when to call them. Parsed `<tool_call>` payloads whose `name` is not in the request `tools` list or the process-level registry are dropped (the response falls back to plain text if nothing remains). `arguments` is held to the API contract that it is a JSON object: a payload the model truncated mid-object, or one whose `arguments` is a bare scalar, emits `{}` and logs a warning rather than a half-written string a client cannot parse. A JSON string that decodes to an object is unwrapped. Tool-result messages are capped at 16 KiB and chat-template control tokens in user, assistant, and tool content are stripped so they cannot close a role turn. Assistant turns are stripped because they hold earlier model output, which an injection can steer the model into emitting role markers.

**Request with tools:**
```bash
curl http://localhost:49453/v1/chat/completions -d '{
  "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
  "tools": [{
    "type": "function",
    "function": {
      "name": "get_weather",
      "description": "Get current weather for a city",
      "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    }
  }],
  "max_tokens": 200
}'
```

**Tool call response:**
```json
{
  "choices": [{
    "message": {
      "role": "assistant",
      "content": null,
      "tool_calls": [{
        "id": "call_123_0",
        "type": "function",
        "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
      }]
    },
    "finish_reason": "tool_calls"
  }]
}
```

**Sending tool results back:**
```bash
curl http://localhost:49453/v1/chat/completions -d '{
  "messages": [
    {"role": "user", "content": "What is the weather in Paris?"},
    {"role": "assistant", "content": null, "tool_calls": [{"id": "call_123_0", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]},
    {"role": "tool", "tool_call_id": "call_123_0", "content": "{\"temp\": 18, \"condition\": \"cloudy\"}"}
  ],
  "max_tokens": 200
}'
```

**tool_choice values:**

| Value | Behavior |
|-------|----------|
| `"auto"` (default) | Model decides whether to call tools |
| `"none"` | Tools stripped from prompt, no tool calls |
| `"required"` | Model instructed to call at least one tool |

Streaming with tools is supported, tool calls are emitted as delta chunks with `tool_calls` array, followed by `finish_reason: "tool_calls"`.

---

## Prompt Prefix Caching

Consecutive API requests that share a common token prefix automatically reuse the KV cache from the previous request. When a chat application sends the full conversation history with each request (the standard OpenAI API pattern), only the new messages are prefilled, the system prompt and earlier messages remain in cache.

This is automatic and transparent, no API changes needed. The server logs prefix cache hits:
```
Prefix cache hit: 1847/2103 tokens reused
```

Cache is invalidated when the prompt prefix changes (e.g., switching conversations or modifying the system prompt). Works with both streaming and non-streaming requests.

### Cross-Instance KV Cache Sharing

For deployments with multiple agave instances serving the same model, KV cache prefixes can be transferred between instances:

**Wire format** (not the disk `checkpoint.KVC` header): a 40-byte header, then
`layer₀_K | layer₀_V | layer₁_K | layer₁_V | …` as little-endian f32.
Per-layer K/V length is `n_tokens × kvd_layer × 4` bytes (`kvd` may differ across layers on dual-attention / MLA models).

| Offset | Size | Field |
|-------:|-----:|-------|
| 0 | 8 | magic `AGVKVPFX` |
| 8 | 4 | format version (currently `1`) |
| 12 | 4 | layer count |
| 16 | 4 | token count, must equal the `n_tokens` query parameter |
| 20 | 4 | KV width of layer 0 |
| 24 | 4 | reserved, zero |
| 28 | 8 | FNV-1a hash of the per-layer KV widths |
| 36 | 4 | first RoPE base the stored keys were rotated with |
| 40 | 4 | second RoPE base (architectures with one base repeat it) |

Import refuses a blob whose magic, version, layer count, layer-0 width, shape
hash or RoPE bases disagree with the loaded model. The body is untrusted, and
without those fields a prefix from a different architecture, cache geometry or
RoPE base restores cleanly and then decodes nonsense.

Stored keys carry the rotation of the positions they were exported from, and
no backend has a rope-delta kernel, so a prefix only restores at the offset it
was taken from. The header turns a mismatch into a rejection; it does not
repair one.

Only architectures that implement `exportKvPrefix` / `importKvPrefix` support this (currently Gemma 4). Export on any other architecture returns `501` (`code: not_implemented`); import returns `400` (`code: kv_import_failed`), which also covers a blob whose size, header or `n_tokens` does not match.
The blob does **not** include prompt token IDs, so a following OpenAI-style request with `reset` still re-prefills unless the server already holds matching prefix-cache IDs from a prior local generation.

**Export**, serialize `N` tokens of KV cache as a binary blob (`n_tokens` is a required query parameter):
```bash
GET /v1/kv_cache?n_tokens=512
→ 200 OK  Content-Type: application/octet-stream
   <binary KV data>
```

**Import**, restore KV cache from a blob (sets `kv_seq_len = N`, clears prefix-cache token IDs, sets `kv_valid`). Honors `X-Request-Id` as an idempotency key (see [Idempotency](#idempotency) below): import overwrites the live KV state, so a retry with the same key replays the recorded response instead of clobbering state advanced since the first import; a `400 kv_import_failed` releases the key so the retry can run. Use a fresh key per import:
```bash
POST /v1/kv_cache?n_tokens=512
Content-Type: application/octet-stream
<binary KV data>
→ 200 OK  {"imported":512}
```

**Under `--serve`'s scheduler** each request owns a KV sequence (one on most
architectures, several on Gemma 4) and prefills from position 0, so there is
no single live cache. Export and import each claim a sequence no running
request owns, and admission pauses until they release it:

- Export reads the most recently released sequence: the one a finished
  request, a grammar or JSON-mode generation, or an import left behind. While
  a running request holds that sequence, export waits for it to finish.
- Import restores into a free sequence (waiting while every sequence is busy)
  and leaves it as the most recently released one, so a following export
  returns the imported prefix until a request reuses that sequence.
- No request generates from imported KV: scheduled requests and grammar or
  JSON-mode generations all re-prefill their prompt from position 0, so the
  `kv_valid` an import sets has no effect while the scheduler runs. Import is
  a staging area for a later export, not a warm start.

Missing `n_tokens` returns `400` (`code: missing_required_parameter`). Present
but non-positive or non-numeric `n_tokens` returns `400` (`code: invalid_value`).
Exporting more tokens than the cache (under the scheduler, the sequence export
reads) currently holds (`n_tokens` > current
`kv_seq_len`) also returns `400` (`code: invalid_value`).

`/v1/kv_cache` and `/v1/kv_cache/info` require authentication if `--api-key` or
`AGAVE_API_KEY` is configured. Use case: compute system-prompt KV on one instance,
distribute to a fleet for warm-start generation without redundant prefill.
Warm-start that skips prefill on the API path needs matching prompt token IDs in
the blob (not yet in the wire format); today import is coherent for chat
continuation / `kv_valid` and for orchestrators that manage prefill themselves.

**Metadata**, lightweight KV state query for external orchestrators (`GET` only; not shadowed by `/v1/kv_cache`):
```bash
GET /v1/kv_cache/info
→ 200 OK
{
  "seq_len": 42,
  "cached_prefix_len": 42,
  "prefix_hash": "a3f1b29c7d8e4f50",
  "kv_used": 100,
  "kv_total": 8192
}
```

`prefix_hash` is the FNV-1a hash of the cached prefix token IDs, use it for fast remote matching to route requests to the most cache-warm instance without full KV export.

---

## Thinking Budget

For reasoning models (DeepSeek R1, QwQ, Gemma 4 thinking variants), limit the number of thinking tokens:

```bash
# Anthropic API format
curl http://localhost:49453/v1/chat/completions -d '{
  "messages": [{"role": "user", "content": "Solve this step by step: ..."}],
  "thinking": {"type": "enabled", "budget_tokens": 2000},
  "max_tokens": 4000
}'

# Flat field format (also accepted)
{
  "thinking_budget_tokens": 2000,
  "max_tokens": 4000
}
```

When the model generates more than `budget_tokens` tokens inside `<think>...</think>`, it is nudged out of the thinking phase by applying a strong positive logit bias to the `</think>` token. This caps reasoning time without hard-stopping mid-thought.

---

## Streaming

Set `"stream": true` for Server-Sent Events:

```bash
curl -N http://localhost:49453/v1/chat/completions -d '{
  "messages": [{"role": "user", "content": "Hello"}],
  "stream": true,
  "max_tokens": 100
}'
```

**Chat completions** (`/v1/chat/completions`): `data: {"choices": [{"delta": {"content": "..."}}]}`.
**Text completions** (`/v1/completions`): `data: {"choices": [{"text": "...", "index": 0, "finish_reason": null}]}`.
Final event: `data: [DONE]`. Usage chunk sent before `[DONE]`.

**Anthropic endpoint** (`/v1/messages`): SSE events: `message_start` → `content_block_start` → `content_block_delta`* → `content_block_stop` → `message_delta` → `message_stop`.

**Responses endpoint** (`/v1/responses`): SSE events: `response.created` → `response.output_item.added` → `response.content_part.added` → `response.output_text.delta`* → `response.output_text.done` → `response.content_part.done` → `response.output_item.done` → `response.completed`.

---

## Error Responses

All endpoints return JSON error bodies on failure.

**OpenAI format** (all endpoints except `/v1/messages`):
```json
{"error": {"message": "Missing or empty messages array", "type": "invalid_request_error", "param": "messages", "code": "missing_required_parameter"}}
```

`param` names the offending field or query key when known; otherwise `null`.
`code` is a stable machine-readable string when known (for example `missing_required_parameter`, `n_not_supported`, `invalid_api_key`, `method_not_allowed`, `unknown_endpoint`, `conversation_not_found`, `request_too_large`, `malformed_request`, `invalid_value`, `rate_limit_exceeded`, `duplicate_request`, `not_implemented`, `cross_origin_forbidden`, `host_forbidden`, `message_too_long`, `image_decode_failed`, `vision_not_supported`, `kv_import_failed`, `unknown_conversation_action`, `no_active_conversation`, `no_user_message`, `conversation_limit_reached`, `conversation_message_limit`, `server_overloaded`); otherwise `null`.

Failures raised before routing (malformed request, oversized body, rejected
Host, cross-origin request, failed auth) use the envelope of the route the
request addressed, so a `/v1/messages` client never receives an OpenAI-shaped
error for a 400, 401, 403, or 413.

**Anthropic format** (`/v1/messages` only):
```json
{"type": "error", "error": {"type": "invalid_request_error", "message": "Missing or empty messages array"}}
```

| Status | When |
|--------|------|
| `400 Bad Request` | Malformed JSON, missing required fields, invalid parameter values |
| `401 Unauthorized` | Missing or invalid `Authorization: Bearer <key>` or `X-API-Key` when `--api-key` is set. Checked before routing, so an unknown path answers `401` rather than `404` or `405` when the key is wrong; `/health`, `/ready` (reduced body), `/favicon.ico` and `/social-card.png` are exempt |
| `403 Forbidden` | Cross-origin request, or non-loopback `Host`, when no `--api-key` is configured |
| `404 Not Found` | Unknown endpoint, or conversation not found |
| `405 Method Not Allowed` | Known endpoint with wrong HTTP method (includes `Allow` header) |
| `409 Conflict` | Repeated `X-Request-Id` still in flight, or a replay whose response cannot be re-sent (see [Idempotency](#idempotency)) |
| `413 Payload Too Large` | Request body exceeds 1 MB server limit |
| `429 Too Many Requests` | Token-bucket rate limiting via `--rate-limit-rpm` / `--rate-limit-tpm` (includes `Retry-After`) |
| `500 Internal Server Error` | Model forward error or unexpected server failure |
| `501 Not Implemented` | Endpoint exists but is not yet implemented (e.g., `/v1/embeddings`) |
| `503 Service Unavailable` | Conversation limit reached, shutting down, connection capacity / spawn failure / request-buffer OOM (capacity responses include `Retry-After`), or degraded (`/ready` only, inference endpoints do not return 503 for degraded state) |

---

## Authentication

```bash
# Prefer AGAVE_API_KEY over --api-key (CLI args appear in process listings)
AGAVE_API_KEY=mysecret agave model.gguf --serve
curl -H "Authorization: Bearer mysecret" http://localhost:49453/v1/chat/completions -d '...'
```

Also accepts Anthropic-style `X-API-Key` header:
```bash
curl -H "X-API-Key: mysecret" http://localhost:49453/v1/messages -d '...'
```

Returns 401 if key missing or wrong. No auth required when neither `--api-key`
nor `AGAVE_API_KEY` is set. If both are set, `AGAVE_API_KEY` is used and the
CLI value is ignored.

---

## Idempotency

`POST /v1/chat`, `POST /v1/chat/regenerate`, `POST /v1/conversations` with
`action=new` or `action=delete`, `POST /v1/kv_cache` (KV prefix import), the destructive
chat commands `/clear` and `/reset`, and the stateless generation routes
`POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/responses`, and
`POST /v1/messages` change state or charge the rate limiter: a client that
retries after a lost response would otherwise append a second user turn,
roll back a second assistant message, create a second conversation,
re-import a prefix over state advanced since the first import, re-clear
the conversation and burn another snapshot sidecar copy, or generate (and
rate-limit charge) a second time. Those routes
accept the sanitized `X-Request-Id` header (up to 64 characters of
`A-Za-z0-9-_.`) as an idempotency key: one key per logical operation,
reused across retries.

| Situation | Result |
|-----------|--------|
| First request with a key | Runs normally, response recorded under the key |
| Same key while the first is still running | `409`, `code` `duplicate_request` |
| Same key within the replay window, non-streaming | Original response re-sent, `Idempotent-Replay: true` |
| Same key, first non-streaming attempt stored a failed generation | Replayed with the recorded `500`, `Idempotent-Replay: true` (the turn is already stored, so the retry must not re-run or re-append) |
| Same key within the replay window, `stream=1` | `409`, `code` `duplicate_request` (streamed bytes are not buffered) |
| Same key after the replay window | Runs again as a new operation |
| No `X-Request-Id` header | Runs normally, nothing is recorded |

The ledger keeps the 64 most recent keys and holds a replayed response for one
hour, so storage is bounded and an abandoned request cannot block its own
retries. Claims are also scoped to the principal that presented the key: on a
server with `--api-key` configured, the scope is a digest of the credential
the request presented (only a credential that matched the configured key
counts), so the same `X-Request-Id` from a different credential runs as its
own operation instead of replaying or suppressing the first. With no
`--api-key`, or with no credential presented, all callers share the anonymous
scope. A key that collides with an unrelated operation by the same caller is
still the caller's responsibility: generate one per logical request, not per
attempt.

A full ledger reclaims the oldest completed key, never one still running:
freeing a live claim would let its owner's retry run the same mutation a second
time while the first is in flight. With all 64 keys in flight the next request
runs without a claim, and the server logs `replay ledger full`; that request
loses its own retry protection until a slot frees, so a retry of it is not
deduplicated. Keep concurrent mutating requests under 64 rather than relying on
the key alone.

The bundled chat UI mints a key per send, per regenerate, and per new chat
(`newRequestId` in `src/web/chat/api.ts`). A failed turn keeps its key, and
Retry reuses it (`failedRequestId` in `src/web/chat/hooks.ts`), so a retry
after the server persisted the turn collapses onto the recorded failure
instead of appending a second turn or popping a second reply.

`POST /v1/kv_cache` (KV prefix import) and the destructive chat commands
`/clear` and `/reset` also honor `X-Request-Id`: import overwrites the live
KV state, and `/clear`/`/reset` wipe the KV cache and the conversation's
messages, so a retry after a lost response would otherwise clobber state
advanced since the first run or burn another snapshot sidecar copy. Both run
through the ledger like the turn they finalize: a retry while in flight is
`409 duplicate_request`, a retry within the replay window replays the
recorded response. A failed import (`400 kv_import_failed`) releases the key
so the retry can run. The read-only chat commands `/model` and `/help` stay
outside the ledger.

The generation routes record a streamed attempt with an empty body, so a
keyed retry of a stream is `409 duplicate_request` rather than a second
(streamed) generation; a key whose pre-generation validation failed
(400/429/500 before any token ran) is released, so a corrected retry with
the same key runs as new. Every other route is stateless or naturally
idempotent: `select` converges on the same id. A retry of it repeats no
side effect.

---

## Response Headers
All responses include these headers:

| Header | Description |
|--------|-------------|
| `X-Request-Id` | Server monotonic request counter for log correlation (matches `req=N` in handler and scheduler logs). Inbound `X-Request-Id` is not reused as this value; a sanitized copy is logged as `xid=` so proxy/client IDs still grep. |
| `X-Content-Type-Options` | `nosniff` |
| `X-Frame-Options` | `DENY` |
| `Referrer-Policy` | `no-referrer` |
| `Permissions-Policy` | Disables geolocation, microphone, camera, accelerometer, gyroscope |
| `Content-Security-Policy` | Restrictive CSP: `default-src 'none'`, inline scripts and styles, plus scripts from `cdn.jsdelivr.net` for the web UI's markdown and highlighting libraries |
| `Cache-Control` | `no-store` on API, SSE, and error responses. `GET /` (chat UI) uses `private, no-cache` plus `ETag` / `Vary: Accept-Encoding`. |
| `Connection` | `close` on every response, SSE included. Each connection serves one request; open a new one per request. |

Rate-limited responses (429) and connection-capacity responses (503 with
`code` `server_overloaded`) include `Retry-After` with seconds until the next
request is allowed.

When no `--api-key` is configured, the server rejects (403) requests whose `Host` is not loopback (`localhost`, `127.0.0.0/8`, `::1`) so a public name that DNS-rebinds to the process cannot drive the API. Cross-origin browser requests (mismatched `Origin` vs `Host`) are also rejected to prevent CSRF against a local `--serve`, as are requests carrying `Sec-Fetch-Site: cross-site`. The `Sec-Fetch-Site` check covers the requests `Origin` cannot see: a cross-site HTML form POST omits `Origin` in some browsers and a cross-site form GET never sends one, so `Origin` alone would let a hostile page drive the mutating routes. Clients that send neither header (curl, SDKs, health probes) are unaffected. Same-origin use of the embedded UI on `http://127.0.0.1` or `http://localhost` is unchanged. CORS `Access-Control-Allow-Origin` is not emitted; use a reverse proxy if a separate web origin must call the API.
