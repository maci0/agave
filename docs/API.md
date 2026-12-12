# Agave HTTP API Reference

**Tutorial:** [Server / HTTP API](tutorial/23-server-http-api.md)

Product version **0.19.0** (0.x SemVer: breaking HTTP/CLI changes may land without a major bump; see [CHANGELOG](../CHANGELOG.md) and [Versioning & Releases](CONTRIBUTING.md#versioning--releases)). Reported in `system_fingerprint` and `/health` `version`.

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

Cross-origin browser calls without an API key return `403` (`cross_origin_forbidden`). `/v1/embeddings` returns `501` (not a stability promise; see [Versioning & Releases](CONTRIBUTING.md#versioning--releases)).

---

## Environment Variables

| Variable | Description |
|----------|-------------|
| `AGAVE_API_KEY` | API key for auth (preferred over `--api-key` to avoid process-list exposure). Blank/unset does not override `--api-key`. |
| `AGAVE_HOST` | Bind address (default: `127.0.0.1`). `--host` wins when both are set. |
| `AGAVE_PORT` | Listen port (default: `49453`). `--port` wins when both are set. |
| `HF_TOKEN` | Hugging Face token for private downloads (`agave pull`). |
| `HF_ENDPOINT` | Hugging Face API base URL for `agave pull` (default `https://huggingface.co`; for mirrors or air-gapped gateways). Must start with `http://` or `https://`; trailing `/` trimmed. |
| `HF_HOME` | Hugging Face cache directory (default: `<cache>/huggingface`; see `XDG_CACHE_HOME`/`HOME`). Absolute only; relative values fail startup. |
| `GITHUB_TOKEN` | GitHub token for `agave update` rate limits; runs unauthenticated if unset. |
| `XDG_CACHE_HOME` | Base cache dir when `HF_HOME` unset (absolute only; relative ignored). Also locates conversation store (`$XDG_CACHE_HOME/agave/conversations.json`) and extracted video frames. |
| `HOME` | Fallback base dir when `XDG_CACHE_HOME` unset/relative (`$HOME/.cache` on Linux, `$HOME/Library/Caches` on macOS). `USERPROFILE` is fallback when `HOME` unset (Windows-hosted shell). |
| `TMPDIR` | Base dir for extracted video frames; overrides `XDG_CACHE_HOME` and `HOME` (absolute only; relative ignored). |
| `AGAVE_VISION_DEBUG` | Set `1` to dump vision encoder intermediate buffers (`0` disables; other values warn and stay off). |
| `AGAVE_DF2_DEBUG` | Set `1` to dump DFlash2 speculation-round traces (`0` disables; other values warn and stay off). |
| `TERM` | `dumb` disables color and decorations; other values use auto (color on TTY). |
| `NO_COLOR` | Disable color ([no-color.org](https://no-color.org)). Blank (`NO_COLOR=`) keeps auto behavior. |

Missing, empty, and whitespace-only values resolve identically as unset (so a sourced `.env.example` with blank values behaves as unset) via two trimming accessors:

- `config.getenv` (`src/config.zig`): reads the environment directly for `pull` (`HF_TOKEN`, `HF_HOME`, `HF_ENDPOINT`), `update` (`GITHUB_TOKEN`), conversation store, Vulkan pipeline cache, and video-frame temp root.
- `config.nonemptyEnv` (`src/main.zig`): trims the startup environment map for all `AGAVE_*` vars and `TERM`/`NO_COLOR` (via `termIsDumbValue` / `noColorValue` in `src/display.zig`).

### Docker Compose variables

Substituted by `docker-compose.yml`; except `AGAVE_PORT`, not read by or forwarded into `agave`.

| Variable | Description |
|----------|-------------|
| `AGAVE_HOST_BIND` | Published host address for container port (default `127.0.0.1`, loopback only) |
| `AGAVE_MODEL` | Model path inside container (default `/models/model.gguf`) |
| `AGAVE_MODELS_DIR` | Host dir mounted read-only at `/models` (default `./models`) |
| `AGAVE_CACHE_DIR` | Host path or named volume backing `/home/agave/.cache` (default volume `agave-cache`) |
| `AGAVE_BACKUP_DIR_HOST` | Host dir mounted at `/backups` for the `backup` compose profile (default `./backups`); refuses same filesystem as store unless `AGAVE_ALLOW_SAME_FS=1`. Container `AGAVE_BACKUP_DIR=/backups` is set by compose. |

---

## Endpoints

### GET /

Serves the built-in web chat UI (single-page HTML; calls `POST /v1/chat` for streaming HTML responses). Requires auth when `--api-key` is set.

Gzip-compressed when `Accept-Encoding` includes `gzip` (`Vary: Accept-Encoding`). Uses a content-hash `ETag` (`-gzip` suffix when encoded; matching `If-None-Match` returns `304`) and `Cache-Control: private, no-cache` for upgrade revalidation. API JSON responses send `Cache-Control: no-store`.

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
| messages | array | required | `[{"role": "user/system/assistant", "content": "..."}]`; `content` is a string or content-part array (see [Vision](#vision)) |
| max_tokens | int | 512 | Max generated tokens, capped at 4096 (alias: `max_completion_tokens`) |
| temperature | float | 0 | 0 = greedy, >0 = sampling |
| top_k | int | 0 | Top-k filtering, 0 = disabled |
| top_p | float | 1.0 | Nucleus sampling threshold |
| min_p | float | 0 | Min-p sampling: keep tokens with prob >= min_p * max_prob [0, 1] |
| frequency_penalty | float | 0 | Penalize by token frequency in output [-2, 2] |
| presence_penalty | float | 0 | Penalize tokens that appeared at all [-2, 2] |
| repetition_penalty | float | 1.0 | Multiplicative penalty for repeated tokens (>1 = penalize) |
| seed | int | random | PRNG seed for reproducibility. If omitted, drawn from OS entropy (or pinned `--sim-clock-ms`) and logged as `req=N seed=S (auto; pass seed to reproduce)` |
| stop | string/array | null | Stop sequence(s): `"stop": "\n"` or `"stop": ["\n", "END"]` |
| xtc_probability | float | 0 | XTC sampling: probability of excluding top tokens [0, 1] |
| xtc_threshold | float | 0.1 | XTC sampling: probability threshold for exclusion [0, 1] |
| dry_multiplier | float | 0 | DRY sampling: penalty multiplier for repeated n-grams (0=disabled) |
| dry_allowed_length | int | 2 | DRY sampling: minimum n-gram length to penalize |
| mirostat | int | 0 | Mirostat sampling mode: 0=disabled, 2=Mirostat 2.0 |
| mirostat_tau | float | 5.0 | Mirostat target entropy (surprise) |
| mirostat_eta | float | 0.1 | Mirostat learning rate |
| logit_bias | object | null | Token ID → bias mapping: `{"123": 5.0, "456": -2.0}` (max 16 entries) |
| logprobs | bool | false | Return output token log probabilities (streaming only) |
| top_logprobs | int | null | Top token logprobs per position, 0-20 (streaming only). Omitting returns only the sampled token's `logprob` with empty `top_logprobs`. Shorter than requested when fewer distinct candidates survive (e.g. `min_p`/XTC masking); read by length, not padding |
| n | int | 1 | Completions count (only n=1 supported; n>1 returns 400) |
| truncation_side | string | "right" | Side dropped when prompt exceeds context: `"right"` drops tail, `"left"` drops beginning (keeps recency) |
| user | string | null | Accepted for OpenAI compatibility and ignored (not logged; often PII) |
| stream | bool | false | Server-Sent Events streaming |
| stream_options | object | null | `{"include_usage": true/false}` to toggle streaming usage chunk (included by default) |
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
  "system_fingerprint": "agave-v0.19.0",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "..."},
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 10, "completion_tokens": 50, "total_tokens": 60}
}
```

`finish_reason`: `"stop"` (natural stop or stop sequence), `"length"` (`max_tokens` reached), or `"tool_calls"` (see [Tool Calling](#tool-calling)).

For thinking models, `<think>...</think>` splits into `reasoning_content` on the message (`"message": {"role": "assistant", "reasoning_content": "...", "content": "..."}`), omitted when empty.

### POST /v1/completions

Text completions (non-chat).

```bash
curl http://localhost:49453/v1/completions -d '{
  "prompt": "The capital of France is",
  "max_tokens": 20
}'
```

Same sampling parameters as chat completions. `prompt` is raw text (no chat template) and must be a string (array/object returns `400`, `code: invalid_value`). Only `n=1` is supported (`n > 1` returns `400`, `code: n_not_supported`).

**Response:**
```json
{
  "id": "cmpl-12345",
  "object": "text_completion",
  "created": 1700000000,
  "model": "model-name",
  "system_fingerprint": "agave-v0.19.0",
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

Same sampling parameters as chat completions. Token limit checks `max_output_tokens`, then `max_tokens`, then `max_completion_tokens`. `input` must be a string (array/object returns `400`, `code: invalid_value`). Only `n=1` is supported (`n > 1` returns `400`, `code: n_not_supported`).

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

`stop_reason`: `"stop"` (natural stop) or `"max_tokens"` (limit reached).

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
| messages | array | required | `[{"role": "user/assistant", "content": "..."}]`; `content` may be a content-part array (`tool_result` parts become tool turns, capped at 16 KiB of text) |
| system | string or array | null | System prompt (separate from `messages`); an array of `{"type": "text"}` blocks is joined in order |
| max_tokens | int | 512 | Max generated tokens, capped at 4096 |
| stop_sequences | array | null | Stop sequence(s) |
| stream | bool | false | Server-Sent Events streaming |
| tools | array | null | Flat Anthropic format: `[{"name", "description", "input_schema"}]` |
| tool_choice | string | auto | `auto`, `any`/`tool` (must call a tool), or `none` |

Accepts all `/v1/chat/completions` sampling parameters, including `n > 1` -> `400` (`code: n_not_supported`). Errors use the Anthropic envelope (no `code` field; HTTP status and `error.type` carry the equivalent meaning).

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

`stop_reason`: `"end_turn"` (natural stop), `"max_tokens"` (limit reached), or `"tool_use"` (parsed `<tool_call>` output becomes `tool_use` blocks). Streaming with tools emits one content block per call (`input_json_delta` carries arguments); unparseable tool calls degrade to plain text.

### POST /v1/chat

Form-encoded chat endpoint used by the web UI at `/`. Accepts `message`, `max_tokens`, `temperature`, `top_k`, `top_p`, `stream`, `system`, and `image`. Returns HTML fragments on success; validation errors (missing/oversize `message`, failed image decode, image on non-vision model) return the `/v1/chat/completions` JSON error envelope (`400`, e.g. `missing_required_parameter`, `message_too_long`, `image_decode_failed`, `vision_not_supported`).

Appends and persists the user turn, honoring `X-Request-Id` as an idempotency key (see [Idempotency](#idempotency)). A tokenizer failure rolls back the user message and returns `500` (`type: server_error`).

If non-streaming generation fails after persistence (forward, enqueue, or grammar error), the server returns and records `500` under the key without releasing the claim, so retries neither append a duplicate turn nor replay a false `200`.

### POST /v1/chat/regenerate

Regenerates the last assistant reply in the active conversation by rolling it back, resetting KV cache, and generating again. Form-encoded body accepts `max_tokens`, `temperature`, `top_k`, `top_p`, `stream` (`stream=1`), and `system`.

```bash
curl -X POST http://localhost:49453/v1/chat/regenerate -d 'stream=1&max_tokens=200'
```

Honors `X-Request-Id` as an idempotency key (see [Idempotency](#idempotency)). A tokenizer failure restores the popped message and returns `500` (`type: server_error`). If non-streaming generation fails after the pop, the server returns and records `500` under the key without releasing the claim, so retries neither pop a second reply nor replay a false success.

### GET|POST /v1/conversations

Manage conversations.

**GET**, List active conversations:

```bash
curl http://localhost:49453/v1/conversations
# [{"id":1,"title":"Chat 1","active":true,"count":4}]
```

**POST**: Create, select, or delete via form-encoded `action` (defaults to `new` when omitted; unrecognized values return `400`, `code: unknown_conversation_action`).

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

Select and delete require a positive integer `id`: missing returns `400` (`code: missing_required_parameter`); `id=0` or non-numeric returns `400` (`code: invalid_value`); unknown returns `404` (`code: conversation_not_found`). Exception for `delete`: an absent id below the next allocatable id (ids are monotonic and never reused) returns `{"ok":true,"cleared":false}` so retries after a lost response converge; `cleared` indicates whether the displayed reply belonged to the deleted conversation (`false` on already-gone ids).

Stored tool turns include `tool_call_id` (matching on-disk storage) so reposting a selected conversation preserves tool-call/result pairing.

`action=new` and `action=delete` honor `X-Request-Id` (see [Idempotency](#idempotency)); `delete` also converges without a key as above, and `select` is naturally idempotent.

Limits: 100 concurrent conversations, 1000 messages each. Titles are opaque (`Chat {id}`), never derived from message text. The OpenAI `user` field is ignored. Message text is zeroed in RAM on delete/clear.

**Durability:** Stored at `$XDG_CACHE_HOME/agave/conversations.json` when `XDG_CACHE_HOME` is absolute (fallback `~/Library/Caches/agave/conversations.json` on macOS, `~/.cache/agave/conversations.json` elsewhere; override `--conv-store PATH`, disable `--no-conv-store`). Atomic saves write sibling `.tmp.<pid>` (`.<counter>` under `--sim-clock-ms`), `fsync`, and rename, preventing crash truncation or concurrent-writer clobbering. On startup, a corrupt file is renamed `{path}.corrupt` and the server starts empty; a newer envelope version is left alone with persistence off for the run. Restart RPO is the last completed mutation (create/select/delete, user message, assistant reply, clear). KV and prefix caches are excluded and re-prefill after restore. Docker Compose mounts `/home/agave/.cache` on `agave-cache` (or `AGAVE_CACHE_DIR`) across container replacement; `docker compose down -v` deletes it.

### POST /v1/embeddings

Not implemented; returns `501` (`code: not_implemented`). Experimental stub outside the supported HTTP contract until a changelog entry ships a real implementation.

### POST /v1/systemone

Answers typed decision questions about a `state` via one prefill per question, taking softmax over each question's label tokens in the first position's logits (`usage.output_tokens` is always `0`). No streaming.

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

`state` is a string, object, or array (objects/arrays pass as raw JSON). `questions` keys map 1:1 to `answers` keys.

| Type | `criteria` | Answer |
|------|-----------|--------|
| `noul` | none | `noul`: yes probability |
| `choice` | object mapping value to description, 2 to 26 entries | `choice`, `confidence`, `probabilities` per value |
| `score` | array of levels (lowest first, 2 to 10 entries; string or `{"label": ..., "description": ...}`) | `score` (probability-weighted mean of level indices), `confidence`, `legend`, `probabilities` per index |

`score` is continuous across levels (an even 0/1 split scores `0.5`).

Limits: 1 to 64 questions, 2 to 26 choices, 2 to 10 score levels. Exceeding limits, unknown `type`, duplicate choice values, overflowing the 32 KiB prompt buffer, or a label not tokenizing to a single token all return `400` (`code: invalid_value`).

Labels: `yes`/`no` (`noul`), `A` through `Z` in request order (`choice`), `0` through `9` (`score`). Softmax normalizes over those labels only, independent of vocabulary verbosity. Each question resets the KV cache, invalidating any cached prompt prefix. Honors `X-Request-Id` as an idempotency key (see [Idempotency](#idempotency)), so a retry after a lost response replays the recorded answers instead of re-running every read.

### POST /v1/tokenize

Counts tokens for `text`, `content`, or `messages` (applies chat template). Non-string `text`/`content` returns `400` (`code: invalid_value`); omitting all three returns `400` (`code: missing_required_parameter`).

```bash
curl http://localhost:49453/v1/tokenize -d '{"text": "Hello world"}'
# {"count": 2, "model": "model-name"}

curl http://localhost:49453/v1/tokenize -d '{"messages": [{"role": "user", "content": "Hello"}]}'
# {"count": 8, "model": "model-name"}
```

### POST /v1/detokenize

Decodes token IDs to text. `tokens` must be an array of at most 4096 non-negative integers; missing/empty returns `400` (`code: missing_required_parameter`), while non-array, non-integer elements, or >4096 entries return `400` (`code: invalid_value`) and reject the whole array.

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

Extra fields beyond OpenAI spec: `backend`, `kv_seq_len` (current KV position), `ctx_size` (max context), `n_layers`/`n_embd`/`vocab_size` (model dimensions), `vision` (multimodal support), `mtp_depth` (MTP prediction depth, `0`=none).

### GET /health

Liveness probe (no auth). Returns `200` for `"ok"` and `"degraded"` (KV pressure or high error rate), `503` only for `"shutting_down"` (use `/ready` to stop routing on degraded). Reports status, monotonic `uptime_s` (immune to NTP steps), active connections, KV occupancy, request counters, and `sleeping` (`true` after `--sleep-after` idle, auto-clears on next request). When `--api-key` is configured without valid auth, returns only `{"status":"...", "reason":"..."}` to prevent fingerprinting.

```json
{"status":"ok","reason":"none","version":"0.19.0","model":"model-name","backend":"metal",
 "uptime_s":120,"active_connections":1,"requests_total":5,"requests_completed":5,
 "requests_failed":0,"requests_cancelled":0,"requests_replayed":0,"queue_depth":0,
 "kv_cache_used":100,"kv_cache_total":8192,"kv_seq_len":42,"ctx_size":4096,
 "scheduler_errors":0,"kv_demotions":0,"sleeping":false}
```

### GET /ready

Readiness probe (no auth). Returns `200` (`"status":"ready"`) when healthy, `503` when `"degraded"` (KV pressure or high error rate) or `"shutting_down"`. Without valid auth when `--api-key` is configured, returns only `{"status":"..."}` (plus `reason` when degraded).

```json
{"status":"ready","queue_depth":0,"kv_cache_used":100,"kv_cache_total":8192}
```

Degraded triggers: `reason: "kv_pressure"` at 90% KV cache occupancy, or `reason: "high_error_rate"` when server faults (`agave_requests_failed_total`: 5xx and inference failures; 4xx tracked apart) reach 50% of at least 10 requests settled **since the last healthy snapshot**. Rebasing on every healthy reading lets recovery clear old bursts and re-trigger on new ones.

Degraded response (503):
```json
{"status":"degraded","reason":"kv_pressure","queue_depth":0,"kv_cache_used":7500,"kv_cache_total":8192}
```

Shutdown response (503):
```json
{"status":"shutting_down","queue_depth":2,"kv_cache_used":100,"kv_cache_total":8192}
```

### GET /metrics

Prometheus metrics: request count, latency, throughput, TTFT, token counts. `agave_up` indicates liveness; `agave_ready` is `1` when `GET /ready` would return `200` and `0` when degraded (KV pressure or high server-fault error rate) or shutting down. Requires auth when `--api-key` or `AGAVE_API_KEY` is set (`401` otherwise).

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

JSON mode stops at the first balanced brace. If `max_tokens` is hit while open, or nesting exceeds 64 levels, it returns partial text with `finish_reason: "length"` instead of `"stop"`: **a `json_object` response is not guaranteed to parse**, so check `finish_reason` before decoding. JSON schema and GBNF grammar enforce constraints during decoding; use them when guaranteed valid output is required.

At most 32 tool calls are returned per turn; excess tool-call tags are dropped and the count is logged server-side.

---

## Vision

Send images to multimodal models (Gemma 4 via SigLIP-2, Qwen 3.5 vision via ViT, with `--mmproj` or built-in vision encoder) as base64 data URIs in the OpenAI `content` array (one image per request; `"type": "text"` for prompt, `"type": "image_url"` for image).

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

HTTP(S) URLs are not fetched: a non-data-URI `image_url` or Anthropic image `source` returns `400` (`code: image_decode_failed`). Sending an image to a non-vision model returns `400` (`code: vision_not_supported`).

HTTP accepts PNG only (JPEG rejected); CLI `--image` also accepts PPM P6. Max resolution is model-dependent (Gemma 4 E2B/E4B: 224×224; Gemma 4 26B: 768×768; Qwen 3.5 vision: model metadata / native).

---

## Tool Calling

OpenAI-compatible tool calling injects definitions into the system prompt. Parsed `<tool_call>` names absent from request `tools` and the process registry are dropped (falling back to plain text if none remain). `arguments` must be a JSON object: truncated payloads or bare scalars emit `{}` with a warning, and JSON strings encoding an object are unwrapped. Tool results are capped at 16 KiB. Chat-template control tokens are stripped from user, tool, and assistant content (including assistant turns, since prompt injection can steer prior model output to emit role markers).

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

Streaming emits `tool_calls` delta chunks followed by `finish_reason: "tool_calls"`.

---

## Prompt Prefix Caching

Consecutive requests sharing a token prefix automatically reuse KV cache so only new messages prefill. Hits log as:
```
Prefix cache hit: 1847/2103 tokens reused
```

Invalidated when the prefix changes (e.g. conversation switch or system prompt edit). Works for streaming and non-streaming.

### Cross-Instance KV Cache Sharing

Transfer KV cache prefixes between instances serving the same model:

**Wire format** (not the disk `checkpoint.KVC` header): a 40-byte header, then `layer₀_K | layer₀_V | layer₁_K | layer₁_V | …` as little-endian f32. Per-layer K/V length is `n_tokens × kvd_layer × 4` bytes (`kvd` may differ across layers on dual-attention / MLA models).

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

Import rejects untrusted blobs whose magic, version, layer count, layer-0 width, shape hash, or RoPE bases disagree with the loaded model. Keys retain their exported positional rotations and no backend has a rope-delta kernel, so prefixes restore only at their exported offset; header checks reject mismatches rather than repairing them.

Supported only on architectures implementing `exportKvPrefix` / `importKvPrefix` (currently Gemma 4). Export elsewhere returns `501` (`code: not_implemented`); import returns `400` (`code: kv_import_failed`), also covering size, header, or `n_tokens` mismatches. Blobs omit prompt token IDs, so a later OpenAI-style request with `reset` still re-prefills unless local prefix-cache IDs already match.

**Export**: serialize `N` tokens of KV cache (`n_tokens` required):
```bash
GET /v1/kv_cache?n_tokens=512
→ 200 OK  Content-Type: application/octet-stream
   <binary KV data>
```

**Import**: restore KV cache (sets `kv_seq_len = N`, clears prefix-cache token IDs, sets `kv_valid`). Honors `X-Request-Id` (see [Idempotency](#idempotency)) so retries replay instead of clobbering newer state; `400 kv_import_failed` releases the key. Use a fresh key per import:
```bash
POST /v1/kv_cache?n_tokens=512
Content-Type: application/octet-stream
<binary KV data>
→ 200 OK  {"imported":512}
```

**Under `--serve`'s scheduler**, each request owns a KV sequence (one on most architectures, multiple on Gemma 4) and prefills from position 0. Export and import claim an idle sequence while admission pauses:

- Export reads the most recently released sequence (from a finished request, grammar/JSON generation, or import), waiting if currently held.
- Import restores into a free sequence (waiting if all are busy) and marks it most recently released for subsequent exports until reused.
- Scheduled requests and grammar/JSON generations always re-prefill from position 0, so `kv_valid` has no effect under the scheduler; import stages KV for export rather than warm-starting inference.

Missing `n_tokens` returns `400` (`code: missing_required_parameter`); non-positive, non-numeric, or `n_tokens` > current `kv_seq_len` (for the sequence export reads under the scheduler) returns `400` (`code: invalid_value`).

`/v1/kv_cache` and `/v1/kv_cache/info` require auth when `--api-key` or `AGAVE_API_KEY` is configured. Warm-start skipping prefill on the API path needs prompt token IDs in the blob (not yet in the wire format); today import supports chat continuation / `kv_valid` and orchestrators managing prefill externally.

**Metadata** (`GET` only; not shadowed by `/v1/kv_cache`):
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

`prefix_hash` is the FNV-1a hash of cached prefix token IDs for cache-aware routing without full KV export.

---

## Thinking Budget

Cap thinking tokens for reasoning models (DeepSeek R1, QwQ, Gemma 4 thinking variants):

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

Past `budget_tokens` inside `<think>...</think>`, a strong positive logit bias on `</think>` nudges reasoning to close without hard-stopping mid-thought.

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

`param` names the offending field or query key when known (else `null`). `code` is a stable machine-readable string when known (e.g. `missing_required_parameter`, `n_not_supported`, `invalid_api_key`, `method_not_allowed`, `unknown_endpoint`, `conversation_not_found`, `request_too_large`, `malformed_request`, `invalid_value`, `rate_limit_exceeded`, `duplicate_request`, `not_implemented`, `cross_origin_forbidden`, `host_forbidden`, `message_too_long`, `image_decode_failed`, `vision_not_supported`, `kv_import_failed`, `unknown_conversation_action`, `no_active_conversation`, `no_user_message`, `conversation_limit_reached`, `conversation_message_limit`, `server_overloaded`), else `null`.

Pre-routing errors (malformed request, oversized body, rejected `Host`, cross-origin, failed auth) use the addressed route's envelope, so `/v1/messages` clients never receive OpenAI-shaped 400/401/403/413 errors.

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

Returns `401` on missing/invalid key. Auth is disabled when neither `--api-key` nor `AGAVE_API_KEY` is set; if both are set, `AGAVE_API_KEY` wins.

---

## Idempotency

Mutating or rate-limit-charged routes honor the sanitized `X-Request-Id` header (up to 64 chars of `A-Za-z0-9-_.`) as an idempotency key (one key per logical operation, reused across retries): `POST /v1/chat`, `POST /v1/chat/regenerate`, `POST /v1/conversations` (`action=new`, `action=delete`), `POST /v1/kv_cache` (KV prefix import), destructive chat commands `/clear` and `/reset`, stateless generation routes `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/responses`, and `POST /v1/messages`, and decision reads `POST /v1/systemone`. This prevents retries after lost responses from duplicating turns, popping a second reply, creating duplicate conversations, clobbering newer KV state, re-clearing (and burning another snapshot sidecar copy), re-running decision reads, or double-generating / double-charging rate limits.

| Situation | Result |
|-----------|--------|
| First request with a key | Runs normally, response recorded under the key |
| Same key while first is in flight | `409`, `code` `duplicate_request` |
| Same key within replay window, non-streaming | Original response re-sent, `Idempotent-Replay: true` |
| Same key, first non-streaming attempt recorded a failed generation | Replayed with recorded `500`, `Idempotent-Replay: true` (turn already stored; retry must not re-run or re-append) |
| Same key within replay window, `stream=1` | `409`, `code` `duplicate_request` (streamed bytes not buffered) |
| Same key after replay window | Runs as a new operation |
| No `X-Request-Id` header | Runs normally, nothing recorded |

The ledger holds the 64 most recent keys with a 1-hour replay window. When `--api-key` is configured, claims are scoped by a digest of the presented valid credential so different credentials do not collide; otherwise all callers share the anonymous scope. Same-caller collisions remain the caller's responsibility (generate one key per logical request, not per attempt).

A full ledger reclaims the oldest completed key, never an in-flight claim. If all 64 keys are in flight, the next request runs unclaimed, logs `replay ledger full`, and loses retry deduplication until a slot frees; keep concurrent mutating requests under 64.

The bundled chat UI mints a key per send, regenerate, and new chat (`newRequestId` in `src/web/chat/api.ts`) and reuses it on Retry (`failedRequestId` in `src/web/chat/hooks.ts`) so persisted failures collapse onto the recorded failure.

A replayed or duplicate-key retry counts work once: it increments `agave_requests_replayed_total`, not `agave_requests_total` or any outcome counter, so metrics after a retry match one run.

Streamed generation attempts record an empty body so keyed retries return `409 duplicate_request`. Keys are released (allowing a retry as new) on failed KV import (`400 kv_import_failed`) and pre-generation validation failures (`400`/`429`/`500` before any token runs). Read-only chat commands (`/model`, `/help`) and naturally idempotent/stateless routes (e.g. `select`) stay outside the ledger.

---

## Response Headers

All responses include:

| Header | Description |
|--------|-------------|
| `X-Request-Id` | Monotonic server request counter for log correlation (matches `req=N` in handler/scheduler logs). Inbound `X-Request-Id` is not echoed here; a sanitized copy logs as `xid=`. |
| `X-Content-Type-Options` | `nosniff` |
| `X-Frame-Options` | `DENY` |
| `Referrer-Policy` | `no-referrer` |
| `Permissions-Policy` | Disables geolocation, microphone, camera, accelerometer, gyroscope |
| `Content-Security-Policy` | `default-src 'none'`, inline scripts/styles, plus scripts from `cdn.jsdelivr.net` for web UI markdown/highlighting |
| `Cache-Control` | `no-store` on API, SSE, and error responses. `GET /` (chat UI) uses `private, no-cache` with `ETag` / `Vary: Accept-Encoding`. |
| `Connection` | `close` on every response (including SSE); open a new connection per request. |

`429` (rate limit) and `503` (`code` `server_overloaded`) responses include `Retry-After` in seconds.

Without `--api-key`, the server rejects (`403`) non-loopback `Host` headers (`localhost`, `127.0.0.0/8`, `::1`, mitigating DNS rebinding), mismatched `Origin` vs `Host`, and `Sec-Fetch-Site: cross-site` (covering cross-site HTML form GET/POST requests that omit `Origin`). Clients sending neither header (curl, SDKs, probes) and same-origin embedded UI on `http://127.0.0.1` or `http://localhost` are unaffected. `Access-Control-Allow-Origin` is never emitted; use a reverse proxy for cross-origin callers.
