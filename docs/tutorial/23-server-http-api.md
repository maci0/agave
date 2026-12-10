# Chapter 23: Server / HTTP API

**Prerequisites:** [Chapter 7: Sampling](07-sampling.md), [Chapter 15: Chat Templates](15-chat-templates.md)

**Time:** ~18 min

> After this chapter you can explain how HTTP requests flow through session management to token generation.

`--serve` wraps Chapter 0's tokenize → prefill → decode → sample loop in HTTP and reuses one `Model` instance across requests. This chapter traces a request from socket to generated token, covering HTTP-specific behavior: prefix reuse, continuous batching, sleep mode, and how grammar, tools, and vision plug into the loop. Endpoint schemas live in [API.md](../API.md).

## 1. One Connection, One Thread, One Dispatch Table

`--serve` opens a TCP listener and spawns one OS thread per accepted connection (`handleConnection`), returning `503` past a fixed connection cap instead of queuing. Each thread parses one HTTP request and dispatches via a flat `if (is_post and path == "...")` chain to API.md routes (`/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/responses`, plus health/metrics/admin). Parsing, routing, and response writing are hand-rolled in `server.zig` with zero external dependencies.

## 2. Body to Sampling Params: A Parser, Not a Retry Loop

`json.zig` scans raw request bodies (JSON for OpenAI/Anthropic endpoints, form-encoded for the web UI's `/v1/chat`) straight into `SamplingParams` and a messages array without building a JSON tree. `SamplingParams.temperature` defaults to `0`, and `use_sampling = sampling.temperature > 0` switches between argmax and sampling, so unmodified requests decode greedily just like the CLI (Chapter 7).

## 3. Formatting Goes Through the Chat Template, Not Hardcoded Roles

Messages, system prompt, and injected tool definitions (section 8) pass through `ChatTemplate.formatConversation()` (Chapter 15). The server never hardcodes `<|user|>`/`<|assistant|>` markers, so model template updates apply automatically. `/v1/completions` skips templating and tokenizes the raw prompt.

## 4. Continuous Batching: Many Requests, One Model

Because one `Model` cannot run concurrent `forward()` calls, `--serve` runs a background vLLM-style iteration-level scheduler (`RequestManager`, `scheduler.zig`). Handler threads `enqueue()` token IDs and poll an atomic generated-token counter; the scheduler thread runs decode steps, admits queued requests by cache-aware priority, and evicts finished or cancelled requests. A single-mutex direct-forward fallback exists for non-scheduler operation, though `--serve` always starts the scheduler.

**Current concurrency limit:** because the model layer exposes a single shared KV sequence (one `kv_seq_len` cursor and block table), admission is capped at one running request (`scheduler.max_running_requests_single_sequence`) so interleaved requests cannot overwrite each other's KV slots from position 0. Queuing, priority ordering, timeouts, and cancellation operate across all waiting requests; only forward execution is serialized until per-request paged sequences are wired through the model vtable.

## 5. Prefix Reuse: Across Requests, and Across Sessions

Although OpenAI-style requests resend full message history, each enqueued token sequence is matched against a radix-tree index of completed sequences (`RadixTree`, `kvcache/manager.zig`) to find the longest cached prefix across any prior request. Today that match drives cache-hit metrics and queue priority (warm requests do not wait behind cold ones); skipping re-prefill by reusing matched KV blocks requires the same per-request sequence wiring as batched decoding.

## 6. Speculative Decoding Rides the Same Prefix Cache

When configured, a draft model runs inside the same per-request generation loop (Chapter 17's draft/verify/accept/correct cycle). Because drafting operates on the request's existing KV state, prefix reuse and speculative decoding compose directly: the draft model proposes from wherever the cached prefix ends.

## 7. Grammar and JSON Schema: a Logit Mask Applied Every Step

`grammar` and `json_schema` compile once per request into a `Grammar` and `GrammarState`. Before each sampling step, `maskLogits()` zeroes logits disallowed by the parser state, preventing invalid tokens without generate-then-retry loops. When only one token is legal, the server emits it directly and skips the forward pass (**jump decoding**), cutting latency on constrained schema tails like closing braces and fixed field names.

## 8. Tools and Vision Extend the Prompt, Not the Loop

Tool definitions render as text injected into the system prompt before templating, prompting the model to emit `<tool_call>...</tool_call>` tags that the server parses into OpenAI `tool_calls` JSON. Base64 images (PNG only) are decoded, resized, encoded by the vision encoder, and spliced as visual embeddings into the prompt before `forward()`. Because the vision encoder and its scratch buffers are shared, image requests acquire `vision_mutex` before the inference mutex, serializing vision encodes against each other and against decode.

## 9. Buffered JSON vs. SSE: Different Shapes, Not Just Different Chunking

Non-streaming requests run to completion and return one JSON object. Streaming requests (`"stream": true`) send SSE headers immediately, poll the scheduler's token buffer, emit one `data: {...}` chunk per token, and end with `data: [DONE]`. Exception: streaming with tool calls buffers the *entire* completion first, then splits `<tool_call>` tags into synthetic delta chunks, giving SSE framing without token-level latency.

## 10. Prefill-Only Mode: No Cache Means No Session

Starting the server with KV cache allocation disabled (`ctx_size` forced to `0` at init) disables sections 5 and 6: every request runs a standalone forward pass with no prefix match or session continuity, suited to scoring or embedding workloads.

## 11. Sleep Mode Is a Status Flag, Not a Suspend

A background thread checks idle time every 10 seconds and sets an atomic `sleeping` flag past the idle threshold. Weights remain resident, the KV cache stays allocated, and the scheduler keeps running. `/health` exposes the flag for external orchestrators (scale-down, routing); the next request clears it immediately with no wake-up cost.

### Code Flow

```mermaid
flowchart TD
  classDef setup fill:#e2e5e8,stroke:#5f7480,color:#25333a
  classDef sync fill:#d0dac9,stroke:#7d9b6a,color:#2f3f26
  classDef danger fill:#e8c3c3,stroke:#c05c5c,color:#4a1c1c
  classDef success fill:#a9ba9e,stroke:#5f7f4c,color:#1e2b18

  Accept["accept connection\n(one thread per connection)"]:::setup --> Parse["parse JSON/form body\n→ SamplingParams + messages"]:::sync
  Parse --> Tmpl["ChatTemplate.formatConversation()\n+ tool defs / grammar / image tokens"]:::sync
  Tmpl --> Enqueue["RequestManager.enqueue()\nradix-tree prefix match"]:::sync

  Enqueue --> Sched{{"scheduler step\n(shared across all active requests)"}}
  Sched -->|"grammar configured"| Mask["maskLogits()\nor jump-decode if 1 legal token"]:::sync
  Sched -->|"draft model configured"| Spec["draft → verify → accept/correct"]:::sync
  Mask --> Sample["sample or argmax\n(temperature==0 default → greedy)"]:::sync
  Spec --> Sample

  Sample --> Check{{"stream?"}}
  Check -->|"yes, plain content"| Sse["emit SSE chunk per token\ndata: [DONE] at end"]:::success
  Check -->|"yes, tool calls"| SseTools["buffer full generation\nthen emit delta chunks"]:::danger
  Check -->|"no"| Json["buffer full generation\none JSON response"]:::success
```

## CLI Quick Reference

Server-related flags from [`src/main.zig`](../../src/main.zig):

| Flag | Short | Default | Description |
|------|-------|---------|-------------|
| `--serve` | `-s` | | Start HTTP server (OpenAI + Anthropic API) |
| `--port` | `-p` | `49453` | Server port |
| `--host` | | `127.0.0.1` | Bind address: IPv4, `localhost`, `0.0.0.0`, or `0` |
| `--api-key` | | | API key for auth. Prefer `AGAVE_API_KEY` (env wins if both set). Required for non-loopback binds |
| `--sleep-after N` | | `0` (disabled) | Enter sleep mode after N seconds idle; signals `/health` sleeping:true |
| `--max-batch-size N` | | `8` | Max requests batched per scheduler cycle; takes effect once per-request paged KV is wired (admission is one-at-a-time today) |
| `--rate-limit-rpm N` | | `0` (unlimited) | Max requests per minute; enables token-bucket rate limiting |
| `--rate-limit-tpm N` | | `0` (unlimited) | Max prompt tokens per minute; enables token-bucket rate limiting |
| `--conv-store PATH` | | `$XDG_CACHE_HOME/agave/conversations.json` (else `~/Library/Caches/agave/conversations.json` on macOS, `~/.cache/agave/conversations.json` elsewhere) | Persist web-UI conversations as JSON (atomic replace) |
| `--no-conv-store` | | | Do not persist or restore conversations (in-memory only) |
| `--no-kv-cache` | | | Prefill-only / embedding server (no decode-phase KV cache) |

```bash
# Basic server
agave model.gguf --serve

# Custom port and host (prefer env so the key is not in the process list)
AGAVE_API_KEY=mysecret agave model.gguf --serve --port 8080 --host 0.0.0.0

# Sleep mode after 5 minutes idle
agave model.gguf --serve --sleep-after 300

# Raise the batch width for when per-request paged KV lands (serialized today)
agave model.gguf --serve --max-batch-size 16

# Rate limiting (60 req/min, 100k prompt tokens/min)
agave model.gguf --serve --rate-limit-rpm 60 --rate-limit-tpm 100000

# Prefill-only / embedding server
agave model.gguf --serve --no-kv-cache

# Persist conversations somewhere other than $XDG_CACHE_HOME/agave/conversations.json
agave model.gguf --serve --conv-store /var/lib/agave/conversations.json
```

## Gotchas

- **Streaming with tool calls buffers the full completion.** As in section 9, `"stream": true` with `tools` finishes generation before emitting synthetic delta chunks: SSE shape without token-level latency.
- **Default sampling is deterministic.** `temperature` defaults to `0` in `json.zig`, and `use_sampling` treats `0` as greedy argmax. Unconfigured requests reproduce identical output for the same prompt and KV state (documented in API.md).
- **Buffered and streaming responses have different JSON shapes.** Buffered responses return one object with `choices[0].message`; streaming emits partial `delta` chunks ending in `data: [DONE]`. Parsers written for one fail on the other (see API.md).
- **Prefix reuse requires an exact prefix.** The radix tree (section 5) matches token IDs from position 0; editing an earlier message instead of appending invalidates everything after the edit, forcing a re-prefill from that point.
- **Web-UI conversations persist to disk by default.** Message text is saved to `$XDG_CACHE_HOME/agave/conversations.json` (or `~/Library/Caches/agave/conversations.json` on macOS, `~/.cache/agave/conversations.json` elsewhere, or `--conv-store`). Restarts restore the list, not the KV cache (so the next request re-prefills). Pass `--no-conv-store` to disable disk persistence.

**In the code:** [`server` request handling](../../src/server/server.zig), [`json` parsing](../../src/server/json.zig), [`scheduler` continuous batching](../../src/server/scheduler.zig)

```text
accept connection (one thread per connection)
parse body → SamplingParams, messages, tools, stream flag
format chat template → tokenize
enqueue into scheduler → radix-tree prefix match, cache-aware priority
scheduler step: grammar mask / jump-decode, draft+verify if speculative
sample (temperature==0 default → greedy)
stream: emit SSE chunks (buffered first if tool calls) | else: buffer JSON response
```

**Next:** [Chapter 24: Advanced Features →](24-advanced-features.md) | **Back:** [Chapter 22: Distributed Inference ←](22-distributed-inference.md) | **Product docs:** [API](../API.md)

---

## Glossary

**continuous batching**: Scheduling where a background thread runs one shared decode step across active requests per iteration rather than blocking each connection on a full generation.

**greedy decoding**: Picking the highest-scoring logit (argmax) instead of sampling; the server default when `temperature` is `0`.

**jump decoding**: Skipping `forward()` when a grammar state allows exactly one legal next token.

**prefix reuse (server)**: Matching incoming token IDs against the longest cached prefix in the shared radix-tree KV cache (Chapter 5) so only tokens past the match need prefilling.

**SSE (Server-Sent Events)**: One-way text streaming (`data: ...` lines over `text/event-stream`), ending with `data: [DONE]`.

**sleep mode**: Atomic status flag set after idle timeout and exposed via `/health` for orchestrators; leaves weights and KV cache resident and clears on the next request.
