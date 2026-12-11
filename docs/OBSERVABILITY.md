# Server observability

What `--serve` exposes and how to pivot between metrics, logs, and probes.

Sources: `src/server/metrics.zig` (`renderPrometheus`), `src/server/server.zig` (access log, health endpoints), `src/server/scheduler.zig` (queue, cache, prefill load), `src/kvcache/tiered.zig` (tier demotion counters).

## Correlation

Each accepted connection receives a monotonic server-assigned `req=<n>` before any log line is written. The same ID appears in:

- Access log (`[HH:MM:SS] req=<n> POST /v1/chat/completions -> 200 (1234ms)`); streams that fail or abort log `500`, `504`, or `499` instead of the `200` already sent in headers.
- Every `std.log` line from that handler thread.
- `X-Request-Id` response header for client reports.
- Scheduler logs (passed to `RequestManager.enqueue`).

Client-supplied correlation headers echo as `xid=<value>` on the access log line only; the server ID stays authoritative.

## Endpoints

| Endpoint | Use |
|---|---|
| `GET /health` | Liveness and model/backend identity. `503` only while shutting down. |
| `GET /ready` | Readiness. `503` when shutting down, under KV pressure, or on high error rate; JSON `reason` names which. |
| `GET /metrics` | Prometheus text format. Requires the API key when configured. |

Unauthenticated `/health` and `/ready` requests collapse details to `{"status":...}` only.

`agave_ready` mirrors `/ready` on `/metrics` (1 when `GET /ready` would return 200, 0 when degraded or shutting down), computed by the same `loadHealthView()` rather than a second formula. Alert on the gauge; query `GET /ready` for JSON `reason`.

## Metrics

Rate and error signals (use `rate()` or `increase()`):

| Metric | Meaning |
|---|---|
| `agave_requests_total` | Accepted requests (including rejected). Excludes `/health`, `/ready`, `/metrics`, `/favicon.ico`, and CORS preflights so scrapes do not skew request rate. |
| `agave_requests_completed_total` | Finished generation. |
| `agave_requests_cancelled_total` | Client disconnect or server timeout mid-generation. |
| `agave_requests_failed_total` | Server faults (5xx, inference failures); numerator used by `/ready`. |
| `agave_requests_client_error_total` | Client 4xx, tracked separately so error rate reflects server faults only. |
| `agave_requests_timeout_total` | Cancellations from server-side deadline. |
| `agave_requests_auth_failed_total` | Invalid API key. |
| `agave_requests_rate_limited_total` | Rejected by rate limiter. |
| `agave_connections_rejected_total` | Rejected at connection capacity. |
| `agave_scheduler_errors_total` | Scheduler step failures. |
| `agave_kv_promote_failures_total` | Failed VRAM promotions. Blocks remain on slower tiers, causing latency that demotion counters alone read as cache pressure; one log line per scheduler step reports count and first error. |
| `agave_conv_store_save_failures_total` | Failed conversation-store writes. Non-streaming mutating requests answer 500 for the turn; streamed turns already sent 200 headers, so their ledger entry records 500 and this counter is the signal that history was dropped. |

Latency histograms (`histogram_quantile` over `_bucket`):

- `agave_request_duration_seconds`: end-to-end latency, including streaming requests and streams ending in server faults.
- `agave_ttft_seconds`: time to first token.
- `agave_request_prompt_tokens`, `agave_request_generation_tokens`: size distributions.
- `agave_time_per_output_token_seconds`, `agave_inter_token_latency_seconds`, `agave_request_queue_time_seconds`: decode, inter-token, and queue-wait time.

Saturation and cache:

| Metric | Meaning |
|---|---|
| `agave_queue_depth`, `agave_active_requests`, `agave_active_connections` | Load in flight. |
| `agave_kv_blocks_used` / `agave_kv_blocks_total` | KV occupancy; `agave_kv_cache_usage_perc` and `agave_gpu_cache_usage_perc` are derived ratios. |
| `agave_kv_cache_tier_blocks{tier,state}` | Per-tier occupancy (`state`: `used`/`total`, `tier`: `vram`/`ram`/`ssd`). Full VRAM under a half-empty total indicates spilling down tiers. |
| `agave_kv_cache_demotions_vram_to_ram_total`, `agave_kv_cache_demotions_ram_to_ssd_total` | Blocks demoted from VRAM (when a promotion needs the slot) and RAM (when RAM is full). Sustained rates signal KV pressure; rising `ram_to_ssd` is the costly tier. |
| `agave_kv_cache_hits_total`, `agave_kv_cache_misses_total`, `agave_prefix_tokens_reused_total`, `agave_prefix_tokens_total`, `agave_prefix_cache_hit_rate` | Prefix-cache stats (`agave_prefix_tokens_total` is the denominator of `agave_prefix_cache_hit_rate`). |
| `agave_input_tokens_in_flight` | Prompt tokens remaining to prefill across running requests. Drops before `agave_active_requests` as prefill finishes; use as routing load signal. |
| `agave_tokens_per_second`, `agave_avg_prompt_throughput_toks_per_s`, `agave_avg_generation_throughput_toks_per_s` | Throughput (last request; since-start averages for the other two). |
| `agave_tokens_generated_total`, `agave_prefill_tokens_total` | Token counters. |

Process state: `agave_up` (liveness), `agave_ready` (readiness), `agave_sleeping` (idle sleep, `--sleep-after`), `agave_process_start_time_seconds`, `agave_build_info{version,backend,language}`, `agave_cache_config_info{block_size,num_gpu_blocks}`.

No metric carries path, model, or client labels, keeping cardinality flat.

## Debugging a request

1. Spot a metric shift, e.g. rising `rate(agave_requests_failed_total[5m])`.
2. Compare `agave_requests_failed_total` (server faults) with `agave_requests_client_error_total` (client 4xx) to isolate server vs traffic faults.
3. Grep the access log for `-> 5` for request IDs and durations. Failed or aborted streams log `-> 499` (client disconnect) or `-> 504` (server deadline) rather than `-> 200`, even though SSE headers already flushed.
4. Grep those IDs for the `std.log` line naming the failed dependency (tokenizer, prefill forward, scheduler enqueue, grammar setup).
5. Separate inference faults from cache pressure with `agave_scheduler_errors_total` and `agave_kv_cache_demotions_*_total`.

Panics abort with `agave: panic req=<n>: <message>` before the stack trace; `req=0` indicates a non-request thread (startup, shutdown, or background worker).

Every path incrementing `agave_requests_cancelled_total` logs `client disconnected during streaming` or `prefill cancelled` with `req=<n>` for per-request attribution.
