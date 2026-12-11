# Privacy and data handling

What agave stores, where it lives, who can read it, and how to remove it. File references are authoritative.

## What counts as personal data here

agave has no accounts, user table, or analytics. Personal data is limited to user input and derived state:

- prompt text and attached image bytes
- model replies
- system prompt entered in the REPL or web UI
- REPL line history (process memory only)
- sampling settings (persisted per browser)

Model files, KV cache, calibration files, and metrics counters contain only downloaded weights or derived numbers with no free-text fields.

## Where it is stored

| Data | Location | Protection |
| --- | --- | --- |
| Server conversations | `<cache>/agave/conversations.json` (cache = absolute `$XDG_CACHE_HOME`, else `$HOME/Library/Caches` on macOS, else `$HOME/.cache`; override `--conv-store <path>`) | owner-only mode 0600, atomic write (`src/server/conv_store.zig`, `src/durable_file.zig:152,163`) |
| Store sidecars | `<path>.corrupt` (corrupt store moved aside), `<path>.overflow` (entries past load caps) | mode 0600; older world-readable stores narrowed to 0600 on load (`src/server/conv_store.zig:210,215`) |
| Browser UI state | `localStorage`: temperature, top_p, max_tokens, stats toggle. `sessionStorage`: system prompt, per-conversation composer drafts (`agave_draft:<id>`) | origin-scoped, never transmitted. Legacy `localStorage` system-prompt key deleted on first read (`src/web/chat/storage.ts:31,36`). Drafts removed when conversation is deleted or cleared (`clearDraft` `src/web/chat/storage.ts:127`, called from `src/web/chat/hooks.ts:459,477`) |
| REPL history | process memory only, up to 256 lines, wiped on eviction and `/clear` (`src/readline.zig:12,59,76`) | never written to disk |
| Request logs | stderr | method, sanitized path, request id, status, duration; no prompt, reply, header value, or key (`src/server/server.zig:1221,1236`) |
| Prometheus metrics | `/metrics`, in memory | counters and histograms only, no free-text labels |
| SSD KV tier (opt-in) | `--kv-ssd-path` file, raw per-block K/V arrays written on tier demotion (`src/kvcache/tiered.zig:549`) | owner-only mode 0600, tightened on every open; deleted on teardown, and a leftover from an unclean shutdown is deleted at the next init with the same path (`src/kvcache/tiered.zig:245,344`) |
| TriAttention calibration | `<model>.cal` beside the model (`src/calibrate.zig:539`) | aggregate per-head statistics, no prompt content; read only under `--kv-eviction tri` |

Nothing is written outside these locations. There is no telemetry, crash reporting, third-party script, or web UI analytics; every `fetch()` is same-origin against the local server (`src/web/chat/api.ts`).

## Network exposure

`--serve` binds `127.0.0.1` by default. Every endpoint except `/health`, `/ready` (reduced body without auth), and `/favicon.ico` (static asset, no server state) requires `--api-key` or `AGAVE_API_KEY` when set. Without auth, the server also rejects non-loopback `Host` headers and cross-origin requests so browser pages cannot drive inference or read conversations (`src/server/server.zig:2236,2249`).

Only `agave pull` contacts a third party (`huggingface.co`) for model metadata and weights, sending the repository id and optional Hugging Face token; it never sends prompts.

## Retention

Conversations persist until deleted; there is no automatic expiry. Store caps are 100 conversations and 1000 messages per conversation; overflow is preserved in `<path>.overflow` rather than silently dropped (`src/server/conv_store.zig:34`).

## Removing the data

- Delete one conversation: `X` beside the title in the web UI sidebar, or `POST /v1/conversations` with `action=delete` and `id`.
- Clear active conversation: `/clear` in the REPL (also wipes line history) or `/clear` as a chat message.
- Erase all disk state: stop the server and delete the store file plus its `.corrupt`, `.overflow`, and `.deleted` sidecars.
- Keep nothing on disk: start with `--no-conv-store` (in-memory only, gone on exit).
- Clear browser state: closing the tab drops the system prompt and composer drafts (deleted/cleared conversation drafts are removed immediately); sampling keys are removable from `localStorage`.

Deletion wipes freed buffers in memory (`src/readline.zig:59,76`, `src/server/server.zig:535,549`) rather than leaving text in the allocator freelist, and the next store save rewrites the file without deleted conversations.

Before deleting (`action=delete`) or clearing (`/clear`, `/reset`), the server copies the full current store to `<store>.deleted` so accidental deletion can be undone (restoring reverts all changes since that snapshot). It is removed by erasing all files or via backup rotation (`AGAVE_KEEP_SNAPSHOT`, `docs/DURABILITY.md`); remove it alongside the live store when deletion must apply to every copy immediately.

## Third parties and sub-processors

None. agave embeds no SDK, loads no remote scripts, and forwards no requests; `huggingface.co` (for `agave pull` only) is the sole external destination.

## Reporting a privacy problem

Report vulnerabilities, including accidental disclosure of conversation data, via [SECURITY.md](../SECURITY.md).
