# Security

Claims in this file are checked against source by the threat-model pass. If one
disagrees with the code, the code wins; see the docs-vs-code check at the end of
[docs/THREAT_MODEL.md](docs/THREAT_MODEL.md#4-mitigations-map).

- **Last reviewed:** 2026-12-08 (pass after `07a46502`: every `path:line` ref re-resolved by symbol against the code; the HSTS claim dropped (the listener sends none on plain HTTP, `src/server/http.zig:433-435`), update tag and cleartext-redirect refusals recorded. Prior: pass after `48d2d168`: refs re-verified by symbol; `agave.service` confinement and the release SBOM gate recorded in the threat model, with the SBOM explicitly not a signature or digest pin). Prior: follow-up after `46058b19`/`d01df811` (HTTP port collision with distributed ports noted; compose and peer-discovery anchors re-verified; binary hardening claims now in threat model). Prior: `gemma4` KV-import anchor re-resolved to the function after `79af73d6`

## Supported versions

Until **1.0.0** there is no multi-version support matrix and no promised LTS.
Fixes, including security fixes, land on current `main` / the latest product
tag that matches `build.zig.zon` `.version`. Older tags are not maintained.
Backports are not the default. See
[Support and lifecycle (0.x)](docs/CONTRIBUTING.md#support-and-lifecycle-0x).

Product version is **0.17.0** (0.x SemVer: breaking HTTP/CLI changes may land
without a major bump; they must appear in [CHANGELOG.md](CHANGELOG.md)).

## Reporting a vulnerability

Report suspected vulnerabilities privately to **maci.stgn@gmail.com**.
Include the affected commit, attacker prerequisites, impact, and a minimal
reproducer. Do not attach exploit payloads, poisoned model files, or live
credentials to a public issue. There is no promised response or fix-shipped SLA.

## Model

The living attack-surface document is [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md).
Operator-facing HTTP auth, CORS, Host-rebind, rate-limit, and header behavior
is specified in [docs/API.md](docs/API.md) and implemented in
`src/server/server.zig`.

The API key covers the HTTP listener only (default TCP 49453). The
tensor-parallel, pipeline-parallel, and disaggregated data ports (TCP
49454/49455/49456, `tp_discovery_port` `src/main.zig:201`, `pp_discovery_port` `src/main.zig:203`, `disagg_default_port` `src/main.zig:205`) and UDP peer discovery are
separate listeners with no authentication, so a deployment that exposes
them must rely on network-level isolation. See T1 in
[docs/THREAT_MODEL.md](docs/THREAT_MODEL.md#risk-ranked-summary).

Peer discovery has **no port of its own**: it reuses the parallel group's
TCP data-port base. `discoverPeer` (`src/parallel/peer_discovery.zig:65`)
takes that same base from `src/main.zig` (`peer_discovery.discoverPeer` `src/main.zig:3709`, `src/main.zig:3735`); rank 0 binds
UDP `port` on all interfaces (`discoverAsRank0` `src/parallel/peer_discovery.zig:102`; workers use `discoverAsWorker` `src/parallel/peer_discovery.zig:379`) while broadcasting the beacon to UDP `port + 1`
(`src/parallel/peer_discovery.zig:129`). For tensor parallelism
that is UDP 49454/49455; for pipeline parallelism, UDP 49455/49456. A
firewall rule that allows 49454-49456 for TCP but denies UDP leaves
discovery closed; a rule written against any other port number, including
one quoted in older revisions of this file, does not.

The key authenticates on 49453 but does not partition: it identifies no
principal, so the KV cache, the prompt-prefix cache, the conversation
store, and the `X-Request-Id` replay ledger are shared by every request
the server accepts. On a single-key deployment, every holder is inside one
trust domain. See T4, T9 in
[docs/THREAT_MODEL.md](docs/THREAT_MODEL.md#risk-ranked-summary).

`docker-compose.yml` publishes the API port on 127.0.0.1 by default
(`docker-compose.yml:32`) and requires `AGAVE_API_KEY` (`:36`). The
distributed ports are not published by compose; a raw `docker run` of the
image does not get that isolation. Nothing reserves 49454-49456 against
`--port`/`AGAVE_PORT` (`default_port` `src/main.zig:199`, port parse `src/main.zig:1478`):
setting the HTTP port to a distributed port collides at bind on a
TP/PP/disagg host instead of being refused up front.

## Operator notes

These are the things worth knowing before you expose a deployment. Five are
controls an operator is likely to assume are on and are not; the last one
writes over the binary:

- **Workload rate limiting is off unless asked for.** `--rate-limit-rpm` and
  `--rate-limit-tpm` both default to `0` (`src/main.zig:634`), which
  substitutes the effectively unlimited value `rate_limit_unlimited_rpm` `src/server/server.zig:155`.
  One global bucket, not per client (`src/server/rate_limiter.zig:58`). A
  server bound to a non-loopback address with a key and no rate-limit flags has
  no compute quota. See T5. Failed keys are still throttled on such a server:
  an auth-only bucket (`auth_throttle_rpm` `src/server/server.zig:159`)
  counts 401s and, once empty, answers 429 before credential checks
  (`authRetryAfter` `src/server/rate_limiter.zig:185`, gate
  `src/server/server.zig:2845`), without capping legitimate inference.
- **`POST /v1/kv_cache` writes model state.** Any API-key holder can post a
  right-sized f32 blob and have it installed into a free KV sequence
  (`src/server/server.zig:835` `importKvState`; per-layer length bounds in
  `importKvPrefix` `src/models/gemma4.zig:1789`). Lengths are checked,
  provenance is not, so injected hidden state is indistinguishable from a
  legitimate warm-start blob, and the next export hands it to any holder as
  if model-generated. No scheduled generation attends to
  imported KV (the scheduler starts each request at its own position,
  `model.setKvSeqLen(req.kv_position)` `src/server/scheduler.zig:866`, `:912`); the exposure is substitution of the
  exported blob rather than poisoned answers through the scheduler. Give
  import-only callers a separate key (none exist yet), or leave the route
  off on a multi-holder deployment. See T10 in
  [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md#risk-ranked-summary).
- **`--kv-tiers vram+ram+ssd` writes KV to disk.** Demoted
  blocks are written to the `--kv-ssd-path` file, created mode 0600
  (`ssd_file_mode` `src/kvcache/tiered.zig:39`, `openSpill` `:105`) and
  tightened on every open (`:120`), matching the conversation store
  (`private_file_mode` `src/durable_file.zig:158`). An unclean shutdown
  leaves it in place (the delete is a teardown step, `deinit`
  `src/kvcache/tiered.zig:337`).
  Point the tier at a private path, or leave it off. See T11.
- **CLI output to a terminal is control-wiped.** Remote filenames, tags, and error text printed by `agave update` and `pull` pass through `wipeControls` (`src/update.zig:343`, applied by `writeErr` `src/update.zig:386` and `writeOut` `src/update.zig:392`), so a hostile release or listing name cannot inject terminal escapes into the operator's shell. Paths that reach a log are likewise capped and sanitized (`sanitizePathForLog` `src/display.zig:331`); server access logs strip the query before logging (`splitPathQuery` `src/server/http.zig:280`).
- **Conversation backup now proves restores and alerts on failure.** The scheduled backup runs `backup`, `check`, then a restore `drill` (`do_drill` `scripts/conv-store-backup.sh:858`) that copies the newest backup to a scratch store, verifies it, and byte-compares it without touching the live store; a failed run fires the `[Unit]` `OnFailure=` alert (`scripts/systemd/agave-conv-store-backup.service:45`) to a greppable journal line rather than compressing silently. Retention expiry is clock-step safe (`retentionExpired` `src/server/conv_store.zig:757`, i128 gap), so a backward clock step cannot make a future-stamped sidecar immortal or expire the only copy early. See T7 in [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md#risk-ranked-summary) and `docs/DURABILITY.md`.
- **The API key does not constrain what text reaches a prompt, and text
  becomes tool calls.** Anyone who can get a string into a prompt -- a
  retrieved document, a shared conversation, a page someone pastes in --
  can try to make the model emit a `<tool_call>` block, which the server
  parses and hands back for the *caller* to execute
  (`nextAllowedToolCall` `src/server/server.zig:2186`). No key is involved
  in that, and holding the key does not reduce it. The server does stop
  the obvious versions: the tags are stripped from prompt text before the
  model sees it (`collectControlTokens` `src/chat_template.zig:459`,
  reasoning delimiters `src/chat_template.zig:434-435`), a template failure fails closed with a
  500 instead of a raw fallback (`src/server/server.zig:3067`; per-source caps `max_message_bytes` `src/chat_template.zig:31`, `max_tool_result_bytes` `src/chat_template.zig:16`, `max_tool_def_bytes` `src/chat_template.zig:43`, `max_tool_call_id_bytes` `src/chat_template.zig:36`, applied in `messageBody` `src/chat_template.zig:540` and `writeToolDef` `src/chat_template.zig:263`), only a tool the request
  declared survives the parse (`toolCallNameAllowed`
  `src/server/server.zig:2117`), arguments are checked against that tool's declared
  schema when it carries one (`declaredToolSchema` `src/server/server.zig:2202`, applied in
  `nextAllowedToolCall` `src/server/server.zig:2186`; `toolArgsConforming`
  `src/server/json.zig:316`), and one turn returns at most 32 calls
  (`max_tool_calls_per_response` `src/server/server.zig:122`). What remains is
  the part that matters: a caller that declares a shell or file-write tool
  and feeds untrusted text into the same prompt has given that text a
  trigger, and nothing in this repository turns that off. Per-tool
  authorization and confirmation for irreversible tools belong on the caller;
  server-side schema conformance narrows which argument shapes reach it, it does
  not authorize them. Model output rendered in the web UI likewise cannot load
  remote images: only `data:`/`blob:` image sources survive
  (`nameImages` `src/web/chat/markdown.ts:221`). See T13 in
  [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md#risk-ranked-summary).
- **Same-host multi-rank runs share fixed shm names.** `/agave_0to1` and
  `/agave_1to0` (`src/parallel/transport.zig` `setupShm` `:353`)
  are mode 0600, so any other process running as the same uid can read or
  inject tensors. See T6.
- **`agave update` overwrites the installed binary.** It is the only code
  path that writes a file the user then executes
  (`replaceVerified` `src/update.zig:213`, `replaceExecutable` `src/update.zig:502`). The download must be
  HTTPS on a GitHub host (`trustedGithubUrl` `src/update.zig:146`) and must
  match a `.sha256` sidecar (`checksumMatches` `src/update.zig:178`; an https request that redirects to cleartext is refused, `src/update.zig:485`; verdict
  `decide` `src/update.zig:197`), remote tag text with control bytes is rejected
  (`tagSafe` `src/update.zig:257`, `InvalidTag`; also refused at asset-name construction, `writeAssetName` `src/update.zig:93`), and the asset and its parent directory
  are fsynced before the success report (`syncFd` `src/durable_file.zig:109`, calls `src/update.zig:240`, `src/update.zig:251`). The
  sidecar is fetched from
  the same release in the same run and is not signed. That is transfer
  integrity, not publisher identity: anything that controls the release, the
  repo, or the network position between you and GitHub controls the bytes
  that become the next binary. See T2 in
  [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md#risk-ranked-summary).
