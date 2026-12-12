# Durability and Recovery

What Agave stores on disk, what survives loss, and how to recover. Written against code and config in this tree; external dependencies are stated plainly.

## State inventory

Durable state lives under `config.cacheDir`: absolute `$XDG_CACHE_HOME/agave/`, else `$HOME/Library/Caches/agave/` on macOS, else `$HOME/.cache/agave/`. In Compose, that is `/home/agave/.cache/agave/` inside the `agave-cache` volume at `/home/agave/.cache`.

| State | Path | Regenerable | Consequence of loss |
|---|---|---|---|
| Conversation store | `<cache>/agave/conversations.json` | no | Web-UI conversations lost permanently |
| Quarantined store | `<cache>/agave/conversations.json.corrupt[.N]` | no | Only copy of an unparseable store |
| Overflow store | `<cache>/agave/conversations.json.overflow[.N]` | no | Records past load caps (overwritten on next save) |
| Pre-deletion store | `<cache>/agave/conversations.json.deleted[.N]` | no | Store immediately before a delete/clear |
| Hub model blobs | `<cache>/huggingface/` | yes (`agave pull`) | Bandwidth and time only |
| Hub model symlinks | `<cache>/agave/models/{org}/{repo}` | yes (`agave pull`) | Convenience path only |
| Vulkan pipeline cache | `<cache>/agave/vk_pipeline_cache.bin` | yes (rebuilt on run) | One slower startup |
| SSD KV spill (`--kv-tiers vram+ram+ssd`) | `--kv-ssd-path` (caller-supplied, relative) | yes (cache only) | Prompt-derived KV blocks, deleted on close; never backed up |
| Expert profile | caller-supplied path | yes | Re-record profile |
| TriAttention calibration | `<model>.cal` next to model | yes (`agave calibrate <model.gguf>`) | Re-measured at full cost; outside cache dir and backup tier |
| Previous binary after `agave update` | `<exe>.bak` beside the executable | no (re-download previous release) | Bad-deploy rollback copy; one generation only, refreshed on each successful-verdict install |
| Sampling settings and stats toggle | browser `localStorage` (`agave_temperature`, `agave_top_p`, `agave_max_tokens`, `agave_show_stats`) | yes (re-set in UI) | Resets to defaults; client-side, outside backup tier |
| System prompt | browser `sessionStorage` (`agave_system_prompt`) | only by retyping | Cleared when tab closes (intentional); do not rely on it |
| Per-conversation drafts | browser `sessionStorage` (`agave_draft:<conversation id>`) | only by retyping | Unsent text, cleared on send/delete/clear; tab-scoped by design |

Only the first four cannot be rebuilt; everything else is cache. Calibration files (named after the model) and browser state (client-side) sit outside the cache directory and backup tier.

All server writes go through `src/durable_file.zig`: write sibling `*.tmp.<pid>`, `fsync`, `rename` over live path, `fsync` parent directory. Mid-write crashes leave the prior file intact, so the live file is always complete and plain file copies are consistent backups (tested in `src/durable_file.zig`). The pid prevents concurrent processes from clobbering each other's temp files; under `--sim-clock-ms`, a per-process call counter replaces pid so simulated crashes leave reproducible temp files.

Verified properties:

- **Hub downloads** (`src/pull.zig`): `fsync` blob before marking complete, verify byte count, and delete blobs failing the GGUF magic check; killed downloads resume rather than publishing truncated models. Snapshot and convenience symlink publishes `fsync` the parent directory after the rename (`durable.syncParent`), so a crash cannot drop the link or resurrect its previous target while the fsynced blob survives.
- **Quarantine** (`src/server/conv_store.zig`): an unparseable conversation store is renamed (or copied if rename fails) to `{path}.corrupt` with a parent-directory `fsync` before reusing the live path. Additional quarantines take `{path}.corrupt.1` up to 8 slots per kind; if full, persistence disables and reports instead of overwriting a slot.
- **Pre-deletion snapshot** (`snapshotBeforeDelete`, `src/server/conv_store.zig`): deleting a conversation (`POST /v1/conversations`, `action=delete`) or clearing the active one (`/clear`, `/reset`) first persists a snapshot of the store as it is at that moment to `{path}.deleted[.N]` beside the live path, then persists the deletion. The snapshot covers the mutation the delete itself makes (messages leaving the live store on disk, in-process copies wiped by the save): if the deletion save then fails (500, ledger-recorded, in-memory store rolled back in-process), the pre-delete bytes already survive beside the live path, and `backup` copies them to the tier, where `restore` can install one. Best-effort and non-blocking: a snapshot failure logs that recovery relies on the backup tier alone and the deletion proceeds. Restoring it brings back the pre-delete store including any changes made since; inspect before restoring when that matters. Live-path `.deleted` slots expire after 24 hours (`deleted_snapshot_retention_sec` in `src/server/conv_store.zig`), after which deletions reuse the oldest expired slot; backup-tier copies follow `AGAVE_KEEP_SNAPSHOT`.
- **Non-corrupt load failures** (`loadConversationsLocked`, `src/server/server.zig`): disable persistence for that run instead of overwriting with an empty list. An unreadable envelope version stays untouched at the live path (not quarantined) with persistence disabled, protecting newer stores on downgrade.
- **Cap overflow and duplicate IDs** (`preserveOverflow`, `src/server/conv_store.zig`): stores over load caps (100 conversations, 1000 messages each) are capped rather than rejected, so load first copies the full original to `{path}.overflow` (same 8-slot rule: `{path}.overflow.1`, etc.) before the next save writes only the capped subset. Duplicate conversation IDs keep the first record, drop later ones, and trigger the same `{path}.overflow` copy.
- **Relocated or disabled store**: `--conv-store PATH` moves the store; `--no-conv-store` keeps conversations in memory only. Pass `--store PATH` to the backup script for relocated stores.
- **Atomic backups** (`copy_atomic` in `scripts/conv-store-backup.sh`): sibling tmp, file `sync`, rename, destination-dir `sync`. Missing `sync` fails the backup.
- **Self-update rollback** (`src/update.zig` `keepPreviousBinary`): before `replaceVerified` installs a new binary, the replaced binary is copied to `<exe>.bak` beside it through the same atomic-create (tmp + rename) plus file-and-parent fsync as the install itself, so a bad deploy rolls back by restoring that copy and a crashed or failed copy leaves the earlier `.bak` byte-complete. One generation only; a refused verdict never touches it, and an unreadable previous binary fails the install rather than reporting `replaced` with no rollback copy.

## Permissions

Message content is owner-only user data:

- The server writes the live store, quarantine copy, and overflow sidecar with mode `0600` (`durable_file.replacePrivate`), and tightens older `0644` stores to `0600` on load.
- The backup script sets its backup directory to `0700` and each copy to `0600` before rename regardless of umask (enforced by self-test).

## RPO and RTO

| Disaster | RPO | RTO | Notes |
|---|---|---|---|
| Host or instance loss, no backup | the whole store | n/a | Total loss of conversations |
| Host or instance loss, backups current | last server save | seconds to restore a small file | Server refuses stores over 64 MiB; `verify` and `restore` reject them first |
| `docker compose down -v` | the whole store | n/a | Deletes the volume |
| Malicious or accidental deletion | last backup taken | same | Only if backups were taken |
| Logical corruption (bad build writing wrong but well-formed store) | interval between backups | seconds to restore | `verify` checks structure, not meaning; see below |
| Mass API deletion + retention window | interval between backups | seconds to restore | Dated copies are the only evidence; they rotate on `AGAVE_KEEP` (logged) |
| Single conversation deleted or cleared | seconds | seconds to restore | `{store}.deleted` is written before overwrite; restoring reverts later changes too |
| Bad deploy (store) | none expected | n/a | Envelope version 1 validated on load; unreadable versions stay in place, not quarantined |
| Bad deploy (`agave update`) | previous binary | seconds | Restore `<exe>.bak` beside the executable (see Rollback below); a forward-only format bump has no store down-path |
| Stale SSD spill after crash | n/a (cache) | next init | Leftover `--kv-ssd-path` file is deleted at init before reopening; no prompt data to restore, KV re-derives from the prompt |

RPO is "last server save", not "last token": the server saves once per completed turn (user + assistant messages together), so a mid-generation crash loses at most the in-flight turn (including the user message). A save that fails (disk full, permission lost) answers 500 for that turn instead of acking it: the turn stays in memory only until a later save lands, and `agave_conv_store_save_failures_total` counts the failures. Streamed turns already sent their 200 headers, so they record 500 in the replay ledger and count here instead.

There is no point-in-time recovery beyond the backup tier (each save replaces the live file). Valid JSON with envelope version 1 and balanced braces but mangled content passes `verify` and enters the next backup, so backup frequency sets RPO for logical corruption.

## Back up

```bash
scripts/conv-store-backup.sh path      # where the store is
scripts/conv-store-backup.sh backup    # copy + verify + prune old
scripts/conv-store-backup.sh --store /srv/agave/conversations.json backup
```

`backup` resolves the store path like the server, copies atomically (tmp + rename), verifies the copy, also copies `.corrupt`, `.overflow`, and `.deleted` sidecars when present, and prunes. It exits nonzero on any failure.

For servers started with `--conv-store PATH`, pass `--store PATH` before `backup`, `check`, `restore`, or `path` (overrides `XDG_CACHE_HOME`), or set `AGAVE_STORE=PATH` (commented in the systemd template; `--store` wins if both are set). Without it, the script targets the wrong path or fails on a missing file.

Two-tier retention:

| Kind | Name | Retained by | Default |
|---|---|---|---|
| Dated backup | `conversations-<stamp>.json` | `AGAVE_KEEP` | 14 |
| Quarantined store, overflow store, pre-deletion store, pre-restore snapshot | `conversations-corrupt-<stamp>.json`, `conversations-overflow-<stamp>.json`, `conversations-deleted-<stamp>.json`, `conversations-prerestore-<stamp>.json` (numbered sidecars end in `-<slot>.json`) | `AGAVE_KEEP_SNAPSHOT` per kind | 5 |

Dated rotation never prunes the newest dated copy that verifies: an oversize or truncated live store fails `verify` hourly, and count-only pruning would evict the last good copy within `AGAVE_KEEP` runs. Unverified copies ahead of it still rotate by count. Dated rotation never touches snapshots. Snapshots rotate per kind (`AGAVE_KEEP_SNAPSHOT` is a floor for each of the four kinds, at most 4× files total). Unchanged sidecars are copied once so repeated runs do not evict earlier sidecars. Pruning matches only the exact patterns above.

Before deleting any rotated file, the script logs its name, size, and envelope version in `{backup dir}/.conversations-rotated.log` (tagged `pruned` or `pruned snapshot`). The log holds no conversation text, sits outside both tiers, and never rotates. `check` reads it and flags a tier that has the log with no dated backups (external deletion rather than unprimed).

Destination is `AGAVE_BACKUP_DIR` (default `$HOME/.agave-backups`). **Place it on a different filesystem than the cache directory.** `backup` and `check` refuse if both share a filesystem (`df -P` device and mount, preventing Docker named volumes and host bind mounts on the same device from looking distinct) and name the device. Set `AGAVE_ALLOW_SAME_FS=1` to override (e.g., for testing). The check is filesystem-level, not disk-level (two partitions on one disk pass). `restore` skips this check.

A second local filesystem is still one failure domain (and the backup unit runs as the server user, which can delete both). Copy the tier off-host on an operator-managed schedule whose destination credentials the server user cannot access (second host, restricted object store, or offline removable disk):

```bash
# Example only: replace the destination with the operator's own. Run from
# the host scheduler, not from inside the backup unit, so a compromised
# server user cannot reach the destination credentials.
rsync -a --delete --chmod=F600,D700 "$AGAVE_BACKUP_DIR"/ backup@second-host:/srv/agave-backups/
```

`--delete` mirrors rotation (off-host RPO stays bounded by `AGAVE_KEEP`); without it, the off-host copy grows unbounded. Either way, the destination must not be writable by the server user. To restore from off-host, point `AGAVE_BACKUP_DIR` at it and run `verify` then `restore` (same layout).

The script is idempotent and safe while serving; run it on a schedule (cron or systemd timer).

`scripts/systemd/agave-conv-store-backup.service` and `agave-conv-store-backup.timer` run hourly (`backup`, `check`, and `drill`, retrying failures), with `Persistent=true` to catch up after missed `:17` runs and a UTC-qualified calendar trigger to avoid a 2-hour DST fall-back gap. Before enabling, edit `User=` and `AGAVE_BACKUP_DIR` and create both (`useradd --system`, `install -d -o <user> -g <user> -m 0700`); missing ones fail unit start. Nothing in this repo installs or enables them. Prefix installs (`zig build --prefix /usr/local`) and the container image ship the script at `/usr/local/bin/conv-store-backup.sh` and units at `/usr/local/lib/systemd/system/`; from a source checkout, install all three (missing script fails with `203/EXEC`):

```bash
install -Dm0755 scripts/conv-store-backup.sh /usr/local/bin/conv-store-backup.sh
install -Dm0644 scripts/systemd/agave-conv-store-backup.service \
  /etc/systemd/system/agave-conv-store-backup.service
install -Dm0644 scripts/systemd/agave-conv-store-backup.timer \
  /etc/systemd/system/agave-conv-store-backup.timer
install -Dm0644 scripts/systemd/agave-backup-alert@.service \
  /etc/systemd/system/agave-backup-alert@.service
systemctl daemon-reload
systemctl enable --now agave-conv-store-backup.timer
```

For systemd server hosting, `scripts/systemd/agave.service` (also shipped under `lib/systemd/system/`) defaults to loopback bind and names `AGAVE_MODEL` (`/srv/agave/model.gguf`; align `ReadOnlyPaths=`). Both server and backup units pin `XDG_CACHE_HOME=/var/lib/agave/.cache` (after `EnvironmentFile=` in the server unit so it cannot drift alone), because systemd's `CacheDirectory=` sets `$CACHE_DIRECTORY` rather than `XDG_CACHE_HOME`. `OnFailure=` must stay in `[Unit]` (`[Service]` ignores it). Create the `agave` account, edit `AGAVE_MODEL`, install, and enable all three:

```bash
install -Dm0644 /usr/local/lib/systemd/system/agave.service \
  /etc/systemd/system/agave.service
install -Dm0644 /usr/local/lib/systemd/system/agave-backup-alert@.service \
  /etc/systemd/system/agave-backup-alert@.service
systemctl daemon-reload
systemctl enable --now agave.service agave-conv-store-backup.timer
```

## Know whether the backup ran

Verify the backup tier is active and readable:

```bash
scripts/conv-store-backup.sh check      # exit 0 = the tier is a recovery path
```

`check` fails if:
- the backup directory is missing or holds no dated backups;
- the newest dated backup is older than `AGAVE_MAX_AGE_HOURS` (default 26);
- any retained dated backup fails verification;
- the backup directory shares a filesystem with the store (skipped when the store path cannot be resolved or is absent on a recovery host);
- any snapshot sidecar (`.corrupt`, `.overflow`, `.deleted`, `.prerestore`) fails verification (each bad file is named and kept, since it is the only copy).

Schedule `check` alongside backups (at least monthly for daily backups; `AGAVE_MAX_AGE_HOURS` must exceed the backup interval) and alert on nonzero exit.

`check` verifies in place; `drill` tests the actual restore install path (copy, tighten permissions, verify installed result) against a scratch store inside the backup directory, then deletes it. The live store is never touched, so `drill` is safe on a schedule (hourly in the shipped systemd unit, or at least monthly for daily backups):

```bash
scripts/conv-store-backup.sh drill
```

`agave-conv-store-backup.service` runs `backup`, `check`, and `drill` sequentially and triggers `OnFailure=agave-backup-alert@%n.service`. `scripts/systemd/agave-backup-alert@.service` logs a greppable journal error; override `ExecStart` with a drop-in for mail or webhook delivery (none is shipped in-repo).

```cron
# Hourly backup, freshness checked every run: a nonzero exit is the alert.
# Pin CRON_TZ=UTC: an unpinned hourly entry follows the host zone, so across a
# fall-back DST transition the repeated local hour fires twice (two absolute
# hours apart, or one hour apart for a wall-clock minute inside the repeated
# hour) and across spring-forward a wall-clock hour is skipped entirely.
# The hourly cadence is an elapsed-time promise, not a local wall-clock one,
# and UTC has no DST gaps or repeats. `CRON_TZ` is honored by cronie and
# Vixie cron; busybox crond ignores it, so set TZ=UTC in the crontab-wide
# environment there instead.
CRON_TZ=UTC
17 * * * * AGAVE_BACKUP_DIR=/mnt/backup/agave $HOME/agave/scripts/conv-store-backup.sh backup
23 * * * * AGAVE_BACKUP_DIR=/mnt/backup/agave $HOME/agave/scripts/conv-store-backup.sh check
29 * * * * AGAVE_BACKUP_DIR=/mnt/backup/agave $HOME/agave/scripts/conv-store-backup.sh drill
```

In Compose, the store sits in `agave-cache` and the image ships `/usr/local/bin/conv-store-backup.sh`. Mount `AGAVE_BACKUP_DIR` outside `/home/agave` (a 64 MiB tmpfs in `docker-compose.yml` wiped on `docker compose up`):

```bash
docker run --rm --entrypoint conv-store-backup.sh \
  -v agave-cache:/home/agave/.cache:ro \
  -v "$PWD/backups:/backups" \
  -e AGAVE_BACKUP_DIR=/backups \
  agave:local backup
```

Or through compose, which runs `backup`, `check`, and `drill` in sequence:

```bash
docker compose --profile backup run --rm backup
```

Schedule that hourly on the host and alert on nonzero exit. `backups/` at repo root is gitignored (holds plaintext prompt history). For restore, drop `:ro`; the host backup directory must be writable by uid `10001`. Alternatively, bind-mount the cache to a host path (`AGAVE_CACHE_DIR=./.agave-cache`, gitignored) and run the script on the host. The volume survives container replacement, not `docker compose down -v` or a pruned Docker data root.

## Restore

```bash
scripts/conv-store-backup.sh verify ~/.agave-backups/conversations-20260927T120000Z.json
scripts/conv-store-backup.sh restore ~/.agave-backups/conversations-20260927T120000Z.json
docker compose restart agave
```

Pass `--store PATH` if the server uses `--conv-store PATH`. Stop the server first (`docker compose stop agave` or equivalent); otherwise its in-memory store overwrites the restored file on the next save.

`restore` verifies the source (rejecting truncated, unbalanced, oversize, or wrong-envelope-version files), snapshots the live store to `{backup dir}/conversations-prerestore-<stamp>.json`, installs atomically via tmp + rename, and verifies the installed file. Restart the server; if it still cannot parse the file, it leaves it in place rather than dropping it.

Envelope version is parsed from the top-level `"version"` integer key (matching `json.extractIntField`), not matched anywhere in the file (so quoted `"version":1` inside message text cannot spoof it); quoted string values (`"version":"1"`) are also rejected.

`restore` accepts any verifying file, including pre-deletion snapshots:

```bash
scripts/conv-store-backup.sh verify ~/.agave-backups/conversations-deleted-20260927T120000Z.json
scripts/conv-store-backup.sh restore ~/.agave-backups/conversations-deleted-20260927T120000Z.json
```

A pre-deletion snapshot restores the whole store as of the delete (reinstating or undoing later changes; the pre-restore snapshot is the undo). `{store}.deleted` and `.deleted.N` beside the live path hold the same pre-delete copies within the 24-hour retention window.

## Verify the restore path

The full backup/restore path runs in CI and locally:

```bash
zig build conv-store-backup-test     # backup, verify, reject-truncated,
                                    # reject-other-envelope-version,
                                    # reject-version-quoted-in-content,
                                    # reject-quoted-version,
                                    # reject-missing-version,
                                    # format-version drift guard,
                                    # load-cap drift guard, reject-oversize,
                                    # restore, pre-restore snapshot,
                                    # retention, retention scope,
                                    # snapshot rotation record,
                                    # sidecars, pre-deletion sidecars,
                                    # same-filesystem refusal,
                                    # check fresh/missing/stale,
                                    # check rejects a shared filesystem,
                                    # check reads the snapshot tier,
                                    # check without a store,
                                    # --store override, whole help text,
                                    # per-kind snapshot retention,
                                    # slot+collision snapshot names,
                                    # stale tmp cleanup,
                                    # stale drill scratch cleanup,
                                    # check verifies every dated copy
scripts/conv-store-backup.sh --self-test   # same, standalone
```

`zig build check` runs `conv-store-backup-test`.

The self-test also guards against drift between the script and `src/server/conv_store.zig` for `STORE_FORMAT_VERSION` (`format_version`) and `MAX_STORE_BYTES` (`max_store_bytes`, ~64 MiB). `verify` rejects oversize stores before the character-by-character brace scan, and `restore` refuses them before snapshotting or overwriting a good live store. On an oversize store, `backup` keeps the unverified copy for inspection, still copies sidecars and prunes so quarantined and pre-deletion sidecars are not stranded, then exits nonzero.

Not covered by the self-test: a store rejected by the running server for a reason outside `verify`'s checks (such files stay at the live path, but verifying that requires a running server).

## Configuration and secrets

`AGAVE_API_KEY` and `HF_TOKEN` exist only in `.env` (gitignored, never in the image) and process environment (`docs/THREAT_MODEL.md`), never in the cache volume or backups. A lost `.env` requires issuing a new key and updating clients; rotate by editing `.env` and running `docker compose up -d`. Keep copies in an external password manager.

## Rollback

`agave update` keeps the replaced binary at `<exe>.bak` (same directory, mode `0755`, fsynced with its parent). To roll back a bad deploy:

```bash
cp agave.bak agave   # beside the installed binary; then restart the service
```

One generation only: the next `agave update` overwrites `.bak` with the then-current binary, so rolling back twice (update, update, expect the first binary) re-downloads the older release instead. A refused update (checksum mismatch, untrusted URL, current) never touches `.bak`.

Store rollback across a format bump has no down-path: `verify` and the server both reject envelope versions other than 1, and a newer store stays at the live path with persistence disabled rather than being quarantined, so downgrading after a bump that wrote version 2 loses writes made since until the new binary returns. Forward-fix (ship a build that reads version 2) or restore the last version-1 backup, accepting the RPO between it and the bump.

## Out of scope

Encryption at rest for the conversation store (plaintext prompts by design; `docs/THREAT_MODEL.md`, T6). Backups inherit this; place `AGAVE_BACKUP_DIR` on an encrypted filesystem.
