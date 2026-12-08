# Durability and Recovery

What Agave keeps on disk, what survives losing it, and how to get it back.
Written against the code and config in this tree; where a guarantee depends on
something outside the repository, that is said plainly.

## State inventory

Everything durable lives under the cache directory (`config.cacheDir`):
absolute `$XDG_CACHE_HOME/agave/`, else `$HOME/Library/Caches/agave/` on
macOS, else `$HOME/.cache/agave/`. In the compose image that is
`/home/agave/.cache/agave/`, inside the `agave-cache` volume mounted at
`/home/agave/.cache`.

| State | Path | Regenerable | Consequence of loss |
|---|---|---|---|
| Conversation store | `<cache>/agave/conversations.json` | no | Web-UI conversations gone for good |
| Quarantined store | `<cache>/agave/conversations.json.corrupt` | no | Only remaining copy of a store the server could not parse |
| Overflow store | `<cache>/agave/conversations.json.overflow` | no | The part of a store past the load caps, which the next save overwrites |
| Pre-deletion store | `<cache>/agave/conversations.json.deleted` | no | The store as it stood just before a conversation was deleted or cleared, which the delete then overwrote |
| Hub model blobs | `<cache>/huggingface/` | yes, `agave pull` re-downloads | Bandwidth and time only |
| Hub model symlinks | `<cache>/agave/models/{org}/{repo}` | yes, `agave pull` recreates them | A convenience path, nothing else |
| Vulkan pipeline cache | `<cache>/agave/vk_pipeline_cache.bin` | yes, rebuilt on first run | One slower startup |
| SSD KV spill (`--kv-tiers vram+ram+ssd`) | `--kv-ssd-path` (caller-supplied, relative) | yes, cache only | Prompt-derived KV blocks, deleted on cache close. Not conversation state, never backed up |
| Expert profile | caller-supplied path | yes | Profile re-recorded |
| TriAttention calibration | `<model>.cal`, next to the model | yes, `agave calibrate <model.gguf>` | Re-measured at full cost, and it is not in the cache dir, so the backup tier never covered it |
| Sampling settings and stats toggle | browser `localStorage`, keys `agave_*` | yes, re-set in the UI | Defaults, so losing it costs nothing. The backup script cannot reach it: it is per-browser state on the client, not a file the server writes |
| System prompt | browser `sessionStorage`, key `agave_system_prompt` | only by retyping it | Gone when the tab closes. Scoped to the tab on purpose so prompt text does not outlive it, so the durability answer is "do not rely on it" rather than "back it up" |

Only the first four cannot be rebuilt. Everything else is a cache with a
rebuild path, so this document is about the conversation store.

Two paths in that table sit outside the cache directory, which is why
nothing in this document's backup tier reaches them: the calibration file is
named after the model, and browser state is not on this host at all. Both are
listed so the inventory is complete, not because the tier could hold them.

Writes for all of them go through `src/durable_file.zig`: write a sibling
`*.tmp.<pid>`, `fsync`, `rename` over the live path, `fsync` the parent
directory. A crash mid-write leaves the previous file intact, and a file at the
live path is always complete. The pid in the tmp name keeps two processes
replacing the same path from truncating or renaming each other's bytes. Under
`--sim-clock-ms` the tmp name carries a per-process call counter instead of
the pid, so a simulated crash leaves a leftover tmp a replay reproduces. That
property is what makes a plain file copy a consistent backup, and it is pinned
by the tests in `src/durable_file.zig`.

Other verified properties, so a future pass leaves them alone:

- Hub downloads `fsync` the blob before advertising it complete
  (`src/pull.zig`), verify the byte count, and delete a blob that fails the
  GGUF magic check. A killed download resumes rather than advertising a
  truncated model.
- A conversation store that fails to parse is quarantined by rename (or, if
  the rename fails, by writing a copy) to `{path}.corrupt` before the live path
  is reused, so a bad parse never destroys the only copy
  (`src/server/conv_store.zig`). The rename is followed by a parent-directory
  `fsync`: the quarantined bytes are the only copy, and without it a crash
  could drop the new entry and resurrect the corrupt live path. A second quarantine takes `{path}.corrupt.1`
  rather than replacing the first: each holds a different store, and each is the
  only copy of it. Up to 8 slots per kind are kept, and a full set is reported
  with persistence disabled rather than overwriting one of them.
- Deleting a conversation (`POST /v1/conversations` with `action=delete`), or
  clearing the active one (`/clear`, `/reset`), is the other way state leaves
  the live path. The mutation persists a store without those messages, so the
  live file stops being a recovery path for them in the same request that erases
  them, and only a backup taken before that moment still holds them. Every one
  of those paths copies the store aside first, at `{path}.deleted`
  (`snapshotBeforeDelete`, `src/server/conv_store.zig`), which `backup` then
  carries with the other sidecars. The snapshot is best-effort and never blocks
  the delete: a failure is logged and the deletion proceeds, so a log line
  saying the recovery window is the backup tier alone is the signal that the
  copy is missing. It holds the store as it was *before* the delete, so
  restoring it brings back the erased conversation along with anything else
  that changed since; read it before installing it when that difference
  matters. The live-path copy is kept for 24 hours
  (`deleted_snapshot_retention_sec` in `src/server/conv_store.zig`): past
  that window the next deletion reuses the oldest expired slot, so content
  the user erased does not sit beside the live store indefinitely. The
  backup tier keeps its own dated copies on `AGAVE_KEEP_SNAPSHOT`.
- Any load failure other than corruption disables persistence for that run
  instead of overwriting the file with an empty list (`src/server/server.zig`,
  `loadConversationsLocked`). A store whose envelope version this build does
  not read is intact, not corrupt: it is left at the live path and persistence
  is disabled, so a downgrade to an older agave does not rename the newer
  build's store aside and replace it with an empty one.
- A store over the load caps (100 conversations, 1000 messages each) is capped
  rather than rejected, and the next save writes back only what loaded. So the
  load writes the whole original to `{path}.overflow` first: without it, the
  part past the caps is destroyed by the first save and the backup taken after
  that save never saw it (`src/server/conv_store.zig`, `preserveOverflow`). A
  second capped store takes `{path}.overflow.1` instead of overwriting the
  first, by the same slot rule as the quarantine copy.
- A conversation id is the store's primary key, so a store carrying the same id
  twice keeps the first record and drops the later one, which no lookup could
  reach behind it. The drop is treated like a cap overflow: the whole original
  goes to `{path}.overflow` before the next save overwrites the live path.
- `--conv-store PATH` points the store anywhere; `--no-conv-store` keeps
  conversations in memory only. The backup script follows a relocated store
  with `--store PATH`.
- The backup copy uses the same discipline as the server: a sibling tmp,
  `sync` on the file, rename, then `sync` on the destination directory, so a
  power loss cannot leave a backup directory that verifies while holding no
  backup. A missing `sync` command fails the backup rather than passing it
  (`copy_atomic` in `scripts/conv-store-backup.sh`).

## Permissions

Message content is user data, so every copy of the store is owner-only:

- The server writes the live store, the quarantine copy, and the overflow
  sidecar with mode `0600` (`durable_file.replacePrivate`), and tightens a
  store written by an older agave to `0600` on load, so an upgrade does not
  leave a `0644` store behind.
- The backup script locks its own backup directory to `0700` and restricts
  each copy to `0600` before the rename publishes it, whatever umask the
  operator runs with. The self-test fails if a backup is not `0600`.

## RPO and RTO

| Disaster | RPO | RTO | Notes |
|---|---|---|---|
| Host or instance loss, no backup | the whole store | n/a | Total loss of conversations |
| Host or instance loss, backups current | last server save | seconds to restore a small file | The server refuses to load a store over 64 MiB, so `verify` and `restore` reject one before it reaches the live path |
| `docker compose down -v` | the whole store | n/a | Deletes the volume |
| Malicious or accidental deletion | last backup taken | same | Only if backups were taken |
| Logical corruption (a bad build writing a wrong but well-formed store) | the interval between backups | seconds to restore | `verify` checks structure, not meaning; see below |
| Mass deletion through the API, then the usual retention window | the interval between backups | seconds to restore | The live store looks like one the server never had, so the dated copies of the deleted conversations are the only evidence. They rotate on `AGAVE_KEEP`; the rotation log names what went |
| A single conversation deleted or cleared | seconds | seconds to restore | Every such request writes `{store}.deleted` beside the live store before overwriting it, so the deleted messages survive the request itself. Restoring that copy brings back everything that changed since it was taken too |
| Bad deploy | none expected | n/a | The on-disk envelope is version 1 and validated on load; an unreadable version is left in place, not silently reinterpreted and not quarantined, so a downgrade keeps the newer build's store for the build that wrote it |

RPO is "last server save", not "last token": the server persists once per
completed turn (user and assistant messages together), so a crash
mid-generation loses at most the turn in flight, user message included.
Schedule the backup at whatever interval matches how much an in-flight
turn costs.

There is no point-in-time recovery beyond the backup tier. Each save replaces
the live file, so the tier is the only history. A store that is valid JSON,
carries envelope version 1, and has balanced braces but is *wrong* (a title
mangled, a message attributed to the wrong conversation) passes `verify` and
will be copied into the next backup, so backup frequency is the RPO for that
class of corruption. Keep the frequency low enough for that to be tolerable.

## Back up

```bash
scripts/conv-store-backup.sh path      # where the store is
scripts/conv-store-backup.sh backup    # copy + verify + prune old
scripts/conv-store-backup.sh --store /srv/agave/conversations.json backup
```

`backup` resolves the path the same way the server does, copies through a
temporary file and renames (so a killed backup never leaves a partial file
that a later restore would install), verifies the copy, also copies a
`.corrupt` or `.overflow` store when one exists, and prunes. It exits nonzero
on every failure; it has no quiet failure mode.

A server started with `--conv-store PATH` writes its store wherever it was
told, which the environment-based resolution above cannot see. Pass
`--store PATH` to `backup`, `check`, `restore`, or `path` for that
deployment; the flag goes before the command and wins over
`XDG_CACHE_HOME`. Without it the job either backs up a path nothing writes or
fails on a missing file, and a store the operator moved is the one kind of
state here with no protection at all. A scheduling unit that cannot pass
`--store` sets `AGAVE_STORE=PATH` instead (the systemd template below
carries it commented out); `--store` still wins when both are set.

Retention has two tiers, because the kinds of file in the backup
directory are not interchangeable:

| Kind | Name | Retained by | Default |
|---|---|---|---|
| Dated backup | `conversations-<stamp>.json` | `AGAVE_KEEP` | 14 |
| Quarantined store, overflow store, pre-deletion store, pre-restore snapshot | `conversations-corrupt-<stamp>.json`, `conversations-overflow-<stamp>.json`, `conversations-deleted-<stamp>.json`, `conversations-prerestore-<stamp>.json` (numbered sidecars end in `-<slot>.json`) | `AGAVE_KEEP_SNAPSHOT` per kind | 5 |

Rotation of dated backups never touches the snapshot tier: a quarantined store
is a file the server could not parse, an overflow store is the part a capped load
dropped, a pre-deletion store is the only copy of a conversation the API erased,
and a pre-restore snapshot is the only undo for a restore installed by mistake.
The snapshot tier rotates per kind, never across kinds, so a run of one kind
cannot evict the last copy of another: `AGAVE_KEEP_SNAPSHOT` is a floor for
each of the four kinds (at most four times that many files in the tier).
An unchanged sidecar is copied once: the server
leaves it beside the live store, so re-copying it every run filled the tier
with identical bytes and pushed the only tier copy of a sidecar the operator
had since removed there out by rotation.

Pruning matches the exact names above, so it never deletes a file this script
did not create.

Every dated backup and every snapshot copy that leaves its tier is recorded in
`{backup dir}/.conversations-rotated.log` before it is removed: the file name,
its size, and the envelope version read from it, one line per removal, tagged
`pruned` for the dated tier and `pruned snapshot` for the snapshot tier.
Rotation is the deletion path this system has, and a store deleted from the
live path is indistinguishable from one the server never had: without the
record, the dated copies of deleted conversations are rotated away on schedule
and the loss becomes permanent with nothing left naming what was there. The
snapshot tier is recorded for the same reason, and it matters more there: a
dated copy going is one point in time fewer, while a quarantined, overflow,
pre-deletion, or pre-restore copy going is the last copy of state the live path
does not hold.
The record carries no conversation text, is written outside both tiers, and is
never itself rotated. `check` reads it, and a tier holding the log with no
dated backup in it was emptied by something other than this script, which it
reports instead of calling the tier unprimed.

Destination is `AGAVE_BACKUP_DIR`, default `$HOME/.agave-backups`. **Set it to
a different filesystem than the cache directory.** A backup on the same disk
protects against a bad save, not against losing the disk, which is the case
that matters, so `backup` refuses to run when both resolve to the same
filesystem (`df -P` device and mount) and names the device, and `check` reaches the same
conclusion from the same test. The mount compare is what keeps a Docker
named volume (one device, its own mount point) and a host bind mount onto
that same device from reading as two filesystems. `AGAVE_ALLOW_SAME_FS=1` overrides both
refusals when that tradeoff is deliberate, for instance while testing. The
check is filesystem-level, not disk-level: two directories on different
partitions of one disk pass it and do not survive losing the disk.
`restore` makes no such check: it installs at the live path wherever the
tier was read from.

A different filesystem on the same host is still the same failure domain:
losing the host, the account, or the disk loses the live store and its
tier together, and the backup unit runs as the server user, so that
credential can delete both. Copy the tier off the host on a schedule the
host does not control the destination of. This repository provisions no
such destination; the operator supplies one (a second host, an object
store the backup user cannot delete from, a removable disk kept
elsewhere) and copies with whatever client that destination already
has. Copying the whole tier is enough, because `restore` reads any file
that verifies and `check` verifies the copies it finds:

```bash
# Example only: replace the destination with the operator's own. Run from
# the host scheduler, not from inside the backup unit, so a compromised
# server user cannot reach the destination credentials.
rsync -a --delete --chmod=F600,D700 "$AGAVE_BACKUP_DIR"/ backup@second-host:/srv/agave-backups/
```

`--delete` mirrors the tier, including rotation: a pruned dated copy
leaves the off-host tier too, so the off-host RPO for a deleted
conversation is still bounded by `AGAVE_KEEP` on the tier that was copied.
Without `--delete` the off-host copy keeps pruned points in time and
grows without bound. Either way the destination account must not be
writable by the server user that runs `backup`; a copy the same
credential can delete is a second copy, not a second failure domain.
Restore from the off-host tier by pointing `AGAVE_BACKUP_DIR` at it and
running `verify` before `restore` (Restore below); the tier layout is
the same.

Put it on a schedule (cron, systemd timer, whatever the host runs). The script
is idempotent and safe to run while the server is serving.

`scripts/systemd/agave-conv-store-backup.service` and
`agave-conv-store-backup.timer` are that schedule for a systemd host: an
hourly run that also runs `check` and retries a failed run, with
`Persistent=true` so a host that was off at :17 backs up at the next boot
instead of waiting for the next hour. The calendar trigger is UTC-qualified
because the hourly cadence is elapsed time; an unqualified trigger would use
the host zone and skip the repeated wall-clock hour at a fall-back transition,
leaving a two-hour absolute gap. Edit `User=` and `AGAVE_BACKUP_DIR` in
the service before enabling it, and create the account and the directory it
names (`useradd --system` for the user, `install -d -o <user> -g <user> -m 0700`
for the destination). A missing one fails the unit at start, not at the first
backup. Nothing in this repository installs or starts them: a prefix install
ships the script in `bin/` and the units under `share/systemd/system/`, and
the operator copies the units into `/etc/systemd/system/` and enables them.

The unit runs `/usr/local/bin/conv-store-backup.sh`. A prefix install
(`zig build --prefix /usr/local`, and the container image) puts the script
there. From a source checkout without a prefix install, place the script as
well as the two unit files:

```bash
install -Dm0755 scripts/conv-store-backup.sh /usr/local/bin/conv-store-backup.sh
install -Dm0644 scripts/systemd/agave-conv-store-backup.service \
  /etc/systemd/system/agave-conv-store-backup.service
install -Dm0644 scripts/systemd/agave-conv-store-backup.timer \
  /etc/systemd/system/agave-conv-store-backup.timer
systemctl daemon-reload
systemctl enable --now agave-conv-store-backup.timer
```

After a prefix install the same three units are at
`/usr/local/share/systemd/system/` (script already in
`/usr/local/bin/conv-store-backup.sh`). Without the script every run fails
203/EXEC, which reads like a stopped backup job rather than a missing
install.

Running the server itself under systemd is `scripts/systemd/agave.service`
(shipped to the same `share/systemd/system/` path): it defaults to a
loopback bind, names the model path in `ExecStart`, and keeps the store
under the service user's `HOME` so this timer covers it. Both units pin
`XDG_CACHE_HOME=/var/lib/agave/.cache` (the server unit after its
`EnvironmentFile=`, so that file cannot move the store alone): systemd
exposes `CacheDirectory=` as `$CACHE_DIRECTORY` and does not derive
`XDG_CACHE_HOME` from it, so an unpinned server and timer agree on the
store path only while both guess `$HOME/.cache` from the same account,
and an `XDG_CACHE_HOME` set for the server alone silently leaves the
timer backing up a path nothing writes. `OnFailure=` sits in `[Unit]`
for the same reason: in `[Service]` systemd ignores it, and a failed
backup alerts nobody. Copy it alongside
the two backup units, edit `AGAVE_MODEL` (the unit spells the path as
`/srv/agave/model.gguf`; point `ReadOnlyPaths=` at the same tree), create
the `agave` account, and enable all three:

```bash
install -Dm0644 /usr/local/share/systemd/system/agave.service \
  /etc/systemd/system/agave.service
systemctl daemon-reload
systemctl enable --now agave.service agave-conv-store-backup.timer
```

## Know whether the backup ran

A backup job that stopped running, or that cannot write its destination, is
indistinguishable from a job with nothing to do. `check` asks:

```bash
scripts/conv-store-backup.sh check      # exit 0 = the tier is a recovery path
```

It fails when the backup directory does not exist, holds no dated backup, holds
a newest backup older than `AGAVE_MAX_AGE_HOURS` (default 26), when any dated
copy no longer verifies (each retained copy is a distinct point-in-time
recovery target, so an older unreadable copy is a hole in the window even
when the newest is fine), or when the tier sits on the same filesystem as the
store. That last one is the case monitoring exists for: a tier moved onto the
cache volume stops every `backup` run at once, and the old copies stay fresh
for a retention window afterwards, so without the check `check` reports a
healthy recovery path for exactly the deployment whose backups stopped being
taken. A store path that cannot be resolved, or whose directory is absent
because the tier is being checked on a recovery host, has no filesystem to
compare against and is not a failure.

`check` also reads the snapshot tier instead of only counting it, and names
each quarantined, overflow, pre-deletion, or pre-restore copy that does not
verify. It fails the run when one does not verify, because the alert keys on
a nonzero exit and a green exit over an unreadable only-copy is the silent
failure this command exists to catch; the file itself is kept, like `backup`
keeps a non-verifying sidecar, because that copy is the only one there is.

Schedule it next to the backup and alert on a nonzero exit; a monthly `check`
against a daily backup is the minimum, since `AGAVE_MAX_AGE_HOURS` has to
exceed the real backup interval to be meaningful.

`check` verifies the newest copy in place. It does not prove a restore works:
the install step (copy to a store path, tighten permissions, verify the
installed result) is what a real restore runs, and `drill` exercises exactly
that against a scratch store under the backup dir, then deletes it. The live
store is never touched, so `drill` is safe to run on a schedule. Run it
hourly next to `check` (the shipped systemd unit does), or at least monthly
against a daily backup.

```bash
scripts/conv-store-backup.sh drill
```

A failed `drill` fails the backup unit the same way a failed `check` does:
no page, no restore, and verification by job exit code alone. That is the
difference between a backup and a hypothesis about one.

The shipped systemd unit (`agave-conv-store-backup.service`) runs `backup`,
`check`, and `drill` as three sequential `ExecStart` lines and names
`OnFailure=agave-backup-alert@%n.service`. The alert template unit
(`scripts/systemd/agave-backup-alert@.service`, installed next to the backup
units) logs a greppable error line to the journal naming the failed unit.
That is the floor, not delivery: override its `ExecStart` with a drop-in
calling the host mail or webhook command so a stopped backup reaches a
person. No address or webhook is named in this repository because none
exists here to name.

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

For the compose deployment the store is inside the `agave-cache` volume. The
image ships this script at `/usr/local/bin/conv-store-backup.sh`, so a
throwaway container can reach it. Point the backup directory somewhere that
outlives the container: `/home/agave` is a 64 MiB tmpfs in
`docker-compose.yml`, so the default `$HOME/.agave-backups` would evaporate on
the next `docker compose up`.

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

Schedule that hourly on the host (cron above) and alert on a nonzero exit.
Without a schedule the compose deployment has a backup command, not backups.

`backups/` at the repo root is gitignored: the tier is plaintext prompt
history, and a `git add -A` must not reach it.

Drop the `:ro` for a restore, which also needs to write the pre-restore
snapshot and the live path. The image runs as uid 10001, so the host backup
directory has to be writable by that uid.

Alternatively bind the cache to a host path (`AGAVE_CACHE_DIR=./.agave-cache`,
which is gitignored) and run the script directly on the host.

The volume outlives a replaced container, so losing the container is not the
disaster. What loses the store is `docker compose down -v` and a pruned Docker
data root, both of which a host-path or separate-filesystem backup survives.

## Restore

```bash
scripts/conv-store-backup.sh verify ~/.agave-backups/conversations-20260927T120000Z.json
scripts/conv-store-backup.sh restore ~/.agave-backups/conversations-20260927T120000Z.json
docker compose restart agave
```

Add `--store PATH` to `restore` when the server was started with
`--conv-store PATH`; without it the restore installs the backup at the
default path and leaves the relocated store untouched. Stop the server
first (`docker compose stop agave`, or however it runs): it holds the store
in memory, and a restore installed under it is overwritten by its next
save.

`restore` verifies the backup before touching anything, refuses a file that is
truncated, unbalanced, over the load cap, or written in a different envelope
version, snapshots the current live store to
`{backup dir}/conversations-prerestore-<stamp>.json` so a wrong restore is
undoable, installs through a temporary file and renames, then verifies what it
installed. Restart the server to load it; a store the current build still
cannot parse is left in place, not dropped, so a failed restore leaves the data
recoverable.

The envelope version is read as the value of the top-level `"version"` key, the
way the server reads it (`json.extractIntField`), not matched anywhere in the
file. Message content is arbitrary user text, and a conversation quoting
`"version":1` used to be enough for a whole-file match to accept a store in
another envelope version: `verify` passed, `restore` installed it over a good
live store, and the server then left it at the live path with persistence
disabled, so the operator had traded a working store for one nothing reads. A
quoted value (`"version":"1"`) is rejected too, since the server never reads it
as a version.

`restore` takes any file that verifies, not only a dated copy, so the
pre-deletion snapshot is an ordinary restore source when a conversation has to
come back:

```bash
scripts/conv-store-backup.sh verify ~/.agave-backups/conversations-deleted-20260927T120000Z.json
scripts/conv-store-backup.sh restore ~/.agave-backups/conversations-deleted-20260927T120000Z.json
```

That copy is the whole store as it was at the moment of the delete, so it also
reinstates every conversation added or deleted since, and the pre-restore
snapshot `restore` writes is the undo for putting the current store back. Read
it first when the difference matters. `{store}.deleted` beside the live path is
the same file before the backup tier has run, and `.deleted.N` holds the older
ones, each kept only inside the 24 hour retention window described above.

## Verify the restore path

A backup that has never been restored is a hypothesis. This repo runs the
whole path in CI and locally:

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

`zig build check` depends on it, so a broken backup or restore fails the gate.

The self-test also compares the script's `STORE_FORMAT_VERSION` against
`format_version` in `src/server/conv_store.zig`. A store format bump that never
reaches the script would otherwise make every `backup` fail after it has
already copied the store, and every `restore` refuse a file the server writes
daily, with the first sign of it being a broken deployment.

It compares `MAX_STORE_BYTES` against `max_store_bytes` the same way. A store
past that cap is well-formed, so it passed `verify` until both grew this check:
`backup` kept copying it, `restore` kept installing it, and the server, which
refuses to load it and disables persistence instead, reported neither. Now
`verify` rejects it on size, before the brace scan that walks a file a
character at a time, and `restore` refuses before it snapshots a good live
store and overwrites it with a copy the server will not read. Reaching this
limit needs roughly 64 MiB of conversation text, so it is a fault and not a
routine path, which is exactly why it needed a check rather than an
assumption. `backup` keeps the unverified copy for inspection and still
exits nonzero, but does not stop there: it copies the sidecars and prunes
before failing, so a store past the cap (which the server leaves frozen at
the live path) does not strand the only copies of quarantined and
pre-deletion state beside it, run after run.

What the self-test does not cover: a restore into a store the current build
rejects at load for a reason neither check can see. The load paths above mean
that copy stays at the live path rather than being dropped, but proving it
needs a running server.

## Configuration and secrets

`AGAVE_API_KEY` and `HF_TOKEN` exist only in the deployment's `.env`
(gitignored, never in the image) and in the process environment
(`docs/THREAT_MODEL.md`). Nothing in the cache volume or the backup tier holds
them, so a lost `.env` means a new key, not a recovered one: every client has
to be updated with the replacement. Rotating is a `.env` edit plus
`docker compose up -d`, which restarts the server. Keep a copy in whatever
password manager the deployment already uses; the repo cannot supply one.

## Out of scope

Encryption at rest for the conversation store: it holds plaintext prompts by
design (`docs/THREAT_MODEL.md`, T6). Backups inherit that; store the backup
directory on an encrypted filesystem.
