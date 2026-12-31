# The conversation cache: where a conversation's state lives

Crucible keeps the attention state of each conversation, so a later turn pays only for its new tokens.

## Three places

| Place | What it holds | Size |
|---|---|---|
| GPU KV pool or slot | Live attention state of running conversations | Dynamic paged segments on all 8 catalog families (`55.6 KiB` to `2.00 MiB` per 64-token page; see [Unified KV pool](UNIFIED_KV_POOL.md)); fixed slot RAM in legacy static-slot mode (about `6.85 GB` per 262,144-token Flash-Next slot) |
| Host cache (`--conversation-cache-mib`) | Turn checkpoints and resume points in RAM | `2.79 MiB` to `163.66 MiB` per full-window paged checkpoint (shorter Inkling 2 and Muse-Glimmer prompts save only live sliding rows; see [Mid-prefill cache checkpoints](SERVER.md#mid-prefill-cache-checkpoints)); about `26.5 KB/token` plus `150 MB` per state in legacy Flash-Next static-slot mode |
| Disk cache (`--state-dir`) | Reusable pages and checkpoints, or legacy states, across restarts | By real size, up to `--state-disk-gib` (`200 GiB` default in `./crucible setup`, `64 GiB` default in `crucible serve`) |

## Choosing a checkpoint interval

A longer `--prefill-checkpoint-interval` leaves wider gaps, so an edit can require more work.
When the host cache fills, wider spacing can also preserve an earlier checkpoint that a shorter
interval would evict.

On Nano, `--conversation-cache-mib 2048` leaves room for 67 full checkpoints. A 310,741-token
prompt has 75 periodic cuts at 4,096 tokens and 37 at 8,192. Turn checkpoints and explicit
breakpoints share the [same budget](SERVER.md#mid-prefill-cache-checkpoints).

To compare intervals, start each run with an empty cache and replay the same edits in the same
order. Compare time to first token and `usage.prompt_tokens_details.cached_tokens` for each
chat completion.

## Pauses between turns

The host cache uses pressure and capacity limits by default (`--cache-idle-minutes 0`).
Set a positive value to make idle sessions eligible for eviction after that many minutes.

With normal memory headroom, idle contraction keeps cached prefixes in RAM, even without `--state-dir`.
The paged KV pool can release unused capacity after 45 seconds. It moves the cached prefixes out of the way first.
Use `--kv-cold-max-idle-seconds N` to let idle contraction also evict prefixes that no request used for N seconds.
The default, `0`, keeps them. A later turn of an evicted conversation computes its prompt again,
unless `--state-dir` has a copy.
Use `--kv-idle-shrink-seconds 0` to disable idle contraction.
Use `--kv-min-segments N` to keep at least N segments resident, subject to the memory limit.

Memory pressure can still cause immediate eviction. Check `stats.pressure_shrink_evicted_pages` and
`stats.idle_shrink_evicted_pages` at `GET /v1/crucible/kv-pool` to identify the cause.

## What the server writes to `--state-dir`

**Unified paged KV pool.** In paged mode, all eight catalog families write to `kv_pages_v1/<identity>/` under `--state-dir`.
Each `.kvp` file holds 64 tokens (`411,904` payload bytes on NemoChonk, `2,097,152` on Inkling 2 Mini, and `851,968` on Muse-Glimmer-1.5-30B).
A `.gdp` file holds a turn checkpoint: GDP for NemoChonk, KDA for GLM-5.3, or GDN and PLE for Qwen4 and Flash-Next.
DeepSeek-V4.1 and Hy4.1-flash store their fixed sliding-window and Engram state.
Inkling 2 stores sliding-window rings and FP32 short-convolution history, and Muse-Glimmer stores sliding-window rings.

On prefix reuse, eviction, and clean shutdown, the pool writes eligible cold pages and checkpoints under the
temperature, daily write, queue, and rate limits.
A restart needs both the prefix pages and a matching checkpoint.
On Inkling 2 and Muse-Glimmer, disk checkpoints store target state only; optional MTP or DFlash2 draft state stays in host RAM.
For example, a saved checkpoint at token 192 lets a 200-token prompt reuse 192 tokens after a restart.
See [Unified KV pool](UNIFIED_KV_POOL.md#disk-layout-and-restart) for the write paths, retry rules, shutdown limits, and drop counters.

**Host checkpoint requirement.** NemoChonk, Inkling 2, and Muse-Glimmer require a positive `--conversation-cache-mib` for checkpoints, prefix reuse, session replay, and `--state-dir`.
At full window size, grid checkpoints need at least `164 MiB` on Inkling 2 Mini and `78 MiB` on Muse-Glimmer-1.5-30B.
With `--conversation-cache-mib 0`, the paged pool still runs in batched mode without checkpoints or `--state-dir`.

**Legacy host cache.** Qwen4 and Flash-Next use the legacy host and disk cache layout only in unpaged static-slot
batched mode (`--short-streams` above 0 or `CRUCIBLE_LOOP_ADAPTER`).
Each saved state uses a small metadata file and shared 4,096-token block files.
The server writes eligible states of at least 16,384 tokens on eviction from the host cache or a slot, and at shutdown.
`CRUCIBLE_EXACT=1` keeps paged families on the unified paged KV pool rather than switching to the legacy layout.
`--serial`, `--session-replay 0`, and NemoChonk, Inkling 2, or Muse-Glimmer with `--conversation-cache-mib 0` reject `--state-dir` at startup.

The queue sizes, speed estimates and shared blocks in the next three sections apply to the legacy layout. The disk limit
applies to both layouts.

## What a slow disk does

The GPU never waits for the disk. A write waits in host memory, in a queue of at most half of `--host-reserve-mib`
(5.5 GiB with the setup default). When the queue is full, the next write is refused, and a later turn that needs
that state computes its prompt again. A turn waits at most 30 seconds for a disk read, then it starts cold.
A slow disk gives slow starts, never a stopped reply or a wrong state.

## How fast the disk must be

The engine makes new state at 48 MB/s at most. Reads decide what you feel:

| Read speed | Restore of a 100K-token state (2.8 GB) | Restore of a 250K-token state (6.6 GB) |
|---|---:|---:|
| 5 GB/s (NVMe) | about 0.6 s | about 1.3 s |
| 0.5 GB/s (SATA SSD) | about 6 s | about 13 s |
| No disk cache: compute again | about 55 s | about 140 s |

The table is arithmetic from the state sizes and the prefill rate, not a measurement of other drives.

## Shared blocks

States with equal blocks share the block files, so the disk gets fewer bytes than the total size of the states.

## The disk limit covers the whole state folder

- `--state-disk-gib` limits all the files in the state folder, not only the files of the running engine.
  The default is `200 GiB` in `./crucible setup` and `64 GiB` in direct `crucible serve`.
  Pass `--state-disk-gib 200` on direct `crucible serve` when reusing a setup state folder so `serve` does not evict files down to `64 GiB`.
- Each state identity (state epoch, pack and state settings) has its own folder. Paged models use
  `kv_pages_v1/<identity>/`. The legacy host cache uses `<identity>/`. An update or a changed setting makes a new folder.
  The old folder stays while the limit has room, so a rollback finds its states.
- One limit covers both types of folder. Thus a change between a paged model and a legacy model keeps one total.
- When the total is above the limit, the engine removes the folders of other identities first, the folder that was used
  longest ago first. It does this at start and before each write. Only then does it remove its own oldest files.
- A running engine locks its folder and the `.lock` file in it. The engine never removes a folder or a file that another
  running engine uses. This is also true on a full disk that has no room for a new `.lock` file. That folder does not
  count against the limit of this engine. Thus two servers on one state folder use at most the sum of their two limits.
- The folder of a server that stops counts for the other server from its next scan. A server that has room scans at most
  once a minute.
- Only one engine can use an identity at a time. A second server with the same model and settings on the same state folder
  runs without the disk cache. It logs `state_disk off reason=locked` or `kv-pool: spill off reason=locked dir=<folder>`.
- When other engines remove the folder of an engine at each try of its start, that engine also runs without the disk
  cache. The log line then has `reason=lock errno=2`.
- A paged engine of v0.56.0 or earlier makes no `.lock` file. An engine of v0.57.0 or earlier does not lock its folder,
  and it does not use `write-ledger.lock`. Stop these engines before you start a newer engine on the same state folder.
- The engine removes only the files that it writes. The two `write-ledger` files, `write-ledger.lock` and other files stay.
  A killed paged engine can leave a `write-ledger.tmp.<N>` file. The next write of a paged engine removes it.
  A `write-ledger.tmp.0<digits>` file holds the count of an engine that stopped. The next paged engine adds it to the ledger.
- Each removed folder gives one log line with its size, its file count and the age of its newest file. The name of a paged
  folder starts with `kv_pages_v1/`:
  `state_disk remove_dir dir=<folder> reason=cap bytes=<B> files=<N> newest_age_s=<S>`.
- When a file cannot be removed, the line also gives `left_files=<N> errno=<E>`. The bytes that stay still count, so
  the engine removes more of its own states. The engine tries that folder again after one hour. After a full disk
  (`errno=28`) or a busy lock (`errno=11`) it tries again at its next trim.
- When a folder cannot be read, the engine logs `state_disk walk_error dir=<folder> errno=<E>` and continues. It does
  not count or remove that folder.
- A legacy folder of another identity also leaves when a legacy engine starts and the folder was not used for 7 days. The
  folder that was used last before this start stays under that rule. Paged folders leave only for the limit.
- The removal changes no reply. A state is read only by an engine of the same identity, so this engine can never read
  the states that it removes.

## SSD wear

- By default, a guard limits the state writes to 300 GiB (322 GB) in one local calendar day
  (server option `--state-disk-write-gib-per-day`, named `--state-write-gib-day` in `./crucible setup`, 0 to 65536, default 300). The paged pool uses `kv_pages_v1/write-ledger`.
  The legacy cache uses `write-ledger` in the state folder. Both files preserve the count across restarts. Above the limit every state write is refused, also at a stop.
  A refused state costs one cold prompt later. `0` makes the folder read only.
- `--state-disk-write-gib-per-day unlimited` removes the daily write limit. The server prints a warning at startup.
  Disk capacity and queue limits still apply. The server continues to count writes.
- Paged engines that run at the same time on one state folder share the daily limit. Each one adds its writes to the
  ledger under `kv_pages_v1/write-ledger.lock` and then uses the total. An engine learns the writes of the others when one
  of its own writes ends, so the total can go above the limit by the writes in progress.
- When an engine cannot update the ledger, it logs `kv-pool: write-ledger errno=<E>` and keeps the bytes in memory. It
  adds them with its next write or at its stop. When another engine keeps the ledger lock during the whole stop, the
  stopping engine keeps the count in the name of a file. The next engine that has the lock adds this count.
- `--state-disk-max-temp-c N` pauses writes at N °C. Reads continue. The default is 0 (off).
- The default write limit is 300 GiB x 365 = 118 TB a year. Compare it with the rating of your SSD (TBW divided by
  the warranty years). A 2 TB drive rated 1,200 TBW over 5 years allows 240 TB a year: the limit is 49% of it.
  For a drive rated 600 TBW, lower the limit (for example to 100).
- The guard counts one state folder. Two servers with two folders have two budgets.

## Where the state folder can be

`serve` uses memory only unless you specify `--state-dir`.
When `./crucible setup` detects a local SSD, it sets `--state-dir` to `~/.cache/crucible/states` by default for all eight catalog families.
Those families are `nemochonk`, `qwen4`, `flash-next`, `glm5`, `deepseek`, `hy4flash`, `inkling2`, and `muse-glimmer`.
Use `--no-state-dir` to keep the cache in memory.
`./crucible doctor` measures disk speed whenever `--state-dir` is enabled or an NVMe Engram model (`deepseek` or `hy4flash`) is selected.
The state folder can be on any disk, also outside your home folder (for example a second, faster SSD).
Set it with `./crucible setup --state-dir DIR`, or start the server with `--state-dir DIR`.
The engine, setup, doctor and uninstall use the same rule:

1. `./crucible setup` and `crucible serve` expand `~` and resolve relative paths against the current working directory; the engine itself requires an absolute path.
2. Links in the parent folders are resolved. A parent link to a folder that is not there (for example a disk that
   is not mounted) is refused. The last name must not be a link.
3. System folders are refused: `/etc`, `/usr`, `/proc`, `/sys`, `/dev`, `/boot`, `/efi`, `/bin`, `/sbin`,
   `/lib`, `/lib32`, `/lib64`, `/var/lib` and all folders in them. The shared top folders `/`, `/run`, `/tmp`,
   `/var`, `/var/tmp`, `/home`, `/mnt`, `/media`, `/opt`, `/srv` and `/root` are refused as the state folder itself.
   They are accepted as parent folders.
4. Your home folder itself is refused. Use a folder of its own in it, for example `~/.cache/crucible/states`.
5. Each parent folder that exists is a real folder of root or of you, and the engine can read it. Write access for all
   users is refused. Group write access is accepted only when the group of the folder is your main group. On a system
   where all users have the same main group (for example `users`), use parent folders with no group write access.
   A folder with the sticky bit (as `/tmp`) is accepted as a parent, also when other users can write it.
6. The state folder belongs to you, is not shared (no sticky bit), and holds only the `write-ledger` file and
   state identity folders or the `kv_pages_v1` folder. The engine sets its mode to 0700 and makes missing parent folders with mode 0700.
   Then it checks the path again. When the real path changed between the two checks, the server does not start.
7. The engine and setup make and open the folder one name at a time from `/`. They do not follow a link at any
   depth, and they check each parent folder again with rule 5. Thus a link that another user puts in a shared folder
   (for example `/tmp`) after the check stops the start, and the error names the link. A folder of another user
   never gets a mode change. A parent folder needs only the search permission (`x`), as before. Thus a parent such
   as `/home` with mode 0711 is accepted.

Why: the folder holds the state of your conversations. Another user must not be able to read it, or move or
replace it while the server runs. The rule keeps that promise without a fixed place in the home folder.
Inside a user namespace (bwrap, a rootless container), each host user that the namespace does not map shows as the
overflow user (65534). Root of the host is one of them. The rule accepts that owner for parent folders there, so in a
namespace it also accepts a parent folder of another host user that the namespace does not map.

`./crucible doctor` shows the result in the row "State folder". A path refusal fails the check, also a parent folder
that cannot be read. A folder with files that Crucible did not make, or a folder whose list cannot be read, gives a
warning, because the server stops at start.
`./crucible uninstall --remove-models` removes the state folder only when setup made it, the rule still accepts it,
and it holds only Crucible state. It never removes the parent folder.

## Limits

- Above a model's native context, YaRN mode keeps conversation states in memory only.
  The native context is 262,144 tokens for Flash-Next and 1,048,576 tokens for Qwen4 and the other catalog families.
  Setup starts a YaRN layout with no state folder. Setup, `./crucible doctor`, `install.sh`, and `crucible serve` refuse
  an explicit `--state-dir` above that model's native context before changing anything on disk.
- A state is read only by an engine with the same state identity (state epoch, pack and state settings). After an
  update that changes it, the first turn of an old conversation computes again one time.
