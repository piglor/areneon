# Native inference ring (`ring/1`)

The shared-memory protocol between a Rust game worker and the per-GPU inference service (ADR-034 §2). It is internal, not a contract (ADR-008): it is never written to disk, hashed into a record or sent over a network. The Rust worker (`crates/areneon-loop-*`) and the Python service (`ml/areneon_ml/native_play/`) code against this page and the golden image `fixtures/native-loop/ring-v1-tiny.hex` (lowercase hex, 64 bytes per line; binary files are not committed; description: `ring-v1-tiny.json`). The Python twin is `ring_layout.py` (layout) and `ring.py` (reader and writer); the Python twin keeps the release/acquire pairs below as plain stores in the order written, which is correct only on x86-64 (total store order), so `ring.py` refuses to import on any other machine (the Rust worker uses real atomics); its tests and the Rust tests read the same bytes.

## What crosses

Only what `RowArena::tensors` (`crates/areneon-loop/src/encode.rs`, restated as `arena.TENSORS`) holds: the eight encoder buffers of a row, a per-row index, control words and the float32 probabilities. The layout source is the arena: names, dtypes, order and strides below are not defined here. No field outside the arena allowlist exists in the ring: no seed, log, opponent team, hidden verdict or path (ADR-034 §4). `ring_layout.ring_fields` lists every named field the layout lays out and `ring_layout.check_allowlist` fails on any name outside the allowlist (the structural names plus the names of `arena.TENSORS`); `test_ring_layout.py` runs it on the real layout and on a layout with a fake field added (the negative control, which must fail). `max_picks` and `max_rows` are exactly the values `RowArena::tensors` uses for its strides (`self.picks` and the `MAX_ROWS` constant, `crates/areneon-observe-core/src/encoder/mod.rs`, re-exported to `encode.rs`); the tensor names, dtypes, order, indexing and stride expressions of the table below are checked against the Rust source text by `test_ring_layout.py`, as `test_arena.py` does for the arena reader.

## Object and lifetime

- One anonymous memfd per worker (`memfd_create`, close-on-exec, sealing allowed), created by the service, labelled `areneon-ring-<run id>-<worker index>` (run id: lowercase hex, at most 32 characters; index: decimal; the label shows in `/proc/<pid>/fd` and is no path). It has no name in `/dev/shm`, so a process that is killed leaves nothing behind: the object lives as long as a process holds the descriptor or a mapping. The service sizes it, writes the image and then seals it against shrinking, growing and further seals; a worker refuses a descriptor that is not a memfd, lacks those seals or whose size is not the ring's. The worker receives the descriptor by inheritance (`pass_fds`), never by name.
- All integers are little-endian; every block starts on a 64-byte boundary; reserved bytes are zero and are checked by the hash.
- Wake-ups: a pair of eventfds per worker, `req` (worker to service) and `done` (service to worker), both `EFD_NONBLOCK`. They are created by the service and inherited by the worker (`pass_fds`); their numbers go to the worker on its command line (`--ring-req-fd`, `--ring-done-fd`). A wake is a write of 1; the reader drains with a read. A wake is only a hint: the control words below are the truth and are always re-read after a wake (see the wake order below). No socket is opened.
- Wake order (no lost wake): a waiter (a) first loads the control word it waits for and returns if it is already set; (b) otherwise blocks in `poll` on its eventfd (and on the liveness descriptor below) with the timeout; (c) on a wake it drains the eventfd with a read, and only then (d) re-reads the control word, going back to (b) only if it is still not set. A writer stores the control word before it writes the eventfd, so a wake that arrives between (a) and (b) leaves the eventfd readable and `poll` returns at once, and a wake drained in (c) was published before the re-read in (d). The 30 s limit is one `poll` timeout with no progress; it is not restarted by a wake that leaves the awaited word unchanged.
- Memory order: the writer fills data, then publishes with a release store of the sequence word; the reader loads it with acquire. The same holds for the other control words: `service_state`, `worker_state` and `status` are written with release stores and read with acquire loads. `status` is stored before `done_seq`, so the acquire load of `done_seq` also makes `status` and the probabilities visible.

## Liveness

The service is the parent of every worker. A worker (a) calls `prctl(PR_SET_PDEATHSIG, SIGKILL)` first thing, having been spawned from the service's main thread (the signal follows the parent thread), then checks that `getppid()` equals the `--service-pid` it was given (closing the race of a service that died before the call) and exits if not; (b) opens `pidfd_open(service pid)` and polls it together with the `done` eventfd on every wait: a service killed by SIGKILL or the OOM killer makes the pidfd readable, so the worker fails its attempt at once and not after the 30 s wake timeout. The service in turn treats an exited worker as `worker_state == 1` or by `waitpid` of its child. A worker never outlives its service.

## Process start-up

1. The Node generation driver spawns the **service** with `stdio` entries 0 to 2 as the driver likes, then two `pipe` entries per worker: for worker `i` (0-based) the service's fds `3 + 2i` and `4 + 2i` are the driver's pipes to that worker's stdin and stdout.
2. The service creates the ring (the sealed memfd) and the eventfd pair of each worker, then spawns worker `i` with `pass_fds` = the ring's memfd and its two eventfds. The service dup2s its fd `3 + 2i` onto the worker's fd 0 and `4 + 2i` onto its fd 1, so the driver still speaks `wave-request/1` to each worker directly. The service never relays game traffic and no socket is opened.
3. The worker receives `--ring-fd`, `--ring-req-fd`, `--ring-done-fd` and `--service-pid` on its command line, maps the ring, validates the whole static header against its own parameters and waits for `service_state == ready`. It starts no game before that.
4. At exit the service sets `service_state = 2`, wakes every `done` eventfd and closes its descriptors; a worker that sees `service_state == 2` fails its attempt. A worker exit sets `worker_state = 1`, which the service reports and ignores.

## Run-lifetime service (`--control`)

`python -m areneon_ml.native_play.service ... --run-dir <run> --control --parent-pid <pid>` starts a service that lives for a whole run and takes weights by checkpoint id, instead of exiting with its workers.

- **Parent binding.** First thing, the service calls `prctl(PR_SET_PDEATHSIG, SIGKILL)` and then checks that `getppid()` equals `--parent-pid`; if not (the parent died before the call) it prints the rule and exits 1. `--control`, `--parent-pid` and `--run-dir` are given together.
- **Channel `service-control/1`.** Requests are JSON lines on stdin, replies JSON lines on stdout, one reply per request. The service waits on the workers' request eventfds and on stdin together, so a request is handled between two half-waves and never delays an answer. With `--calls-ahead 2` a request that arrives ends the taking of new sections; it is handled when every call on its way is answered.

| Request | Reply |
| --- | --- |
| `{"kind":"reload","generation":G,"preview":id,"battle":id}` | `{"kind":"reloaded","generation":G,"gate":"full"\|"probe","passed":true,"served":{role: digest}}` after the weights were copied in and the reload gate passed |
| `{"kind":"status"}` | `{"kind":"status","workers_alive":bool,"replays":n}` |
| `{"kind":"stop"}` | none: the service stops and exits 0 |

- **Refusals.** `{"kind":"refused","rule":"..."}` answers a malformed line, an unknown kind, a missing or extra field, a reload while a half-wave is published (retry after it is answered), and ids that are missing, malformed or of the wrong role; in each case the service keeps serving the weights it had. A reload whose gate fails (or a service whose weights could not be restored) replies `refused` and exits 1: no half-wave is served on weights that did not pass. A request line over 1 MiB (checked as bytes arrive and on every complete line) is refused and ends the service (1).
- **Serve error.** If a forward raises, the sections in flight are answered with the error status (their workers fail their attempt), the service writes one unasked `{"kind":"failed","rule":"..."}` line, stops cleanly and exits 1.
- **Signals.** SIGTERM and SIGHUP stop the service cleanly (workers reaped, exit 128 + the signal); a signal that arrives while the service is already stopping is ignored, so the stop is never cut short. A SIGKILL, or the parent-death kill, cannot run that, and leaves nothing in `/dev/shm`: the rings are memfds, freed when the last process holding one is gone.
- **Host usage.** Reload only between generations: a gate blocks answers for its whole duration, even when it starts idle (the first one of a run is the full check). The parent-death signal follows the spawning thread, not the process, so start the service from a thread that lives as long as the run.
- **Stop.** `stop`, or the end of stdin (the driver exited), stops the service: the rings and eventfds are closed and the workers waited for (terminated after 5 s).
- **GPU wait.** On a CUDA device the service (and the wave host) sets blocking-sync scheduling on the device's primary context before anything touches CUDA, so it waits on the GPU by sleeping, not spinning; it refuses to start if that cannot be set. The service prints one `cuda_sync` evidence line on stderr; `inference-env.json` is unchanged.
- Without `--control` the service behaves as before: it serves until its workers exit.

## Run-lifetime host

`play-generation --session` with `--native-wave --native-workers N` keeps one inference service and its `N` workers for the whole run (`--service-lifetime run`, the default there). `--service-lifetime play` starts a service and workers for each generation, as a one-shot `play-generation` does; use it to roll back.

- **Start.** The first generation starts the service (control mode, parent = the session process, the first generation's checkpoints) while the team pool is read. The ring objects and the pipes to the workers are made once; workers run in session mode (`--requests session`): the service starts them that way whenever it runs with `--control`.
- **Each generation.** With nothing in play, the host sends `reload` with the generation and its two checkpoint ids and waits for `reloaded` with `passed: true`. Only then does it write each worker its share of the wave as one request line on the pipe it already has, read the worker's lines up to its `done`, and answer the generation as before. A plan with fewer games than the run has workers goes to as many workers as it has games, one each, and the others wait for the next wave. The games are the ones a service started for that plan alone plays; the environment record names the run's worker count, where that service would name the plan's smaller one. A generation without native games asks the workers nothing.
- **A reload ahead of its generation.** Between two generations the session also takes `{"kind":"reload","generation":N,"preview":ID,"battle":ID}`. It starts that reload at once and answers nothing. The next request has to be generation N with the same pair: it takes the answer, waiting for it if need be, and fails with it when the reload failed. A service that ended after it had passed fails the generation in the same way, as a failed reload before any game and not as a service lost in play. Another generation or pair, or a second reload request, ends the session and plays nothing. The driver sends it with `--early-start-check`, once the checkpoints are stored and before the generation is committed, and never after the run's last generation.
- **Served weights.** `served-weights.json` of the generation names, per role, the checkpoint id and `served_weights_digest`: the digest the service gave in its `reloaded` reply. With `--service-lifetime play` the digest is absent.
- **Never concurrent.** The control channel is written only when no wave is in play and no reload is waiting. A call that would break this fails with code `busy` and writes nothing.
- **Two generations in play (`--next-round-early`, off by default; for a session whose one service lives for the run).** A generation that is asked for while another one plays begins when the last game of that one is written, beside its checks, and not after its end (`generation-session.ts`). At most two are in play. The caller sees them in the order of its requests: the later one's lines are kept until the earlier one's `generation_end`, and a failure of the later one is told after it. The two take turns on the service (`round-turns.ts`): a wave is played only on the pair of its own generation. If a failed check makes the earlier generation play again, it waits for the wave in play, reloads its own pair (whose digests must be the ones it began with), and the later generation reloads its pair when it has the next turn. Whether the later generation may be kept is the caller's decision. In the phase log `generation_unnamed` is not exact while two generations overlap.
- **Failure.** A refused or failed reload, a reply that is not a passed reload of the generation asked for, a service that says `failed`, a service or worker that exits while the run goes on, and a worker that speaks or ends while nothing was asked of it (watched between waves too, so the run ends at once): the generation fails (exit code 1, which ends the session), the service is terminated (killed after a grace period), and its ring objects and scratch directory are removed. Errors carry a code (`reload_refused`, `service_failed`, `service_died`, `worker_died`, `protocol`, `busy`, `closed`, `start`) and the service's last stderr lines. A wave that fails yields no record.
- **End.** When the session ends (an `end` request, the end of input or a failure), or the process gets SIGTERM, SIGINT or SIGHUP (it then exits with 128 plus the signal) the host sends `stop`, waits for the service to exit. A wave still in play is ended with SIGTERM instead of a `stop`. A process killed by SIGKILL leaves the service to its parent-death signal; a service killed that way leaves nothing in `/dev/shm`.
- **Limits.** Reload takes seconds to minutes on the first generation (the full check) and is shorter after it; the host does not time it out and watches the service's liveness instead. What a generation's output depends on is its request and the reloaded weights: the workers build each request's host, engine, slots, seeds and sampling streams from that request alone; what they keep (the mapped ring and its sequence words, read-only reviewed tables) is transport or data. The environment record differs from a fresh service's in one field, `r_inv.report_sha256`, which a reload chains onto the start report.

## Static header (offset 0, 256 bytes)

| Offset | Size | Field | Value / rule |
|---|---|---|---|
| 0 | 8 | magic | `ARNRING\0` |
| 8 | 4 | format | `1` |
| 12 | 4 | static_end | `256 + 64 * n_sections` (end of the section table) |
| 16 | 4 | encoder_format | the encoder's `ENCODER_FORMAT` |
| 20 | 4 | reserved | 0 |
| 24 | 32 | encoder_digest | the 32 bytes of the hex after `enc<format>:` in the encoder version string |
| 56 | 32 | layout_hash | SHA-256 of bytes `[0, static_end)` with this field zeroed |
| 88 | 4 | halves | half-waves in flight, 1 to 64 (`MAX_HALVES`, a sanity cap against a corrupt header; 2 today) |
| 92 | 4 | roles | `2`: 0 `battle`, 1 `preview` (`network.ROLES` order) |
| 96 | 4 | buckets | candidate buckets, 1 to 64 (`MAX_BUCKETS`) |
| 100 | 4 | n_sections | `halves * roles * buckets` |
| 104 | 4 | max_picks | `team_tok` stride |
| 108 | 4 | max_rows | token rows per row (`MAX_ROWS`) |
| 112 | 4 | slots | candidate slots (`SLOTS`) |
| 116 | 4 | reserved | 0 |
| 120 | 8 | file_size | total bytes, equal to the mapping's size |
| 128 | 8 | control_offset | `align64(static_end)` |
| 136 | 8 | sections_offset | `256` |
| 144 | 32 | strides | 8 x u32, values per block, in tensor order (table below) |
| 176 | 8 | dtypes | 8 x u8: 1 int64, 2 float32, in tensor order |
| 184 | 72 | reserved | 0 |

## Section table (offset 256, 64 bytes per section)

Section index `i = (half * roles + role) * buckets + bucket`. The entry:

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | rows (the capacity of the bucket's graph: `DEFAULT_ROWS` and `WIDE_ROWS` of `buckets.py`) |
| 4 | 4 | max_candidates (the bucket width) |
| 8 | 8 | meta_offset |
| 16 | 8 | tensors_offset |
| 24 | 8 | probs_offset |
| 32 | 8 | size (from meta_offset to the end of the section's last block, aligned) |
| 40 | 24 | reserved, 0 |

Rows and widths are the same for every half and role of one bucket.

## Control block (at `control_offset`, one 64-byte line each)

Global line (index 0): `service_state` u32 at 0 (0 starting, 1 ready, 2 stopped), `worker_state` u32 at 4 (0 running, 1 stopped). Section line `1 + i` (offset `control_offset + 64 * (1 + i)`):

| Offset | Size | Field | Written by |
|---|---|---|---|
| 0 | 8 | req_seq | worker, release, after rows and `live_rows` |
| 8 | 8 | done_seq | service, release, after probabilities and `status` |
| 16 | 4 | live_rows | worker: rows `0..live_rows` of this section hold a request |
| 20 | 4 | status | service: 0 ok, 1 error (the worker fails the attempt) |

A half-wave round trip of a section: the worker writes rows, `live_rows`, then `req_seq = k + 1`, then wakes `req`. The service sees `req_seq != done_seq`, computes, writes probabilities, `status`, then `done_seq = req_seq`, then wakes `done`. The worker may rewrite the rows only once `done_seq == req_seq`. A section with `live_rows == 0` is never published. Sequence numbers start at 0 and only increase by 1.

## Section data (from `meta_offset`)

1. **Row table**, `rows * 16` bytes; row `r` is `candidates` u32, `mon_rows` u32, `n_own` u32, `flags` u32 (bit 0: preview, others 0). These are the `RowRef` fields the arena reader takes (`ordinal` is `r`; the candidate `offset` is `r * max_candidates`).
2. **Tensors** at `tensors_offset`, eight blocks in `TENSORS` order, each starting on a 64-byte boundary. Block `t` holds `rows * stride[t]` values for a `row` buffer and `rows * max_candidates * stride[t]` for a `candidate` buffer. Row `r`'s values start at block value `r * stride` (row) or `r * max_candidates * stride` (candidate); its first `candidates * stride` values (for `mon_*`, its `mon_rows` token rows) are the content and the rest is undefined padding that the service never reads.

| # | Name | dtype | Per | Stride (values) |
|---|---|---|---|---|
| 0 | mon_cat | int64 | row | `max_rows * len(layout.mon_cat)` |
| 1 | mon_num | float32 | row | `max_rows * len(layout.mon_num)` |
| 2 | field_cat | int64 | row | `len(layout.field_cat)` |
| 3 | field_num | float32 | row | `len(layout.field_num)` |
| 4 | cand_cat | int64 | candidate | `slots * len(layout.cand_cat)` |
| 5 | cand_tok | int64 | candidate | `slots * len(layout.cand_tok)` |
| 6 | team_tok | int64 | candidate | `max_picks` |
| 7 | pending | float32 | candidate | `1` |

3. **Probabilities** at `probs_offset`, `rows * max_candidates` float32: row `r`'s candidates `0..candidates` are the tempered masked softmax; the rest is `0.0`. The service writes every live row's whole `max_candidates` width.

## Fail closed (ADR-034 §2)

Each of these fails the attempt of every affected worker (nothing is committed; the attempt replays on the Showdown path), with a message that states a rule and no value:

- the object is not a ring, or any header field, the hash, a section offset or the mapping size differs from what the peer computed for itself (`encoder_format`, `encoder_digest`, `layout_hash`, strides, buckets, rows);
- a row's `candidates`, `mon_rows` or `n_own` does not fit its section, or `live_rows` exceeds `rows`, or `flags` has a reserved bit;
- the probabilities of a live row are not all finite, not in `[0, 1]`, or nonzero past `candidates`;
- `req_seq` moves by anything but 1, or `done_seq` exceeds `req_seq`;
- `status` is 1, `service_state` is 2 or `worker_state` is 1 while a request is pending;
- a wake timeout: the worker waits at most 30 s (and the service 30 s for a pending request to be taken) with no progress.

## Registration and the copy path

The service maps each ring and asks CUDA to page-lock it (`cudaHostRegister`, flag `cudaHostRegisterMapped`) so the host-to-device copy reads the shared pages directly. If registration fails it copies the used rows into its own pinned buffer instead. The mode is recorded as `host_register` (`zero_copy` or `copy`) in `inference-env.json`; it changes no result. Gate G-0' measures which one a machine gets (the G-0' script, added with the service).

## `ring/2`: an encoder with a feature set

`ring/2` is `ring/1` with one more buffer after `pending`: `cand_num`, float32, per candidate, `SLOTS * len(layout.cand_num)` values, the numbers of the candidate slots. The header's `format` is 2, `strides` holds 9 x u32 at 144, and `dtypes` 9 x u8 at 184. Everything else is as above. The two sides choose the format from the encoder's layout alone, so an encoder without a feature set has a `ring/1`, byte for byte as before, and a peer of the other format is refused by the header check. The arena has no buffers for the threat and foe priority rows, so only `probe-damage/1` can cross.

## Golden image

`ring-v1-tiny` is the ring of `GOLDEN_PARAMS` in `ring_layout.py`: two halves, buckets `(2 candidates, 3 rows)` and `(4, 2)`, `max_rows 3`, `slots 2`, `max_picks 2`, strides `6 3 2 1 2 4 2 1`. Half 0, `battle`, bucket 0 holds one answered request: row 0 with 2 candidates, 2 token rows and 1 own; tensor `t` holds `(t + 1) * 100 + p` at value `p` of the row's used extent; probabilities `0.25, 0.75`; `req_seq = done_seq = 1`, `live_rows = 1`; the service is `ready`. `ring-v1-tiny.json` lists every offset and the image's SHA-256. Regenerate with `uv run python -m areneon_ml.native_play.ring_layout fixtures/native-loop/ring-v1-tiny`; a change to the layout is a new `ring/N`, never an edit of `ring/1`.

`ring-v2-tiny` is the same ring with a ninth stride of 10, so a `ring/2`: tensor 8, `cand_num`, holds `900 + p`. Regenerate with `--features` before the path. The Rust and the Python tests read both images.
