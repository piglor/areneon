# Native training loop crate (`crates/areneon-loop`, ADR-032)

Steps L0 and L2 of the native training loop. L0 is the deterministic core that must be bit-equal to the Python worker and the
TypeScript harness before any loop exists. No engine, GPU, torch or network dependency; Rust never decides mechanics
or legality.

## L0: sampler and identity

- `sampler`: `sample_u` (first 53 bits of SHA-256 over the JCS of `{seed, game, player, policy_id, request_seq}`),
  `truncate` (the A6 threshold rule: first highest kept, float32 values over their float64 sum, rounded to float32) and
  `select` (float64 cumulative sum of float32 probabilities, first candidate whose sum exceeds `u / 2^53`; `argmax`).
  Equal to `ml/areneon_ml/worker/sampler.py` and `sampleU`.
- `policy_id`: the `policy:` id with the `native-wave` inference member, added only when set, so every earlier id is
  unchanged. The ADR vector `policy:09f04d0d...` is pinned in Rust, `policyId` (TS) and `policy_id` (Python).
- `json`: a minimal RFC 8785 serialiser (integers only) for the values hashed above.

Tests: `fixtures/native-loop/sampler-vectors.json` (written by `tests/ml/native/make_sampler_vectors.py` from Python
`hashlib` and `sampler.py`; a Python test requires it fresh) and `tests/oracle.rs`, 10^6 cases against `sampler.py`
(needs `python3`; `ARENEON_REQUIRE_PYTHON=1` makes its absence a failure).

Gates: `make rust` (fmt, clippy `-D warnings`, `cargo llvm-cov` at least 90% lines) and `make rust-deny`; the `rust` CI
job runs both with checksum-pinned binaries, sharded over runners (`scripts/rust_cover.py`: the heaviest test binaries have a shard each, and the `rust` job merges the shards' line coverage and enforces the 90% floors in total and per file). The root workspace excludes `vendor/`: the vendored Ninjask fork is its own
package with its own lock and toolchain (`make ninjask`).

## L2: the wave scheduler on a fake engine (`wave`, `engine`, `policy`, `plan`, `record`, `fake`)

No PyO3 host and no real observation (L3 needs ADR-033's `PlayerView`). The engine is the `Engine` port; the exact tests
use `fake::FakeEngine` and `fake::FakePolicy`, and `crates/areneon-loop-ninjask` wraps the vendored Ninjask fork.

- **Slots and halves** (ADR-032 section 2): `run(pool, cfg, plan, G, make_engine, policy)` keeps `min(G, plan entries)`
  games in flight in two half-waves A and B; each half owns its engine and its games. `PlanEntry` is a `league-seed/1`
  entry (`plan::league_game_streams` equals `leagueGameStreams`, four pinned vectors); a finished game's slot takes the
  next entry in plan order, assigned by the driver thread when it submits the half's next step (`RunResult::assigned` is
  the plan's own order). The Rust worker asks for half of a request's games as slots, or with `--in-flight all` for all of them, up to
  `--slots` either way. With `--halves go-on` (`Host::going_on`) `apply` also advances the half in the same job, but only once every
  entry has started, so that the order in which slots get entries stays the driver's. The records are the same with any of these.
- **Policy-row buffer**: each waiting policy seat is one row. Rows are grouped by role (Preview, Battle) and by candidate
  bucket (`DEFAULT_BUCKETS` 16, 32, 64, 128, 384 with 512 rows per replay and 1024 with 128), chunked per replay, padding counted in `Stats`.
  A request wider than the widest bucket (1024) fails the attempt (`AttemptError::NoBucket`); see "Findings".
- **Step**: `Half::advance` starts the games given and runs every game to its next policy row or its end (scripted seats
  answered inline by `Scripted::ActorRule`; a pending candidate the engine refuses is recorded with its `[Unavailable
  choice]` text and the game stays in its slot with `request_seq` + 1). `Half::apply` draws each choice with the L0
  sampler (`u` from the seat's label, the policy id and the request number) and submits it. Both return a `Handle` at
  once and run on the rayon pool; `Handle::wait` blocks only the caller. `run` drives the ADR's loop: infer half A while
  half B's apply and advance run, then swap. `run_split` gives each half a pool of its own.
- **Failure**: an engine, policy or sampler error, invalid probabilities (wrong count, non-finite), a job panic or a live
  game with nothing to answer fails the whole attempt (`AttemptError`), never one game.
- **Records**: `NativeGameRecord::to_json` is the shape of `native-episode.ts` (`fixtures/native-loop/fake-record.json`
  is a loop-written record; `native-loop-record.test.ts` holds its keys equal to the TypeScript type and passes it through
  the reader's shape check). `RecordMode::Null` writes no channels or request hashes (the G-a measurement). The request
  hashes of a real game come from the channel the observation crate reads (L3, `seat_log`).
- **Determinism**: a game's record is a function of its plan entry alone, so the records sorted by plan index are
  byte-identical for any slot count, half split or thread count (`tests/wave.rs`, against a sequential reference that
  shares no code with `wave.rs`).

Tests (`tests/wave.rs`, `tests/record_fixture.rs`): exact counts per role and seat kind, refill order, pending refusals
with the next `request_seq` and request hashes, the tail, bucket grouping and chunking, invalid probabilities, policy and
engine failures, a panicking engine, the asynchronous API one call at a time, and byte-identical records for G in {1, 2,
3, 7, 16, 37, 4096} on 1, 2 and 5 threads. `ARENEON_UPDATE_GOLDEN=1 cargo test --test record_fixture` rewrites the fixture.

### Gate G-a (loop overhead on the real engine)

`crates/areneon-loop-ninjask` is outside the root workspace (it needs the vendored fork, and the fork has its own lock):
`cargo build --release --manifest-path crates/areneon-loop-ninjask/Cargo.toml --examples`, then
`gate_a <dex.json> <teams.txt> <threads> [games-per-thread] [slots] [repeats] [games]` (`GATE_A_ONLY=a,b` picks
measurements). It needs the fork at 63b78909 or later (the batch API of N1; the gitlink must have been bumped, #1533).
Measurements, each in a rayon pool of `threads` workers on the same Showdown-seeded games and team pool:
`baseline` is the fork's own `batch_bench` loop (`observe`, `step`, random picks); `raw` is the loop's engine calls with
no scheduler; `loop-indexed` is the scheduler on `IndexedEngine` (the engine's own index path, a count and an index per
decision, null observation, null policy, the real SHA-256 sampler, `RecordMode::Null`); `loop-strings` is the scheduler on
`NinjaskEngine` (Showdown candidate strings, the path a real record needs); `loop-split` and `loop-sharded` are the
two-pool and S-shard variants. The numbers and the machine load are on ticket #1537.

Real-engine limits to carry to L3 and L4 (`NinjaskEngine`, `IndexedEngine`): `refused` is the bare `[Unavailable choice]`
string (the batch API reports that a pick was refused, not the line); `request_hashes` are empty and channels exist only
with channels on; `request_seq` counts the requests the loop was shown on the channel-less measurement path (it drifts from the channel's numbering after a
wait request); with channels (a record that can become an Episode) it is the channel's own numbering, wait requests included. `RecordMode::Null` is measurement only: its records carry no channels and cannot become Episodes. Build the
adapter and harness with `make native-loop-ninjask` (needs `vendor/ninjask` at 63b78909 or later; build it once after the
gitlink bump, #447).

**G-a rule (owner decision, #1586):** the loop passes when it reaches at least 80% of Ninjask's batch API on the same
calls without a scheduler (the `raw` path) at 1, 6, 12 and 19 threads; scaling is reported, not gated; multi-process
sharding is the default shape. Measured on a loaded hybrid machine (load 3-5): i7-14700KF, 28 logical CPUs; fork at
63b78909, its release profile; rustc 1.97.1; 4,096 slots, 1,500 games per thread, medians of three; decisions/s per thread.

| threads | raw (same calls, no scheduler) | loop-strings | loop / raw | verdict | baseline (observe + step) | loop-indexed |
|---|---|---|---|---|---|---|
| 1 | 11,897 | 12,263 | 103% | pass | 57,484 | 98,841 |
| 6 | 7,579 | 8,377 | 111% | pass | 23,833 | 44,793 |
| 12 | 5,197 | 5,416 | 104% | pass | 14,243 | 24,932 |
| 19 | 4,631 | 3,895 | 84% | pass | 10,491 | 17,025 |

The Showdown-string path is bound by the fork's `Batch::candidates` (request JSON built and parsed, about 4.7x the index
path); the loop adds nothing over it. The index path (null observation) is 162% to 188% of the fork's observe + step rate.
Scaling at 19 threads against one thread (reported): 0.17x loop-indexed, 0.18x the fork's batch API, 0.32x loop-strings,
0.39x raw. Finding about the shape, not a gate: a 768-game generation (all in flight) does not feed 19 threads in one loop
(83k decisions/s, load 9); S = threads / 4 loops run as threads of one process (`loop-sharded`) reached 414k to 430k at
12 and 19 threads against 186k to 191k for the baseline. Battle requests can list more than 384 candidates (450 seen; 2 of
7,005 battle rows on random play, 15% in the 129 to 384 bucket), which the former default buckets refused as an attempt failure;
the defaults now end at 1024 candidates with 128 rows (ADR-032 erratum A1, #1602), which moves the pinned policy-id vector.

**ADR-032 erratum A1 (= E4, #1583; owner decision 2026-12-01).** The wiki records the G-a rule above as an erratum to ADR-032 §8 (G-a is judged against the engine's own batch API on the same calls without a scheduler, the `raw` path, at 1, 6, 12 and 19 threads; at least 80% of the raw rate at each thread count; thread scaling reported, not gated; multi-process sharding is the default shape). It also requires ADR-032 §2's default candidate buckets to cover doubles requests above 384 candidates (450 observed; an L2 finding), with the policy-id vector updated; the bucket values stay configuration and the change itself is a separate ticket. The proposed errata E1 to E3 of ADR-032 are applied as ADR-010 erratum A10 (`policy-worker.md`) and ADR-030 and ADR-031 erratum A1 (`training-loop-learner.md`).

## L3b: the Python host extension (`crates/areneon-loop-py`, ADR-032 section 3, #1538)

Outside the root workspace like the adapter (it needs `make ninjask`). `core` is everything that is not Python: `Setup` (the
format export, the pool of packed teams, the plan, slots, threads, the generation's configuration) builds a `Host` over a
`PortEngine` (the Ninjask adapter that keeps a construction failure and answers it on every call), with the null observation,
or with a `RowEncoder` when the setup carries an `EncoderSetup` (MC-2: see L3c below). `python` (feature `python`) is the thin binding of `Host::EXPORTS` and nothing else:
`Host(dex_path, teams, plan, slots, threads, max_turns, policy_id, record="null", argmax=True, truncation_min_ppm=None, buckets=None, encoder=None)`,
`advance`, `wait` (releases the GIL), `rows` (tuples of role word, bucket, slot, seat, `request_seq`, candidate count,
offset and the row's place `(ordinal, mon_rows, n_own, preview)` or `None` without an encoder; no candidate text), `answers` and `buffer` (an address and a length or capacity in float32 values: the pinned answer
buffer, one address for the host's life, which Python registers once and fills in place; each buffer starts on a 4096-byte page boundary and is padded to whole pages, so `cudaHostRegister` never sees a shared page, and a buffer is at least one page even for an empty half-wave), `apply`, `take_records` (JCS JSON
text) and `stats`. A plan entry is `(index, seed, attempt, ledger_hash, team_indices, team_hashes, seats, baseline_seed)`: a seat code is 0 policy, 1 actor-rule or 2 random-legal (MC-3), any other code is a `ValueError`, and `baseline_seed` (an unsigned 32-bit integer or `None`) is given exactly when a seat is 2 (the stream of each such seat), a missing or extra one is a `ValueError`. `stats` is a list of `(name, whole number)` pairs: `games_started`, `games_finished`, `policy_decisions`, `scripted_decisions`, `refusals`, `advances`, `live_slots`, `total_slots`, `advances_under_quarter` and the phase timers `engine_ns`, `reducer_encoder_ns`, `sampler_ns` (wall-clock nanoseconds summed over jobs and half-waves, saturating; operational, outside every hash; `policy_ns` is the Python driver's). Records are `closed` or `open` (branded: every channel validated by `seat_log`, request hashes the
validator's) or `null` (measurement only). A call that does not fit the half-wave's state raises `HostError`; a bad setup
raises `ValueError` with a message that states the rule, never a path or a team.

PyO3 is exactly the fork's dependency: `pyo3 = "0.30"`, `extension-module`, `abi3-py312`, and every `pyo3*` crate in the
crate's `Cargo.lock` at the version and checksum of the fork's own lock (`smoke/check_lock.py`, run in the `ninjask` job). The
module is built by `make native-loop-py`: a copy of the cdylib as `areneon_loop_py.abi3.so` under `.tmp/loop-py/python` (put it
on `PYTHONPATH`; CPython 3.12 or later), with no PyPI build tool. `make native-loop-py-smoke` imports it and plays a plan on
the real engine through the exported calls.

**The #1593 producer rule.** A channel reaches the loop only through the `PlayerView` validator (`seat_log`). In the crates that
link the engine, `clippy.toml` disallows the types `ninjask::battle::log::{Viewer, LogEntry}` and the methods that render the
engine's per-viewer log or the secret half of a split line; `tests/producer_rule.rs` refuses an allow of these lints anywhere but
in `seat_log`, any `#[expect]`, a crate-level allow of them, a blanket allow of the lint groups and a protocol line typed by hand,
each with a planted negative control. `tests/swapped_viewer.rs` plays real battles with channels on and requires the validator to
accept each seat's own stream and to refuse the other seat's stream and the omniscient log for either seat. `tests/surface.rs`
holds the binding's methods to `EXPORTS` and keeps log, channel and candidate-text names out of it. `seat_log` is in
`areneon-loop`, which does not link the engine, so the lint config lives in the two engine-linked crates and the existing scan of
`areneon-loop/tests/surface.rs` keeps the names out of `areneon-loop` itself.

CI: the `ninjask` job runs `native-loop-py-check` (fmt, clippy `-D warnings`, the crate's tests on the real engine with the format
export `make ninjask` wrote and two packed synthetic teams of the committed fixtures) and then builds and imports the module.

## L3c: encoder rows in the wave (`encode`, ADR-032 section 5 item 4, ADR-033 sections 4 and 5.4, #1537 and #1538)

A configuration whose `observer` is a `RowEncoder` (`Observer::rows`) encodes every parked policy request. Per game and
policy seat the wave keeps a `SeatRows`: the seat's own `SeatChannel` (the validator's brand, so only a player's own
lines) and the native reducer of `areneon-observe-core` fed incrementally, the lines past those already read. When
`build_rows` parks a seat it takes the seat's channel from the engine (it ends in the request being answered), syncs the
new lines, encodes the query (the seat's own team by the plan's `team_indices`, the request's candidates) with the
`Encoder` of `areneon-observe-core` into the half-wave's `RowArena`, and records the ADR-033 section 5.4 whole-query digest
as the decision's `tensor_sha256` (the observer's own `digest` is a placeholder until then).

- **Arena.** Allocated once per half-wave (`2 * slots` row ordinals; candidates up to the smaller of the observer's
  `candidate_budget` and `2 * slots * widest bucket`) and never reallocated, so `Host::row_tensors` gives addresses that stay
  valid. State tensors (`mon_cat`, `mon_num`, `field_cat`, `field_num`) have one fixed stride per row ordinal, `mon_*` padded
  to 16 token rows with zeros; candidate tensors (`cand_cat`, `cand_tok`, `team_tok`, `pending`) are ragged, a row's
  candidates starting at its answer offset. `RowInfo::row` (`RowRef`) says where a parked row is and how much of it is
  written (`mon_rows`, `n_own`, `preview`); the Python side pads into its bucket rows from that. A row is cleared and
  rewritten each time it is parked.
- **Fail closed.** `RowEncoder::load` refuses an option set outside the native predicate (the encoder's own refusal:
  `probe-damage/3`, unported options) and every `candidate_features` set with more than the damage rows, as
  `probe-damage/2` or `probe-outcome/1` (`EncodeError::Features`): the `probe-outcome/1` rows come from the probe service (slice 5) and plug in beside the query
  here. A channel that does not end in the seat's request, one whose request differs in kind from the engine's, a line the validator or the reader refuses, a request the encoder cannot read, a missing team or an arena that is
  too small fails the attempt (`AttemptError::Rows`).
- **The opponent sheet.** With the `opponent_sheet` option the rows carry the sheet block of each request, built from the seat's own channel
  and its own team: the closed regime's belief block, or the open regime's engine-sent sheet with the belief's share brought. The encoder
  configuration's `sheet` member names the files (relative to the data root) the blocks are built from: `prior`, `vocabulary`,
  `belief_config`, `features_hash` and `routing_ledger` (the vocabulary's shown-species table is the `shown-species.json` beside it), and
  `sha256` holds the SHA-256 of each of these files, the shown-species table included: a file with other bytes is refused when the encoder is built.
  `packages/team-dataset/scripts/native-sheet-config.ts --config RUN_CONFIG --out FILE` writes the member for a run config, from the files the TypeScript belief
  reads and the live ledger, and the service takes it as `--sheet-config FILE`; it refuses a run that names another belief or another ledger's backend. The option names the belief's feature set hash (`features_hash`) in both regimes, and
  the open regime's blocks name it through the derived engine-sheet hash, as the Python encoder and the worker check it. The own trapping check
  is answered by the native engine. A game starts natively only when the routing ledger admits every engine entity its blocks can ask about
  (both teams' entities and every forme the opponent's species can show): `RowEncoder::unadmitted` names the first one that is not. A game
  that is not guaranteed is routed before the run: the generation's router applies the same screen (`routePlan` with the belief's data as `sheet`;
  `sheetEntities` is the TypeScript twin of `RowEncoder::unadmitted`, held equal to it by `fixtures/native-loop/sheet-route.json`), so the game plays
  on Showdown in the same run (counted under the reason `entity`, or `sheet` for a species the belief's data lacks). The host's own check is the
  backstop: a game that reaches it unguaranteed fails the attempt with `EncodeError::Unrouted`, never started natively and never dropped. A request whose block still
  cannot be served (a probe that cannot model the own side, or a sheet the builder does not serve) is `EncodeError::Sheet`, which fails the
  attempt: the row is never encoded over a block that shows less, and no single game falls back on its own.
- **Damage feature rows.** An encoder with the `candidate_features` option needs the configuration's `features` member (`features_config.rs`): the probe ledger, the form table and the mechanics config, each with the SHA-256 of its bytes; the pins; the closed format's export; and the pinned probe's and the validator's services. `packages/team-dataset/scripts/native-features-config.ts` writes it and the service takes it as `--features-config FILE`. A process builds the serving once per configuration, so its services and what they answered last for the run. A request the builder refuses is the seat's forfeit, as in TypeScript. Rows that can't be built (a service, a table or the reader failed) end that game alone: the worker names it in a `skipped` line with the cause `feature_rows` and the rule, and the generation plays it on Showdown. A worker sees only its own share, so it doesn't stop because of such games, however many they are. The generation counts them over all workers against its cap (one game in a hundred, at least one) and stops with the rules that failed when there are more.
  The sets that take each Pokemon as it is on the field now (`probe-damage/4`, `probe-damage-sheet/1`) read the terrain, what each opposing Pokemon holds and the ability in force on it with the readers that the TypeScript side uses (`HeldFacts`, the terrain table of the active format). `probe-damage/1` and `/2` keep the reading their stored rows were made with. Every set reads a cosmetic form as its base species (`cosmetic-forms.json`).
- **What recomputing the sheet blocks costs.** The native summary and the run metrics say it, outside every hash: `sheet_blocks`, for
  the committed attempt only, holds `decisions` (the pair's native decisions played with a block), `recomputed` (blocks built again) and
  `ms` (milliseconds spent building them again, without the hash comparison, summed over the threads that build them).
  `scenarios` is there when the run leaves trapping scenarios out (below): `skipped` were not played, `replayed` were played to check the rule.
  `sheet_cost` of the run metrics adds the other parts: building the blocks in play and loading them ([opponent sheet](opponent-sheet.md)).
- **Where they are built.** The writers hand each Episode's channel, team and regime to a pool of worker threads (`sheet-pool.ts`, one
  thread for each writer; `sheet-service.ts` is what a thread runs) and wait for its blocks, so the thread that plays goes on. The blocks
  are a pure function of the Episode, so the number of threads changes no byte. A thread that fails or ends fails the generation, and
  nothing of the attempt is committed. A session keeps its threads for the next generation; they end with their process.
- **Leaving out trapping scenarios.** About half of the time of a rebuild is spent on short Showdown battles that say whether a possible
  opponent could trap the player's Pokemon. With `ARENEON_TRAP_SCENARIOS=needed` in the environment (`scripts/start_run.py
  --needed-trap-scenarios`) a battle is left out when nothing in it takes part in trapping; `all` is the default. No block changes.
  - What takes part is read from the pinned engine's data and kept in `fixtures/showdown/<format>/trap-effects.json`. On an engine that
    reads otherwise nothing is left out, and both counts of `scenarios` stay 0.
  - A battle is still played when the request shows a trapping flag, when an own Pokemon holds an ability, item or move of that list or got
    an ability or item during the battle, and for each candidate the first time a thread meets it.
  - For 2% of the blocks, chosen by their hash, the battles that were left out are played after all. If one shows a trapping flag, or
    a candidate's first battle does, the watchdog stops the run with the cause `trap_contradiction` and does not try it again. A person has to
    accept that stop before the run can go on ([watchdog](../run-watchdog.md)).
  - Two limits of that stop. The thread that finds the flag writes a small file beside the run; on a full disk it cannot, and the fault is
    then tried again like any other. And only the watchdog of the same machine reads that file, so a generation shared between machines must
    not use the setting until such a finding travels with its share. `scripts/start_run.py` refuses it together with `--native-units`.
- **A helper that hangs.** A sheet thread and an audit digest process each have a limit for loading and for one piece of work (one Episode's
  blocks, one digest), and a sheet thread has a limit for its heap. Past a limit the helper is ended and the generation fails as it does when
  the helper dies; the error names the limit. The time a task waits for its turn, and the time in which the play process itself stands
  still, do not count. The limits are in `config/native/helper-limits.v1.json`: for each the longest healthy piece of work that was measured,
  and the factor it is multiplied by. For a machine that needs more, add a new file with new measurements and name it in
  `packages/team-dataset/src/native-helper-limits.ts`. The heap limit counts objects, not buffers; a heap that fills very fast can still end
  the whole play process.
- **The binding builds it (MC-2, #1538).** `encoder=(root, config_json, team_sets_json, candidate_budget)` on `Host`:
  `root` holds the committed engine data, `config_json` is the `EncoderConfig` (`volatile_buckets`, `condition_buckets`,
  `max_moves`, `max_team`, `max_picks`, `stat_scale`, `turn_scale`, optionally `options` as `read_options`; no other key),
  `team_sets_json` is one array of Showdown sets per team of the pool, in the pool's order. The record must be `closed` or
  `open` (rows are read from validated channels). A `candidate_features` set, any other option the native encoder refuses,
  malformed JSON, a team count that is not the pool's or unreadable engine data raises `ValueError` with a message that
  states the rule (the engine-data message names no path). `RowEncoder::load` leaks the encoder's tables (`Box::leak`) once per process for each
  engine-data root and encoder configuration and shares them with every later load of the same two (a worker in
  `--requests session` mode builds a host per request, so the tables are not rebuilt; only the teams are per request;
  `static_loads` counts the builds). `rows` tuples end in
  `(ordinal, mon_rows, n_own, preview)`, the `RowRef` the Python side reads the arena by. Gate: `tests/host_rows_on_ninjask.rs`
  (8 buffers, a place per parked row, digests equal to the observation crates' for the engine's own channels and candidates,
  `candidate_features` refused).
- **No new native build input.** The encoder is built once per process and root and configuration, and leaked (`Box::leak`; a deep copy of the reducer data's
  vocabulary) so that per-game readers can hold it across waves; nothing in `areneon-observe*` changed.
- **Gate** (`tests/rows_gate.rs`, `scripts/native_rows_reference.py`, in the `rust` job with the Python environment): the
  reference encodes every channel corpus decision (both seats), the A1 and A2 pairs and the golden choice corpus with the
  Python `Encoder`, into `$RUNNER_TEMP`, for the option-less encoder and the lineage's `candidate_matchup` +
  `recent_history` + `history_facts`; the loop's row path (validated channel, incremental reader, arena) must give equal
  whole-query digests, a planted flipped digest is found, and nothing is committed. `tests/rows_wave.rs` plays recorded
  channels through the wave and the host and holds each decision's digest to the observation crates' for the same channel
  and candidates.
- **Parallel rows.** `build_rows` places the rows serially (slot, then seat: ordinals and answer offsets), asks the engine for
  each seat's channel in that order, then encodes one job per game on the host's pool (`rayon`, the `threads` setting).
  `RowArena::split` cuts the arena into per-row slices with the safe `split_at_mut`, so every job writes slices no other job
  holds; no `unsafe`. The places, offsets, arena content, decision digests and the first error (in row order) are those of
  one worker, whatever the thread count (`tests/rows_wave.rs`).
- **Not here.** The padding into bucket rows and the CUDA registration are the Python side's.

- **Phase timers** (#1538). `Stats` carries `engine_ns` (engine start, pending, requests, choose, and the end-of-game outcome, channel check and record in `finish_ended`),
  `reducer_encoder_ns` (`build_rows`, with its channel reads) and `sampler_ns` (applying the policy's draw), `u64` nanoseconds from
  `std::time::Instant`, summed over jobs and merged across half-waves like the counts. `sheet_build_ns` is the time of the
  rows' opponent sheet blocks, summed over the threads that encode them; it lies inside the reducer and encoder step but adds up threads, so it can be the larger number, and
  the hosts report it among their counters, not as a stage. They are measurements only: they
  never enter a record or a hashed output, so record bytes do not depend on them or on the thread count. The jobs of
  a half overlap with the policy's inference, so the sum is CPU-side time per phase, not wall-clock of the wave.

## L4b: the native `damage-aware@v3` scorer and its port (`damage_aware`, `native_port`, ADR-032 section 7, #1588)

Not admitted: games with a `damage-aware@v3` seat stay routed to Showdown (`scripted_actor`, counted) until the admission
below has run; the routing flip is the data entry `native_actors` of `route-plan.ts`.

- **L4b-1 (`damage_aware`)**: the scorer, reproducing `damage-aware-actor.ts` and `-view.ts` decision for decision behind the
  `Port` trait (own slots, foes, `damage` and `speed_order` queries): choice parser, value function, target rules, turn-order
  discount, tie order, fallbacks, the epsilon stream and the ten counts. Held to the TypeScript actor by recorded decisions:
  `fixtures/loop/<format>/damage-aware-v3/regression.json` (the committed corpora, 26 games) and `branches.json` (the same actor with faults
  injected through its own seams: refused probe answers, a refused `stats` query, an assumed set that cannot be built, flagged
  lines, a speed-order tie group; `scripts/damage-aware-regression.ts [--branches]`). The tie group is a TypeScript-parity case, not a
  real probe tie: the honest probe never gave one, so the recorder's probe seam merges a speed order's groups. `damage-aware-regression.test.ts` replays every
  game of both records from the TypeScript actor and requires the committed bytes; `tests/damage_aware_regression.rs` replays them
  through the scorer. A regression set only: drawn from committed corpora, it is not admission evidence (ADR-030 rule 7).
- **L4b-2a (`native_port`)**: what `damageView` does between the scorer and the probe, over three seams. `View` reads a request
  (own actives as combatants, the opposing positions' public facts, the declared field); `Assumer` builds an assumed set from public
  facts with abilities ruled out; `Probe` answers `stats`, `damage` and `speed_order` queries. `Session` is one game's state:
  the memo by query (equal queries are equal hashes, so a repeated query is asked once and `probe_runs` counts probes actually
  run), the remembered refusal and speed-order limit of `askLimitedG`, the maximum hit points by paste. `NativePort` adds the choice
  location numbering (location L is position L - 1 of the sorted letters, empty and fainted positions included), the record's hit-point
  rounding, `assumedForG`'s status rule and the counts that building the foes adds. `Routed` is the probe the loop uses: the admitted
  native probe, and the pinned TypeScript probe for every query the ledger does not admit or the native layer abstains on, counted
  by entity (never a guess). The assumer gets the opponent roster index, as `assumedOf` does, and must fail when the ruled-out
  abilities are exhausted (the port also refuses a repeated ability). `NativePort` and `Session` are checked by hand-worked unit
  tests through the real scorer until the real `View` and `Assumer` of L4b-2b exist; the port-level invariance test shows the
  port forwards only what the view gives it (equal views give equal queries, choices and counts; a view that leaks a hidden fact
  changes them), which is not yet a test over the real reader.
- **L4b-2b-i (`observed`, `wire`)**: the real `View` and `Assumer`. `SeatReader` feeds one seat's validated `SeatChannel` to the
  observe-core public reader and reads its state through the JSON writer the bit-equality gate holds equal to the TypeScript
  reader (a serialisation per decision; typed accessors would be a performance step, not a correctness one). `ObservedView` reads
  the own actives from the seat's own request and team (the pastes come from the legality cache), the opposing positions' public
  facts and the declared field; `ObservedAssumer` drives the assumed-set round machine over the legality cache, answering the
  public-status question once per ability the port ruled out. `wire` is the probe query's JSON and canonical key and the outcome
  reader a transport answers through (`Transport`, `WireProbe`). `tests/damage_aware_observed.rs` replays
  `fixtures/loop/<format>/damage-aware-v3/games.json` (seeded battles played by the TypeScript actor, with each seat's channel, team, legal
  sets, verdicts and probe answers; `damage-aware-games.test.ts` holds it equal to a fresh recording): choices and the nine
  counts equal the TypeScript actor's at every request, and a query that differs by a byte finds no recorded answer. The
  invariance test compares two battles of a pair whose opponents differ only in unrevealed fields (equal asks, choices and counts at
  equal channel prefixes); its negative control gives the assumer a real opponent item and the queries change. A regression set
  from committed corpora, not admission evidence.
- **L4b-2b-ii (`native_probe`, `shadow`, `replay`, the admission example)**: the real probe behind the seam. `NativeProbeProcess`
  (a `NativeProbe`) drives the fork's `ninjask-probe` over named pipes (sets registered by number, a watchdog per request, a death
  budget of three restarts, every start failure or timeout an abstention, never a guess); `LedgerAdmission` reads the committed
  native-probe ledger for the vendored fork's commit and `Routed` sends a query to the process only where it admits every entity of
  the query (a declared Mega is named by the engine's forme table, `LedgerAdmission::with_form_table`, config key `form_table`, which a run must set, and admitted when the ledger admits its entities; with a stone or species the table lacks, it stays with the pinned probe). Everything else goes to the pinned TypeScript probe,
  `packages/showdown-bridge/scripts/probe-service.ts` behind `wire::LineTransport` (one JSON line in, one out). The seat with the
  real probe equals the TypeScript actor's choices, nine counts and per-decision `probe_keys` on the committed games and on a fresh
  smoke (`tests/damage_aware_native.rs`, the `ninjask` CI job). `ShadowedSeat` is the ADR-031 shadow hook: a deterministic sample of
  decisions (the `differential-shadow/1` key over `{game, request_seq, seed}`) is also decided with every query answered by the
  pinned probe; differences are counted and never change a choice. The admission is
  `examples/native_seat_admission.rs` over fresh shards from `packages/team-dataset/scripts/differential-native-seat.ts record`
  (`freshSeed`, `differential-fresh/1`, the TypeScript actor recorded): a shadowed routed pass and a per-query pass, one
  `{record, record_hash}` line, admitted only with zero differences, at least 200,000 decisions and evidence that the native probe took
  part: queries compared, answered natively and decisions shadowed all above zero, at least 50% of the queries it was asked answered
  natively (the rest abstained at the layer), and `native:process` abstentions (never started, died) at most 1% of them. The record
  binds the ledger by `ledger_sha256`, the pinned engine by `showdown_commit` and the tables the seat reads (engine data, cosmetic forms,
  baseline, assumed-set tables, mechanics config, volatile-copy table and the reader's data) by `seat_tables_sha256`: the seat and `verify` refuse a record made
  with other tables, and still read a record from before the field, which has none; `LedgerAdmission::read` and `verify` both check
  the ledger (its commit, the engine, the 200,000-item fresh floor, no count mismatch, and every entity's flag recomputed from its
  counts; `verify` runs the full `readAdmissionLines`), so a doctored ledger is refused. A query with a declared Mega Evolution
  (either combatant's, or the own action's in a speed order) is routed native only when the form table names its Mega forme and the ledger
  admits that entity; with no table, or a stone or species the table lacks, it goes to the pinned probe (the own action's declared Mega adds no entity). `verify` reads it back.
  Run offline: record 16 shards (`--shard K/16 --decisions 12750`; a larger shard passes the engine's string limit), then the example (about 15 minutes
  per pass), roughly one hour. The `on_big_stack` spawn cost per decision is measured by `the_big_stack_spawns_are_cheap_next_to_a_decision`.
- **MC-DA (`damage_seat`, #1588, #1538)**: the seat as a scripted seat of the wave. The plan has a seat kind `DamageAware`; the run's
  `Observer` hands the wave a `SeatMaker` (`Observer::damage_aware`, default none), which opens one `ShadowedSeat` per game and seat
  (`DamageAwareSeat` over `Routed(NativeProbeProcess, pinned probe, ledger)`, the ADR-031 shadow check on the decisions
  `ShadowPolicy` samples, every one when the rate is 10^6 ppm). The wave gives the seat its own channel lines (validated through
  `SeatChannel`, so a line that is not a player's own view fails the attempt), the request's legal set split into non-pending and
  pending candidates, and its own team's index; the plan entry, the opponent's team and the battle seed never reach it (`SeatOpen`
  holds the game number, the seat and its own team). The answer must be one of the candidates. Its decisions count as scripted
  decisions. Each finished game adds a `GameReport` per seat to `Stats::damage_aware` (plan index, seat, the scorer's counts, the
  routing counts of the probe by native / not admitted by the ledger / abstained by entity, the shadow report), sorted by plan index
  and merged across half-waves, so the reports are equal for any slot and thread count. When the ledger refuses the pin every probe
  query goes to the pinned probe and is counted `unadmitted`.
  One pinned probe service and one legality service serve the whole run (`SharedTransport`, `SharedSource`: both are functions of the
  query alone; the legality source memoises by set key across games); the native probe is a process per game, started on its first
  query. **Fail closed**: a `NativeSeatMaker` exists only for a verified admission record (`SeatAdmission`, the one line
  `native_seat_admission` writes, read back under the floors of `readSeatAdmission`: hash, rule, backend version, ledger and engine,
  zero differences, 200,000 decisions, evidence that the native probe took part). Without the record `NativeSeatMaker::new` fails with
  `DamageAwareError::MissingAdmission`; a plan that seats the damage-aware in a run with no maker fails with `NotConfigured`
  (`check_plan`, in `wave::run_split` and `Host::new`) before any engine is built. The TypeScript reader still checks the fresh corpus
  and the ledger's evidence when the routing is flipped. `tests/damage_aware_wave.rs` plays the committed games of the TypeScript actor
  through the wave on a recorded engine: choices and the ten counts equal at every request, routing counted, shadow clean, records
  equal for 1 to 4 threads and 4 to 40 slots, fail closed, the invariance across opponents that differ in everything the plan knows
  (and across the pairs of the corpus) and a forged channel as the negative control; the `ninjask` job also plays them with the
  real probe process under the committed ledger.
  The binding takes seat code 3 and a `damage_aware` configuration (`core::damage_maker`: the admission record first, then the
  ledger, the probe process, the pinned and the legality services; the pool's team sets come from the host). The wave request
  (`wave-request/1`) may seat code 3 (an optional value of an existing field: a request without it keeps every byte and hash) and
  carries nothing of the admission: the wave host (`python -m areneon_ml.native_play.wave_host`) is given the seat's configuration
  with `--damage-aware-config`, refuses a plan that seats it without one (exit 1, nothing on stdout, before a network is loaded),
  and reports each damage-aware seat in its `done` line (`seat_reports`, only when one played). The `ninjask` job plays a tiny wave
  with the seat under a test-approved record (the committed ledger, a self-consistent record) and refuses a wave under no, a tampered,
  a refusing and an absent record.
- **Not yet**: the routing flip (games stay routed `scripted_actor`), and the admission record itself (run offline, committed with the ledger).

## L5a: the wave loop as the generation's native play backend, against a fake host (#1538, #1596)

The orchestration side of ADR-032 section 7, behind a small port so the real host (the PyO3 extension, the Python issuing driver, the Rust rows)
drops in later. `packages/team-dataset/src`:

- **`native-wave-host.ts`**: `WaveHost.play(request)` answers one attempt's natively routed plan entries as JSON-line events (`record` with
  its recorded steps when it has them, `forfeit`, `sample`, `done`); `waveBackend` is a `NativeBackend`, so `playNativeGeneration` hands its records to the
  existing L4 writers under the attempt machine (#531), the shadow sample and forced replay are the existing ones, and routed games stay on
  Showdown. Records are handed on as they come, so the writers work beside the play, and what is made of them is put in plan order: the files do not depend on the
  order the games end in. A failure, however late, ends the attempt, and the writer discards all it wrote. Fail closed (`WaveHostError`): a record or forfeit the
  plan did not ask for, a game twice, a record of another attempt, ledger, seed or team pair, a stream without its `done` line, with a wrong
  count or short of a game, a line after `done`, a host that dies. A game the host did not finish never becomes a record, so never an Episode.
- **`native-wave-process.ts`**: the host as a child process; the request is one JSON line on stdin, the answer is lines on stdout, stderr goes
  to a callback. A non-zero exit, a signal, a line that is not JSON or not an event, or a child that cannot start is a rule sentence.
- **`native-wave-counters.ts`**: G-c (busy share and the share of wall time with fewer than a quarter of the slots live, from the host's
  per-cycle samples) and G-d (the time the writers hold each record, per decision and as a share of the play wall time). Integers, operational,
  outside every hash.
- **`native-wave-budget.ts`**: `T_rust = T - 2 - W - ceil(1.4 R)`, with `T` = 24 threads unless `--native-unit-threads` says otherwise, and the choice of R (0 to 8, default 4 without metrics) so the routed games
  and the native waves are expected to finish together.
- **`native-wave-parking.ts`**: a miss parks its slot for one cycle, below a live-slot threshold the half-wave blocks instead. The #1596
  batch-invariance test plays the same plan with no parking, random forced parking, a pre-warmed cache and every miss blocked, and requires
  byte-identical records and steps while the games end in different orders (negative control: the orders differ).
- **`native-wave-eligible.ts`**: the run-level predicate (`probe-damage-belief/1` and any feature set the native path does not
  serve, `search_labels`, a search candidate, a Team Preview solver) as rule sentences; `fixtures/native-loop/native-eligible.json`
  holds the cases both languages must agree on.

Tests: `test/native-wave-*.test.ts`, on a fake host (`test/support/fake-wave-host.ts`), a fake host process, and one generation through
`playNativeGeneration` with the pinned Showdown as the host's engine (voided attempt rerun; a crashed host stops the generation).

**A host that fails in play** (it had started, and dies or answers something invalid) stops the run command, with the host's own words on stderr. Nothing of
the generation is kept and no event is written, so the next start plays the same generation natively again: a dead host never makes a run slow. The watchdog makes that start by itself after 30 seconds, and
three starts without a new generation stop the run (`no_progress`, see `docs/run-watchdog.md`). A run plays on Showdown only when somebody sets that mode (`areneon_ml.loop switch-backend`), or after a safety
check failed. An event log of an earlier version may still hold a `mode` event with cause `host_failure`. These end the run in the same way:
a host that never started (no such program, a missing module, another ABI, a check of its start that fails), the run's one service failing at a reload between two generations, and too many
skipped games. A host has started when it answered something or wrote its `inference-env.json`, which hosts and game workers do after the checks of their start and before the first game; the run's
one service also when it has played a wave or answered a second reload. A new start of the run starts the service again, also when the run is on Showdown.

### L5a-2: `--native-wave` through the play script and the driver

`play-generation.ts --native-state ... --native-wave [--native-routed R]` (operational flags, no hashed record carries them) plays the natively routed
games with `waveBackend` over the host program named by `ARENEON_WAVE_HOST_COMMAND` (a JSON list: program, arguments); the forced-mode engine of the shadow
check is still the Ninjask server. The runner refuses, before anything starts, a run the predicate refuses and the native probe router beside the wave. The
thread budget (`R` defaults to 4) and the G-c/G-d counters are added to the generation's native summary as `wave` (outside every hash). The Python driver
(`areneon_ml.loop run --native-wave [--native-routed R]`, needs `--backend-ledger`; `R` in 0 to 8) applies `native_wave_refusals` (the twin of the TypeScript
predicate over `fixtures/native-loop/native-eligible.json`) and passes the flags on. R is a budget in this slice: the routed games still play in the one game process;
choosing R from the previous generation's metrics (`chooseRouted`) and running the routed games in R processes come with the real host.
### L5a-3: the wave request and the host's closing line (M-C MC-7)

`ARENEON_WAVE_HOST_COMMAND` names a process that reads one `WaveRequest` line on stdin and writes `record`, `forfeit`, `sample` and `done` lines on stdout
(`native-wave-process.ts`). A real host cannot rebuild a run's teams, seats or sampling from the config safely, so the request (`native-wave-request.ts`,
committed example `fixtures/native-loop/wave-request.json`) carries them:

- `request_format` (`wave-request/1`): an unknown or absent value is refused, as is an unknown field or a non-integer number. A change of meaning is a new value.
- `teams`: only the pool indices the attempt's entries use, sorted, each with its pool `hash`, its `packed` form (the engine's input) and its `sets` JSON. A
  request with entries and no teams, an entry naming a team the request lacks, or a team no entry uses is refused.
- `entries`: per plan entry `game`, `seed`, `teams {p1,p2}`, `seats {p1,p2}` and `baseline_seed`. Seat codes: 0 policy, 1 actor-rule, 2 random-legal; any other value
  is refused (a damage-aware baseline is not a wave seat and is refused while the request is built). Self-play is 0 and 0; a baseline game gives the policy seat 0.
- `sampling`: `mode` (`sample` or `argmax`), `temperature_ppm` (1 to 1,000,000) and `truncation_min_ppm` (0 for none) from the run config (`generation.play`).
- `inference_env_path`: where the host writes `inference-env.json` (ADR-032 section 4), `<generation out>/inference-env.json`. The file names what the played numbers may depend on: the GPU with its driver and libraries, torch and its settings, and `processor` (the model, its vector instruction sets and the one torch's kernels use). A file written before `processor` existed is still read, and counts as another environment. The current clock, the microcode, the number of cores and the host's name are not in it, so a move between two machines with the same processor, GPU and software keeps the environment. A move to another processor model starts the five full-audit generations again.
- `max_turns` (optional): the turn at which the engine stops a game, the run config's `generation.max_turns`; the request builder always sends it, so the
  config is the one source (it reaches `Setup.max_turns` and the adapter's `batch.turn_limit`; the worker's `DEFAULT_MAX_TURNS` only supplies the default of an absent field, as the TS and Python readers do, and never the limit of a configured run). A request without the field is byte for byte
  a `wave-request/1` as it was written before the field, and plays 100, the default of that earlier protocol. A non-integer or a value below 1 is refused. The engine stops a battle once its turn counter reaches the limit and writes no result line, so a game the limit stops has no `|tie` in its channels (the Showdown runner's cap writes one); the adapter never types protocol lines (`tests/producer_rule.rs`), so ending such a game as the runner does needs the fork to write the tie itself. The Rust game worker (`crates/areneon-loop-py/src/worker/request.rs`) reads the field the same way as `wave_host.py` (same rule wording, `DEFAULT_MAX_TURNS` 100 when absent) and sets `Setup.max_turns` from it.
- `threads`: the Rust pool's threads (see below).

Player perspective only: the request is what the host plays, the two seats' teams as the engine's input. It holds no observation, log, verdict or battle seed
beyond the entry's own `seed` (the engine's input), and no hidden information of either seat; the host builds each seat's model input from that seat's own channel.

The host's `done` line may also carry `stats` (whole numbers under lowercase names, at most 64) and `stages` (the whole nanoseconds of `engine_ns`,
`reducer_encoder_ns`, `policy_ns`, `sampler_ns`, all four). They are summed over the generation's attempts and added to the summary's `wave` block as `host_stats` and
`stages` (absent when no host reported them). Operational: outside every hash.

`--native-threads N` (1 to 1024, only with `--native-wave`) replaces the Rust pool's share of the thread budget (`budget.rust`, so `request.threads` and the summary's
`wave.threads.rust`). It is an operational flag: no hashed record, identity, plan, seed or Episode reads it, and a test plays a generation with and without it and
requires the same training set hash and the same summary outside the `wave` block.

`--native-unit-threads N` (3 to 1024, only with `--native-wave`) says how many processor threads this play process may count on; the default is 24. The thread budget splits
that number. When several play processes share a machine, give each its own part. It is operational like `--native-threads`, which replaces the Rust pool's share of the result.

`--native-workers N` (1 to 999, only with `--native-wave`) plays each attempt through the per-GPU inference service and N Rust game workers (`areneon-wave-worker`)
instead of one Python wave host process. `ARENEON_WAVE_SERVICE_COMMAND` (a JSON list: program, fixed arguments such as `-m areneon_ml.native_play.service --worker-bin <worker> --dex <export> --run-dir ...`)
names the service; without the flag `ARENEON_WAVE_HOST_COMMAND` names the in-process host as before. Leave the checkpoints out of either command: the play adds
the generation's own (`--run-dir`, `--preview`, `--battle`), and refuses a command that names another checkpoint or gives `--seeded-config`. The flag is operational: it is not a run-config field and changes no hash.
Records are handed on only after every worker and the service ended cleanly. One service lives for one attempt. The play starts the service before it reads the team pool, so the
service's start-up (networks, row-invariance gate, cross-worker check) runs beside that read; a plan with fewer games than workers gets a service of its own size instead.

**Worker request mode.** `areneon-wave-worker --requests single` (the default) reads one `wave-request/1` line, plays it, writes its events and exits; the input must end after that
line. `--requests session` keeps the process: the policy is set up once before the first request (for a ring worker, the mapped and validated ring and its liveness watch), then each
request line is played in turn, and the process exits 0 when the input ends. An empty request (no
entries) gets its `done` with no games; a malformed request ends the session with exit 2, a failed one with exit 1, after the output of the requests before it. In
both modes each `record` event is written as soon as its game has ended (by a thread of its own, so a slow reader does not hold up the play) and `done` only when every game of the
plan is accounted for: a failed request may have written records, never a `done`, and its records are not used. A request with closed and open-sheet entries has one
host for each regime. They play one after the other, or with `--regimes together` at the same time on the request's threads: the rows they have parked then go to the policy in one call (in
the same ring sections, so the ring and the graphs keep their size), which takes fewer calls and more memory in the worker. For a run on the inference service, set
`ARENEON_NATIVE_REGIMES=together` in its environment, or start it with `scripts/start_run.py --regimes-together`; `apart` is the default. What a game plays does not depend on the games beside it. The run-lifetime host passes them on at once. The host, the engine threads and the environment file are per request (the environment file is read again before each request, so a changed file is the next
request's environment); the encoder's tables are built once per process; the ring's sequence numbers go on across requests. Each request's output is that of a process of its own
(its `done` counters count that request alone); the tests play two real requests, one seating the damage-aware seat, in one session and compare them to separate processes. The
service does not start workers in session mode yet: the consumer that keeps one worker per run and sends it a request per generation is a separate change.

The service keeps its two start-up checks in a cache directory, so a service that starts with the same code, weights, device and pool adopts the earlier result instead of
measuring again (a hit re-runs a small sample of each check on its own device first; a miss, a changed input or a failing check runs it in full, and only a pass is stored).
The directory is, in order: `--rinv-cache <dir>` among the service command's arguments, else `ARENEON_RINV_CACHE`, else `.tmp/rinv-cache` in the repository. Set
`ARENEON_RINV_CACHE=` (empty) to run without it. The directory must be owned by the current user and writable by nobody else.

### L5a-5: the wave host process (M-C MC-8, `ml/areneon_ml/native_play/wave_host.py`)

`python -m areneon_ml.native_play.wave_host --dex <format export> (--run-dir D --preview ID --battle ID | --seeded-config C)` is the program
`ARENEON_WAVE_HOST_COMMAND` names. It reads one `wave-request/1` line on stdin (the Python twin of `parseWaveRequest`: closed fields, integers only, the same
seat codes, teams sorted and all used), loads the networks (the id-checked `load_checkpoint` path; `--seeded-config` is an untrained pair for tests and gates), builds the
`BucketedInference` at the request's temperature, runs the environment gate (R-inv, writing `inference-env.json` at the request's `inference_env_path`; a rerun of the
attempt must find the same environment) and then plays the plan with the issuing driver of `host.py` over the PyO3 `Host` (`RustHostPort`, rows read from the host's own
arena by `ArenaQuerySource`): `advance`, the policy forwards written in place into the answer buffer (registered once with CUDA on a GPU), `apply`, half-wave by half-wave.
The request's teams are the host's pool in order, so a record's team numbers are mapped back to the request's pool indices; `plan_index` is the entry's `game`.

Output: the records of the whole attempt as `record` lines (plan order, JCS), then `done` with `games`, `stats` (the host's counters plus `policy_rows` and `replays`) and
`stages` in nanoseconds (`engine_ns`, `reducer_encoder_ns`, `sampler_ns` from the host's stats, `policy_ns` measured around the forwards; a host that reports no phase timers
leaves its stages at 0). Nothing is written until the attempt finished and every record was held to the plan (each game once, none extra, team numbers in the request).

Fail closed: a malformed request exits 2, any other failure (host error, shape error, environment, R-inv, an unexpected exception by its type only) exits 1; stdout stays
empty, stderr carries a rule sentence, never a value of the request. No `sample` events are emitted (G-c counters are absent for the real host). The seat-code and phase-timer
adapters (`plan_row`, `split_stats`) are the only places that know the binding's plan row and stats names (MC-5 moves them). Tests: `tests/ml/native_play/test_wave_host.py`
(fakes), and on the real module in the `ninjask` job `test_wave_host_real.py` and `packages/team-dataset/test/native-wave-real-host.test.ts` (the process spawned through
`processWaveHost`, a malformed request and a host with no networks refused).

### L5a-4: shadow steps by native re-simulation (M-C MC-9; proposed ADR-032 erratum, owner acknowledgement needed)

The ADR-031 shadow check compares, for each sampled game, the native engine's steps (channels, requests and draws per step) with the pinned Showdown's replay of the
same choices. The Rust wave records only each seat's channels, the choices and the request hashes, no steps. So `steps` is optional in the wave `record` event, and a
record without steps is shadow-checked as follows (`waveBackend`, option `natural`; `native-run.ts` builds it as the Ninjask server in natural mode, as the forced one):

- The shadow replays a sampled game on Showdown (`replay`) before it reads the game's steps (`steps`). At that point, and only then, the backend plays the record's
  choices again on the native engine in natural mode, with the plan entry's seed, the pool's two teams and the same guarded loop (`playBackendGame`) that the
  non-wave native host uses. Its start output and merged step outputs are the game's steps. An unsampled game is never replayed; asking for the steps of a game that was
  not replayed is a `WaveHostError`.
- With `check_processes` above 1 the replays of the sampled games run in that many worker threads (`native-wave-pool.ts`), each with its own copy of the pinned Showdown and its own native
  server; `playNativeGeneration` names the games ahead (`NativeBackend.ahead`), and the shadow awaits and compares them in the sample's order in the play process, as without threads. A thread
  that fails or ends fails every game that waits, so the attempt fails. The re-score's sample is dealt out to as many batch-1 workers, and the number of decisions they scored must be the sample's.
  With candidate features the damage row check runs in as many threads of its own (`rows-check.ts`), which take the sampled Episodes from a shared counter. With
  `early_rows` (the loop's `--rows-check-threads`) they start when the writers have ended, beside the stream; the answer is judged where it is without it.
- With `early_checks` (the loop's `--early-checks`) the re-score's workers start (`readyWorkers` in `native-rescore.ts`) and the shadow's games are named ahead at that moment too. Both samples are
  drawn as without it; a worker whose early start failed is replaced when it is used, and those not used are closed when the attempt's play ends.
- With `writer_threads` (the loop's `--writer-threads`) each writer of finished games is a worker thread (`writer-pool.ts`, `writer-service.ts`) that calls the same `writeRecord` as the play process,
  from a task of plain data (`native-record-task.ts`), with its own engine, feature set and audit process. It is refused when its engine or feature set is not the play process's. The threads end with
  the last written game. One that fails or ends fails the attempt, and its directory is removed only when every thread has ended. A run that reads opponent sheet blocks is refused.
- With `keep_writer_threads` as well (`--keep-writer-threads`) the play process keeps those threads (`keptWriterThreads`) and lends them to one attempt at a time; another one that asks waits until they are given back. The run-long wave host then hands each
  record line to a thread as bytes in shared memory (`held-record.ts`). The thread parses it, makes the checks of `parseWaveEvent` and `compareLists`, answers with the few fields the play process decides from, and
  holds the record until the play process has held those fields to the plan and asks for the game to be written; it takes no other game meanwhile. The play process keeps the line, and parses it only when the shadow
  check or the floor of a sampled audit asks for that game. A line that breaks a rule ends the run's host as a line read by the play process does; a lost thread fails the attempt and is no failure of the host.
- The replayed channels and request hashes must equal the record's for both seats, line for line. Otherwise (or when the replay cannot be played, or ends as a forfeit, or no
  `natural` backend was given) the attempt fails with `WaveHostError`: fail closed, no Episode comes from that attempt, and the error leaves the shadow port (nothing of that attempt is committed).
- A record that carries steps keeps them and no replay happens (the fake host and the older in-process hosts).
- Showdown's replay (`recordBattleTrace`, spec `unjudged_runner: true`) builds each mask once, with the trace's own per-step clone judge, which is what the shadow compares. The runner inside it does not run its second clone judgement (hidden verdicts): the replay actors read no legal set, so the runner records none, and the consistency check between the two judgements skips the verdict comparison while still comparing request hashes and legal sets. The replayed channels, the request hashes, and a refusal of an illegal recorded choice by the engine are unchanged.

**What this changes in the claim.** ADR-032 and ADR-031 read as if the shadow compared the wave's own engine output with Showdown. It does not. The steps the
shadow compares come from a second, sequential native run over the recorded choices; the wave's own run is tied to them only by channel equality (what each seat saw, which
is also what the Episode is written from). Draws, requests and the state hash of the wave's own run are therefore not compared with Showdown. The shadow still proves
that the native engine, given those teams, seed and choices, matches Showdown at the five ADR-028 items; channel equality proves the wave produced the same player-visible
game as that run. A wave-only divergence that leaves both seats' channels unchanged (for example a different draw that no line shows) is not detected. Proposed erratum
to ADR-032 section 7 (wiki not edited here): the shadow of the wave path is by native re-simulation with channel equality, not by the wave's own steps.

### L5a-5: the tensor audit on the wave path (M-C MC-11)

ADR-032 section 5.4: the loop records, per policy decision, the whole-query digest of the tensors it fed the network (`tensor_sha256`, ADR-033 section 5.4) and the
writers recompute it from the written Episode, which holds only the seat's own channel. Before this slice the runner had no encoder to recompute with, so the audit was off.
On the wave path it is always on; the other native paths record no digest (`tensor_sha256` is empty) and stay `off`.

- **Digest port** (`native-audit-port.ts`). A `DigestPort` recomputes one observation's digest. The default is a child process, `python -m areneon_ml.loop.digest_service
  --config RUN_CONFIG --engine-data ENGINE_DATA`, named by `ARENEON_AUDIT_COMMAND` (a JSON list: program, arguments; missing or malformed is a `AuditPortError` before any host
  starts). It starts at the first query, answers in order and is closed with the host. `nativeRunnerWith({ audit })` injects another port for a test.
- **Service** (`ml/areneon_ml/loop/digest_service.py`). JSON lines over stdio: `ready`, then `{"id","query"}` in, `{"id","digest"}` or `{"id","error"}` out. It encodes the query
  with the reference `Encoder` of the run config's own encoder and hashes the unpadded `EncodedQuery` with `areneon_ml.model.query_digest`.
- **Player perspective only.** The port builds the query field by field: the seat's channel up to its request, its own team (`{team}`) and the candidates of that request
  (`enumerateCandidates`, ADR-006 order), never the identity, manifest, seed, the other seat's channel or the opponent's team. The service refuses, by rule, any query or
  observation with another key, so even a caller that tried could not hand it an opponent's team. An error names a rule, never a value of the query.
- **Comparison and fail closed.** The comparison is `auditNativeTensors` (unchanged): each audited decision's recorded digest against the recomputed one. A mismatch is a
  `NativeAuditError`: the attempt's files are removed, nothing of it reaches a stream, and the generation takes the existing canary path (backend mode `showdown`, replayed on
  Showdown). The error names the comparison (`tensor_digest` or `sheet_block_hash`), the game's place in the plan, the seat and the decisions that differ, never a value;
  `native/g<N>.json` keeps it in `audit_failures` and the training loop says it on stderr. It is the first seat found, not a count of all. A run with several play units (`--native-units` above 1) and a generation that ends without a summary do not fill `audit_failures`. A failure of the port itself (process exit, a line that is not JSON, a refused query (the child's own text is not repeated), a request the service answers with another id) is an `AuditPortError`:
  the writer discards the attempt's files and the error ends the generation (nothing is committed, no fallback); the summary's `tensor_audit` is `{mode, checked, mismatched, ms}`, `mismatched` 0 for a committed attempt. The run metrics carry it when the audit was on, with `checked` 0 when every game went to Showdown.
- **A full audit that checks nothing fails closed.** If native games were played in `full` mode and no decision was compared (no seat accepted, no decision recorded),
  `NativeAuditEmptyError` ends the generation and the attempt's files are removed. `auditNativeTensors` also refuses a record holding a decision the Episode has no observation
  for (it would never be compared). Every Policy seat of the wave records a digest (`wave.rs`, `encode.rs`); scripted seats record none and are not audited.
- **Audited seats.** Only the run's own policy seats (`policy_id`, `routed_policy_id`), the decisions it trains on (`NativeAuditInput.seat`); an opponent's seat is not audited.
- **Mode** (operational, outside every hash): `ARENEON_NATIVE_AUDIT` is `full` (default: every decision of every native game) or `sampled:<stride>` (the decisions of the games whose
  plan index is a multiple of the stride; the plan, and so the sample, is a function of the run's seed, so the same decisions are audited on every run of the plan). `off` is refused.
  **Owner decision for the M-C window:** ADR-032 says full in the first clean generations and sampled after (the run-metrics contract says the same), but no config field or
  ADR rule names the stride or the generation at which to switch. The default is full; a sampled steady state needs the owner to choose the stride.
- **Schedule of a training run.** `loop run --native-workers` sets the mode of each generation itself (`audit` in the standing file, which wins over
  `ARENEON_NATIVE_AUDIT`): full until five clean generations have been audited in full, then every 13th game. The count starts again when the inference environment, the worker
  program or the checkout's code and data change (every file under `config`, `fixtures`, `ml/areneon_ml`, `packages` and `rules`, tests left out), and the first generation of every process is audited in full. It is read from the
  committed generations, so a resume goes on with it (`ml/areneon_ml/loop/audit_schedule.py`).
- **Floor of a sample.** A sampled audit compares at least 5% of the auditable decisions and at least 1,024 (all of them when there are fewer). What the
  sampled games lack is audited from further games, in plan order, before the attempt can commit (`native-audit-floor.ts`); the summary's `audit_floor`
  gives the auditable decisions, the floor and what the sample itself held.
- **Limits.** The audit query carries no candidate feature rows, so an encoder config with `candidate_features` makes the service refuse (the audit fails closed): the wave path does not
  record rows yet (L3c, probe service). The candidates the service encodes are the TypeScript enumeration's; a difference from the Rust enumeration is a mismatch, found
  by this audit (and held by `tests/rows_gate.rs` on the Rust side).

Tests: `test/native-audit-port.test.ts` (the query and the process, over `test/support/fake-digest-process.ts`), `test/native-wave-generation.test.ts` (clean record 0 mismatches,
a flipped digest voids the attempt, a sampled audit checks exactly the sampled games' decisions), `test/native-run.test.ts` (the wiring), `tests/ml/loop/test_digest_service.py`
(the digest equals the reference encoder's and the recorded value of `fixtures/native-loop/audit-queries.json`, the queries the Node port builds, the service refuses what is not the seat's own view).

## A game that is skipped: a reader refusal for capacity, or a refused choice

The rule for a native attempt is to fail closed: any refusal of the reader on a game's channel ends the attempt and no generation is committed. One class is
handled differently, because a single game with more than the reader can hold (a Pokemon that has shown more distinct moves than the reducer's per-Pokemon capacity)
would otherwise void the whole generation. When the reader refuses a game with the class `CapacityOverflow` (matched on the typed refusal, never on its text), the
worker skips that game and counts it. The network encoder's own limits (`max_moves`, `max_team`) are treated the same way.

A game played on Showdown is skipped for that second reason too: the policy worker marks its refusal with `cause: "encoder_capacity"`, the game is
written to the log (`game N (seed) skipped: reader_capacity: ...`) and counted in `reader_capacity_skips`. Every other fault of a Showdown game ends the generation.

One other defect is handled the same way: the native engine refuses, as invalid, a candidate its own list offered as legal. The game cannot go on, because the engine
is the authority and there is no other answer to give for it, but the games beside it are not touched. Its cause word is `refused_choice` and it has a counter of its
own, `refused_choice_skips`. It is not a forfeit: a forfeit would score the defect as a loss of the seat. A choice the engine refuses because of something the player
could not know (a trapped Pokemon) is not this: that one is an ordinary refusal and the seat is asked again.

For both causes:

- The game produces no record, no Episode and no training row. Its slot is refilled from the plan, and the games that did play are byte-identical to a run whose plan
  never held the skipped game (rows, offsets and places are rebuilt without it).
- The worker writes one `skipped` line per skipped game, after the `record` lines and before `done`:
  `{"kind":"skipped","skipped":{"cause":"reader_capacity","plan_index":N}}` (or `"refused_choice"`). The `done` line's `games` counts records plus skips, and its `stats` carry
  `reader_capacity_skips` and `refused_choice_skips`, each when there is at least one.
- Skipping is an opt-in of the host (`Host::skipping`); the worker opts in, the Python binding does not, so the legacy Python wave path still fails closed.
- The cap, shared by the two causes and by both engines, is one skipped game in a hundred of the attempt's plan, rounded up, and at least one (`skipCap`: 1 game for up to 100 games, 2 for 101 to 200, and so on).
  One game is the smallest skip that can matter at any size; beyond one in a hundred the refusals are no longer an outlier and the attempt fails closed as before
  with the number of games of each cause. Only the generation (`native-wave-host.ts`, `playNative`) counts, over all its workers. A worker has no limit of its own: it holds a share of the plan,
  so its share alone could stop a run that is far below the cap.
- Any other refusal class of the reader (an unknown id, an unknown line, a malformed field) still voids the attempt.
- In the generation's files the skipped game keeps its row in `generation.json` with `outcome: "skipped"`, no winner, 0 turns and no Episode, and for a
  refused choice `skip_cause: "refused_choice"` (a skipped row without it met the capacity of the reader or the encoder). The
  `league-run.json` record gains the optional `reader_capacity_skips` and `refused_choice_skips` (each at least 1, written only when a game was skipped for it, so every other record keeps its bytes). The
  counts then read `played + forfeits + reader_capacity_skips + refused_choice_skips = games`, and `refused_choice_skips` cannot exceed `native.native_games`. The inspector and the progress
  report list a skipped game as neither played nor forfeited.

## A game with a wrong list of switches: kept, and played on Showdown

After a wave has ended, the host compares the list the native engine offered at every forced switch with the list the pinned enumerator makes from the same
player's own channel and own choices. The cause of a difference decides what happens:

| Cause | What differs | What the generation does |
|---|---|---|
| `candidate_list` | the native list also offers a Pokemon that the partner's own waiting switch brings in | the same attempt is played again without the game; Showdown plays it, for the rest of the generation too |
| `refused_choice` | the engine refused a choice of its own list | the game is skipped, as described above |
| `other_list` | anything else, also a forced switch whose list the worker did not hand over | native play ends as it does when an audited tensor differs, and the generation is played on Showdown |

The games sent to Showdown this way, the games sent there because a worker could not build their damage rows and the skipped games count together against the cap of skipped games; more of them end the generation. The native summary names
the games in the optional field `rerouted`; `generation.json` shows them as Showdown's. A generation without such a game has the same bytes as before.

When the generation is played in shares or by several play units, each share does this for its own games and carries their records; the cap is held over all shares together
(`shared-generation.md`).

**The kept record.** In a run on teams that are not generated it is `private`, and only the project owner plays it again, in their own terminal or through an agent they allowed. Every such game is written to `refused-games/game-<n>-<hash>.json` in the generation's folder before anything is played again. If it cannot be
written, the attempt stops. The record holds what playing the game again needs: the Showdown pin, the native engine's commit and the SHA-256 of its worker program (null when
the engine runs in the host's process), the format, the seed, both teams and seats, all choices up to the refusal, the turn and the request, both engines' lists, the networks'
hashes, the generation and the attempt. Showdown's list is null when Showdown does not come to that request.

- It is committed with the generation, is in its manifest, and goes to the results bucket and to a new machine with it. An interrupted try hands its records to the next one, and
  pruning never removes them.
- It has `data_class: "synthetic"`, and a game is only kept when both teams are known to be synthetic. It holds both teams, so nothing that a policy reads may read it. Messages name the
  cause and the place, never a value.
- After the commit of the generation the run writes one line that starts with `ALERT native play:` to its log for each record.

**Playing one again.** With the environment of a native run (`ARENEON_NINJASK_PYTHON`, `ARENEON_NINJASK_PYTHONPATH`, `ARENEON_NINJASK_DATA`):

```bash
node packages/team-dataset/scripts/compare-refused-game.ts <run>/generations/g000012/refused-games/game-7-0123456789ab.json
```

It prints the cause, what only one of the two lists holds, and the first difference between the two engines, or that there is none. It refuses a record of another Showdown pin or
another native engine. The run itself needs neither the script nor the record.
