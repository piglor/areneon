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
job runs both with checksum-pinned binaries. The root workspace excludes `vendor/`: the vendored Ninjask fork is its own
package with its own lock and toolchain (`make ninjask`).

## L2: the wave scheduler on a fake engine (`wave`, `engine`, `policy`, `plan`, `record`, `fake`)

No PyO3 host and no real observation (L3 needs ADR-033's `PlayerView`). The engine is the `Engine` port; the exact tests
use `fake::FakeEngine` and `fake::FakePolicy`, and `crates/areneon-loop-ninjask` wraps the vendored Ninjask fork.

- **Slots and halves** (ADR-032 section 2): `run(pool, cfg, plan, G, make_engine, policy)` keeps `min(G, plan entries)`
  games in flight in two half-waves A and B; each half owns its engine and its games. `PlanEntry` is a `league-seed/1`
  entry (`plan::league_game_streams` equals `leagueGameStreams`, four pinned vectors); a finished game's slot takes the
  next entry in plan order, assigned by the driver thread when it submits the half's next step (`RunResult::assigned` is
  the plan's own order).
- **Policy-row buffer**: each waiting policy seat is one row. Rows are grouped by role (Preview, Battle) and by candidate
  bucket (`DEFAULT_BUCKETS` 16, 32, 64, 128, 384; 512 rows per replay), chunked per replay, padding counted in `Stats`.
  A request wider than the widest bucket fails the attempt (`AttemptError::NoBucket`); see "Findings".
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
  hashes of a real game come from the channel the observation crate reads (L3).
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

Result (ticket #1537; i7-14700KF, 28 logical CPUs, hybrid, shared with other work at load 3 to 5; fork at 63b78909 built with
its own release profile; rustc 1.97.1; 4,096 slots, 1,500 games per thread, medians of three; decisions/s per thread):

| threads | baseline (observe + step) | loop-indexed | loop-indexed / baseline | raw candidates path | loop-strings |
|---|---|---|---|---|---|
| 1 | 57,484 | 98,841 | 172% | 11,897 | 12,263 |
| 6 | 23,833 | 44,793 | 188% | 7,579 | 8,377 |
| 12 | 14,243 | 24,932 | 175% | 5,197 | 5,416 |
| 19 | 10,491 | 17,025 | 162% | 4,631 | 3,895 |

The null-observation loop is at 162% to 188% of the fork's own batch rate per thread (pass, at least 80%). The Showdown-string
path is at about 21% of it at one thread, and the loop adds nothing over the same engine calls without a scheduler: the cost is
the fork's `Batch::candidates`, which builds the request JSON and parses it (about 4.7x the index path). Scaling at 19 threads
against one thread is 0.17x linear for the loop and 0.18x for the fork's own batch API on the same pool: the 0.7x floor is not met
by either, so it is not the loop's overhead alone. A generation-shaped plan (768 games, all in flight) does not give 19 threads
enough work per step (unsharded 83k decisions/s at 19 threads); `loop-sharded` (S = threads / 4 independent loops, the ADR's
`--game-processes`) reaches 414k to 430k at 12 and 19 threads against 186k to 191k for the baseline (load 9 during that run).
Battle requests can list more than 384 candidates (450 seen; 2 of 7,005 battle rows on random play, 15% fall in the 129 to 384
bucket), which the default buckets refuse as an attempt failure: the ADR's default needs a wider top bucket (see the ticket).
