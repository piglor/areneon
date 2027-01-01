# Starting a training run on a generated team dataset

The generation loop draws its teams from the interim pool of committed fixture
teams unless the run config names a generated dataset (`team_dataset` in the
`TrainingRunConfig`: a directory and a dataset hash). The pool then
holds the dev and training teams of the dataset, never the validation teams, and
each team is read back through the dataset reader (the pinned engine validates
it, every hash is recomputed). A run without `team_dataset` plays the interim
pool exactly as before.

Notes on how the teams are used:

- A set that names a Mega forme starts a battle as its base forme (the engine's
  validator normalises it); the pool holds that form, and the cumulative team set
  lists its hashes. The stamped hash is over this normalised form, so a
  Mega-forme paste's raw hash differs from its stamped hash.
- Pastes that normalise identically collapse to one pool entry.
- `generation.excluded_abilities` of the run config is applied to the pool.
- The dataset is generated without `--reference`, so it deduplicates against
  nothing; its own validation split is the one the pool refuses duplicates of.

## 1. Generate the local training split

The training split is never committed. Generate a dataset into the gitignored
`.tmp/` (about a minute for the pilot, then about 1 ms per draw). The keys are
public values for a public dataset; pick fresh 64-hex strings for a new dataset.

```bash
node packages/team-dataset/scripts/generate.ts generate \
  --config config/teams/gen9championsvgc2026regmc/generator.json \
  --labels config/teams/gen9championsvgc2026regmc/labels.json \
  --format gen9championsvgc2026regmc --out .tmp/datasets/train-v1 \
  --dataset-id train-v1 --generation-key HEX64 --assignment-key HEX64 \
  --dev 200 --validation 200 --training 20000
```

Verify it and print its dataset hash (SHA-256 of the manifest hash and the sorted record hashes of every split, recomputed from the records, so any swapped, added or removed record changes it):

```bash
node packages/team-dataset/scripts/dataset-hash.ts --dir .tmp/datasets/train-v1 --format gen9championsvgc2026regmc
```

## 2. Configure the run

`config/training/public-gpu16.json` is sized for a 16 GB GPU (6 layers of width
256, 256 self-play games and 64 games against each scripted baseline per
generation, 8 games in parallel). Copy it, then change:

- `model.encoder.max_moves`: 9. That is the most moves an opponent can have seen
  of one Pokémon: its own four, four of a Zoroark shown in its place, and
  Struggle. (The file keeps the 8 that earlier runs used.) The encoder never drops
  a move: a game with a Pokémon that shows more is left out of its generation, and
  more than one such game in a hundred ends the run;
- `seeds.run_key`: a fresh name for every run (it names the battle seeds, the
  team draws and each Episode's collection record);
- `team_dataset.dataset_hash`: the hash printed above (`path` is relative to
  the repository root, where the driver runs).

The config is hashed as a whole, so a change is a new run.

**The learning rate of a Regulation M-D run.** That file learns at 300 (millionths). New Regulation M-D networks of this size
collapsed at 300, so the watchdog refuses to start one at 300 or more, a rising schedule's last value included
(`config/experiments/collapsed-learning-rates.json`). `python -m areneon_ml.loop run` without the watchdog does not check this.

**The production run.** `config/production/gen9championsvgc2026regmd.v1.json` says what is decided for it. Nothing in it is open
now: the policy is `control`, which has no input for the opponent's sheet, all games are closed, and `ledger` names the full-tier battle ledger
([the native engine](architecture/native-battle.md)). While a declaration has open points, `open` prints them. `write` makes the run config, the watchdog's limits and a record of what they were made of
in `.tmp/production/`; it refuses while anything is open. `scripts/start_run.py` starts a run of that name only from this
config, with `--limits` naming these limits (no field may differ), and only while the declaration is unchanged. A machine that
plays the run needs the declaration (it is in the checkout) and `.tmp/production/record-<run_key>.json`:

```bash
.venv/bin/python -m scripts.production_run open config/production/gen9championsvgc2026regmd.v1.json
.venv/bin/python -m scripts.production_run write config/production/gen9championsvgc2026regmd.v1.json
```

*A run that goes on from a stored round.* A declaration with `"start": {"run_key": "RUN-1", "generation": 100, "optimiser": "carried"}` is
[a new run from that round](#starting-a-run-from-a-stored-round-of-an-earlier-run-start_from). Give `write` what `start-point` printed for it with
`--start-point FILE`. With `"minibatch": "declared"` its `minibatch_size` counts in place of the template's. Rounds count from 1 again: the
strength check, and the check of the native engine with the run's own model, are due at the same rounds as in any new run.
`gen9championsvgc2026regmd.from-248.v1.json` goes on from round 248 of the first production run, on an L4. Its `seconds_per_generation` is the
time of round 2, which the watchdog compares, not that of a later, shorter round. `gen9championsvgc2026regmd.from-zero.v1.json` starts from fresh networks
and waits for decisions; `open` prints which.

*Another weight of later decisions.* `"gae_lambda_micro": 800000` in a declaration counts in place of the template's `ppo.gae_lambda_micro`.

*A pair for the native engine's campaign.* `config/production/gen9championsvgc2026regmd.check-pair.v1.json` is a run of the same kind that
only makes a learned pair for `docs/native-pair-campaign.md`: the sheet arm from fresh networks, 80 generations, generated teams. Its last generation is
the one to test. No later run may build on it, because its battle ledger is provisional. Keep its generation 0 whole.

*Which policy.* `arm` is `sheet` or `control`, or `experiment`: then the matches of the sheet experiment decide it when the config is
written. Give `write` the experiment's declaration and what `loop progress` printed of each declared match. The sheet policy is
taken only when the lower end of its 95% interval is above one half in every match. A match that does not count, or a missing one, is
refused. The record keeps the hashes of these files.

```bash
.venv/bin/python -m scripts.production_run write config/production/gen9championsvgc2026regmd.v1.json \
  --experiment declaration.json --match match-1.json --match match-2.json
```

*Real teams.* `teams` is `"generated"`, or the share of the seats that play whole real teams, in thousandths: `{"real_permille": 300}`. Such a run
needs two snapshots, [the owner's](own-teams.md) and [a public one](public-teams.md). Name both in a file on your own computer and give it to `write` with
`--real-teams FILE`:

```json
{
  "format": "real-teams/1",
  "own": { "snapshot_hash": "<hash>", "pool_commitment": "<commitment>", "training_teams": 40 },
  "public": { "snapshot_hash": "<hash>", "source_weights": [{ "source_id": "league-a", "weight": 4 }] }
}
```

`training_teams` is the number the owner's snapshot command printed after "For training". The owner's share is 1.5 thousandths for each of them, at
most 150, and the public teams have the rest: with 40 teams, 60 and 240. Without both, nothing is written. The run is private, and it starts
only with the owner's permit ([On a machine without your terminal](own-teams.md#on-a-machine-without-your-terminal)).

*The strength check.* `strength_check` is `"off"`, or an object. The numbers here only show the form:

```json
{"every": 20, "games": 600, "stop_below_ppm": 505000, "in_a_row": 3, "teams": "config/evaluation/rate-pilot-teams.json"}
```

Every 20 generations the newest networks then play those of 20 generations before. Three scores in a row below 50.5% stop the run
(`plateau` in `docs/run-watchdog.md`). The teams are generated ones that the run does not train on. Make them on the
machine of the run before it starts; `start_run` finds them there and refuses a start without them:

```bash
node packages/team-dataset/scripts/evaluation-teams.ts --config config/evaluation/rate-pilot-teams.json \
  --training .tmp/inputs/md-production-1/dataset --out .tmp/inputs/md-production-1/strength-teams
```

**The damage-aware baseline as a training opponent.** `generation.baseline_games`
may list `{"actor": "damage-aware", "policy_id": "damage-aware@v1", "games": N}`
beside `random-legal` and `actor-rule` (ADR-018); `"policy_id": "damage-aware@v3"` plays the corrected
scorer of `config/baselines/damage-aware.v3.json` instead (#1183), with its own identity hash and counts in
`baselines`. That seat is scripted: it
chooses by the pinned engine's own damage and turn order, read through the
mechanics probe, from its own view only, and it is never queried against the
policy worker. Its Episodes are kept and the training loader refuses them; only
the frozen pair's seats train. A run that adds it is a new run (a new `run_key`):
the list is part of the config hash. `league-run.json` then carries `baselines`:
the baseline's policy id, its identity hash (config, mechanics config, adapter
format, state-reader file and version manifest: games with another hash are
another baseline) and the summed per-game counts (decisions, probe queries and
runs, `unsupported` answers, reader and assumed-set fallbacks, `epsilon_plays`).
A rising `unsupported_queries` or fallback count shows the baseline drifting
towards `actor-rule`. Wall-clock time is not recorded in the run files (they stay
byte-identical). The baseline reads the committed vocabulary of the one
supported format (`gen9championsvgc2026regmc`) and refuses another. The record
and the config must agree: `baselines` lists exactly the config's damage-aware
entries; one identity hash per policy id per generation is enforced when the
record is built (a record holds one hash per entry). The cost measured in
ADR-018 slice 2 on a loaded shared machine (a pessimistic estimate, not a
guarantee) was a median of about 170 ms per baseline decision (95th percentile
about 350 ms, worst about 520 ms) and about 14 minutes for 200 games at 25
decisions each, so size the share of games against it from that figure: a
baseline game costs roughly 5 to 10 times a `random-legal` game in
simulator time. Use `epsilon_ppm` of the baseline's reviewed config record for
diversity only in training; it is part of the identity.

## 3. Start the run

The learner runs from the separate GPU environment (`ml/gpu-env/README.md`); the
policy worker stays on CPU torch from the root environment, unless the run's config says
`generation.inference.device: cuda` (section 11), which starts the play workers from
the GPU environment instead.

`--engine-data` names the engine-derived table of the run's format, and each format has the version
`config/regulation/engine-data.json` gives it: `engine-data-2.json` for `gen9championsvgc2026regmd`,
`engine-data.json` for `gen9championsvgc2026regmc` (the commands below use that one). An older table than the
format's is refused, and the message names the file to give.

```bash
ml/gpu-env/.venv/bin/python -m areneon_ml.loop run --config my-run.json \
  --run-dir .tmp/runs/my-run --engine-data fixtures/showdown/gen9championsvgc2026regmc/engine-data.json \
  --generations 10 --worker-python .venv/bin/python
```

A run with a `team_dataset` starts `packages/team-dataset/scripts/play-generation.ts`
for each generation; one without starts the bridge's own script. The driver
resumes a killed run from the last committed generation.

Self-play is bound by the one policy worker and the one Node process that judges every
request. `--game-processes S` shares a generation's games over `S` Node processes and
`--policy-workers K` gives each its own `K` worker processes (for example `--game-processes 4
--policy-workers 3` on a 28-core machine). Both default to 1 and are flags of the driver, not
fields of the run config: the plan, the seeds, every Episode, the stream and the learner-state
hashes are the same for any `S` and `K` (a game stays on one worker, every worker is
deterministic and no draw depends on which process served a game). Each game process loads the
team pool itself, so memory and start-up CPU grow with `S`. Byte equality holds while no query overruns its latency budget (an overrun is a recorded
forfeit, as at one worker). Progress evaluation never batches or shards.

After each generation commits, the driver writes `<run-dir>/metrics/g<NNNNNN>.json`: wall
clock per phase (play, load, train, write, seal), throughput, the learner's peak
accelerator memory (null on a CPU learner), device and threads, and optionally the peak
reserved accelerator memory and the peak resident sets (see below). The file is outside the
generation manifest and every hash, so reruns stay byte-identical. A crash between the
commit and the write loses that generation's timings, and a resume does not write them
again; the run dashboard (`python -m areneon_ml.loop report`) says `not recorded` for it
and lists the SHA-256 of each metrics file among its inputs.

### Sizing a run to a machine

The operational flags below change how much memory and how many cores a generation
uses and, but for `--learner-micro-batch` and `--learner-shared-parts` (which round the weights differently), nothing it writes: the plan, the seeds, every Episode, the stream, the tensors and the
learner-state hashes are the same for any value (each flag has a test; the play flags were compared on a full-size generation with `diff -r`,
the load flags by a digest over every tensor). None is in the run config.

| flag | what it sets | default |
| --- | --- | --- |
| `--game-processes S` | Node game processes that share a generation's games | 1 |
| `--policy-workers K` | policy worker processes per game process | 1 |
| `--max-concurrent-starts N` | policy workers (handshakes) starting at once across all game processes; passed to the play script only when given (#1394) | 2 (the play script's) |
| `--no-memory-guard` | skip the memory guard below (for experts) | guard on |
| `--node-heap-mb M` | `--max-old-space-size` of each Node game process | Node's own |
| `--generation-timeout-minutes M` | wall-clock limit of a generation's play phase; past it the driver kills the Node process tree and the generation fails, nothing committed | 180 |
| `--per-generation-process` | start one play process per generation instead of one play session for the run (see "One play session for the run"); the files are the same bytes | one session |
| `--load-processes N\|auto` | worker processes that check and encode the stream in the load phase (and that encode the teacher draw of `ppo.imitation` in the train phase); `auto` sizes them at each load phase from the usable cores (half, at most 16) and the `MemAvailable` read at that moment (400 MB each above a 2 GB reserve; an estimate, not a guarantee), capped by `--load-memory-mb` | 1 |
| `--learner-profile FILE` | the next four learner settings from one file of `config/learner/`: `--learner-micro-batch`, `--learner-resident-mb`, `--learner-shared-parts` and `--early-load-workers` (see "The learner's settings in one file" below) | none |
| `--learner-shared-parts` | in the learner, score a Battle minibatch's real candidates alone and compute each different slot action of a decision once. The function is the same, but the weights round differently, as with another micro-batch, and after a few hundred steps they are clearly different weights: compare two such runs by their playing strength. Not together with `--learner-cuda-graphs`. On an L4 an update took a third of the time (see "The learner's settings in one file" below). To measure it on your card, on a played generation, with nothing else using the card: `python scripts/learner_path_check.py --run-dir RUN --engine-data FILE --micro-batches 64,128,256`. Recorded as `learner_shared_parts` in `metrics/g*.json` | off |
| `--learner-ready-actions` | with `--learner-shared-parts` and `--learner-resident-mb`: find the different slot actions of every Battle decision once, when the decisions are put on the device, not again in every pass, where the learner has to wait for the device to count them. The weights, checkpoints and reports are the same bytes, so a run in progress may turn it on. It takes a part of the resident memory; where that does not fit, the run prints a line and works as without it. The gain is not measured yet | off |
| `--switch-learner-path` | a run that goes on refuses to change `--learner-shared-parts`; this allows it. Do not use it in the middle of a run that you compare with another one | off |
| `--early-load-workers N` | for a run with natively played games: `N` worker processes (start with 4) check and encode each finished game while others are still played, so the load phase finds it ready. The trajectories and every hash are the same. `metrics/g*.json` counts in `early_load` how many Episodes were ready and why the others were read as before, and the run prints one line a generation. The update cannot start before the last Episode is encoded: when games are written faster (`--writer-threads`), more workers are needed. If the phase `load_games` in the file `ARENEON_PHASE_LOG` names takes more than a few seconds, they do not keep up. | off |
| `--load-beside-checks` | with `--early-load-workers`: read the generation's stream while its games are still checked against Showdown and a sample of its decisions is scored again, instead of afterwards. Nothing is trained before both checks have passed: when one fails, what was read is dropped. If the generation is played again, or anything goes wrong with the early read, the load phase reads the whole stream itself: the early workers have ended by then, so that generation loads slower than without the option, with the same result. The trajectories and every hash are the same. The run's `early load` line says `loaded beside the checks` when it was used, and the phase `load_beside` in the file `ARENEON_PHASE_LOG` names is the time it took. On an L4 with 2,304 games a generation the load phase fell from about 19.4 to 0.3 s, and the two checks beside it took about 3 s longer | off |
| `--train-beside-checks` | with `--load-beside-checks`: make the learner's update while those checks still run. It starts once every game is played and the stream is read. Until the checks have passed, its result is in the learner's memory only: no checkpoint, learner state, report or metric is written and the inference service gets nothing. When a check fails, or the generation is played again, or the update runs out of memory, the weights, the optimiser and the random stream go back to what they were; a generation that is still good is then trained as without the option. Every hash is the same. The run prints `trained beside the checks in N s` for a generation that used it, and `train` in `metrics/g*.json` is then only the time the run still waited for the update; the phase `train_beside` in the file `ARENEON_PHASE_LOG` names is the whole of it. The update and the checks share the processors and the GPU, so both can take longer. Not with CUDA graphs, `ppo.imitation` or `ppo.search_distill` | off |
| `--train-before-stream` | with `--train-beside-checks`: start that update as soon as the generation's last game is finished, before its training stream is written and read. It needs the early result of every Episode: when one is missing (an early worker that ended, the memory limit), the update starts from the stream as without the option. The update counts only if the stream then holds, Episode by Episode and in the same order, exactly the bytes it was made from, its TrainingSet is the one it belongs to, and every check passes; otherwise it is undone as described above. Every hash is the same. The phase `load_games` in the file `ARENEON_PHASE_LOG` names is the time from the last game to the start of the update. The comparison with the stream is the phase `confirm_stream` and is made by a process of its own, so that it does not slow the update down; if that process ends or does not answer, the learner's process compares. A generation with `load_beside` instead started its update from the stream. The update, the stream and the checks share the processors | off |
| `--hand-over-early` | with `--train-before-stream`: take the early load workers' results over while games are still played, at the workers' low priority, so that little is left to take when the last game is finished. Every hash is the same. The learner's process then holds the results during the games as well; together they stay under the memory limit of `--early-load-mb`. The phase `take_over` in the file `ARENEON_PHASE_LOG` names is the time during which it did so | off |
| `--hash-beside-training` | flush and hash a generation's files in another process while the learner trains, so that the commit after the training only has the new files left. Every file and hash is the same: an early hash counts only for a file that has not changed since, and everything else is hashed at the commit. A file that cannot be written to disk fails the round, as without the option. | off |
| `--early-load-mb M` | the memory the results of those workers may take in all; above it the rest is read in the load phase. Expect about 0.7 GB for 768 games and 2.1 GB for 2,304, and up to about 750 MB for each worker beside it on a large machine | 4096 |
| `--keep-loaders` | with `--early-load-workers`: start these workers once, in the first generation of this start of the run, and give them one generation after another, together with the process that compares the stream for `--train-before-stream`. Without it every generation starts new ones and ends them, which takes longer the more workers there are and the more memory the learner's process holds. Every hash is the same. A worker gives its memory back after each generation and does nothing until the next. All are replaced when one of them has ended, does not answer or did not hand over everything. With one or two workers there is little to save | off |
| `--share-loader-memory` | with `--early-load-workers`: read these workers' results in memory they share with the learner's process. Without it every result goes through a pipe and is copied twice in one thread of that process, which the start of the update waits for. Every hash is the same. The results count towards `--early-load-mb` as before; those of a voided attempt keep their place until the generation is over, so after one the results may take up to twice as much. With `--keep-loaders` the workers keep this memory from one generation to the next. A result that has no room there goes through the pipe, also when the results of the generation before are still in use. The line `early load` a generation prints says how many results were read this way | off |
| `--no-teacher-prefetch` | with `ppo.imitation`, fetch the teacher draw in the train phase instead of while the generation plays. By default the draw's first indices (a quarter more than the previous generation's K, from the learner's own seed) are read and encoded in forked workers during the play and found in memory by the update, which reads only a shortfall; every file is the same bytes either way. The prefetch holds that draw, for every member of a population, in memory from the play on and runs its workers beside the play | off |
| `--load-memory-mb M` | cap on what the load workers may add (about 400 MB each); fewer run if `N` does not fit | none |
| `--learner-micro-batch N` | run each learner minibatch through the network in chunks of at most `N` decisions, backpropagating each chunk at once scaled by its share (gradient accumulation); also on `learner clone` and `learner bench`; recorded as `learner_micro_batch` in `metrics/g*.json` | none (one pass) |
| `--keep-records` | before each generation, copy the native event log and the run's records in `native/` to `<run-dir>.records/<generation>/`, for a results push that starts late ([run-results.md](run-results.md)). The push deletes the copies it has stored; without a push they stay | off |
| `--learner-resident-mb N` | hold a role's decisions on the learner's device when they fit `N` MB, without padding (about 41 KB a Battle decision and 145 KB a Preview decision of the damage-feature network), and build each minibatch there, padded as `collate` pads it, instead of collating and copying it; a role that does not fit, by the budget or by the memory the device has left, keeps the default path; byte-neutral (gradients, checkpoints and reports equal the default path's bit for bit, proven on the CPU twin) | none (collate and copy) |
| `--learner-cuda-graphs` | replay the learner's micro-batch steps and no-gradient scoring passes as CUDA graphs, captured once per input shape; bit-identical to the eager path (weights, checkpoints and reports are the same bytes), so a run in progress may turn it on. The same as `learner.cuda_graphs: true` in the run config, which is part of the run's identity, where this flag is not. Needs `learner.device` `cuda` and `--learner-micro-batch`; refused for a population run. A capture that fails stops new captures and that step runs eagerly; one that runs out of device memory also drops every captured graph and frees its memory, and the run goes on eagerly | off (eager) |

`--learner-micro-batch` is the one flag here that is not byte-neutral: it does not change the config
or the hashes of anything but the learner's weights, and the chunked gradients equal the single pass's
only up to float32 rounding (the sums are taken in another order), so a run is reproducible only for
the same value (and, as ever, the same machine and software). Absent, the learner is the single pass of
every earlier release, byte for byte. **Without shared parts, use it on a card with 24 GB or more and nothing else on it: `--learner-micro-batch 256`. Beside the inference service of a native run on an L4 use 64: a minibatch of the widest decisions did not fit there in one chunk**
(the whole 256-decision minibatch in one chunk; measured on an L4 with the encoded teacher cache, a
generation's learner step ran 825 decisions a second against 427 at 64, and the two updates agree: mean
policy KL 6e-8, top-1 agreement 1.0). The learner stays in float32 with TF32 off: TF32 gave 7 % more
throughput and a different policy (top-1 agreement 0.94). With the encoded teacher cache (on by default,
below) one `--load-processes` worker is as fast as four, so leave it at 1 and keep the cores for game
generation. **On a 16 GB card use `--learner-micro-batch 64`.** Each query
in a minibatch is padded to the minibatch's largest candidate count (about 45 MB of activations a query
at width 256), so one optimiser step reached about 16 GB on a 16 GB card, WSL then paged to system
memory and the train phase ran 8 to 9 times slower (463 s against 53 s for the same work). With 64 the
same generation trained in 53.1 s at a peak of 4.18 GB allocated and 8.09 GB reserved; with 128, 64.9 s
at 8.03 GB allocated and 15.88 GB reserved (at the edge). The no-gradient passes (frozen log-probabilities,
anchor scores, the imitation and label evaluations) are chunked by the same size, which can change their
padding and so their values at float rounding.

#### The learner's settings in one file

**On an L4, start a new run with `--learner-profile config/learner/colab-l4-shared-v1.json`.** It takes the whole minibatch of 256 at
once with shared parts, keeps up to 4096 MB of decisions on the card, and encodes finished games early with 4 workers. An option
typed beside the file has to agree with it. On another machine the run warns and goes on. The early loader needs natively
played games, so a run without them refuses the file. A file that a run has used is never edited: other settings are a new file.

Measured on one L4 (12 CPUs), 384 games a generation, minibatches of 256, the learner alone on the card:

| learner | seconds for an update | allocated | reserved |
| --- | --- | --- | --- |
| shared parts, 256 at once | 14.6 | 4,069 MiB | 5,098 MiB |
| without shared parts, the fastest setting (CUDA graphs, parts of 128) | 45.2 to 45.4 | 4,922 MiB | 12,658 MiB |

In the training loop, without shared parts and in parts of 64, the train phase of the second generation took 43.7 to 44.2 s. Early loading cut the load phase
from 13.2 to 3.4 s, and the play took 0.9 % longer. All four of those runs ended with the same checkpoints. With shared parts
whole generations were timed on an L4 with 12 CPUs, six writers, the full tensor audit and networks that had learned nothing: 355 s for 1,536
games, and 449 s for 2,304 games with both checks at once in three parts (`--parallel-checks --check-processes 3`). Without damage rows.

**Beside the running inference service it fits on an L4**, measured with the memory check below: decisions as wide as they can be and a
full store took 7,427 MiB for the learner. With 10,288 MiB for the service at its fullest, 4,848 of the card's 22,563 MiB were left.
That was without the damage rows. Damage rows need more. So
before a long run, start the run's own command once through the memory check, with a run directory to throw away:

```bash
python scripts/learner_memory_check.py memory.json run --run-dir .tmp/memory-check --generations 1 <the run's other options>
```

It plays and trains one generation with the service on the card, then takes minibatches as wide as a decision can be beside a full
store. In `memory.json` the entry with `micro_batch` 256 has to say `fits: true`, and `total_mib` less
`allocated_mib` less the larger of `others_mib` and 10,288 (the service at its fullest) has to leave at least 2,048. If it does not, use smaller parts, in a new file.

**A run that is already going should keep its learner.** The file changes no format, encoder version, config hash or other
identity, and checkpoints stay readable either way. But the weights are not the same bits: after two updates on a quarter of
the games they were apart by 6e-5 of the way those updates had moved them, about as far as with parts of another size, and that
grows with every update. A run that started without shared parts therefore refuses the file. `--switch-learner-path` allows it from the next
generation on; do not use it in a run that you compare with another one. A generation trained with shared parts holds one more
file, `learner-path.json`, which its manifest lists.

What a process holds, measured on the 28-core, 24 GB, 16 GB GPU machine with the 20,000 team
`train-v1` pool, 768 games per generation (`S` = 4, `K` = 2):

- A Node game process peaked at 1.1 GB over a generation before the change (about 0.86 GB of
  it reached while loading the team pool). It writes each Episode to the
  generation's `episodes/` directory when its game ends and keeps none, so its memory no longer
  grows with the number of games (the stream is built by reading the files back one at a time).
  `--node-heap-mb 640` makes V8 collect before it grows: 0.59 GB for the largest game process
  at the same wall time (219 s against 242 s without the change). At 448 it was 0.57 GB and 230 s;
  nothing below 448 was tried, and a heap cap too small for the pool would fail the process, so
  start near 640.
- A policy worker is 0.42 GB (CPU torch and the two networks) and does not shrink. A CUDA policy
  worker (`generation.inference.device: cuda`, section 11) is about 3.3 times that: 1.44 GiB at
  this network size (see "Host memory of CUDA workers" in section 11).
- The whole play tree peaked at 7.76 GB before, 7.56 GB with Episodes on disk and 5.70 GB
  with `--node-heap-mb 640`. A rule of thumb for the play phase:
  `RAM = S x (0.6 + 0.43 x K) GB`, so `S` = 4, `K` = 2 is about 5.8 GB and `S` = 6, `K` = 3 about 11 GB.
  With CUDA workers it is `RAM = S x (0.6 + 1.6 x K) GB`: `S` = 2, `K` = 1 is 4.4 GB, `S` = 6, `K` = 2
  is 22.8 GB, which does not fit a 23 GB machine.
- The driver holds the learner and the generation's encoded steps (on the CPU; only the
  current minibatches go to the GPU). Its resident set peaked at 0.78 GB in the load phase of a
  1.2 GB stream (18,959 steps), 0.93 GB with `--load-processes 6`; a CUDA learner adds its
  context, so plan 1.5 to 2 GB per run (measured on the CPU only). Each load worker peaked at 0.29
  GB, most of it shared with the driver by fork, and `--load-memory-mb` limits them (400 MB each).
- The load phase of that stream took 103 s in one process. The contract check no longer
  re-checks the repeated log prefix (91 s), and `--load-processes 6` gives 23 s and 12 gives 16 s,
  to the same tensors (a digest over every tensor of the 2,432 trajectories is equal before and
  after). The workers' results are sent as one byte blob each, not through `multiprocessing`'s
  tensor transport, which sends every tensor through its own file descriptor and made the
  parallel load slower than the serial one.
- On the GPU a 6-layer, 256-wide learner on that stream peaked at 4.5 GB allocated and 7.6 GB
  reserved. The learner process used to keep the reserve between generations (the 15.5 GB seen with two
  concurrent runs was the peak allocated, 4.9 GB each, plus cache). The driver now calls `torch.cuda.empty_cache()` after each
  train phase: the reserve drops to 1.0 GB (305 MB of it in use: weights and optimiser state)
  until the next phase. `run-metrics` records the peak reserved memory next to the peak
  allocated. From outside, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in the learner's
  environment limits fragmentation further.

The memory guard (#1394). At 9 game processes a 4-member population generation was OOM-killed on a
23 GB machine (peak about 18 GB plus swap at 6 processes). Before each play phase the driver
compares `MemAvailable` from `/proc/meminfo` (swap is not counted: a run that swaps misses its latency
budgets), less 4 GB kept for the driver and the load phase (its resident set was observed at 3.2 to 3.6 GB), with `S` times an estimate per game process, and if `S` does not fit it refuses with a fixed
message (a `PlayError`, exit 4, nothing started) naming the largest `S` that does. It never lowers `S` itself: you choose.
The estimate is the largest game process peak plus `K` times the largest policy worker peak (times the
members of a population run) of the newest `metrics/g*.json` that has both
`peak_rss_bytes.game_process` and `peak_rss_bytes.policy_worker` (a population run reports them too since #1394, as the single lineage does); with none (generation 0, or a run
without Linux resident-set figures) the default is 0.6 GB per game process plus 0.43 GB per policy
worker, the rule of thumb above, with every member of a population counted (the 4-member, 6-process smoke needed about 2.4 GB a process: S = 6 passes at 19 GB idle and S = 9 is refused). Once learned peaks exist a population run counts `min(members, 1 + ceil(members / S))` members per process instead, since each process plays a consecutive run of the member-ordered plan. The figures are read from one machine's `MemAvailable`, a moment
estimate: a run that starts when other work is about to grow can still swap. Where `/proc/meminfo`
cannot be read the guard does nothing. `--no-memory-guard` skips it. Operational, outside every hash.

How many runs fit. On this machine host RAM is the limit, then the 6 GB swap: one run at
`S` = 4, `K` = 2 with `--node-heap-mb 640` needs about 5.7 GB during play (and 1.5 GB in load and
train), so two overlap in 24 GB with room to spare and three only if their play phases are
staggered (play was about 220 s of a generation that took 280 to 400 s here) or `S` is lowered. Before this change
two runs filled the swap and made workers miss their 30 s latency budget (a recorded
`latency_overrun` forfeit): never let a machine swap during play. The GPU was not the limit: train took 20 to 36 s of each generation and its reserve is now given
back. On a larger machine scale `S` with the cores (4 game processes on 28 cores were measured;
the best ratio is not) and the memory with the rule above; a rented GPU needs no change beyond `device: "cuda"`.

A population run (ADR-021) takes `--game-processes` and `--policy-workers` too (#1333) and its generation
files are the same for any value (`training-loop-population-features.python.test.ts` compares one process
with two game processes of two workers per member, with candidate features, a shared trunk and a Battle-only
warm start). Each game process starts policy workers only for the members that hold a seat in its slice of
the plan, `K` of them per member, plus one worker for each past-pool snapshot a wave uses; a member's
workers are 0.43 GB each, so the rule of thumb above becomes `RAM = S x (0.6 + 0.43 x K x M)` GB for `M`
members that all play in every slice (they do, in practice), and the ladder games of a snapshot add at most
the snapshots in use at once. A run that names `candidate_features` builds its rows in every game
process (the play-time sidecar and the post-game pass, as in a single lineage), which is what makes
game processes worth having. `--profile` does not apply to a population run, and an opponent sheet
and exploiter seats are still refused.

The run's `metrics/g<NNNNNN>.json` has the resident-set peaks of the driver, the largest game
process and the largest policy worker (`peak_rss_bytes`, Linux, optional) and the peak reserved
accelerator memory (`peak_accelerator_reserved_bytes`, optional), so a run reports what it used.
`device_memory_at_end` (a CUDA learner only) is the memory in use on the learner's device at the end of training, every
process counted, and the device's total. With `--native-workers` the inference service stays on the device while the
learner trains: what it holds is about `in_use` less the peak reserved memory, and `in_use` must stay well under `total`.
`learner_passes` says what the learner's minibatches held, for each network: `padded_candidates` over `candidates` is what
padding costs (every decision of a pass is padded to the widest one), and `store` says whether `--learner-resident-mb`
was used (`held`), not asked for (`off`), or over its budget or the device's free memory (`too_big`).
The driver's figure is the process's high-water mark so far, not the generation's.

After a change that must not change what a run computes, play the same config and seed before and after it, two
generations or more, and compare: `python -m scripts.compare_rounds BEFORE_RUN AFTER_RUN`. It says for each generation
whether games, weights and learner state are equal in every byte, and fails when they are not.

## 4. Look at a generation: the progress evaluation

`python -m areneon_ml.loop progress` plays the frozen pair of a committed
generation against the scripted baselines on the **validation** teams of the
run's team dataset, so you can see whether training moves. It is a **progress
view only**. It is not the sealed Training gate (#790): it makes no strength
claim, it never selects a checkpoint, and nothing in the run reads its output.
"Progress view on validation teams. Not the Training gate. Loss is not skill."

```bash
.venv/bin/python -m areneon_ml.loop progress --run-dir .tmp/runs/my-run \
  --engine-data fixtures/showdown/gen9championsvgc2026regmc/engine-data.json \
  --generation 5 --games 100 --record-games 8      # or --all
```

`--all` evaluates the committed generations whose number is a multiple of 5,
generation 0 included (0, 5, 10, ...), which is the default schedule (ADR-017
erratum E2); `--generation G` evaluates any one generation. A committed
generation is verified and skipped, never rewritten.

It reads the run directory and never writes into it. The results go to the
progress root, `<run-dir>.progress/` (or `--progress-dir`), one directory per
generation, committed atomically (a partial directory, `manifest.json` last, one
rename) and never overwritten: running the command again verifies what is there
and skips it.

- `progress.json` is the `ProgressEvaluationRecord`: integers only (wins, ties,
  losses, turns, forfeits by side and cause, one row per game).
- `games/<match>-<k>.json` are `ProgressGameRecord`s, the first `--record-games`
  games of every match: the seed, both teams, both seats' candidates and
  choices, and the engine's **omniscient** log. That log holds both sides'
  hidden information. It is for you to look at on a synthetic run: never a
  policy input, never training data (the training loader refuses it), and it
  stays under the progress root.

**One match alone.** `--only-match actor-rule-argmax` plays that match and nothing else, in a quarter of the time; the other
names are `actor-rule-sample`, `random-legal-argmax` and `random-legal-sample`. Its games are the ones the whole evaluation plays in
that match. It is refused beside an option that adds or changes matches, and needs a `--progress-dir` of its own.

**What is played.** Four matches per generation: `random-legal@v1` and
`actor-rule@v1`, each against the pair in sample mode (temperature 1, as in
training) and in argmax mode. With `--previous-matches`, from generation 1 on,
there are two more, against the previous generation's frozen pair:
`previous-sample` (both pairs sample) and `previous-argmax` (both argmax), six
in all. They are off by default because a comparison of adjacent generations is
too noisy to show progress (ADR-017 erratum E2). A `previous-*` row names the
opponent's checkpoint ids and is a **seen, same-lineage comparison**: the two
pairs share a lineage, so it can cycle and it says nothing about a held-out
opponent. Generation 0 has no previous generation and plays four whatever the
flag says; the output says so. The previous pair is served by a second worker.
A committed generation is never rewritten, so the matches cannot be added to
it: evaluate into a new `--progress-dir` (the command reports `previous: none`
for a generation without them).
`--search-mode argmax|sample` (ADR-026 slice P) evaluates the generation's pair played with
decision-time search (the committed `rerank-1` config; learned pair with decision-time search
(one-ply re-rank), the belief matched to the synthetic generator: an upper bound for this
evaluation) in that one play mode, alone, into a progress directory of its own: matches
`search-<opponent>-<mode>` against the baselines, `--versus-run-dir` and the control
`search-self-no-search-<mode>` (the same pair, same mode, no search). Each match records the
search identity and integer counts of both sides (the control searches nothing). A search is
slow (seconds per searched decision): use few pairs for a first look. Search results are never
held-out evidence. For a run whose validation split is too small, `--eval-dataset-dir` and
`--eval-dataset-hash` measure on a larger evaluation-only dataset, which must hold none of the
run's own dev or training teams.
`--damage-aware` adds, for any generation, `damage-aware-sample` and
`damage-aware-argmax` (with `--damage-aware-version v3`, `damage-aware-v3-sample` and
`damage-aware-v3-argmax` against `damage-aware@v3`; v1 is the default and its records are unchanged): the pair against the damage-aware scripted baseline
(ADR-018), which chooses by the pinned engine's own damage and turn order from
its own channel and team only, on the same pairs, seeds and both seats as the
other baselines. It is off by default because it is slower than the others
(it asks the mechanics probe at every decision, see **Cost**). It is a **seen
scripted baseline**: the lineage can have trained against it, so its rows are
never held-out evidence and never a gate result. Each match row carries the
baseline identity hash (SHA-256 of the JCS of its config hash, mechanics config
hash, adapter format, state-reader hash and version manifest: games with another
hash are another baseline, and one record holds one) and the integer counts
summed over its games, and each game row and each stored game carry that game's
counts: decisions, scored decisions, probe queries and runs, queries the probe
answered `unsupported` (scored 0, never approximated), and fallbacks to the
`actor-rule` candidate (a flagged line of the state reader, or no legal assumed
opponent set). A baseline drifting towards `actor-rule` therefore shows as
unsupported queries and fallbacks. The counts recompute on read: a match's are
the sum of its rows', and a stored game's are its row's. Every damage-aware
match has a wall-clock budget, `--damage-aware-budget-minutes` (default 30); a
match that passes it fails the whole evaluation and commits nothing. A
committed generation without the matches is kept, never rewritten (evaluate
into a new `--progress-dir` to add them). The command prints the wall-clock
milliseconds of every match and the mean and slowest game of each (`game_ms`); the
records hold no time.
`--anchors 0,10,20` adds, for each listed generation earlier than the one evaluated,
an `anchor-g<A>-sample` and an `anchor-g<A>-argmax` match against generation A's
frozen pair (`--anchor-games` games each, even, default 200, so 100 pairs), each
served by a worker of its own; the checkpoint ids and policy ids of an anchor are
verified from generation A's own records when the evaluation is made and again when
a committed directory is verified. An `anchor-*` row is a **seen, same-lineage
comparison** too, and a directory committed without the anchors it was asked for
is kept and reported (`anchors: ... missing`).

**Head to head against another run (ADR-010 erratum A4 item 6).**
`--generation G --versus-run-dir OTHER --versus-generation H [--run-games 200]`
adds `run-sample` and `run-argmax` matches: this run's generation-G pair against
run OTHER's generation-H frozen pair (sample against sample, argmax against
argmax), every validation pair of this run's plan from both seats on the same seeds,
beside the usual `actor-rule@v1` and `random-legal@v1` matches. The other run is
only read (no lock, nothing written into it); it gets a worker of its own that loads
its checkpoints and is checked against its own encoder version, so the two runs need
not share one. Refused before any game: the same run directory or run key, a
different format or team dataset (so one validation split), a run without a team
dataset, a generation the other run has not committed, a non-synthetic checkpoint
record, a progress seed equal to a seed of either
run's committed plans, a validation team in either run's `team-set.json`, and more
games than disjoint pairs. The opponent variant of the record is
`{kind: "run", run_id, run_config_hash, generation, policy_id, checkpoints}`
(`plan.run_games_per_match` is present exactly when such matches are). The printed
summary carries `head_to_head` (label "cross-run comparison", the other run,
and `lineage`: the C1/C6 checker's verdict on both runs' records, "independent
lineage" only when the ancestries are disjoint, else "related lineage: shared
start"). Runs started from equal initial seeds share their seeded generation-0
pair; that is a relation to label, not a refusal. The comparison is refused only
when the two compared pairs share a checkpoint, or one of them is in the other's
ancestry (a pair against its own past); the dashboard and the
replay pages carry the same label, with the pair-level interval and the pair score
minus 1/2. It is a progress view, never held-out evidence or a gate result, and the
adopt rule is applied by the experiment, not here. Use a progress directory of its own
(a committed generation is never rewritten). The actor-rule matches in the record are
this run's, on the same pairs and seeds; the other run's actor-rule score on these
pairs is not played.

**Head to head with population runs (ADR-021, #1442).** Either run, or both, may be a
population run. The evaluated run's member is `--member` (default: the generation's ladder top)
and the other run's is `--versus-member` (default: that generation's ladder top; refused for a
single-lineage run, an unknown member and a generation the other run has not committed). The
chosen member's generation manifest and records are verified exactly as a single member's
evaluation does, and its policy ids come from its own run config. The relation label is the
usual C1/C6 one over both runs' records (members that descend from one shared clone read
"related lineage: shared start"). A population run is still refused `--anchors`,
`--previous-matches`, `--preview-ablation`, `--search-mode` and `--preview-solve`. The `run`
opponent entry gains an optional `member` (`m<k>`) when the other run is a population run; a
single-run head to head keeps every byte.

**Extra play modes and the play-mode gap (ADR-023, #1044, #1042).** A progress result is
read with its play mode: every match, score cell and replay page names it (`argmax`,
`sample`, `sample, T 0.5`, `sample, T 1, threshold 0.03`). `progress --modes
sample:t500000,sample:th30000,sample:t500000:th30000` adds extra modes to the usual two
(`argmax` and `sample` are always played and may be listed; the grammar is closed, ppm
1 to 999999, and an explicit temperature 1 is refused). Each extra mode is played against
the three scripted baselines (`random-legal@v1`, `actor-rule@v1`, `damage-aware@v1/v3`)
and, with `--versus-run-dir`, against the other run's pair with BOTH sides sampling at
the same temperature and threshold, on the same pairs, seats and seeds. Anchor and
previous-generation matches keep their two modes. The matches are
`<opponent>-sample[-t<ppm>][-th<ppm>]` (for example `run-sample-t500000-th30000`) and carry
the optional `temperature_ppm` and `truncation` of the version 2 match (a minor change within
version 2; a record without them keeps its bytes and hash); the Python reader recomputes each
candidate policy id from the pair, the mode and the settings (ADR-023 section 1) and the
command checks the other run's id too, so a record whose id is not its mode's is refused. Not
with `--preview-ablation` or `--search-mode`; use a progress directory of its own for a
generation already committed. Without `--modes` the files are the bytes they were.

The printed summary (`play_mode_gap`), the dashboard ("Play-mode gap (argmax minus mode)")
and the head-to-head show, for each baseline and for the cross-run head-to-head, the gap of
every other mode to argmax on the same pairs: the mean over pairs of the argmax pair score
minus the mode's pair score, with the pair-level bootstrap interval on a stream labelled
`gap:<opponent>:argmax:<mode>`. It is derived on display and never stored, labelled
"diagnostic: play-mode gap, conditional on the fixed validation plan", and is no test, claim
or gate. Anchor and previous-generation rows say "both sides play the same mode; the
play-mode gap is not read from them"; a version 1 record says "not available: version 1
record".

**A declared evaluation key (#1177).**
`progress --evaluation-key KEY` replaces the run key in `progress-pairing/1` and
`progress-seed/1` for every match of the evaluation (baselines, damage-aware, anchors,
previous, `run-*`, the Preview ablation), so the pairs, candidate seats, battle seeds and
baseline streams are a function of (KEY, validation teams) alone. Two runs evaluated with
the same KEY on the same validation teams therefore play the same games in the same
order, and their scores per pair can be paired (`stats.paired_differences`,
`stats.pair_interval`); without the flag each run's own key keys its plan and two runs'
baseline matches are unpaired. KEY is an id token (`[A-Za-z0-9][A-Za-z0-9._:-]{0,127}`)
and must differ from the evaluated run's own `run_key` (omit the flag to use it: one
spelling per plan). Sampling labels are unchanged (seed, seat and policy id), and the
bootstrap stream of the interval stays keyed by the run key. The same refusals apply,
checked against the key's seeds: a progress seed equal to a seed of a committed plan of
the run (and of the `--versus` run), a team in the newest `team-set.json`, more games
than pairs. The record names the key in `plan.evaluation_key` and each stored game in
`evaluation_key` (absent: the run key keyed the plan, so existing records keep their
bytes); the readers recompute each seed from it. A committed generation is kept only for
the same key (a lenient read for `report` and `replay`), the dashboard notes it, and the
look log names it per match.

**Another dataset's validation split (ADR-020 E-17.1).**
`--eval-dataset-dir DIR --eval-dataset-hash HEX64` (both, or neither; `scripted-h2h`
takes the same two flags) measures the generation on the validation split of a
verified dataset other than the run's own, so both arms of an experiment are
scored on the same held-out teams. The directory is read exactly as the run's own
is (`readDataset`: manifest against the config, label set and engine, every record
round-tripped through the engine and the validator) and its `datasetHash`
(`packages/team-dataset/scripts/dataset-hash.ts`) must be the one given. Pairs,
seeds and seats are the plan's as always (`progress-pairing/1`, `progress-seed/1`,
every pair from both seats). Refused before any game, as for the run's own
split: a team whose played-form hash is in the run's newest `team-set.json`, a
progress seed equal to a seed of a committed plan, and more games than the
dataset's validation pairs; and in addition a hash that differs from the dataset's,
and the run's own training dataset passed through the option (leave it out then).
The version 2 record names it in `teams.evaluation_dataset_hash` (absent: the run's
own dataset, so existing records keep their bytes; `teams.dataset_hash` stays the
run's own and the two never agree). A committed generation is kept only for the same
dataset: a directory made on the run's own split is refused with the option, and
the other way round, so use a progress directory per dataset. The dashboard says
"Evaluation teams: the validation split of another verified dataset than the run's
own", and the look is logged in the validation look log like any other. Scores on
different datasets are not comparable; a held-out set from slice 3 of ADR-020 is
used through this same option (only the validation split is read today; the
evaluation-only split comes with that slice). `scripted-h2h` takes the same flags (renamed
from `--dataset-dir/--dataset-hash` on purpose) but has no run of its own, so its record
puts the given hash in `teams.dataset_hash`.

**Every pair is played from both seats (ADR-017 erratum E2).** Validation pair
`k` is two games, `2k` and `2k+1`: the candidate on p1 holding team `a` against
the opponent on p2 holding `b`, then the opponent on p1 holding `a` against the
candidate on p2 holding `b`. The teams stay on their seats and the policies
swap, so the two games cancel the seat and the team advantage; both games use
the same `progress-seed/1` battle seed (the pair index names it; the sampling
draw still differs, because the seat is in its label). A match of `n` pairs has
`2n` games, so `--games` and `--anchor-games` are even, and **the unit of
analysis is the pair**. The pairs and seeds are the same for every opponent,
mode and generation, so two generations are compared on the same plan. At most
as many games per match as there are validation teams (214 for 214 teams: 107
pairs); more is refused, never wrapped. The run's `team-set.json` must not hold
a validation team, and no progress seed may equal a seed of a committed
training plan; either refuses the command. The seed check runs at evaluation
time against the plans committed then: a later generation's `plan.json` is not
covered by an earlier record, and an evaluation of generation 0 sees no plans
yet. The remaining risk is about 2^-128 per seed (the two derivations hash
different purpose strings). A request above the pairs the validation split
gives is refused before the worker starts, naming the limit.

**Records.** A new evaluation writes a `ProgressEvaluationRecordV2`
(`schema_version` 2, contract `progress-evaluation-record-2` beside the
unchanged version 1). Its games name their pair (`game >> 1`, also an optional
`pair` field of the stored game record, a minor change within v1, whose seed is
then the pair's). The opponent variants are `baseline`, `previous`, `anchor`
(`{kind, generation, policy_id, checkpoints}`) and `run`; `plan.anchor_games_per_match` is
present exactly when anchor matches are, and `teams.pairs_used` is half the
largest games per match. A version 1 record (one game per pair, the candidate
alternating seats) stays readable as it is and is never rewritten or upgraded.
A version 2 record carries no per-game Wilson interval: its games are not
independent, and its printed summary and dashboard show the pair-level interval
below (**The pair-level interval**). The replay pages for version 2 are a separate
ticket (#951).

**The pair-level interval (ADR-017 erratum E2 items 2 and 6; #948).** For a
version 2 record the unit is the pair. A pair's score is the mean of its two game
scores (0, 1/4, 1/2, 3/4, 1; a tie is half, a forfeit a scored loss for the side
that forfeited), kept as an integer in half-games (0 to 4), and each pair counts
once. The interval is a **percentile bootstrap over pairs** (the protocol's 6.1
team-clustered bootstrap specialised to disjoint pairs, not the 6.3 block plan),
in integers only: `B = 4000` resamples of `n` pairs with replacement, each
summarised by its integer sum; the interval is the sorted sums at ranks
`floor(B * 25 / 1000)` = 100 and `B - 1 - 100` (the 2.5% and 97.5% order
statistics, a 95% interval), in parts per million, rounded outward. `B` and the
rule are fixed in `progress/stats.py` and are not stored (the protocol's
`B_boot` of 20,000 belongs to the sealed run; a progress view does not need it).
The resampling stream is SHA-256 over `JCS({run_key, generation, label, purpose:
"progress-bootstrap/1"})` used as `SHA-256(key || counter)` in 32-bit words with
rejection (no modulo bias), where `label` names the statistic (`match:<id>`,
`ablation:<baseline>:<variant>:<score|minus-learned>`); so the same record shows
the same interval on every machine and every look, and two statistics do not
share draws. `summary_of` returns, instead of the Wilson keys, `pairs`,
`interval_low_ppm`, `interval_high_ppm` and an `interval` label ("pair-level
percentile bootstrap, descriptive, conditional on the fixed validation plan"); a
match against an anchor or the previous generation also returns `diff_mean_ppm`,
`diff_low_ppm` and `diff_high_ppm`, the pair score minus 1/2 (the same resamples,
shifted). The Preview ablation rows carry `low_ppm` and `high_ppm`, and the paired
difference to the learned Preview its own interval over `d_k`
(`paired_differences`). Intervals are **descriptive**: one evaluation shows many
(every match, baseline, anchor and variant) with no multiplicity control, none is a
test, a rating or a claim, and all are conditional on the fixed validation plan.
Nothing is stored: the record keeps counts and game rows. Version 1 records keep
the per-game Wilson interval, unchanged. Paired differences of the candidate
against an anchor's own baseline matches (`d_k` = candidate minus anchor on the
same baseline pairs) need the anchor to play the baselines in the same record;
the record does not hold those matches yet, so only `paired_differences` (used for
the ablation) exists, and the head-to-head `diff_*` is what anchors give today.

**Team Preview ablation (#940).** `--preview-ablation` with
`--generation G` (1 or more; not `--all`; no `--anchors` or `--previous-matches`)
plays generation G's **Battle network** with three Team Previews instead of the
usual matches: (i) its own learned Preview, (ii) a uniformly random Preview and
(iii) generation 0's learned Preview, each in argmax against `random-legal@v1`
and `actor-rule@v1`: six matches `preview-<variant>-<baseline>-argmax`
(`learned`, `random`, `g0`), on the same validation pairs and seeds and from both
seats as every other match. The random Preview is a uniform pick among the legal
Preview choices the engine listed in the candidate's own request (no rule is
written in the code), seeded per seat and game from the policy stream label
(`random-preview@v1`, protocol D9); the worker is not asked for the Preview, and
it never sees opponent information. Generation 0's Preview needs a worker of its
own that holds that Preview and G's Battle. Use a progress directory of its own
(`--progress-dir`): it holds one `g<NNNNNN>/` per generation like any other. The
record is a `ProgressEvaluationRecordV2` whose matches carry an optional
`candidate_preview` (`learned`, `random` or `generation` with its checkpoint id);
a candidate's policy id is built from that Preview (`random-preview@v1` for the
random one), and an earlier generation's Preview is checked against that
generation's own records. The command prints, per baseline and variant, the mean
pair score in parts per million and, for the random and the earlier Preview, the
paired difference to the learned one on the same pairs: the mean of `d_k`
(variant minus learned) and how many pairs were better, equal or worse. All
integers, with the pair-level interval of the section above, conditional on the
fixed validation plan. With 100 pairs a Preview matters only if
the difference is clear of what the pair-to-pair spread allows: the counts of
better and worse pairs are the first thing to look at. A progress view, never
the Training gate.

**Reading the numbers.**

- The record stores counts. A **score** counts a tie as half a win:
  `(wins + ties / 2) / games`. The command prints it, with its **Wilson 95%
  interval** (version 1 records;
  a version 2 record has the pair-level interval above), in parts per million (`score_ppm`, `wilson_low_ppm`,
  `wilson_high_ppm`); the interval is derived, never stored. For a version 1
  record at 100 games a score of 0.5 has an interval of about 0.40 to 0.60.
- Every interval is **conditional on the fixed validation plan**: it describes
  these validation teams under this pairing and these seeds, not the team
  generator's whole distribution. That is a labelled deviation from protocol
  6.2, which allows Wilson only for fresh team pairs from the generator (a
  protocol erratum candidate). Within a match the games are independent given the
  plan (version 1); across matches, modes and generations they share the plan on
  purpose.
- Looking at several generations is a sequence of looks: their intervals are not
  simultaneous, and a difference between two generations is not a test result.
- Every look at a validation result is logged. The validation teams are used
  again at every look, so the result is a progress view the owner has looked at
  many times: it is never cited as held-out evidence, a strength claim or a gate
  result. The log is the sibling file `<run-dir>.progress.looks.jsonl` (for a
  custom root, `<progress-dir>.looks.jsonl`), never inside the progress root or the
  run. `progress`, `report` and `replay --progress-dir` each append one line
  (run, generations, matches, game counts, command) under an exclusive lock when
  they show a result; `inspect` shows none and writes none. Each line is the JCS
  bytes of the entry with the SHA-256 of the line before (the first carries a
  fixed genesis value), so a dropped, changed or reordered line is refused by
  every reader and by the next append. The dashboard shows the number of looks
  and lists the log's SHA-256 among its inputs.
- A forfeit is a scored loss for the failing side, kept with its cause. A harness
  incident (an unsupported candidate, an enumerator defect, a protocol error)
  fails the whole evaluation: nothing is committed and the command exits
  non-zero.
- The pair trains against these two baselines, so a score against them is a
  progress signal, not a held-out result. A score says how the pair did there,
  not how strong it is.

**Cost.** The evaluation runs one query per forward pass on CPU, with no
batching. A measured run on the shared development machine (a 6-layer, width-256
pair, while a training run used the CPU) took about 0.6 s per game and about 25 s
of fixed start-up per command (verifying the generation, reading the dataset), so
100 games in each of the 4 matches took about 5 minutes. Each anchor adds two matches of `--anchor-games` games (200 games: about 4
minutes at 0.6 s per game, more while two networks answer). With the two previous-generation
matches (600 games, from generation 1, `--previous-matches`) the same machine gives about
6.5 minutes
per generation: 48 games at generation 2 took 29 s (0.6 s per game) and a three-generation
`--all` of 8 games per match took 2.5 minutes in all. The figure depends on the
machine and on how long the games are. The damage-aware baseline asks the mechanics probe at
every scored decision: measured on the same shared machine (load average 3 to 8)
over 118 games per match (59 validation pairs, a stand-in candidate that plays the
`actor-rule` choice, games of 11 turns on average), a damage-aware game took about 1.5 s
on average and 3.9 s at the slowest (about 115 ms per decision), against about 0.17 s
for an `actor-rule` game. A 200-game damage-aware match is then about 5 minutes at the mean
and about 13 minutes at the slowest game, inside the 30-minute working budget; a pair that
plays longer games costs more in proportion. Both modes together add about twice that. The measurement used a stand-in candidate; a learned pair that plays
longer games costs more. The budget is checked after every game, so a single game that hangs
is bounded by the per-decision latency budget, not by the match budget. The readers check that
the records agree on one identity hash; the evaluation recomputes it from the reviewed records
and the pinned engine when it plays.

### Closed-sheet refusals against private teams

A run whose pool has a private component and whose pair reads `opponent_sheet` records, for each
closed-sheet game, how many opponent-sheet blocks each seat built and how many the belief or the
sheet builder refused, split by the class of the team that seat faced. The row of
`generations/gNNNNNN/generation.json` carries `sheet_by_opponent`: `private` and `synthetic`, each
`{requests, refused, refusals: [{code, count}]}` (refusals sorted by code), and the two add up to
the row's `sheet`. A class no seat faced is absent, so `private` present means a seat faced one of
the owner's teams. Open-sheet games and runs without a private component carry no split, and their
rows keep every byte.

The report adds the table "Closed-sheet refusals by opponent team class" (`python -m areneon_ml.loop
report`), one `private` and one `synthetic` line per generation: the games, the games with at
least one refusal, the blocks, the refused blocks and the refusals by code. To read one generation
by hand:

```bash
jq '[.games[] | select(.sheet_by_opponent.private) | .sheet_by_opponent.private] |
    {games: length, refused_games: map(select(.refused > 0)) | length,
     refused: (map(.refused) | add), blocks: (map(.requests) | add)}' \
  RUN/generations/g000007/generation.json
```

If "Games with a refusal" for `private` is ever above 0, the private teams move to open-sheet
games only. Everything recorded is a count or one of the belief's fixed refusal codes: no team, hash,
pool index, species or set. A refusal that throws (a defect of the run, not a refused block) stops
the game and is not counted here.

## 5. Teacher data for the cloning learner

The cloning learner (ADR-019 track 1, `python -m areneon_ml.learner clone`) imitates
the scripted baseline `damage-aware@v1` (ADR-018). `teacher-run.ts` plays that
teacher and writes the one directory the learner needs: league Episodes of
synthetic teams, a learner-ready `TrainingSet` whose behaviour policy is the
teacher, and the teacher's identity. It is a teacher run of its own (its own
`--run-key`), not a generation of a training run, and it needs no policy worker.

```bash
node packages/team-dataset/scripts/dataset-hash.ts --dir DATASET_DIR --format gen9championsvgc2026regmc   # the --dataset-hash value
node packages/team-dataset/scripts/teacher-run.ts --run-key TEACHER-1 --format gen9championsvgc2026regmc \
  --games 1500 --dataset DATASET_DIR --dataset-hash HEX64 --game-processes 8 --out .tmp/teacher/TEACHER-1
```

- **Who plays.** `--games N` are teacher-against-teacher games: both seats are the
  teacher and both seats' Episodes train (2 Episodes per game). `--random-games` and
  `--actor-rule-games` add games against `random-legal@v1` or `actor-rule@v1` for
  diversity: the teacher takes one seat (it alternates), only its seat loads, and the
  baseline seat's Episode is kept in `episodes/` but not loaded (the loader would refuse it); so "every Episode of the run" loads only in a run without baseline games. The other seat's policy
  id is always in the Episode's collection record (`opponent_policy_id`).
- **Teams.** From the dataset's dev and training records through the loop's own
  `datasetTeamPool` (validation never; the dataset hash must match). Without
  `--dataset` the interim fixture pool is used (tests, smoke runs).
  `--excluded-abilities` defaults to `Illusion`, as the committed run configs do.
- **Seeds.** `league-seed/1` generation 1 under the teacher run's key: the same key,
  pool and commit give the same bytes, whatever `--game-processes` is (each process
  plays the games `g` with `g mod N = i`). The battle seed is in `plan.json` and in each
  Episode's `collection.seed` (the A1 Episode contract requires it); no
  `TrainingExample` carries a seed or a draw.
- **Exploration.** `--epsilon-ppm` (ADR-018 Q5, training use only; default 0) makes the
  teacher play a random candidate with that chance. It is another baseline identity and
  the policy id becomes `damage-aware@v1-eps<ppm>`.
- **Budget.** `--battle-ms` and `--preview-ms` (default 30,000) are the teacher's
  per-decision limit; an overrun, or any failure of the teacher, is a harness incident
  and fails the run (exit 1, nothing is written under `--out`). The teacher's integer
  counts (decisions, scored decisions, probe queries and runs, `unsupported_queries`,
  `reader_fallbacks`, `assumed_set_fallbacks`, `epsilon_plays`, `probe_refusals`), per game and summed, are
  in `teacher.json` with the baseline identity hash and the budget, so a teacher drifting
  towards `actor-rule` is visible. A speed order the probe cannot state (an action that
  queues more than a move, a fractional-priority item) is counted as `unsupported` and
  scores no discount, as ADR-018 says. Any other `MechanicsProbeError` of a query the actor built (a declared state the engine does not take; not a config for another format, which is a defect of the run) never ends a game: that request is answered by the `actor-rule` candidate and counted in `probe_refusals` (a high rate means the teacher plays like `actor-rule`; the same count is in a league run's `baselines` counts, written only when above 0). A public status contradicts an unrevealed assumed ability that would block it (Limber on a paralysed Pokemon), so the next ability of the record's order is assumed instead (found by public-main-004, game 604). The probe queries of that check add to `queries` and `probe_runs`. A probe result of kind `refused` (an invalid set the actor built) is still a defect and fails the run. The probes' results for queries they used to answer are unchanged and `MECHANICS_ADAPTER_FORMAT` is deliberately not bumped (only states they used to refuse are now declared), so the baseline identity hash stays the same.

The directory (built beside `--out` and renamed into place at the end):

| File | Content |
|---|---|
| `episodes/<hash>.json` | every played seat's Episode (league collection, `run_id` the key) |
| `stream.jsonl`, `training-set.json` | the teacher's examples and their `TrainingSet` (`learner_ready`, `synthetic`, `behaviour_policy_id` the teacher) |
| `teacher.json` | (beside the plan; also `teacher_identity_hash` in `run.json`) policy id, baseline identity hash, epsilon, budget, counts |
| `plan.json`, `run.json` | the plan (harness seeds, owner only) and the game rows, hashes and dataset hash |
| `version-manifest.json` | `showdown_commit`, `format_id`, `regulation`, `ruleset_hash`, `format_rules_hash` |

The printed line carries `training_set_hash` (SHA-256 of the TrainingSet's JCS bytes):
that is `CloneRunConfig.teacher.training_set_hash`, with `teacher.behaviour_policy_id`
the printed `teacher_policy_id`. Then:

```bash
.venv/bin/python -m areneon_ml.learner clone --config CLONE.json --stream-dir .tmp/teacher/TEACHER-1 \
  --engine-data fixtures/showdown/gen9championsvgc2026regmc/engine-data.json \
  --version-manifest .tmp/teacher/TEACHER-1/version-manifest.json --out .tmp/clone/CLONE-1
```

**Cost.** Measured on the shared development machine (CPU, one process, the fixtures
dataset, while a validation evaluation ran): about 2.3 s per teacher-against-teacher
game (5 to 12 turns, about 11 decisions per seat, so about 11 examples per Episode)
and about 3 s of start-up. 12 games took 31 s in one process and 11 s with 4 game
processes, byte-identical. So 1,500 games (3,000 Episodes, about 33,000 examples) take
about 1 hour in one process and about 10 minutes with 8; the real dataset's pool load
adds to the start-up. Memory grows with the number of Episodes held (the same as a
generation of that many games).

### Situation weights in the clone loss and `clone-eval` (ADR-010 erratum A13)

A clone of a scripted teacher learns rare situations poorly under the plain mean cross-entropy
(the P4b clone repeats Protect after a Protect more than its teacher). `clone.situation_weights
{streak_ppm, threatened_ppm?}` in the `CloneRunConfig` gives a Battle decision a larger share of
the gradient: `streak` (a living own active with a Protect streak and a stalling move offered),
`threatened` (A11.2's flag, only with `threatened_ppm`) or `other` (weight 1,000,000). The loss is
`mean((w_i / w_bar) * CE_i)` with `w_bar` the mean weight over the Battle training part, computed
once, so the mean factor is 1 and the learning rate keeps its meaning; the shuffle, minibatches,
epochs and optimiser steps are those of a clone without the block. Without the block nothing
changes. `streak_ppm` needs the encoder option `recent_history`, `threatened_ppm` a feature set
with threat rows. `clone-report.json` then adds, for the Battle role, the weights, `weight_mean_ppm`
and per-group tables of the training and held-back parts (unweighted loss, top-1, chance, and for
`streak` how often the teacher and the clone choose a stalling move); `epoch_loss` is the weighted
objective.

```bash
.venv/bin/python -m areneon_ml.learner clone-eval --clone-dir .tmp/clone/CLONE-1 \
  --stream-dir .tmp/teacher/TEACHER-1 \
  --engine-data fixtures/showdown/gen9championsvgc2026regmc/engine-data-2.json [--out table.json]
```

`clone-eval` prints the same group table for any existing clone (CPU, nothing of the clone changes;
the held-back part is the one the clone's own holdout key chooses), so an earlier clone can be
measured on the same footing.

### Binding a clone made before the provenance binding

A clone directory written before #853 has no `provenance.json`, and `import-clone` refuses it.
Bind it once, in place:

```bash
.venv/bin/python -m areneon_ml.learner bind --clone-dir .tmp/clone/CLONE-1
```

The command first verifies what the cloning run and `import-clone` require (a clone record per
role named by its checkpoint id, each checkpoint hashing to its record's id, `sources.json`
mapping each teacher set to `[]`, the clone state agreeing with the records) and writes
`provenance.json` only if all of it holds. Any mismatch exits 3 and writes nothing; rerunning on a
bound directory is a no-op; a different existing binding is never overwritten.

### Starting a run from the cloned pair (`warm_start`)

A run config may declare `"warm_start": {"preview": "<id>", "battle": "<id>"}` (the checkpoint
ids the cloning run printed under `checkpoints`; ADR-010 erratum A2). Generation 0 is then that
pair, frozen as it is with no learner step, instead of the seeded random pair; generation 1
plays it. Bring the pair into the run directory first, from the local clone output (nothing is
fetched):

```bash
.venv/bin/python -m areneon_ml.loop import-clone --clone-dir .tmp/clone/CLONE-1 --run-dir .tmp/runs/RUN-1
```

That copies the two checkpoints into `RUN-1/checkpoints/` and the two clone records into
`RUN-1/warm-start/records/`; running it again is a no-op, and it never replaces a record with
different bytes. `loop run` then checks, before generation 0, that each checkpoint hashes to its
id, holds the network of its role and was made for the run's engine-data table, encoder version
and `model` section (its bytes must re-serialise as themselves), and that its record is a
clone record (a teacher training set, no parent, synthetic) for the run's format. Anything else
stops the run with exit 3. The `model` section of the run config must be the one the cloning
run used. The warm start is part of the run config hash, so it is a new `run_key`.

The learner's Adam moments and generator start fresh at generation 1 (the supervised phase's
optimiser state is not carried over). Generation 0 stores the clone records as they are (a
checkpoint has one record), so `loop provenance` lists them and maps the teacher set to `[]`:
`independent` then reports two warm-started runs that share a teacher set as not independent,
and runs with different teacher sets, or none, as independent (ADR-019 section 6).

#### Battle-only warm start

`"warm_start": {"battle": "<id>"}` warm-starts the Battle network alone (#1165). Use it when the
teacher's Team Preview choice is a single fixed one (`damage-aware@v1` plays the `actor-rule`
candidate there), so a cloned Preview would start almost deterministic and the KL anchor would
hold it there. Import only the Battle half:

```bash
.venv/bin/python -m areneon_ml.loop import-clone --clone-dir .tmp/clone/CLONE-1 --run-dir .tmp/runs/RUN-1 --roles battle
```

Preview then starts from the seeded init of `seeds.init_preview`, the same weights as a scratch
run's generation 0, and its generation 0 record is an ordinary one (no training set, no parent).
`ppo.value_warmup` and `ppo.anchor` act on the Battle role only: Preview's first update is a
plain PPO update, and `train-report.json` carries `value_warmup`, `anchor_kl` and
`anchor_beta_micro` for `battle` alone. The Battle lineage names the clone; from generation 1 both
roles descend from it through the games it played. A both-role or absent `warm_start` is read and
hashed exactly as before.

### Starting a run from a stored round of an earlier run (`start_from`)

Use this to compare two settings fairly: make two runs that start from the same stored round,
change one setting in one of them, and play the same number of games in both. Each is a new run,
with its own directory, `seeds.run_key` and config hash. The earlier run is only read.

1. Print the block that names the start. The round must be a finished one, from 1 on:

   ```bash
   .venv/bin/python -m areneon_ml.loop start-point --earlier-run-dir .tmp/runs/RUN-1 --generation 100
   ```

   It prints `start_from` with the earlier run's key, config hash and round, both checkpoint ids,
   the hash of the stored learner state and the hash of the run's records up to that round.
   `optimiser` is `carried` (Adam's moments and step counts go on). With `--fresh-optimiser` it is
   `fresh`: they start at zero, and the first updates are larger than the earlier run's were.
2. Copy the earlier run's config for each branch, give each its own `seeds.run_key`, add the block,
   take out `warm_start` if there is one, and change the one setting in one of them. Give both
   branches the same `seeds.games_key` and the same `seeds.learner`: then both draw the same battle
   seeds, teams and opponents, game by game, and keep their own names. The key is new, not the
   earlier run's. Without it the games are drawn from `run_key`, and two branches play different ones.
3. Copy the start into the new run directory, then run it as usual:

   ```bash
   .venv/bin/python -m areneon_ml.loop import-start-point --earlier-run-dir .tmp/runs/RUN-1 --run-dir .tmp/runs/BRANCH-A --config branch-a.json
   ```

   This writes `BRANCH-A/start-point/`. Running it again changes nothing, and another start is
   never overwritten. From here on the earlier run is not needed. A copy of the earlier run without
   the games of its older rounds is enough, if it still has the learner state of the stored round.

**On another machine.** Do steps 1 to 3 where the earlier run is stored, then copy the new run
directory, which holds only `start-point/`, and the config to the machine that trains. The folder has
both networks and the optimiser state in one file, the earlier config, the team list and the records:
about 220 MB for networks of 6 layers of width 256. Nothing has to be trusted on the way: the config
names the hash of every part, and the run refuses to start when one differs.

Generation 0 is the stored pair with no learner step, so generation 1 is played by exactly those
networks. It keeps the earlier run's checkpoint records, and `loop provenance` lists the whole
ancestry: two branches of one run are reported as related, never as independent.

**What a branch may change:** `ppo.epochs`, `ppo.minibatch_size`, `ppo.gae_lambda_micro`, `generation.games`,
`ppo.learning_rate_micro` and its schedule, `ppo.entropy_coef_micro` and its schedule,
`generation.baseline_games`, and what names the run (`seeds`, `lineage_id`, `experiment_arm`, the path
of the same team dataset). Every other difference is refused, with the settings named. A change under
`model` or of `format_id` is refused because the stored networks would not fit it.

**A new `ppo.gae_lambda_micro` also changes what the win estimate learns towards.** Its target is
the advantage plus the old estimate, so a smaller value leans more on the estimate itself and less on
the result of the game. What it estimates stays the same. The explained variance in the train report is
measured against that target, so do not compare it across the change; `calibration` is measured
against the results and can be compared.

**Schedules count from the branch's first update.** An unchanged linear learning rate or entropy
schedule would go back to its first value, so it is refused; the message says what value the earlier
run had reached. Set that value without a schedule, or give a new schedule. A finished
`ppo.value_warmup` is left out; `sheet_regimes.open_only_generations` must be what was left.

**Which runs are equal.** Two branches with equal configs are byte-equal where a run is
reproducible at all (batched inference is not). An unchanged branch is *not* equal to the earlier
run's own next rounds, though it starts from the same networks and optimiser state: battles and
teams are drawn from another key, rounds are counted from 1 again (they seed the games and the
order of the minibatches), and the learner's generator starts from its seed. So compare a changed
branch with an unchanged branch, not with the earlier run.

**A run with your own teams** (`private_pool`) may be the start of another such run, and of no other
run. The new run is as private as the earlier one and names the same teams with the same shares, so
the same teams stay kept back for testing. Do steps 1 to 3 in your own terminal, on the computer
where the earlier run lies: both commands refuse an AI agent unless you have
[allowed it](own-teams.md#let-an-ai-agent-do-it), and a start permit does not count for them. Both run directories lie inside `private-data/`, open to you only:

```bash
mkdir -m 700 private-data/runs/RUN-2
.venv/bin/python -m areneon_ml.loop start-point --earlier-run-dir private-data/runs/RUN-1 --generation 100 --out private-data/start-point-RUN-2.json
.venv/bin/python -m areneon_ml.loop import-start-point --earlier-run-dir private-data/runs/RUN-1 --run-dir private-data/runs/RUN-2 --config CONFIG.json
```

Use `--out`, not `>`: a command that reads such a run refuses when its output does not go to the
terminal. The file holds hashes and numbers only. When the earlier run played with a training teams
file, the new run plays with that same file only. When a command stops with an error, the reason is
in `private-data/tmp/last-error.txt` or in the new run directory's `last-error.txt`: it can quote a
team, so do not paste it anywhere. The earlier run is only read, so it can still go on by itself.

**Refused as a start:** any other run with real teams in it or in its ancestry, a population, a round with an
uncleared taint in its ancestry, and a copy that lacks lines of its backend event log. A run that
learnt from a native engine below the full tier may only be the start of an `experiment_arm`. A pair
that may not be adopted may be a start for an experiment; no pair of the new run may be adopted then
either. A branch that plays natively still needs its own model check unless it is an
`experiment_arm`.

### Warming up the value head first (`ppo.value_warmup`)

A cloned pair has a trained policy and an untrained value head, so the first advantage estimates
of a PPO update would be noise and the first updates could undo the clone. A warm-started run may
declare `"ppo": {..., "value_warmup": {"generations": N}}` (integer, at least 1; ADR-019 section 4,
#1111; the reader refuses it without `warm_start`). Learner updates 1 to N (generation 1 up to
generation N) then train the value head only, on the cloned pair's own rollouts; update N + 1 and
every later one is normal PPO.

- **Frozen:** every parameter of both networks outside the value head (`value.*`), the shared
  transformer trunk included. The cloned policy's outputs are therefore byte-identical through the
  warm-up; the checkpoints of generations 1 to N differ from generation 0's in value-head tensors
  only.
- **Loss and optimiser:** the value error alone (`value_coef` only rescales it, so it is not
  applied), minibatches and epochs as configured, `target_kl_micro` not applied (the policy does
  not move). The same Adam optimiser steps, and it skips a parameter that has no gradient, so the
  frozen parameters get no moments during the warm-up: their Adam state first appears at update
  N + 1. The value head's moments carry on into PPO.
- **Schedule:** `learning_rate_schedule` counts the warm-up updates in its update index.
- **Records:** `train-report.json` marks each role `"value_warmup": true` on a warm-up update only,
  and the learner-state sidecar's `ppo` block carries the setting (the sidecar of a run without it
  is unchanged). A run without the field keeps every hash and file. It is a new `run_key`.
- **Resume:** the warm-up position is the learner generation counter, which a resume restores, so
  a run killed inside or after the warm-up reaches the same learner-state hashes.
- **With the KL anchor (#968):** the anchor measures divergence from the cloned policy; during the
  warm-up the policy does not move, so it is inactive, and it acts from update N + 1 (see the next
  section).

### Staying close to the cloned pair: the KL anchor (`ppo.anchor`)

A warm-started run may add a penalty for drifting from the cloned pair early and let it fade:
`"ppo": {..., "anchor": {"kl_micro": 100000, "schedule": {"kind": "linear", "final_micro": 0,
"generations": 10}}}` (ADR-019 section 4, ADR-010 erratum A2 item 3, #968; the reader refuses it
without `warm_start`; `kl_micro` 1 to 100,000,000, the schedule is `constant` or `linear` with
`final_micro` 0 to 100,000,000 and `generations` at least 1). Choosing the values is the
experiment's job, not this document's.

- **Loss:** per decision, `beta * KL(pi_theta || pi_anchor)` is added to the PPO loss, both
  policies being the softmax over the real candidates of that decision (padding masked), averaged
  over the minibatch with the other terms. `pi_anchor` is the warm-start pair itself, loaded from
  the run's checkpoint store (the declared ids, checked as at generation 0) and never trained; its
  log-probabilities are computed once per generation per role from its frozen weights with no
  gradient, like the behaviour policy's. Both roles alike.
- **Beta:** `kl_micro` for a constant schedule; for a linear one, with `t` the anchor update index
  from 0, `beta(t) = kl_micro + trunc((final_micro - kl_micro) * min(t, generations) / generations)`
  in exact integers (the rule of `learning_rate_schedule`, truncating toward zero), so update
  `generations` and every later one use exactly `final_micro` (0 releases the policy completely;
  the KL is still reported).
- **With `value_warmup` N:** the policy is frozen for updates 0 to N-1, so the anchor is inactive
  there (beta 0, KL 0, no anchor pass). `t` counts from the first POLICY update: update `u` >= N
  uses `beta(u - N)`, so the decay is not spent while nothing moves (the learning-rate schedule,
  by contrast, counts the warm-up updates). Without a warm-up `t` is the update index.
- **Records:** `train-report.json` gains, per role and only when the anchor is set,
  `anchor_kl` (mean KL over the role's minibatches, the update's own, measured before each step)
  and `anchor_beta_micro` (the beta that update used). The learner-state sidecar records
  `anchor_beta_micro` (the newest update's beta) only when set, and a restore refuses a sidecar
  whose beta is not the schedule's. The dashboard shows an "Anchor KL" chart beside entropy and
  approximate KL when the reports carry it. A run without the field keeps every hash and file. It
  is a new `run_key`.
- **Resume:** nothing is stored beyond the counter; the anchor pair is loaded from the store again
  at every start, so a run killed anywhere reaches the same learner-state hashes.
- **Threatened decisions (ADR-010 erratum A11.2):** `ppo.anchor.threatened {kl_micro, schedule}`
  gives the decisions that are Threatened their own beta (the anchor's own `kl_micro`, which may
  then be 0, weighs every other decision). A Battle decision is Threatened when some living own
  active slot of its request is Threatened under the diagnostic's definition (`situation.ts`),
  read from the example's `threats`, `speeds` and `foe_priorities` rows, so the run needs
  `candidate_features` of `probe-damage/2` or `probe-outcome/1`. The report gains
  `anchor_threatened_steps`, `anchor_kl_threatened` and `anchor_threatened_beta_micro` (Battle
  role), the sidecar `anchor_threatened_beta_micro`.
- **Play temperature (ADR-023):** the amendment that computes the KL between the tempered trained
  and tempered anchor policies applies to a run that declares `generation.play`; that field is not
  in the run config yet, so this slice uses temperature 1 throughout, and the run that adds it
  carries the combination.

### Mixing the teacher into PPO: `ppo.imitation`

A Battle-only warm run may add a supervised term on the fixed states of the scripted teacher's
`TrainingSet` (ADR-010 erratum A11.3, #1367): `"ppo": {..., "imitation": {"training_set_hash":
"<64 hex>", "coef_micro": 100000, "share_ppm": 250000, "schedule": {"kind": "constant"}}}`. The
reader refuses it without `warm_start`; a population takes it (below). `training_set_hash` is the SHA-256
of the teacher manifest's JCS bytes (the same hash a clone config names); `coef_micro` is lambda_im
(1 to 100,000,000), `share_ppm` the teacher steps of an update as a share of its Battle steps, and
`schedule` is the anchor's (`constant` or `linear` to a final that may be 0).

- **Import first (nothing is fetched):** `python -m areneon_ml.loop import-teacher --stream-dir D
  --run-dir R` copies `D/stream.jsonl` and `D/training-set.json` into `R/teacher/<hash>/`. It
  checks the stream against the manifest, refuses a manifest that is not synthetic, not
  `learner_ready` or played by a learned `policy:` id, refuses a hash other than the run config's
  `ppo.imitation.training_set_hash` (once `R/run-config.json` exists), never replaces a file with
  other bytes and does nothing when run again. The run holds the directory lock, so import before
  starting the run.
- **Read:** on first use the learner checks the stream through the stream reader with its
  manifest and encodes every example once (dropping the tensors), so any refusal above, and any
  example the run's encoder refuses (a feature set the run does not read, rows missing), is a
  `LearnerDataError` (exit 3) at the first update. Only the byte offsets of the Battle examples
  are kept; each update encodes just the K examples it draws and drops them, so memory is bounded
  by K, not by the set's size. The teacher's Team Preview examples are not used.
- **Marker (#1501):** the check and encode above is minutes for a large stream (931 s, about 15
  minutes, for the 2.58 GB IM1 set at a machine load of 18 to 23), and a queue that starts one
  driver process per generation paid it at every generation. A pass that returned now writes
  `R/teacher/<hash>/verified-<64 hex>.json` beside the stream: the Battle offsets, a self-hash and
  the key (the manifest hash, the stream size, each role's encoder version and engine-data hash, a
  hash of every source file under `areneon_ml`, `areneon_contracts` and the contract schemas as it
  was when the process started, and the versions of the libraries the check runs on). A process that
  starts with a matching marker skips the line checks and the encode pass and keeps ONE check: the
  SHA-256 of the whole stream against the manifest's. That read happens at every start: about 2 s
  warm for 2.58 GB. Cold, if the read ran as slowly as the 6.6 MB/s seen after a reboot during the
  old pass, it would be about 6.5 minutes; that is an upper bound and never worse than the old
  pass, which read the file at least as often and parsed it as well. Any change under `areneon_ml`,
  `areneon_contracts` or the contract schemas (any commit that touches them) costs one
  re-verification, a full pass, per run directory, because the code identity is in the key; the
  markers of older code stay beside the new one (under 1 MB each) and are never read. A marker is a
  cache: no generation file, checkpoint, learner state or hash depends on it, and deleting it costs
  one pass. An absent, damaged or foreign marker, or a stream that fails the digest, runs the old
  pass with its own refusals. `import-teacher` writes none (it has no run encoders), so each run
  directory pays one pass. **Documented follow-up, not built:** an optional fast path that trusts
  the stream's size, mtime and inode and skips the SHA-256 would save the 2 s (cold: up to minutes)
  per start, at the price of not noticing an in-place edit that restores the mtime or silent bit rot.
- **Encoded teacher cache:** the first `fetch` of a run directory (and of every new code identity,
  encoder or stream) encodes every Battle example of the teacher stream once and writes
  `R/teacher/<hash>/encoded-<64 hex>.bin` beside the stream: one byte blob per example (the
  loader's `pack_piece` format, tensors bit for bit) and a sealed footer holding the marker's key,
  each blob's place and the SHA-256 of the blobs. Every later process reads only the examples its
  draw names, so the per-generation fetch no longer reads, parses or encodes. The file is used only
  when the footer seals, holds this key and the stream's example count and the blobs hash to the
  footer's digest (a read of the file at the first use, like the stream's own digest check);
  anything else is built again. A build that fails (a full disk, a read-only directory) is not
  tried again by that process: its fetches read only their draw, as before the cache. A good
  write deletes the other `encoded-*.bin` files of the directory (older code identities, other
  encoders; each is as large as the whole encoded stream). It is written atomically, never committed, and is a pure cache: the
  draw and every step it returns are the bytes of the uncached path, and no generation file,
  checkpoint or hash depends on it. Delete it to force a rebuild. The disk it needs is the encoded
  size of the whole stream (not just one draw). `scripts/learner_production_benchmark.py` pays the
  one-time build in its warm-up iteration, so keep `--warmup` at 1 or more.
- **Scoring batch (operational, off by default):** `Learner(score_batch=N)` runs the no-gradient
  passes (frozen, anchor, uniform and teacher scoring) in forward passes of N decisions whatever the
  micro-batch. Another batch size is not bit-equal even on a CPU (rows differ at float32 rounding,
  a test bounds it at 1e-5); on a GPU a kernel may round differently too, so a run that must stay
  bit-identical to an earlier one leaves it unset. No command line or run config sets it; the
  benchmark takes `--score-batch`.
  `python -m scripts.learner_production_benchmark --equivalence 64,256:1024` runs one update under
  each variant (`MICRO` or `MICRO:SCORE`) from the same weights, data and seeds and writes JSON: the
  relative parameter difference, the policy KL (mean, max) and top-1 agreement between the two
  updated networks on held-out teacher decisions, the value MSE, and the same KL and MSE between the
  update's start and end, the scale to judge the difference against.
- **Copy overlap and fused Adam (operational, both off by default):** `Learner(prefetch=True)`, on a
  CUDA device and without a resident store, collates the next chunk's batch, pins it and copies it
  on a side stream while the current chunk computes (micro-batched training and the no-gradient
  scoring passes). Only copies move, so every value, gradient and report is the default path's; on
  a CPU it changes nothing. `Learner(fused_adam=True)` uses torch's fused Adam kernel, which rounds
  differently from the default Adam (the default is already the foreach kernel on CUDA, bit-equal
  to the per-tensor loop, a test pins that), so a run that must stay bit-identical leaves it unset.
  The benchmark takes `--prefetch` and `--fused-adam`, and the equivalence variants take
  `+prefetch` and `+fused` (`--equivalence 64,64+prefetch`).
- **Loss:** `lambda_im(t) * mean(-log pi_theta(teacher choice))` over the minibatch's teacher
  steps, the softmax over each example's real candidates at the run's play temperature, no clip and
  no value term. K = floor(`share_ppm` * N_battle / 10^6) steps per update (capped at the set's
  size) are drawn without replacement by a generator of their own, seeded from the learner seed,
  the update index and the purpose `imitation/1`, shuffled per epoch and spread over the Battle
  minibatches; the learner's main generator is untouched, so a run without the block and the
  Preview role keep their orders. Off during `ppo.value_warmup` (the policy is frozen); `t`
  counts from the first policy update, as the anchor's does. Under `shared_trunk` its gradient
  reaches the shared trunk.
- **Records:** `train-report.json`, Battle role, only with the block: `imitation_steps`,
  `imitation_coef_micro` (0 on a warm-up update), `imitation_ce_before` and `imitation_ce_after`
  (mean cross-entropy over the drawn steps at the frozen weights and after the epochs) and
  `imitation_top1_ppm` (agreement with the teacher after the epochs). The sidecar records
  `imitation_coef_micro` for a linear schedule only; a restore refuses one that is not the
  schedule's.
- **Provenance (C6):** from generation 1 each checkpoint record lists the teacher set in
  `training_set_hashes` (with the PPO set), and the sources registry maps it to `[]`, an outside
  behaviour-cloning source, exactly as a warm start's teacher set. Two runs that read one teacher
  set are therefore not independent; `L2` must use its own teacher run.
- **In a population (#1437):** the same block works with a `population` config. Run
  `import-teacher` once on the run directory; the population driver indexes that one stream and
  every member's Battle update draws its K steps from it with the member's own learner seed (its
  `population-seed/1` draw, or the new seed a copy takes), so a member's draws depend on its seed
  and the update index alone, never on scheduling, start slots or game processes. A seed of 2^53
  or more enters the draw's preimage as its decimal string (a single run's seed is below that and
  keeps its bytes). Each member's `train-report.json` and sidecar carry the keys above, and each
  member's records list the teacher set beside the member's own stream, mapped to `[]` in the
  sources registry like a single run's, so `provenance` / `classify` see it in every member.

### Predicting the foe's next move: `aux_move_head` and `ppo.aux_moves`

A training-only head that shapes the Battle trunk toward the threats an opponent can still show
(ADR-010 erratum A12.2, #1384): `"model": {"options": {"aux_move_head": true}}` and `"ppo":
{..., "aux_moves": {"coef_micro": 50000}}`. The two come together: the reader refuses the term
without the head and the head without the term in a run config (a clone config may hold the head
alone; a clone trains no head). It is a new run from generation 0; checkpoints carry format `"2"`.

- **Head:** `aux_moves.*` (Linear d to d, GELU, Linear d to the move vocabulary) on each opponent
  token's final trunk output, built last, so a seeded network's other weights, logits and value are
  those of the network without it (a clone with the head has the clone's policy tensors byte for
  byte). `forward` never computes it; the learner calls `forward_aux`. The worker, the scorer and
  `encoder_version` are untouched: no play-time cost.
- **Labels (`learner/aux_moves.py`)** come from the player's own channel only. At each Battle step
  the reduced state lists each opponent entry's revealed moves; the label of (step, entry) is the
  set of moves it first reveals at the first later step where that set grew. Masked, never a
  negative: no later reveal (moves shown only after the last decision included), the entry
  Transformed at the step or before the reveal (or its list shrank in between: Transform or
  Illusion ended), Struggle, and phantom entries.
- **Loss:** `coef * mean` over the minibatch's unmasked targets of the cross-entropy of a softmax
  over the move vocabulary (already revealed moves and the two reserved indices masked) against
  the uniform distribution over the label set. The gradient reaches the shared trunk. During
  `ppo.value_warmup` the trunk is frozen and the head trains with the value head.
- **Records:** `train-report.json`, Battle role, only with the block: `aux_moves_steps`
  (unmasked targets of the update's table, counted once), `aux_moves_masked` (the opponent entries
  of the table's decisions with no label: no later reveal, Transformed or shrunk list, so the masked
  share is masked / (steps + masked)), `aux_moves_loss` and `aux_moves_top1` (mean
  cross-entropy and the share whose best unmasked move is in the label, over the minibatches'
  targets of every epoch, so a different denominator from `aux_moves_steps`, measured before each
  step). The sidecar needs no key (the `ppo` block and the model
  options are in it).
- **Cost:** one small MLP on at most six tokens a step. Measured on the tiny test network
  (CPU, one thread, shared machine): about +9% learner time per generation; at a real size the
  trunk dominates and the erratum expects under 5%.

### Keeping every move alive: `ppo.uniform_kl`

A zero-avoiding term (ADR-010 erratum A14.1, #1433), `"ppo": {..., "uniform_kl": {"coef_micro":
10000, "schedule": {"kind": "constant"}}}` (`coef_micro` 1 to 1,000,000; the schedule is the
anchor's: `constant`, or `linear` to a final that may be 0). It acts on any run (no warm start) and
a config that carries it is a new run from generation 0. Without the block every byte, report and
hash is today's.

- **Term:** the Battle loss gains `lambda(t) * mean KL(u || pi_theta)` over the decisions with at
  least two non-pending candidates, where `u` is uniform on the NON-PENDING real candidates and
  `pi_theta` the softmax over ALL real candidates (pending ones stay in the normaliser) at the play
  temperature (`generation.play`). It equals `-ln n - (1/n) sum ln pi_i` over the support, and its
  logit gradient is `lambda (pi_k - 1/n)` on the support and `lambda pi_k` on a pending candidate. It
  is the inclusive direction: unlike the entropy bonus (whose push vanishes on a candidate near
  zero) it keeps lifting a situational move such as Encore. A pending candidate is left out of the
  target because its legality depends on hidden information. No clip (the gradient is bounded by
  lambda). Joint candidates are the network's candidates: a non-product set (target rules, Mega once
  a side) is not exactly uniform per slot.
- **Schedule:** `t` counts POLICY updates as the anchor's index does: during `ppo.value_warmup`
  (policy frozen) the term is off (lambda 0) and update `u` >= N uses `t = u - N`. It composes with
  the A11 anchor and the entropy bonus (all three are summed, none couples them), with a minibatch
  chunked by `--learner-micro-batch` (each chunk is weighted by its share of the minibatch's
  decisions with a term, so the gradients equal the single pass) and with `shared_trunk` (its gradient
  reaches the shared trunk).
- **Records:** `train-report.json`, Battle role, only with the block: `uniform_kl` (mean over the
  minibatch decisions with a term, measured before each step, 0.0 with none), `uniform_kl_coef_micro`
  (this update's lambda, 0 on a warm-up update), `uniform_kl_steps` (the table's decisions with a
  term, 0 on a warm-up update) and `uniform_floor_ppm` (the share of support candidates whose
  probability is below `1/(100 n)` at the frozen weights, one extra no-gradient forward pass per
  generation; 0 on a warm-up update). The sidecar records `uniform_kl_coef_micro` only for a linear
  schedule and `restore_state` refuses one that is not the schedule's. The dashboard reader takes
  the four keys as optional and together.

### Predicting each foe's next action, item and ability: `aux_opponent_heads` and `ppo.aux_opponent`

Three training-only heads that shape the Battle trunk toward what an opponent will do and show
(ADR-010 erratum A14.2, #1434): `"model": {"options": {"aux_opponent_heads": true}}` and `"ppo":
{..., "aux_opponent": {"action_micro": 50000, "item_micro": 25000, "ability_micro": 25000}}`. At
least one key, each 1 to 1,000,000; a head without a key has no term and no labels are read for it.
The block and the option come together in a run config (a clone config may hold the heads alone; a
clone trains none). It is a new run from generation 0; checkpoints carry format `"2"`. It composes
with `aux_move_head` (A12.2), `shared_trunk` and the value warm-up.

- **Heads:** `aux_action.*` (Linear d to d, GELU, Linear d to the move vocabulary plus one SWITCH
  index, the last), `aux_item.*` and `aux_ability.*` on each opponent token's trunk output, built
  last (after `aux_moves`), so a seeded network's other weights, logits and value are those of the
  network without them (a clone with the heads has the clone's policy tensors byte for byte).
  `forward` never computes them; the learner calls `forward_opponent`, which applies each head to
  the target rows only. The worker, the scorer and `encoder_version` are untouched.
- **Labels (`learner/aux_opponent.py`)** come from the player's own channel only, never from the
  opponent's team, the omniscient log or a verdict. *Action:* at a move request, for each living
  opponent entry in an active position, the first event of that position between this request and
  the next Battle request (cut at the first `|turn|`) is the label: a switch before any move or
  `cant` line is SWITCH, a move line with no `[from]` tag is that move; masked: a `[from]lockedmove`
  line, `cant`, Struggle, a faint, a drag, a switch after a move (Eject Button), no event, a
  `replace` of the position anywhere in the game; a move with another `[from]` tag (a call) is
  skipped. The last Battle decision has no later request in the stream, so no window and no label
  (the stream carries no channel tail). *Item and ability:* for each non-phantom entry whose item
  (ability) the reducer does not show, the first own reveal later in the game (`-enditem`, `-item`
  with no `[from]` or Frisk, a `[from] item:` line without `[of]`, `-mega` for the stone; `-ability`
  without `[from]`/`[of]`, a `[from] ability:` line without `[of]`, the Frisk holder); masked: a
  transfer, copy or change first (`-item` with another `[from]`, a silent `-enditem`, `-ability`
  with `[from]`/`[of]`, `-endability`, Skill Swap, Neutralizing Gas), Mega Evolution (ability), a
  reveal while Transformed (ability), an Illusion `replace` anywhere (both heads), a nickname two
  entries share, an id the vocabulary lacks, no later reveal. No negative is ever taken from
  absence. Targets and the Pokemon switched in are not predicted.
- **Loss:** per head, `coef * mean` over the minibatch's unmasked targets of the cross-entropy of a
  softmax over the head's vocabulary (reserved indices masked) against the label. The gradient
  reaches the shared trunk. During `ppo.value_warmup` the trunk is frozen and the heads train with
  the value head (`WARMUP_PREFIXES`). Micro-batching scales each head's term by its own target
  share, so the chunked gradients equal the single pass.
- **Records:** `train-report.json`, Battle role, only for the heads with a coefficient, four keys
  each (the dashboard reader's optional keys, together per head): `aux_<head>_steps` (unmasked
  targets of the update's table), `aux_<head>_masked` (units with no label), `aux_<head>_loss`
  and `aux_<head>_top1` (mean cross-entropy and the share whose best unmasked index is the label,
  over the minibatches' targets of every epoch, measured before each step).
- **Cost:** three small MLPs on the target rows only. Measured on the tiny test network (CPU, one
  thread, shared machine): about +22% learner time per generation (all three heads, vocabularies
  large against the tiny width); at a real size the trunk dominates (the erratum expects a few
  percent). Label building is linear in the channel length and runs in the loader workers.

## 6. Your own teams as a test set: the private test (owner only)

The private test (ADR-015 erratum E1, item 2) measures one frozen pair on your own teams, from
both seats, with nothing trained and nothing but counts and scores written. Run it in your own
terminal (a plain terminal or tmux): it refuses unless stdin, stdout and stderr are terminals and
`/dev/tty` opens. It also refuses an AI agent (`CLAUDECODE` or `AI_AGENT` is set) unless you have
[allowed it](own-teams.md#let-an-ai-agent-do-it).

```bash
mkdir -m 700 private-data/tests      # the output root: existing, mode 0700, a private-data path segment
.venv/bin/python -m areneon_ml.loop private-test \
  --run-dir RUN_DIR --generation G --engine-data fixtures/showdown/gen9championsvgc2026regmc/engine-data.json \
  --out-root private-data/tests --source staging --worker-python .venv/bin/python \
  [--teams-dir private-data/teams] [--max-pairs N] [--damage-aware [--damage-aware-budget-minutes M]] \
  [--opponent-run-dir OTHER_RUN --opponent-generation H] [--salt-file NAME]
```

- **Who plays.** The run's committed generation G (its manifest is verified, read-only, as the
  progress evaluation reads it): the frozen pair in `sample` and in `argmax` mode against
  `random-legal@v1` and `actor-rule@v1`, plus `damage-aware@v1` with `--damage-aware` (the same
  wall-clock budget rule as the progress evaluation) and another committed pair with
  `--opponent-run-dir` and `--opponent-generation` (sample against sample, argmax against argmax).
  One policy query at a time, on CPU. A policy failure is a scored loss with its cause.
- **Team source.** `--source staging` reads `--teams-dir` (default `private-data/teams`) through
  `PasteDirectorySource`; it has no hold-out flag, so only a pair with no private ancestry may be
  tested on it. `--source snapshot --snapshot-hash H [--snapshots-dir DIR] --subset all|holdout`
  reads the pinned snapshot's verified local copy (`private-data/snapshots/H/`) through the one
  snapshot check, and takes its active records (`all`) or only its hold-out records (`holdout`).
  `--source dataset` plays the validation split of the run's public team dataset (the run config's
  `team_dataset`; the record is still `private` when the pair or the opponent is). Each team goes
  through `importPaste` and `validateTeam`; a refusal is a code and the 1-based position of the
  team in the source's order (staging: file name order), never validator text.
- **Pair with private ancestry.** If a checkpoint record of the pair (or of the opponent pair) is
  `private`, the test is refused unless the source is a snapshot's `holdout` subset or the public
  dataset. The staged directory and a snapshot's `all` are refused. (Producing a private-ancestry
  checkpoint is a later ticket of Epic #1058; this is the rule it will meet.)
- **Plan.** The teams are ordered by HMAC-SHA256 under a per-test 256-bit salt
  (`private-test-pairing/1`) and cut into disjoint pairs; every pair is played from both seats
  with one battle seed (`private-test-seed/1`, keyed by the same salt, so no seed is shared with
  `league-seed/1` or `progress-seed/1`). All disjoint pairs are played unless `--max-pairs` limits
  them: N teams give N/2 pairs and N games per opponent and mode, so a small subset (the hold-out
  one) has wide intervals. The teams stay on their seats and the policies swap between the two
  games of a pair. The `all-pairs` plan of the ticket (every unordered pair, bootstrap over teams)
  is not built. A run that fails after the salt was written leaves an unused salt file in the root. The salt is written once to
  `private-test-salt-<id>.key` (mode 0600) in the output root; repeat a test with
  `--salt-file private-test-salt-<id>.key` and the same inputs and you get the same record bytes.
  Another salt gives another commitment and another pairing. Delete the salt file only when you
  do not need to repeat the test.
- **What it prints and writes.** Standard output is one line: the label `private test set; not
  the Training gate; not validation`, the record's file name and hash, the number of looks, the
  test set's commitment (SHA-256 of `{salt, sorted canonical team hashes}`, so the set is named
  without a team), the team and pair counts, and per match the games, wins, ties, losses, forfeits
  by side and cause, the pair-score sum, the mean score and a 95% percentile bootstrap interval
  over the pairs, in parts per million (derived from the record alone; descriptive, never a
  test or a claim). Under the output root it writes exactly three kinds of file: the
  `PrivateTestRecord` (`private-test-<hash>.json`, `data_class: private`, integers only: counts,
  no team, species, team hash, file name or seed), the salt file, and the look log
  `private-test.looks.jsonl` (a hash-chained line per look, as the validation look log). It
  writes no game record, omniscient log, Episode, replay or dashboard page, and never overwrites a
  file. A private record is never committed (the data-class guard refuses it) and is never an
  input to a gate candidate choice, a registered plan or a public run.
- **Failure.** Every failure shows one fixed line, `private-test: <code>` and, for a team, a
  position (`usage`, `private_pair_source`, `team_import_failed 7`, `team_invalid 7`,
  `snapshot_unverified`, `worker_failed`, `play_failed`, ...); exit 2 for usage, 3 for a
  refusal of the guard, the root, the run or the record, 4 for a failure of the simulator side.
  Nothing else is shown, so a team never reaches a terminal log.

## 7. Two scripted baselines against each other: the scripted head-to-head

The scripted head-to-head (ADR-025 section 13) plays one scripted baseline against another on the
validation pairs of a team dataset, each pair from both seats, with no learned policy and no worker.
It is the harness of the `damage-aware@v2` against `damage-aware@v1` experiment; it is a progress
view on validation teams, never the Training gate.

```bash
python -m areneon_ml.loop scripted-h2h --config RUN_CONFIG.json \
  --arm-a damage-aware@v1 --arm-b damage-aware@v2 --pairs 400 --out H2H_DIR \
  [--eval-dataset-dir EVAL_DATASET --eval-dataset-hash HEX64] [--game-processes 4] \
  [--wall-time-cap-minutes 480] [--looks LOOKS.jsonl] [--node node]
```

- **Plan.** `--pairs N` plays `2 N` games on the first N disjoint pairs of the validation split
  (`progress-pairing/1`), arm a on p1 for an even game and on p2 for an odd one, both games of a
  pair on the pair's `progress-seed/1` battle seed. The run config gives the run key (so the seeds
  and the pairing), the format, the turn cap and the latency budgets; `--eval-dataset-dir` and
  `--eval-dataset-hash` replace its team dataset by another verified one (the same option as the progress evaluation). `damage-aware@v2` plays
  teams of its prior's generator: teams outside the prior's support make the belief refuse and v2
  play the `actor-rule` candidate, which is counted (expected 0 on dataset teams).
- **Parallelism.** `--game-processes S` shares the games over `S` Node processes (process k plays
  the games `g mod S = k`); the record is the same for every `S` and for a rerun. Measured on this
  workstation under load (shared with two training runs): 4 pairs (8 games) of v1 against v2 took
  97 s on one process and 51 s on two, so about 12 s per game on one process; 800 + 800 games is
  roughly 5.4 CPU-hours, about 1.5 to 3 hours of wall time on four processes. These figures are
  measurements of one machine at one time, not a claim that they repeat.
- **Cap.** `--wall-time-cap-minutes` is checked after every game; passing it is a gate failure
  (exit 4, nothing committed, no look logged).
- **Output.** `H2H_DIR/head-to-head.json` (a `ScriptedHeadToHeadRecord`; new directory, never
  overwritten) and one printed JSON line: the record hash, each arm's baseline identity hash (a
  v2 arm also its belief identity, prior and belief-config hashes), the pair-level bootstrap
  interval of each arm's pair score (`progress/stats.py`, descriptive, conditional on the fixed
  validation plan), the pair-score histogram, wins, ties and forfeits by arm and cause, each
  damage-aware arm's counts (including `reader_fallbacks`, `assumed_set_fallbacks` and
  `probe_refusals`) and v2's belief counts (decisions, worlds, redraws, contradicted worlds,
  requests with no consistent world, refusals by code).
- **Look log.** Every run appends a `scripted-h2h` line to the validation look log before the
  result is shown (`<H2H_DIR>.looks.jsonl`, or `--looks` to share one chain across a fixed run and
  its replication). Validation is never quoted as held-out evidence.

## 8. Is the Preview exploitable? Best-response gain, the blind control and the room (E0-P)

An evaluation-only responder with white-box access to a frozen pair's weights (ADR-029 section 2)
chooses its Team Preview against the pair from a payoff table, with no game outcome, and the
pair's own Battle network plays every game. It measures how much a responder that knows the
evaluated policy gains over the pair against itself (BRG), how much of that gain needs the
knowledge (the blind control `BRG_blind` and the exploitation margin `BRG - BRG_blind`) and the
room the table leaves the pair's own Preview (R).

```bash
python -m areneon_ml.loop best-response --run-dir RUN --generation G --mode argmax --pairs 200 \
  --worlds 4 --k-own 16 --own-rule distinct-leads --leaf first-request --out BR_DIR \
  --engine-data fixtures/showdown/gen9championsvgc2026regmc/engine-data.json \
  --eval-dataset-dir EVAL_DIR --eval-dataset-hash HASH --evaluation-key E0P-KEY \
  [--leaf rollout:2] [--preview-budget-ms 3600000] [--looks FILE] [--node node] [--worker-python PY]
```

- **Cost.** One table is `k_own` rows by every ordered lead pair (30) by `--worlds` hypothetical
  battles and a worker query each; a game plays four arms and builds up to two tables per
  decision side, so a pair costs minutes at the real network size. Size `--pairs`, `--worlds` and
  `--k-own` to the machine before a long run (nothing shards the games).
- **Output.** `BR_DIR/best-response.json` (a `BestResponseRecord`; new directory, never
  overwritten) and one printed JSON line: the record hash and, per statistic, the mean and the
  pair-level bootstrap interval (`progress/stats.py`, descriptive, conditional on the fixed
  validation plan): BRG, `BRG_blind`, the margin and R, each arm's pair score, forfeits by arm and
  cause, how many decisions fell back to the pair's own Preview and why, how often the responder
  and the blind control chose alike, and the work the tables did.
- **Validity.** The summary and the printed result carry `valid` and `invalid_reasons`: not valid
  when more than 5% of the responder arm's or room arm's decisions fell back to the pair's own
  Preview, when any arm forfeited more than 2% of its games, or when any arm forfeited on latency
  (the table is built inside the timed Preview decision; the budget is the same for every arm).
  The record is unchanged: it holds every per-pair outcome, so one-sided 5% bounds can be
  computed offline with no rerun. With the rollout leaf the blind control draws the back set
  from the network's conditional, so it is not exactly uniform over the 180 strategies.
- **Labels.** "Evaluation-only responder with white-box access to the evaluated policy's weights;
  a conditional lower bound on validation teams; not the Training gate; never held-out evidence."
  A pair that reads candidate features is refused.
- **Look log.** Every run appends a `best-response` line to the validation look log before the
  result is shown (`<BR_DIR>.looks.jsonl`, or `--looks`), naming the evaluation key when given.

## 9. Where a generation's time goes: the P0 measurement (ADR-028 section 1)

`--profile` (a flag of `python -m areneon_ml.loop run`, operational like `--game-processes`: not in the
run config, not in any hash) times a generation and writes the result as the optional `profile`
of its `metrics/g<NNNNNN>.json`. Every file of the generation is byte-identical with and without
it (the tiny loop test compares them); a timer only reads a clock, and nothing in the loop, the loader or
the learner reads the figures. A population run does not take it.

What is timed (integers, whole milliseconds):

| Where | Name | What |
| --- | --- | --- |
| each game process | `e_sim` | the engine taking a choice (the stream write) and producing the next requests |
| | `e_judge` | `CloneJudge`, the legal choice set and the hidden verdicts |
| | `e_probe` | the mechanics probe, the candidate feature builder, the opponent sheet builder and the scripted baseline actors |
| | `o_obs` | decoding a request, copying the channel, enumerating candidates, building the observation (JCS, hash) |
| | `ipc_wait` | waiting for a worker's reply (summed over requests, so games in flight overlap it) |
| | `pool_load`, `merge` | loading the team pool; the parent's serial tail after the games (stream, hashing, run record, files) |
| | `cpu_ms`, `peak_rss_bytes`, `decisions` | per process: user plus system CPU, peak resident set, Episode decision entries (both seats, baseline seats included) |
| each policy worker | `w_enc`, `w_fwd` | reduce plus encode of a query; the forward pass and softmax (wall, and the thread's CPU) |
| | `cpu_ms`, `peak_rss_bytes`, `queries` | per worker process (each restart of a worker is one more entry; its start-up CPU is in `cpu_ms`) |
| the load phase | `validate`, `reduce`, `encode` | contract check of every stream line; log-to-state reduction (with the view's rqid clean); the encoder (summed over the load workers, wall and CPU) |

The game processes leave their figures in a scratch directory the parent makes (`areneon-profile-*` in the
system temporary directory, removed at the end; `--profile-dir` is the internal flag that hands it to the
processes it starts and to the workers), and the parent prints them as one extra stdout line
(`{"profile": ...}`) that the driver reads into the record.

A native run has no such record, because its player reports no profile. Name a file in `ARENEON_PHASE_LOG`
instead: every process appends one JSON line per phase to it, and after each load phase the loop appends
three lines of process `load`, `validate`, `reduce` and `encode`, with the milliseconds of every load worker
added up. It works for a Showdown run as well and changes no file of a generation.

### The loop share L

```bash
python -m areneon_ml.loop loop-share --run-dir RUN [--generation 3,4]
```

It reads the metrics files only and prints, per profiled generation, the breakdown and
`L = c x play_wall / T` (ppm), where `T` is play + load + train + write + seal and `c` is the CPU share
of `{E_sim, E_judge, O_obs, W_enc, W_fwd}` among the CPU the game processes (less their pool load and
merge) and the workers spent. `c` is computed twice and the smaller is used (`c_source` says which):
from CPU time (`c_cpu_ppm`), and from per-request wall attribution (`c_wall_ppm`: `E_sim + E_judge +
O_obs + IPC wait` over the same plus `E_probe`; the IPC wait already contains the worker's time; this reading is an upper bound, because the waits of games in flight overlap, so the CPU reading is usually the smaller). The
game-process figures are wall time of code that does not wait, which is its CPU time up to scheduling.
`E_probe` and the scripted baselines are never part of `L`. The dashboard shows the same table
("Where the time went") for a profiled run.

### The idle-machine conditions (ADR-028 section 1; any breach voids the measurement)

- 1-minute load average at most 1.0 before the start; no other run, training, evaluation or benchmark
  process during the measurement.
- `MemAvailable` at least 8 GiB at the start and at least 4 GiB throughout; no growth of swap in use.
- GPU, where there is a card: no process inside WSL holds it (no process with an fd on `/dev/dxg`, and `nvidia-smi --query-compute-apps` empty) and utilisation at most
  5% at the start. GPU memory held outside WSL (the Windows display on a WSL2 machine) is a baseline and is allowed (#1539);
  the record carries the memory (MiB) and utilisation (%) the guard saw.
- `uptime` and `/proc/meminfo` sampled every minute and journaled with the result.
- The throughput harness (`packages/team-dataset/scripts/throughput-bench.ts`, `docs/architecture/throughput.md`) enforces
  these before it starts a run (`--mode idle`), samples them every minute during it and voids a run that breaks one.
- Config: the #1179 control config (768 games: 448 self-play, 320 baseline) and, if ADR-022 tier A is
  adopted, its feature config; each is named in the journal by its file SHA-256 and `run_config_hash`.
  Two consecutive full-size generations of each, with the operational flags the run uses.

### The commands

```bash
# the conditions (journal the output)
uptime; grep -E 'MemAvailable|SwapTotal|SwapFree' /proc/meminfo
sha256sum CONFIG.json   # the run_config_hash is in every metrics/g*.json
# sample once a minute in a second shell while the run goes
while true; do date -u +%FT%TZ; uptime; grep -E 'MemAvailable|SwapFree' /proc/meminfo; sleep 60; done >> samples.txt

# two consecutive generations, profiled (flags as for the real run)
ml/gpu-env/.venv/bin/python -m areneon_ml.loop run --config CONFIG.json --run-dir .tmp/runs/p0 \
  --engine-data fixtures/showdown/gen9championsvgc2026regmc/engine-data.json --generations 2 \
  --worker-python .venv/bin/python --game-processes S --policy-workers K --profile

python -m areneon_ml.loop loop-share --run-dir .tmp/runs/p0 --generation 1,2
```

Journal the output, `samples.txt`, the machine, the pin and both hashes on #1190. Limits: a worker's
`cpu_ms` counts only the CPU after its session began (torch import and checkpoint loading are left out),
but a game process's `cpu_ms` still includes Node and engine start-up, which stays in `game_play_cpu`
(it is not play); the wall readings of the game processes include any time the
operating system did not schedule them, which an idle machine keeps small; the load split is summed
over the load workers, so it can exceed the load phase's wall time.

### The batch seam (`--batch-seam`, ADR-030 step 1)

`python -m areneon_ml.loop run ... --batch-seam` advances the games of each wave in lockstep: a wave's
pending feature builds are answered through one batched mechanics call per round (the pinned engine's
probe, in query order) and its policy queries are issued together, instead of each decision calling the
probe and the worker by itself. It is operational like `--game-processes` (not in the config, no hash,
id or file byte moves: `training-loop.python.test.ts` compares every file of every generation with and
without it) and every game process writes one stderr line `batch seam: {...}` with the batch sizes
(`queries_per_round`, `builds_per_flush`, `asks_per_issue`; counts only). A population run refuses it.
It is the interface the damage kernel (step 3) and the GPU worker (step 4) plug into; on its own it
runs the same engine work in another order.

### Many generations in one process (`play-generation.ts --session`)

`play-generation.ts --session` opens the run once (config, engine, team pool read and checked once, the
further game processes' pool file written once) and then plays the generations it is asked for, one after
the other, in the same process. Give it the flags that do not change from one generation to the next
(`--config`, `--run-dir`, `--engine-data`, `--encoder-version`, `--worker-python`, `--policy-workers`,
`--game-processes`, ...) and none of those that name a generation (`--generation`, `--preview`, `--battle`,
`--policy-id`, `--out`, `--native-state`, `--native-summary`, `--routed-policy-id`); a population config is
refused. It prints `{"kind":"session","format":"generation-session/1"}`, then reads one JSON object per
line on stdin:

    {"kind":"generation","generation":2,"preview":ID,"battle":ID,"policy_id":POLICY,"out":DIR}

(a native generation adds `native_state`, `native_summary` and `routed_policy_id`, all three). Any other
field is refused (exit 2). For each request it prints the lines the one-shot command prints and then
`{"kind":"generation_end","generation":2,"code":0}`. A generation that ends with a code other than 0
ends the session with that code: start a new process. `{"kind":"end"}` ends the session at once (a
generation still playing is abandoned and reports code 1); the end of stdin ends it after the generation
in play, or at once when it ended because the process that started the session died. A generation played in a
session writes the same files, byte for byte, as a fresh one-shot process for the same checkpoints and plan. A
native session with `--native-workers` keeps one inference service for all its generations;
`--service-lifetime play` starts one for each generation instead.

Every generation directory (a session's and the one-shot command's, Showdown and native) holds
`served-weights.json`: `{"battle":{"id":ID},"format":"served-weights/1","preview":{"id":ID}}`, the
checkpoints the generation was played with. A checkpoint id is the SHA-256 of its file, and the command
reads each file from `RUN/checkpoints/<id>.safetensors` and refuses (the generation fails before any game)
a missing file or bytes that hash to another id, so the id proves the bytes. A role may also carry
`served_weights_digest`, the digest of the parameters a long-lived inference service served; it is absent
when the service is started for each generation (`--service-lifetime play`), and a
record without it keeps its bytes. The file is in the generation's file list and therefore in its
`manifest.json` hash.

A session's native flags (`--native-wave`, `--native-routed`, `--native-probe-ledger`) apply to native
requests only: a request without `native_state` is refused (exit 2) while any of them is set. After sending
`{"kind":"end"}`, wait for the process to exit, not for `generation_end`, before touching a generation's
`out` directory: a generation that was still playing is abandoned and the process ends it.


### One play session for the run (`loop run`, the default)

`python -m areneon_ml.loop run` starts one `play-generation.ts --session` process when it plays its first
generation and sends it each generation as one request line; it ends the session (`{"kind":"end"}`, then
waits for the process) when the run ends, on an error and on SIGTERM or Ctrl-C (the driver turns SIGTERM
into an exit that runs this cleanup, and a second signal while it waits still kills the whole process tree;
a session killed with the driver's process group goes with it; a session whose driver is gone alone ends when
its input closes). The pool, the engine and the config are read once for the run, and every file under
`generations/` and `checkpoints/` is the same bytes as with one process per generation
(`training-loop.python.test.ts` compares them; the `metrics/` files hold wall-clock readings and differ in any
two runs, so only their names are compared). The session has its own start limit
(`--session-start-minutes`, default `--generation-timeout-minutes`): it covers reading the config, the engine and
the team pool before the first generation. The session's flags
are the run's (`--policy-workers`, `--game-processes`, `--batch-seam`, `--profile`, the native wave flags, ...);
a native run's wave flags cannot change inside one run. `--per-generation-process` turns it off and starts one
process per generation, for comparison; a GPU-inference run (`generation.inference.device`) and a population
run always start one process per generation.

A native run is held to its native host: `native/host.json` in the run directory names the host of its
generations (`engine`; `wave-host` with `--native-wave`; `service` with `--native-workers`, or
`service-per-generation` when `--per-generation-process` is given too), and a resume that asks for another one is refused. To
change it on purpose, add `--switch-play-host`; the file then also names the first generation of the new host.

**To move a run off the native engine, or back,** stop the driver, run one command and start the driver again:

```bash
.venv/bin/python -m areneon_ml.loop switch-backend --run-dir RUN --to showdown
.venv/bin/python -m areneon_ml.loop switch-backend --run-dir RUN --to native --journal NUMBER
```

The next generation, and every later one, is played in that mode; what is already committed stays as it is. The command
refuses while a driver is running, and when the run already plays that way. Anybody may switch to Showdown.
**Back to native is the owner's decision:** `--journal` is the number of the journal note that holds it. The number is
kept in `backend-events.jsonl` so that the note can be found. It does not prove who ran the command, and an automated agent
runs it only on the owner's own words. It is refused after the check with the run's own model found a difference, and
while that check is overdue and has not passed.

**The check with the run's own model.** A run that starts from a fresh network on the native engine has to show, by a
deadline, that both engines still agree when its own model plays. Experiment arms and runs with a warm start need no such check.

1. When the generation that plays is committed, say which battles it plays, before it plays them:

   ```bash
   .venv/bin/python -m areneon_ml.loop declare-check --run-dir RUN --generation 30 --first-index 400000 --last-index 423999 \
     --campaign-commit COMMIT --team-dataset-hash HASH
   ```

   `COMMIT` is the commit of the checkout that plays the battles, and `HASH` the `dataset_hash` of the run's team dataset.

2. Play those battles from that checkout, which must have no changed files:

   ```bash
   .venv/bin/python -m areneon_ml.loop.own_model_campaign --run-dir RUN --generation 30 --engine-data TABLE.json --max-hours 12
   ```

   `TABLE.json` is the engine data the run was trained with. The command only reads the run directory, so the driver may go on.
   It plays every declared battle with that generation's model, half of them with open sheets if the model reads the sheet, and
   adds battles when too few steps were compared, up to the rule's limit. `--processes` is how many battles are played at once
   (half the processors by default). Everything goes to `RUN.check-400000/`, next to the run directory. After a stop, the same
   command goes on. It ends with exit code 0 (a pass), 1 (a difference, or too few steps), 2 (a wrong request, nothing was
   played) or 3 (not finished). It names a difference as soon as it sees one, and still plays the other battles.
   For a run on real teams it takes the networks from a private run directory only, and plays the same battles on generated
   teams. If the run has the owner's teams, this command and `record-check` need the owner's terminal, their start permit, or an agent that
   they [allowed](own-teams.md#let-an-ai-agent-do-it).
3. Stop the driver, record the result file (`RUN.check-400000/result.json`), also when it is no pass, and start the driver again:

   ```bash
   .venv/bin/python -m areneon_ml.loop record-check --run-dir RUN --result RESULT.json
   ```

The earliest generation, the deadline, the number of steps and the battles that may be used are in
`config/differential/native-check-rule.v3.json`.

- **A pass** is written into the records of the native generations that follow. A result counts only for this run's own
  engine, Showdown commit, starting ledger and model. A broken, short or missing result counts as none.
- **No pass by the deadline:** the run goes on, but on Showdown, and says so. After a late pass, the owner switches back with
  `switch-backend --to native --journal NUMBER`.
- **A difference,** even in an unfinished campaign or after a pass: the run stays on Showdown for good.
- **Too few steps:** the campaign may add battles above its declared last index, up to the rule's limit. A new try
  after that needs a new declaration with battles nobody has seen.
- **A campaign that gave no result file** (it crashed, was stopped or never started) has to be explained, or no pair of the
  run can be adopted: `drop-check --run-dir RUN --first-index 400000 --why crashed --last-index 407311 --journal NUMBER`.
  `--last-index` is the last battle that was played, added ones included (leave it out with `--why never-started`); the next
  range starts above it. `--journal` is the journal note that says what happened. **Nobody can check either of them:** they are
  the operator's word, kept so that it can be read later.
- **Do not edit or delete `native/own-model-check.json`.** The event log names its hash after every change. A run whose file is
  missing or different does not start and cannot be adopted: put the file back from a copy of the run directory.

**Before you adopt a pair,** ask whether the engine that played its games allows it:

```bash
.venv/bin/python -m areneon_ml.loop adoptable --run-dir RUN --generation 60
```

It reads the run and writes nothing. It refuses, with every reason, when

- a tainted generation that nobody cleared is among the pair's ancestors;
- they were played natively below the full tier, or their records do not name the engine;
- a native generation up to the pair has no tensor audit, or its summary (`native/g<N>.json`) is gone: every generation played
  without `--native-wave`, for example;
- a run from a fresh network has no passed check with its own model, or that check found a difference;
- battles were declared for that check and nobody recorded what became of them.

A pair from a warm start of the Battle network alone, played natively, is always refused: its Preview network started fresh, so
it needs that check, but a run with a warm start has none to declare.

It does not say how strong the pair is.

The answer also holds `event_log_head`, the position and hash of the last line of the run's event log. Keep it with your notes:
if somebody cut the last lines off the log and removed the state file with them, the shorter log would still be a valid chain, and
only comparing it with an earlier head shows that lines are gone.

`loop provenance` asks the same question before it exports a run with natively played games, and puts the answer into
the export (`adoption.json`). With `--not-for-adoption` it exports the run all the same, and marks the export. `--mark-refused`
does that only when the answer is no, and warns: a tool that copies runs of any kind uses it. Neither helps when a
whole line of `backend-events.jsonl` is wrong or the chain is broken: the run cannot be exported until the log is repaired. A torn last
line, which a crash leaves, is only a warning. A log that lacks events the newest generation still holds is a reason against adoption.
`areneon_ml.checkpoint classify` and `independent` print the answer, and `adoption_evidence: false` for a marked export and for
one that carries no answer; for a run that never played natively, ask with `--run-dir`.

**Whatever you add that adopts, exports or publishes a checkpoint calls `adoptable()`** (`ml/areneon_ml/loop/adoption.py`) and
stops when it refuses. A backup of a run's results never asks: it must not fail. But whatever restores a checkpoint from
such a backup to use or publish it has to ask.

### Native games on one inference service (`--native-profile FILE`)

`loop run ... --native-profile config/native-play/<name>.json` plays the native games on one inference service and its Rust
game workers, with the workers, engine threads, game slots and policy workers the file names. The throughput launcher
takes the same file (`mc-generations.ts --native-profile FILE`) and refuses to start when anything it would play with
differs, so the speed it measures is the speed of that file. They start with the first generation, stay for the whole run (they wait while the learner trains) and end with
it. Before each generation the service loads that generation's weights and checks itself; the first check after a start,
a resume included, is the full one.

- **Which file.** One per kind of machine; `status` says whether a measurement on that machine chose its settings
  (`measured`) or not (`provisional`), and `basis` where they come from. On a machine with other cores or another GPU than
  `machine` names, the run says so and goes on: the games are the same, the speed is not the measured one.
- **Sizes worked out from the machine (`auto`).** `config/native-play/any-machine-v1.json` names no machine: its workers, engine threads
  and writers are `auto`. So can be `--early-load-workers`, `--check-processes` and `--rows-check-threads`. A start works them out from
  the processors and the free memory it may use; a container's limits count. A number, typed or in the file, always wins, but
  `--early-load-workers auto` is used instead of the number in a `--learner-profile`.

  | Size | One for every | At most | 4 processors | 12 | 48 |
  |---|---|---|---|---|---|
  | `native_workers` | 4 processors | 6 | 1 | 3 | 6 |
  | `native_threads` | 2 | 24 | 2 | 6 | 24 |
  | `writers` | 2 | 12 | 2 | 6 | 12 |
  | `--early-load-workers` | 2 | 24 | 2 | 6 | 24 |
  | `--check-processes` | 4 | 6 | 1 | 3 | 6 |
  | `--rows-check-threads` | 3 | 4 | 1 | 4 | 4 |

  When the memory is short, there are fewer early load workers first, then fewer writers. The sizes are meant to change only how
  fast a run is. That a round has the same bytes with other numbers is measured for the early load workers and the engine's threads, not yet
  for the other four. They are in `native/sizes.json` of the run, with the machine they come from. **A run keeps them when it goes on, also
  on another machine**, and says so there; give `--work-out-sizes-again` once to have new ones. The service's rows and slots and the
  learner's part size are never `auto`: they belong to what a run computes. Not for more than one play unit. The rule gives the sizes that were
  chosen by hand for 12 processors (but 6 early load workers, not 4) and for 48 (but 24 engine threads, not the 12 of
  `config/native-play/g4-12-writers-v1.json`). On a G4 with 48 processors the games of a generation took 10.8 s with 24 engine threads and
  13.3 s with 12, and had the same bytes; the whole round gained about 1 s, because the writing of the games then decides its end.
  A run that wrote down 12 keeps 12.
- **The writers.** `writers` says how many finished games are written at once. For a pair that reads the opponent sheet, as many
  threads build the games' sheet blocks again, beside the play instead of on its thread. Each writer also has an audit process of its
  own. A thread took about 0.5 GB of main memory and an audit process about 0.25 GB in a test on one PC, and neither uses the GPU. The files whose name ends in `-v1` have no such setting: they
  play with 2 writers, and so with 2 such threads and 2 audit processes.
  At most 15 writers start: the play counts on 24 threads in all, whatever the machine has, and keeps 8 of them for other
  processes and one for the engine. With 16 it stops with "the writers and the routed processes leave the Rust pool no thread".
- **The engine threads.** `native_threads` is for all workers together and is shared out in whole numbers, at least one each:
  with 3 workers 2 and 3 both give each worker one thread, and 6 gives each two.
- **On an L4 with 12 CPUs** start a new run with `config/native-play/colab-l4-v4.json`, which has 3 writers. A warm generation of
  768 games took 169.9 s with 3 and 189.1 s with 2; 4 and 6 were no faster. With 1,536 games the 3 writers were the limit
  again (38 s of waiting), so measure more writers before a run with generations of that size. A run that has begun keeps its file.
- **The rows of a graph.** `service_rows` gives every inference graph that many rows; the files without it leave 512, and 128 for
  the widest graph. A graph always computes all its rows, and a call holds about 40 decisions on average, so fewer rows take less
  time. The answers then differ by rounding: use another number only for a new run. The throughput launcher refuses such a file.
  To see how many decisions the calls hold, name a file in `ARENEON_CALL_LOG`: for each generation it gets a line with the calls and
  the workers' parts of them, counted by role, width and number of decisions.
- **What a profile does not allow.** The service command then holds only the interpreter with its `PYTHONPATH`, the service's
  files and `--slots`, each flag once and in full: `--device`, `--rows` and the like are refused. So are a damage-aware
  configuration with another shadow rate or seed than the profile's, other values typed beside it, and
  `--per-generation-process`.
- **What is recorded.** `native/profile.json` keeps, for each start that differs from the one before, the machine, how it
  differs from the profile's, and the environment variables that change speed (`OMP_NUM_THREADS`, `ARENEON_RINV_CACHE`
  and similar), and the service's command with the SHA-256 of the files it names. Paths are kept relative to the
  repository or from `~`, so no user name gets into the record. The launcher leaves the same facts in `native-profile.json` beside a run's record.
- **Never edit a file a run has used.** Other settings are a new file. The run keeps its profile's name and hash in
  `native/profile.json`; a resume with another profile, an edited one or none is refused, unless you add
  `--switch-native-profile`.
- **The checks at once (`--parallel-checks`).** After a generation's games, a sample of them is replayed on Showdown and
  a sample of the decisions is scored again. For networks that read damage rows, the rows of a
  sample of games are also computed again and compared. With this flag these checks run at the same time. All must still pass before
  anything of the generation is kept or trained on, and the result is the same. It is refused together with
  `--native-units` above 1, where each unit checks its own games. It is off by default. On an L4 with
  12 CPUs, together with `--check-processes 3`, it saved about 37 s of a generation of 1,536 games (318 s, not 355). To measure it elsewhere, name a file in `ARENEON_PHASE_LOG` and compare the
  phase `checks` (all together) with `rescore` plus `shadow`, and `rows_shadow` with damage rows, of a run without the flag. The CPU of
  each of these phases is that of the whole play process, so with the flag the same CPU time is counted in all of them.
- **Each check in several parts (`--check-processes N`, 1 to 8).** With N above 1, N threads replay the sampled games on
  Showdown beside each other, and N processes share the sampled decisions that are scored again. With damage rows,
  N more threads compare them; with N = 1 the play process does that itself, or one thread with `--parallel-checks`. The same games and decisions are checked, the play process still compares every game itself, and one difference in any part, or a part that dies,
  fails the generation as before. The result is the same. It needs `--native-wave`, is refused together with
  `--native-units` above 1, and can be used with or without `--parallel-checks`. With both, up to twice N parts run at once, three times N with damage rows.
  It is 1 by default. Only 3 was measured on an L4, together with `--parallel-checks` (above); for others compare the phases
  `rescore` and `shadow` in the file `ARENEON_PHASE_LOG` names. Memory: about 0.5 GB for each replay thread and 0.43 GB for each scoring
  process after the first, so about 1.4 GB more for N = 2 and 2.4 GB for N = 3, and with damage rows another 0.5 GB for each of their N threads, from the end of the games until the checks are over.
  The memory guard counts it.
- **The damage row check earlier (`--rows-check-threads N`, 1 to 8).** With `--parallel-checks` the check of the damage rows
  starts after the training stream is written and has as many threads as `--check-processes`. With this option it has N threads
  of its own, which start when the last native game is written, so they also work while the stream is made. The same rows are checked, and a
  difference or a thread that dies fails the generation as before. Without damage rows it does nothing. It is off by default. The gain was calculated from a
  measured L4 run with 12 CPUs, not measured: with N = 4, about 20 s a generation of 2,304 games. To measure it, compare the
  phase `checks` in the file `ARENEON_PHASE_LOG` names. On a G4 with 48 processors 8 threads were no faster than 4 and made the stream
  slower: the stream took 6 to 9 s with 4 and 10 to 13 s with 8, the row check 16 to 20 s and 18 to 20 s. Memory: 0.5 GB for each of the N threads instead of each of the
  `--check-processes` ones; the memory guard counts it.
- **The other checks earlier (`--early-checks`).** With `--parallel-checks` the processes that score decisions again and the
  replays against Showdown start after the training stream is written. With this option the processes start, and with
  `--check-processes` above 1 the replays begin, when the last native game is written, so they also work while the stream is made.
  The same decisions and games are checked and the same things fail; a process that does not start that early is started again at the usual
  point. It is off by default and is refused with `--native-units` above 1. On a G4 with 48 processors it gained nothing:
  the stream took 13 s with it and 6 to 9 s without (4 row check threads), and the rounds were not shorter. To measure it elsewhere, compare the
  phases `stream` and `checks` in the file `ARENEON_PHASE_LOG` names. It takes no more memory than the checks do, only sooner.
- **Finished games written on threads (`--writer-threads`).** Without it the writers of finished native games take turns on one
  thread of the play process. With it each writer (their number is in the native profile) has a thread with its own copy of the engine
  and its own audit process, so games are written at the same time. The files, checks and failures are the same: each
  Episode is still read back and verified, and an audit difference or a thread that dies fails the attempt. It is off by default, is
  refused for a run that reads opponent sheets or has `--native-units` above 1, and is not measured on an L4 yet. To measure it,
  compare the phase `writing` in the file `ARENEON_PHASE_LOG` names. Memory: about 0.2 GB for each thread on a PC; the memory guard counts 0.25 GB.
- **More at the same time while games are played (`--all-games-at-once`, `--halves-go-on`, `--calls-ahead 2`).** Three switches for a run
  with `--native-workers`, each of its own and off by default. Every question gets the same answer and every game has the same
  record, so no hash changes and a run may turn them on or off at any start; `native/profile.json` keeps them in the service's command.
  - `--all-games-at-once`: a worker starts all its games at once, up to its slots. Without it half of them wait for a free slot, and there
    are more and smaller GPU calls. Row buffers of a worker with 384 games: about 0.12 GB in place of 0.06. The memory guard counts 0.25 GB more for each worker.
  - `--halves-go-on`: each half of a worker's games works out its next questions right after its moves, without waiting until the other half is
    answered. It begins when the last game has started, so use it with `--all-games-at-once`.
  - `--calls-ahead 2`: while the GPU works on one call, the service prepares the next. It is still one thread and one stream. The memory guard counts 1 GB more.

  On a PC the second call took a fixed list of calls from 14.0 to 11.8 s, with the same answers. Whole generations are not measured yet: compare the phase `wave` in the file
  `ARENEON_PHASE_LOG` names.
- **Writer threads that stay (`--keep-writer-threads`).** With `--writer-threads` alone each round starts new threads, and each loads
  the engine and compiles its code again. With this flag they start once in a play session and stay from round to round; only
  their audit processes end with each round's last written game. The thread that writes a game also reads the game's record: the
  play process only cuts the game workers' output into lines and hands each line on. Nothing is checked less. The record's shape
  and its lists of forced switches are checked in the thread, its place in the plan in the play process, and the few games that the
  checks afterwards look at again are read a second time there. A record that breaks a rule, an audit difference or a thread that
  dies fails the attempt as before; after a thread has died the next attempt gets new ones. The files of a round are the same with and
  without it, so it can be turned on or off at any start. It needs `--writer-threads`, is refused with `--per-generation-process`, is off by
  default and is not measured on a rented machine yet. The threads' memory is taken for the whole session.
- **A look at every inference graph (`--rescore-every-graph`).** The decisions that are scored again are 1% of a
  generation's, at least 256. An inference graph that is rarely used, such as the one for the longest lists of choices, may have
  none among them. With this flag at least 32 decisions of each graph the generation used are scored again (all of them when
  there are fewer), on top of the 1%, and the `rescore` block of the generation's summary gets `graphs`: for each graph how
  many decisions it answered and how many were scored again. It needs `--native-wave` and is off by default. The cost was
  calculated, not measured: about 2 to 4 s a generation of 2,304 games on an L4 with `--check-processes 3`.
- **The start check of the next pair, early (`--early-start-check`).** Before each generation the inference service loads the
  new pair and checks it. With this flag it does so while the generation that made the pair is still written and committed.
  The next games still wait for that commit and for a passed check. When the check fails, the finished generation is
  committed first and the run then stops, as without the flag. It needs `--native-workers`, and is refused with
  `--per-generation-process` or `--native-units` above 1. It is off by default. On an L4 with
  2,304 games a generation the wait for the check fell from about 20.5 to 6.9 s. In the file `ARENEON_PHASE_LOG` names,
  `reload_ahead` is the whole check and `reload` what the next generation still waited for it.
- **The games of the next generation, early (`--next-round-early`).** With `ppo.rounds_behind` in the run config a generation
  is played by an older pair, which is there before the generation in front of it is trained. With this flag its games start
  when the last game of that one is written, and not after its commit. They are kept only if that generation changed nothing
  that they were played on; if it did, they are played again, and the run says so. The games and the networks are the same either way. If such a
  generation halts native play, or finds a difference that does not show again, the run stops and says what to look at. It
  needs `--native-workers` and is refused with `--per-generation-process` or `--native-units` above 1. It is off by default,
  and its speed and memory are not measured yet. Two generations are in memory at once. The memory guard counts for the second
  one what each generation starts for itself: the policy workers, the writers' threads and processes, the checks' parts and
  threads, and the early load workers with what they hold (each generation has its own, as if `--keep-loaders` were given). It looks only before the first generation of a start. Sizes that
  are `auto` are worked out as for a machine with half the processors, because the games and the work of the generation before
  run at the same time. That halves the engine's threads too, which may cost more than it gains and is not measured;
  `--native-threads` sets them by hand.
  A run that wrote its sizes down before keeps them: give `--work-out-sizes-again` once when you turn this on or off.
- **Without a profile.** `--native-wave --native-workers N [--native-threads T]` sets them by hand. A run whose learner or
  inference is on a GPU refuses that, unless you add `--unmeasured-native-settings`: no speed test then describes the run.
  (Inference takes the GPU unless its command gives `--device cpu`.) The flag belongs to the start, not to the run: a run
  that began with settings typed by hand needs it again each time you resume it.

Export the service's command first, a JSON list with the program and its fixed arguments:

```bash
export ARENEON_WAVE_SERVICE_COMMAND='["env","PYTHONPATH=<repo>/ml:<repo>/packages/schema/python:<repo>/.tmp/loop-py/python","<repo>/ml/gpu-env/.venv/bin/python","-m","areneon_ml.native_play.service","--worker-bin","<repo>/.tmp/loop-py/bin/areneon-wave-worker","--dex","<repo>/.tmp/ninjask/data/format/<format>.json","--root","<repo>","--engine-data","<repo>/fixtures/showdown/<format>/engine-data.json","--damage-aware-config","<repo>/.tmp/mc/damage-aware.json"]'
```

For a run whose encoder reads the opponent sheet, the run writes `native/sheet-config.json` itself and adds it to the
command (`--sheet-config`). A run with `sheet_regimes` also needs the open format's export: the run takes `<open format>.json`
from the directory of `--dex` (`--open-dex` names another), and refuses to start without it.

For a run whose encoder reads damage rows (`candidate_features`), the run writes `<run-dir>.play/features-config.json` and adds it
to the command (`--features-config`). It takes the format's exports from the directory of `--dex`, which must be the `format`
directory `make ninjask` wrote. The file holds this machine's paths, so it lies beside the run directory and is not archived. The
run's config must name a committed probe ledger (a `probe-native` entry in `generation.backends`), or the run is refused.
To choose the number of Showdown probe processes of each game worker, write the file yourself
(`native-features-config.ts --pinned-processes N`) and name it in the command.

Before anything plays, the run checks what the command names: the game worker must be the build of the run's engine commit
(`build.json` in its install; `scripts/fetch-native-module.sh` writes it), and unless the command gives `--device cpu`, its Python
must have a torch with CUDA that finds the GPU. A worker built by hand has no such record and plays only with `--device cpu`.
The memory guard also counts what the generation starts beside its game processes: the service (4 GB) and its game workers (1 GB each),
and for each writer a sheet thread (0.5 GB, for a pair that reads the sheet) and an audit process (0.25 GB), and the parts of `--check-processes`. These are estimates.
With `--play-session` they count for the first round after a start only. From then on the guard compares the free memory with what
the rounds since the start took on this machine: the deepest fall of `MemAvailable` in a round, read twice a second, and 4 GB more.
The first round also starts the session. So for the second one, what the first left in memory is taken off and 6 GB are added, but at least half of what it took counts;
from the third on the first no longer counts.
The estimates count again when a round starts other things. If another program takes memory during a round, that round counts as
larger. If another program gives memory back at the same moment as the round takes it, the round counts as smaller.

The profile's `--slots` is added; a command that names another number is refused. Leave the checkpoints out (`--preview`, `--battle`, `--seeded-config`): the run adds each generation's own, and refuses a
command that names one. Use absolute paths, or start the run in the directory they are relative to. The tensor audit's
command (`ARENEON_AUDIT_COMMAND`) is made from the run's own files unless you export one.

The run schedules its tensor audit: every decision until five clean generations have been audited in full, then a sample, and
in full again (five generations) after a change of the inference environment, the worker program or the checkout, and in the
first generation after a start. `native/g<N>.json` says what each generation was asked for (`audit`), and `metrics/g<N>.json` what was compared
and what it cost (`tensor_audit`). `ARENEON_NATIVE_AUDIT` has no effect on such a run.
A full audit costs up to about 3 ms of CPU per decision (measured on one PC for a pair that reads the opponent sheet; less without
it, more on a slower machine) and a sampled one about a thirteenth of that, so each start of the
driver costs one full audit: about 3 minutes of CPU for a generation of 64,000 decisions, spread over as many audit processes as
the profile has writers. A start on another
commit costs five of them, unless only tests or documents changed. So does a start on another processor model, GPU or driver. Restart a run when you need to, not as a routine.

**Going on with another machine.** A run goes on by itself when its next start is on another GPU, driver, library version or
processor. The new machine first has to pass the row-invariance check, or nothing is played. After the first generation there,
the run says on its error output which fields of `inference-env.json` changed, and that generation holds one more file,
`environment-change.json`, with the generation it was compared with and those fields. Its games are as valid for training as the
others. But a generation played again gives equal bytes only in the environment it was played in: the dashboard says where the
environment changed and which generations share one. So change the machine between two generations only when you need to, and not in a
run that you compare with another one byte by byte. A run with `--native-units` above 1 does not go on: it stops before that
generation is committed, and goes on when it is started on machines like the ones before. Or play one generation with one unit in
the new environment: after that the run may go on with several units there.

Do not update the checkout of a run that is going. The run plays on with the code it started with, but it says so on its
error output, marks the generations in `native/g<N>.json` (`checkout_changed`, or `checkout_changed_during_play`) and audits in
full again. Stop the run first, update, then start it again.

If the service or a worker dies, the generation fails with a `PlayError` that carries the end of their error output,
every process of the session is ended and the run stops. Start the same command again: it plays that generation again
with a new service.

A session that fails is not restarted inside the run. A generation that ends with a code other than 0, a
process that dies or stops printing, a malformed line and a generation past `--generation-timeout-minutes`
all kill the process tree (the process, everything below it, and anything it started and left behind) and the driver stops with the `PlayError` (it carries the end of
the process's stderr). That generation is void: its `.g000NNN.partial` directory is discarded the next time a
driver starts, and nothing of it is committed. Start the driver again to resume: it plays from the last
committed generation with a new session. Nothing is carried over from the dead session; every in-process
cache and every inference service starts from nothing. So the new service runs the full row-invariance checks itself,
at its start or at its first checkpoint reload, whatever the dead service had checked. They run at the start, and the
first reload does not repeat them for the same weights in the same environment. When the start took a stored result
(`--rinv-cache`), they run at the first reload.

## 10. The C1/C6 sources registry (provenance)

`python -m areneon_ml.checkpoint classify|independent --run-dir R ...` derives the records and the
training-set sources registry from the verified run and prints `"basis": "run-dir"` and the
registry's `sources_hash`. This is the authoritative path: an evaluation plan must pin the
`sources_hash` computed with `--run-dir`. The `--records DIR --sources FILE` path (basis
`exported-binding`) reads a directory written by `loop provenance` or `learner clone`, which
carries `provenance.json` (the registry's hash and each record's hash). That is a
self-consistency check: it catches a single-file edit or a corrupted copy, but not someone who
rewrites both files. `import-clone` verifies the same binding of a clone output before it trusts
its `sources.json`.

## 11. Batched self-play inference (`generation.inference`, ADR-028 section 2 F2)

By default the policy worker scores one query per forward pass (batch 1), as evaluation requires. A run
may ask for the forward pass of its training self-play and scripted-baseline games to be batched on the
CPU:

```json
"generation": { ..., "n_parallel": 8, "inference": { "kind": "batched", "max_batch": 4 } }
```

`max_batch` is 2 to `n_parallel`; neither a population run nor a run with `generation.search_labels` can set it (labels are training targets and stay batch-1 functions of the Episode). The run is a new run from
generation 0 (the field enters `run_config_hash`).

What batches, and what does not. The game processes still send one query per decision; the worker
(`--inference-max-batch`, which the play script gives it from the config) reads the queries that are queued,
up to `max_batch`, reduces and encodes each alone, and runs the network once over the padded batch of each
role (`NetworkScorer.score_batch`). Float32, CPU torch from the shipped closure, deterministic algorithms on;
there is no GPU inference unless `generation.inference.device: cuda` (the next subsection). Only `W_fwd` batches.

Identity. The pair's `behaviour_policy_id` gains `inference: {kind, max_batch}` in its preimage (TS
`policyId`, Python `policy_id`; the vectors are pinned on both sides), so a stream played this way is
refused by a learner that expects the unbatched id and the reverse. The worker states its batching in the
handshake (`ready.inference`), the client puts what it expects in the `hello`, and each side refuses a
difference: a client that asks for batch 1 refuses a batching worker, and a batching worker refuses a hello
that expects another batching. Only the generation play script gives a client the option; the progress
evaluation, the head to head, the private test, the scripted head to head, the best-response command and
every other client are built with none, so they score batch 1 (a source scan tests this).

Claims. For a batched run these hold, and tests check them: the plan, seeds, teams and policy ids are the
same on a rerun; every committed generation verifies; retraining from a committed stream reproduces the
learner-state hash; a generation killed at any stage resumes to a valid generation. These do NOT hold:
a byte-identical rerun of a generation, the same bytes for any `--game-processes` and `--policy-workers`,
and the SIGKILL-resumes-to-equal-bytes claim (what is grouped into a batch depends on timing, and a padded
batch is not bit-identical to batch 1, so a choice can differ and the game then goes differently).

Divergence measure. Each game process computes a key for every decision the pair plays (a hash of the
decision's own request and sampling draw `u`) and keeps the query of the decisions with the smallest keys,
at least 512 of them and 2 percent of the decisions so far, so memory grows with the sample and not with the
generation. When its games are done it scores the smallest-keyed of them, at least 1 percent of its
decisions and at least 256 (all of them when fewer were played), again at batch 1 on a worker of its own with each decision's own `u`, and asks the
batched worker and the batch-1 worker for the prior (temperature 1) of the same queries. The play script prints
`{"inference_divergence": ...}` and the driver stores it as the optional `inference_divergence` of
`metrics/g<N>.json` (outside every hash): `decisions` played, `sampled`, `differing` (the sampled decisions
whose choice differs from the played one), `max_prior_diff_ppm` (the largest absolute difference of any
candidate's prior) and `target_met` (the sample reached the target of `min(decisions, max(256, 1 percent))`; false only when fewer were kept, which a real generation does not do, and a tiny run's few decisions can). The batched priors it is compared with depend on what happened to be queued with each query, so `max_prior_diff_ppm` is a noisy diagnostic and not a bound; the dashboard shows the figures per generation under a note that the run is not byte-reproducible.
It adds one worker start and a few thousand queries to the end of the play phase, which the play time
includes. Before and after play times on an idle machine are measured as for section 9 and journaled on the
ticket.

Latency. A query waits for the others queued with it, so its `elapsed_ms` and its share of the
per-decision budget include the whole batch's forward pass (up to `max_batch` queries); the budgets of the
run config apply to that, and a run that batches should size `max_batch` against `latency_budget_ms`.

### GPU inference for training self-play (`device: "cuda"`, ADR-030 step 4)

A batched run may also run its batched forward passes on the GPU, beside the learner:

```json
"generation": { ..., "inference": { "kind": "batched", "max_batch": 4, "device": "cuda" } }
```

The field enters `run_config_hash` (a new run from generation 0) and the pair's `behaviour_policy_id`
(`inference: {kind, max_batch, device}`; the CPU batching above is stated by omission, so its ids are
unchanged; the vectors are pinned in TS and Python). The play workers are started from the unshipped
`ml/gpu-env` Python (CUDA torch; ADR-010 section 5.2: CUDA is never in the shipped closure, and the GPU
worker is never shipped):

```bash
ml/gpu-env/.venv/bin/python -m areneon_ml.loop run --config C --run-dir R --engine-data E --generations N \
    --worker-python .venv/bin/python --inference-worker-python ml/gpu-env/.venv/bin/python
```

`--worker-python` stays the CPU Python: the batch-1 control worker of the divergence measure always runs
there, so for a GPU run `differing` is the GPU worker's share of choice differences against the CPU at
batch 1 (GPU and CPU results are not guaranteed equal), and the record says `device: "cuda"`. The worker
(`--inference-device cuda`) states the device in its handshake, so every batch-1 client (progress evaluation,
head to head, private test, scripted head to head, sealed paths) and every CPU-batching client refuses it,
and it refuses their hellos. It refuses to start without a usable CUDA device (exit 5); it never silently
plays on the CPU.

Fail closed. The worker keeps its networks as loaded (on the CPU) and works on a copy on the GPU. An
allocation failure, while copying the networks (where the CUDA context is created) or in any pass (where
cuBLAS allocates its handle), drops the copy, empties the CUDA cache and answers that pass and the rest of
the session on the CPU path, once per worker. An allocation failure is torch's `OutOfMemoryError` and, by
message, the plain `RuntimeError` that CUDA and cuBLAS raise in the same condition (`CUDA error: out of
memory`, `CUBLAS_STATUS_ALLOC_FAILED`, `Error 2: out of memory` at context creation); every other error,
including any other `RuntimeError`, is loud and ends the worker. What torch raises was checked on the RTX
5070 Ti (torch 2.14.1+cu130, #1502): a tiny `torch.cuda.set_per_process_memory_fraction` makes the caching
allocator raise `torch.cuda.OutOfMemoryError` ("CUDA out of memory. Tried to allocate ...") for a tensor, for
a linear layer's workspace and for a matmul; the context itself cannot be starved of GPU memory without
filling the card, so it was starved of host address space instead (`ulimit -v` 4 to 15 GB): the first CUDA
operation then raises a plain `RuntimeError` ("Unexpected error from cudaGetDeviceCount() ... Error 2: out
of memory"), and `torch.cuda.is_available()` is then false, which is why `empty_cache` is best effort. A
real cuBLAS `ALLOC_FAILED` was not forced (it needs the card full); its text is the one torch documents
and the tests give each form to a stub. The rollback flag
`--inference-cpu` (operational: the stated setting and the policy id are unchanged) starts every play
worker on that path from the start; it needs no `--inference-worker-python`. Each play worker leaves its
counts in a scratch directory of the driver, as a file of its own (`inference-<pid>-<random>.json`: a
reused pid cannot overwrite another worker's), written when its session starts, rewritten at most once a
second while it serves and once more at the end, so a worker that is killed is still counted. A failing
write is reported once on the worker's stderr and never changes its exit code or hides its error. The driver
stores their sum as the optional `inference_device` of `metrics/g<N>.json` (`workers`, `device_batches`,
`cpu_batches`, `allocation_fallbacks`, `forced`; outside every hash); a generation whose workers left no
counts at all is recorded with `workers: 0`, never left without the field. The reader's rules: the config's
device only, at most one fallback per worker, a forced generation has no device pass and no fallback, and
no worker means no counts. The dashboard tabulates every played generation under the divergence with an
"Answered on" column: `GPU`, `GPU (n of m workers fell back to the CPU path)`, `CPU path (every worker fell
back)`, `CPU path (rolled back)`, `no worker reported` or `not recorded`. A rolled-back or fallen-back
generation keeps `device: "cuda"` in its policy id and in the divergence record (the setting is the run's
identity), so the "differing choices" of such a generation measure the CPU batched path against batch 1,
not the GPU worker, and the page says so. A worker uses torch's default CUDA device (`cuda:0`) and no
device is selectable: the play script gives a worker no environment, so `CUDA_VISIBLE_DEVICES` does not
reach it; the setting is for a machine with one card.

Host memory of CUDA workers. A CUDA worker holds the CUDA context and libraries in host RAM as well as GPU
memory, so it is about 3.3 times a CPU worker: a peak resident set (`VmHWM`) of 1,452 to 1,474 MiB (1.44
GiB) for the real network (`config/training/public-gpu16.json`'s model: 256 wide, 6 layers; two seeded
checkpoints of 30 and 32 MB), over seven runs of 15 to 132 queries in batches of 1 to 8, through the worker
CLI with `env -i` and the `ml/gpu-env` Python, against 449 MiB for the CPU worker on the same checkpoints
(the review of #418 measured 1.52 GB against 0.31 GB with a tiny network). A rolled-back worker started
from the same CUDA Python imports CUDA torch without creating a context: 0.79 GiB measured. The GPU side
is about 0.4 GiB per worker (the context and the network copy; a difference of `nvidia-smi` `memory.used`
on a card shared with a learner, so approximate). The memory guard (`loop run` refuses a play phase that
does not fit the memory available, `--no-memory-guard` turns it off) therefore estimates a CUDA worker at
1.6 GB (`DEFAULT_GPU_POLICY_WORKER_BYTES`, the measured peak plus 11 percent) until a generation has
reported a measured peak, and learns only from generations whose workers ran passes on the device: the
peak of a rolled-back or fallen-back generation is a CPU worker's. `--game-processes 6 --policy-workers 2`
is twelve workers, about 23 GB of host RAM against about 5 GB of CPU workers (the guard refuses it on a
23 GB machine). Start with few workers (`--game-processes 2 --policy-workers 1` is 4.4 GB), read
`peak_rss_bytes.policy_worker` and `inference_device` in the first generation's metrics, and raise the
counts from the measurement.

GPU memory. Play and train are separate phases of a generation, so the learner and the workers never run a
pass at the same time; the driver empties the CUDA cache after each train phase, and the learner's weights
stay on the GPU during play. Every GPU worker holds its own CUDA context and network copy, so
`--game-processes` times `--policy-workers` workers share the card: size them by measurement, and an
allocation failure falls back to the CPU rather than failing the generation.

Claims. Those of the CPU batching hold (plan, seeds, teams and policy ids on a rerun; every committed
generation verifies; retraining from a committed stream on the CPU learner reproduces the learner-state
hash), and the same ones do not (byte-identical reruns). The speed gate of ADR-030 step 4 (play time falls
by at least half of the worker wait measured in step 2) is measured on an idle machine and journaled on the
ticket; without the gain the setting is closed as "no gain".

## 12. Evaluating a run whose bulk data was pruned (`--allow-pruned`)

After a run is decided, its bulky files are deleted from the committed generations older than the
newest: `stream.jsonl`, `learner-<g>.safetensors` and everything under `episodes/`, at the
generation root or under `members/<m>/` of a population run. Each generation's manifest still
lists them, so every read-only command that verifies all generations (a head to head's lineage
check, `report`, the previous, anchor and ablation pairs of `progress`) then refuses the run with
`g<N>: its files differ from its manifest`.

`python -m areneon_ml.loop progress ... --allow-pruned` and `python -m areneon_ml.loop report ...
--allow-pruned` accept such a generation: a manifest file may be absent only if it is one of those
bulk files; every file that is present must still hash as committed, and an extra file, a changed
file or any other missing file (records, `train-report.json`, `learner-<g>.json`, `plan.json`,
`generation.json`, the team set, ...) still fails. The generation being evaluated, the other run's
compared generation and each run's newest generation are always verified whole. The flag is
operational (no record or hash changes) and training, resume and `provenance` never use it.

## 13. Native generations: failures and their events

A run whose config declares `generation.backends` plays its generations through the attempt machine (ADR-032). A generation that does not commit (attempts exhausted, a failed discard, a canary halt) still leaves the events it wrote (ledger revocations, taints, a mode change to Showdown): the play script writes them to its `--native-summary` file (`aborted: true`, atomically: temporary file, fsync, rename) before it exits non-zero, and the driver appends them to the run log under the run lock. A resume appends any that a crash kept out of the log (`recover_aborted`); a summary file it cannot read is refused and left in place, never deleted. If the Node process dies before it writes the summary, the events are lost and a retry replays the same plan. `--journaled-heads FILE` (a JSON list of `{seq, hash}` chain heads the owner journaled outside the run) is required once the run log holds an owner `clear`, and is refused for a run that declares no backend.

**A damage row that differs from Showdown's.** Each native generation computes the damage rows of a sample of its games again on Showdown. If one differs, the attempt is thrown away and the run plays on Showdown, which is much slower, until the owner decides. Every earlier generation that played natively is marked as well.

- The watchdog prints a `WARNING` with the generation, the time, the reason and the marked generations. The run report has the same sentence at the top.
- A pair that learned from a marked generation can't be adopted: `python -m areneon_ml.loop adoptable --run-dir RUN --generation N` refuses it. `loop provenance` refuses the run as well, unless you ask for an export that is marked as no evidence for adoption (`--not-for-adoption` or `--mark-refused`). Pulling the run from the archive works, warns, and marks its export in the same way.
- **Known limit:** the mark is an event in `backend-events.jsonl`, and the halted generation keeps a copy once it has committed. If somebody deletes the log after the halt and before that commit, the mark can be lost. Only a log head that was written down outside the run (`event_log_head`, `--journaled-heads`) shows that events are missing.
- Only the owner may lift the mark, with a `clear` event after the cause is known. **No command writes that event yet**, so today a mark stays: `switch-backend` changes only where the run plays.

### Running a native run (the owner's M-A command)

A run that declares `generation.backends` plays each generation in one game process: leave `--game-processes` at 1 (the loop refuses any other number).

The native backend plays training generations only (ADR-031); evaluation, progress and search never reach it. A run needs the built module, the real full-tier root ledger the repository's routing form names, and a config whose `generation.backends` names that ledger (`backend_format`, `backend_commit`, `admission_hash`, `routing_format` 2, `tier` `full`); `backend_format` and `backend_commit` are the ledger header's `backend` fields, `admission_hash` is the ledger's computed hash (the header has none):

```json
"generation": { "backends": [ { "kind": "battle-native", "backend_format": "<ledger backend_format>", "backend_commit": "4524805dcad89d6826b76458550b132f6c7f9196",
  "admission_hash": "<admissionHash(ledger)>", "routing_format": 2, "tier": "full" } ] }
```

A second entry may name the native mechanics probe and its ledger: `{ "kind": "probe-native", "backend_format": …, "backend_commit": …, "admission_hash": … }`, after the battle entry and only for a config with the `candidate_features` encoder option. The probe answers the queries its ledger admits; every other query goes to Showdown. The ledger must be a committed file under `config/backends` and of the same engine commit as the run's battle ledger, or the run is refused at the start.

```bash
scripts/fetch-native-module.sh <monorepo commit>            # .tmp/ninjask: python/, data/ (CPython 3.12 or newer)
node packages/team-dataset/scripts/native-campaign-ledger-asset.ts fetch \
  --form config/backends/gen9championsvgc2026regmd.native-battle.routing.a2eddd7d-aec85fc1-44ad8558bd3a.jsonl --out .tmp/native-ledger.jsonl
ARENEON_NINJASK_PYTHON=/path/to/python3.12 \
ARENEON_NINJASK_DATA=$PWD/.tmp/ninjask/data ARENEON_NINJASK_PYTHONPATH=$PWD/.tmp/ninjask/python \
  .venv/bin/python -m areneon_ml.loop run --config CONFIG.json --run-dir RUN --engine-data fixtures/showdown/gen9championsvgc2026regmc/engine-data.json \
  --generations N --backend-ledger .tmp/native-ledger.jsonl --unaudited-experiment \
  --worker-python .venv/bin/python --node node   # the flags the end-to-end test passes
```

This command is for an experiment. It plays without `--native-wave`, so no tensor audit compares what the policy saw in its native games with the reference encoder, and no pair of the run may be adopted; without `--unaudited-experiment` the loop refuses it. A training run plays with `--native-wave` ("Native games on one inference service"), which audits every generation. A run that reads `candidate_features` cannot use it, because no wave host builds them: leave the option out, or play the run on Showdown.

Trust model of `fetch-native-module.sh`: it accepts the artifact of a `workflow_dispatch` run of any branch whose head SHA equals the requested commit, so for a commit that is not on main, that commit's own `native-module.yml` built the module (its code ran in CI and produced what lands in `.tmp/ninjask` and `.tmp/loop-py`). Fetch only commits you trust: your own reviewed branches or main. The script warns on stderr when the commit is not an ancestor of `origin/main`. An older commit whose workflow predates the input-less `native-module.yml` cannot be built this way. The installer sets mode 0755 on `ninjask-probe` and on `areneon-wave-worker` (the artifact zip drops mode bits).

Each generation plays the games its routing admits on the native engine and the rest on Showdown under the routed id, shadow-checks a weighted sample against the pinned engine, and commits only an attempt whose shadow is clean (a difference revokes the entities involved, taints earlier generations that held them, and re-runs the generation as the next attempt). `RUN/backend-events.jsonl` is the hash-chained log of those events; `RUN/native/g<N>.json` holds each generation's summary (attempts, what each shadow saw, tensor audit, the ledger delta); the ledger in force is kept as a delta from the root ledger in each generation (`native-ledger-delta.json`) and in `RUN/native/ledger-delta.json` for a generation that did not commit, which is what a resume rebuilds the standing from.

The end-to-end test is `packages/team-dataset/test/native-loop.python.test.ts` (skipped without the module, the ledger at `.tmp/native-ledger.jsonl` or `ARENEON_NATIVE_LEDGER`, and the Python environment; required under `ARENEON_REQUIRE_NINJASK=1`; about 10 minutes).

### Measuring the native play phase against Showdown (M-A, #1539)

`throughput-bench.ts run --arm ma` measures decisions per host-core-hour of ONE generation's play phase two ways on the same plan and pool: the native loop path exactly as the run above plays it (the `native-loop` arm: `play-generation.ts --native-state`, judge pending on the native engine, the full-tier ledger's routing with the routed games played on Showdown under the routed id, the shadow sample of `max(5%, 64)` replayed on Showdown with forced draws, a clean first attempt required) and the Showdown loop path (the `showdown` arm: the same script without `--native-state`), each with the CPU policy worker on both seats and features off. Load and learner phases are not part of either arm. The harness counts the CPU of EVERY process and thread of an arm's tree: game process (native play, routed games, shadow replays), the native engine's server and its threads, the policy workers.

What to prepare (owner, once): the checkout set up (`make setup`, so `.venv` and `vendor/pokemon-showdown/dist` exist; a git worktree needs the submodule or a symlink to a built one), the built module and the ledger as in the section above (`native-campaign-ledger-asset.ts fetch` prints the ledger's `admission_hash` and `scripts/fetch-native-module.sh` needs `gh` logged in and `jq`; the `backend_format` and `backend_commit` are in the first ledger line's `header.backend`); a run config like the native run's (`team_dataset`, `generation.backends`, `generation.games` of at least 2,000, no `candidate_features` or `opponent_sheet` in `model.encoder.options`, no `generation.inference`; both arms read this one file, so their `run_config_hash` and plan are equal) (build it from `config/training/public-gpu16.json`: a fresh `seeds.run_key`, `learner.device` `cpu`, `team_dataset.path` of the dataset and its `dataset_hash` from `node packages/team-dataset/scripts/dataset-hash.ts --dir DATASET --format gen9championsvgc2026regmc`, `generation.games` and `baseline_games`, and the `backends` entry above) and a run directory holding the generation-0 checkpoints (about 15 s; the ledger flag is required, the `ARENEON_NINJASK_*` variables are not for `--generations 0`):

```bash
.venv/bin/python -m areneon_ml.loop run --config CONFIG.json --run-dir RUN --engine-data fixtures/showdown/gen9championsvgc2026regmc/engine-data.json \
  --generations 0 --backend-ledger .tmp/native-ledger.jsonl --node node --worker-python .venv/bin/python   # prints {"checkpoints": {"battle": B, "preview": P, ...}}
```

The pool decides the routed share: a ledger admits only the entities its pool reached. The committed full-tier ledger 65aa6f09 (fork be0cc045) was built on `train-v1` (200,000 battles with the learned pair; `docs/architecture/native-battle.md`, "The train-v1 campaign"), so the M-A runs on `train-v1`. The earlier full-tier ledger 6a82a1ca was built on `fixtures-v1` (110 teams): under `routing_format` 2 a 2,048-game plan on `fixtures-v1` played about 89% natively, but the same plan on `train-v1` (19,565 teams, 239 entities not admitted, 13.8% of its teams fully admitted) about 1.5% (30 of 2,048). A campaign report's 1,000,000 ppm under format 2 is measured on the pool the ledger was built from, so it says nothing about another pool. Check the share before a window without playing: `fixtures`-style offline routing is `routePlan` over `planGeneration` and the pool's teams.

The window (idle machine, GPU idle, load average at most 1.0, no other run; `--mode idle` refuses to start otherwise, exit 3):

```bash
node packages/team-dataset/scripts/throughput-bench.ts guard
node packages/team-dataset/scripts/throughput-bench.ts run --arm ma --out .tmp/ma/out --run-id ma --repeats 3 --wait-idle-minutes 10 \
  --config CONFIG.json --run-dir RUN --preview P --battle B --engine-data fixtures/showdown/gen9championsvgc2026regmc/engine-data.json \
  --worker-python .venv/bin/python --ids-python .venv/bin/python --backend-ledger .tmp/native-ledger.jsonl \
  --ninjask-python /path/to/python3.12 --ninjask-data $PWD/.tmp/ninjask/data --ninjask-pythonpath $PWD/.tmp/ninjask/python \
  --native-threads 1 --policy-workers 1
node packages/team-dataset/scripts/throughput-bench.ts ratios .tmp/ma/out/ma-sd-r* .tmp/ma/out/ma-nat-r*
```

Rounds interleave and the order alternates (`ma-sd-r1`, `ma-nat-r1`, then `ma-nat-r2`, `ma-sd-r2`, ...). The native arm is one game process by construction, so `--arm ma` refuses any `--game-processes` other than 1, and `ratios` flags arms that differ in policy workers or game processes. Differences from the driver's own play call that remain: the harness passes `--profile` and optional `--node-heap-mb`, but not `--max-concurrent-starts`, `--batch-seam` or the memory guard (play-generation.ts defaults apply). The play writes only into its `--out` directory (removed after the record unless `--keep-arm-output`); the run directory is read only (checkpoints, run log), so it is not changed by a measurement. The generation-0 `run` command prints one JSON line whose `checkpoints` hold the ids P (`preview`) and B (`battle`); they are also the file names under `RUN/checkpoints/`. Scale the native threads and writers with separate invocations into the same `--out` under other `--run-id`s (`--arm native-loop`, one invocation per `--native-threads` value 1, 2, 4, 6, 8; `--native-writers N`) and pass `ratios` the Showdown runs plus ONE thread setting at a time, since it takes medians over all the records it is given; `--arm native-loop` alone measures the native arm without the Showdown one. Per-GPU-hour does not apply (no GPU). `--mode non-idle --nice 19` is the labelled way to try it beside other work, never a gate value.

A smoke run first (a few minutes, beside other work): the same commands with `generation.games` 24 and two baseline games of 4, `--repeats 1 --mode non-idle --nice 19` (`non-idle` is the labelled way to run beside other work). Measured on a smoke (32 games per arm, 1 game process, 1 policy worker): about 50 s wall and 55 s host CPU per arm, about 1.6 s of wall per game, both arms VALID, 0 shadow divergences, effective ratio 0.85x. In that smoke 93.75% of the plan's games were routed to Showdown (2 of 32 played natively, on `train-v1`): see the pool-coverage note above for why the pool decides the routed share, and read it first. A full run of 2,000 games and 3 interleaved repeats at that rate is 6 arms of about 55 minutes, about 5.5 hours, in `--mode idle`.

Each arm leaves its harness `record.json` and a `loop-play.json` beside it (the engine and the decisions of every planned game, and the native arm's routing, shadow and attempt counts). A run is void, with the reason in the arm's report error, when the native generation needed a second attempt or its shadow check saw a difference (the divergence voids the run, ADR-028), as for any broken idle condition. `ratios` prints:

- the **effective ratio**: native over Showdown decisions per host-core-hour on the full plan, routed games and shadow replays included (measured on both sides);
- the **same-admitted-pool ratio**: only the games the native arm played natively against the same decisions on Showdown. The effective ratio is the ONLY measured number; this one is an ATTRIBUTED, upward-biased estimate. The harness measures a process tree, not a game: routed decisions are priced at the Showdown arm's full CPU per decision, shadow-replay decisions at its CPU per decision without the policy-worker role (a replay asks no policy), and the remaining native-arm CPU is taken as the native games'. The number of shadow decisions is estimated (shadow games times the native games' mean length; `loop-play.json` does not name the shadowed games). It assumes Showdown costs the same per decision wherever it runs and is stated as such with the figure. A run whose `loop-play.json` decisions (routed-id Episodes included) differ from the training set's is void;
- the routed share (ppm of the plan's games) and the shadow games and divergences per run.

Native start-up and tear-down are inside both figures (a plan of 2,000 games is long enough). The `command` arm (`engine-arm.ts`, judge none, no routing) stays the "engine swap only" figure and is unchanged.

#### The M-A result (window of 2026-12-09)

**The run:**
- `--mode idle`, 3 interleaved repeats, 2,128 games and 79,317 decisions per arm.
- `train-v1`, full-tier ledger 65aa6f09 (fork be0cc045), one game process and one CPU policy worker per arm.
- All 6 runs were valid. Every native game was played natively (0 ppm routed to Showdown). Each native run had 107 shadow replays with 0 divergences.

| arm | decisions per host-core-hour, median (range) |
|---|---|
| `native-loop` | 177,031 (176,626 to 177,457) |
| `showdown` | 179,641 (178,842 to 181,528) |

The effective ratio is 0.98x as `ratios` gives it (the ratio of the two medians is 0.99x; the attributed same-pool estimate is 0.99x). **On this path the native engine gives no speed-up.** The engine is not where the time goes. In native run 1 the whole process tree used 1,613 s of CPU:

| role | CPU | share | per decision |
|---|---|---|---|
| policy worker (Python reducer, encoder, CPU forward) | 1,273 s | 79% | 16.1 ms |
| game process (Node) | 306 s | 19% | 3.9 ms |
| native engine server | 33 s | 2% | 0.4 ms |

The Showdown arm's policy worker (1,282 s) and game process (307 s) cost the same. The engine is 2% of the tree's CPU, so by Amdahl's law removing it entirely would gain at most about 1.02x; even removing the whole Node game process (19%) would cap the gain at about 1.2x.

**A short profile of the native arm** (208 games, 7,426 decisions):
- **Torch forward: 6.4 ms per decision.** It is compute-bound on one CPU thread; batches of 1 to 32 cost 6.4 to 7.5 ms per query, so batching on the CPU gains nothing.
- **Reducer and encoder: about 3 ms.**
- **IPC and serialization: about 3.3 ms.** Every query re-sends, re-validates and re-reduces the whole channel.
- **Node, per decision: about 3.2 ms.** Hashing and canonical JSON are the largest part. The 3.9 ms in the table above also holds fixed costs: about 29 s of pool load and 22 s of shadow replay over the run.

**What follows:**
- The Rust reducer and encoder alone give about 1.15x.
- An incremental worker feed raises that to about 1.45x.
- Only GPU-batched inference over many concurrent games removes the forward.

The earlier "engine swap only" figure of the `command` arm (7.87x per host-core-hour, judge none, no policy worker) measures the engine alone; this window measures the whole loop, where the engine is 2% of the cost. So the throughput claim is measured on the Rust loop with GPU-batched policy (M-C), not on this TS host path. Raw numbers, commands and machine state are on Redmine #1539.

### Measuring native play with native probe routing (M-B, #1539)

`throughput-bench.ts run --arm mb` is the M-A window (`--arm ma`) with one change in the native arm: the policy's candidate-feature queries are answered by the native probe through the ledger router (`--native-probe-ledger`, `docs/architecture/native-probe.md`, "Wired into native play"). Everything else is `ma`'s: the Showdown arm is interleaved on the same config, plan and pool, one game process, the harness counts the CPU of the whole tree (now including the `ninjask-probe` child), a run is void on a second attempt or a shadow difference. Arm ids: `showdown` and `native-loop-probe`; run ids `mb-sd-rN` and `mb-nat-rN`.

What differs from the M-A preparation:

- The run config names a candidate feature set (`model.encoder.options.candidate_features`, e.g. `{"feature_set": "probe-outcome/1"}`; copy the config the M-B run trains with). `--arm mb` refuses a config without one, and the policy id and checkpoints must be those of that config (the id carries the features; run `-m areneon_ml.loop run ... --generations 0` with this config for the checkpoints P and B). The Showdown arm of the same run reads the same file and computes the features with the pinned probe, inline.
- `ARENEON_NINJASK_PROBE` (or `--ninjask-probe`) is the built `ninjask-probe` of the module root `.tmp/ninjask` (`target/release/ninjask-probe`), whose `build.json` must name the clean pinned fork commit; `--ninjask-data` is the data directory (it holds `format/<format_id>.json`). Both are held before anything starts.
- `--native-probe-ledger` is the probe admission ledger (`config/backends/gen9championsvgc2026regmd.native-probe.admission.a2eddd7d-aec85fc1.jsonl`); `--native-probe-admission-hash HEX64` is optional (pin the ledger).

The window (same machine conditions as M-A):

```bash
node packages/team-dataset/scripts/throughput-bench.ts guard
node packages/team-dataset/scripts/throughput-bench.ts run --arm mb --out .tmp/mb/out --run-id mb --repeats 3 --wait-idle-minutes 10 \
  --config CONFIG_FEATURES.json --run-dir RUN_FEATURES --preview P --battle B --engine-data fixtures/showdown/gen9championsvgc2026regmc/engine-data.json \
  --worker-python .venv/bin/python --ids-python .venv/bin/python --backend-ledger .tmp/native-ledger.jsonl \
  --ninjask-python /path/to/python3.12 --ninjask-data $PWD/.tmp/ninjask/data --ninjask-pythonpath $PWD/.tmp/ninjask/python \
  --ninjask-probe $PWD/.tmp/ninjask/target/release/ninjask-probe \
  --native-probe-ledger config/backends/gen9championsvgc2026regmd.native-probe.admission.a2eddd7d-aec85fc1.jsonl \
  --native-threads 1 --policy-workers 1
node packages/team-dataset/scripts/throughput-bench.ts ratios .tmp/mb/out/mb-sd-r* .tmp/mb/out/mb-nat-r*
node packages/team-dataset/scripts/throughput-bench.ts summarise .tmp/mb/out .tmp/ma/out
```

Like with like against M-A: the M-A window ran with features off, so its numbers are not the control for M-B (the policy, its id and the work per decision differ). The control is the Showdown arm of the `mb` run itself (same config with features on) and, for the router's own effect, `--arm ma` run on `CONFIG_FEATURES.json` and its checkpoints (native play with the pinned probe inline, no router): the `ma` run needs the features config and no other change, and `ma`'s `ratios` then compares the same work. `summarise` over both output directories lists `native-loop-probe` beside `native-loop` and `showdown` (it flags runs of one arm that differ in plan, config, code or mode as not comparable). A smoke run (`--repeats 1 --mode non-idle --nice 19`, `generation.games` 24, baseline games 4) needs the same: a features config, the ledger, the probe binary with its `build.json`, and a ledger that admits entities of the pool (otherwise `native probe:` shows `native` 0 and the arm measures the pinned probe). Each native run leaves `native-probe.json` beside `record.json` and the "Native probe share" table in `summarise` (native share = `native / distinct` in ppm, with the queries, ledger-routed and abstained counts and the probe's restarts); a run whose play wrote no `native probe:` line is void.

### Measuring the native wave play (M-C) and profiling the phase split (#1539)

`throughput-bench.ts run --arm mc` measures the native wave play (the M-C arm: native engine, native probes, native reducer and encoder, GPU-batched policy) against the Showdown baseline at 4 and 6 game processes, and sweeps the native threads. The wave launcher is `packages/team-dataset/scripts/native-wave-arm.ts` (`src/throughput/wave-launcher.ts`): it prepares the standing (`prepareStanding`), runs `play-generation.ts --native-state --native-wave --native-threads N --native-summary --profile` with the wave host command (`--wave-host-command`, else `ARENEON_WAVE_HOST_COMMAND`, a JSON list; a missing or malformed one is a usage error), and writes the ArmReport from the run record, the play's stdout and the native summary's `wave.stages` (nanoseconds to whole milliseconds, rounded half up; `probes` is 0). The summary's `routing` block (diagnostic, outside every hash and record) says why the generation's Showdown games were routed there: `reasons` and `details` (reason, the first unadmitted entity or the foreign actor id, games), whose counts add up to the record's `routed_games`. A play that exits non-zero, leaves no summary, no wave block or no stages, does not commit its first attempt or shows a shadow difference leaves no report, and the harness voids the run. The standing (and the policy ids, when `--policy-id` and `--encoder-version` are not given) is a process whose CPU the arm's tree would count and which scales with the thread count: make it before the harness starts the arm with `native-wave-arm.ts --prepare-only` (same flags, once per thread count), then run the arm with `--standing PATH` (the `native-state.json` in the work directory) and the two ids, so no setup process is in the measured tree. The work directory's play output is cleared before each run, and the launcher cross-checks the Episodes' decisions against the play's training set (the arm is the M-C arm of one game process; `--game-processes` of the harness is the Showdown baseline's). The host process `areneon_ml.native_play` is the role `wave_host`.

The launcher is the command after `--`. The harness puts the thread count where `{threads}` stands in its arguments, the report path where `{report}` stands, and the run's id where `{run}` stands (a work directory named with it keeps each repeat's `native-summary.json`; with `--standing` pointing at the prepared `.tmp/mc/work/{threads}`, the standing is shared and read-only), and gives the process `RAYON_NUM_THREADS` (and `ARENEON_NATIVE_THREADS`, for the launcher's own use). Its report names its stages (`ArmReport.stages`, process-milliseconds summed over its processes, sorted by name) `engine`, `probes`, `reducer_encoder`, `policy` and `sampler`; a stage under another name is listed as unmapped and counts as `other`. The record is written under the harness's arm identity `native-wave` with the parameter `native_threads`, whatever the launcher's own report names itself.

The window (idle machine, the same conditions as M-A, GPU idle apart from the arm):

```bash
node packages/team-dataset/scripts/throughput-bench.ts guard
node packages/team-dataset/scripts/throughput-bench.ts run --arm mc --out .tmp/mc/out --run-id mc --repeats 3 --wait-idle-minutes 10 --gpu \
  --native-threads 1,2,3,4,5,6,7,8 --game-processes 4,6 \
  --config CONFIG.json --run-dir RUN --preview P --battle B --engine-data fixtures/showdown/gen9championsvgc2026regmc/engine-data.json \
  --worker-python .venv/bin/python --ids-python .venv/bin/python \
  -- node packages/team-dataset/scripts/native-wave-arm.ts --native-wave --native-threads {threads} --arm-report {report} --work-dir .tmp/mc/work/{threads} \
  --config CONFIG.json --run-dir RUN --preview P --battle B --engine-data ENGINE_DATA --worker-python .venv/bin/python --ids-python .venv/bin/python --backend-ledger LEDGER \
  --wave-host-command '["python","-m","areneon_ml.native_play"]' --gpu
node packages/team-dataset/scripts/throughput-bench.ts summarise .tmp/mc/out
node packages/team-dataset/scripts/throughput-bench.ts profile .tmp/mc/out
```

- Run ids are `mc-gp4-rN`, `mc-gp6-rN` (the Showdown baseline) and `mc-t1-rN` to `mc-t8-rN` (the sweep). Round r runs the baseline, then the sweep; round r + 1 the sweep, then the baseline, so a drift of the machine favours neither side. `--native-threads` is a list (default 1 to 8); `--game-processes` defaults to `4,6`. `--no-baseline` runs the sweep alone (then `--pool-id` is required, and `--pool-hash` as for `--arm command`).
- CPU accounting is the harness's, for every arm: the user plus system CPU of every process and every thread of the arm's tree from launch to exit. The thread that issues the GPU work is a thread of the wave host, so its CPU is in the host's figure; the roles `wave_host`, `native_server` and `policy_worker` name the processes. Nothing outside the tree (a daemon the launcher detaches) is counted, and the run is void when a process is left behind.
- `--gpu` marks the arm as using the GPU (per-GPU-hour rate and the card's utilisation are then in the record).
- `run --mode non-idle` is the labelled way to try the arm beside other work, never a gate value.

The phase split per decision (`profile`, or `run --profile`, which defaults to `--mode non-idle` and prints the split after the runs) is microseconds of host CPU per decision, per arm (the median over its valid runs), in five phases: engine, probes, reducer and encoder, policy, sampler. For the Showdown and the native loop arms the stages are those of `play-generation.ts --profile`: `engine_step` and `legal_mask` are the engine, `features` the probes, `observation` and `policy_encode` the reducer and encoder, `policy_forward` the policy; those arms report no sampler (`n/a`). `other` is the host CPU no stage names (start-up, IPC, writers, shadow replays), so per run the phases and `other` add up to `total` (unless the stages overcount; `other` is then 0), and the printed medians are medians per column. A second table gives the CPU per decision by role.

Profiling the CURRENT native loop arm right after M-B, beside other work (a few hundred games, one repeat):

```bash
node packages/team-dataset/scripts/throughput-bench.ts run --arm mb --profile --nice 19 --out .tmp/profile/out --run-id prof \
  ...the --arm mb flags of the section above...
node packages/team-dataset/scripts/throughput-bench.ts profile .tmp/profile/out
```

`--profile` works with every `run` arm (`showdown`, `native-loop`, `ma`, `mb`, `mc`, `command`); `profile` reads any directory of records. Both label a non-idle result NON-IDLE: relative figures only.

To profile the native arm, or A/B test a change to it, on a rented Colab machine instead of the idle one, see `docs/colab-native-profile.md`. To measure the native arm against the Showdown arm there, see `docs/colab-speed-test.md`. To compare two learning-rate settings there, see `docs/colab-learning-rate-pilot.md`.

#### The M-C measurement window (runbook, #1539, #1538)

The window measures the native wave play against the Showdown baseline on one idle machine, then judges the ratio against the ADR-031 floor. Run it from the main checkout on `main` (fast-forwarded), as the owner: it needs the owner's machine (the native module, the wave host's Python extension, the GPU) and the owner's go. Every step below is a command; the two gates are scripts that read and refuse, never fix (`packages/team-dataset/scripts/mc-window.ts`, `src/throughput/mc-window.ts`, the window's reviewed data in `config/throughput/mc-window.json`).

**Owner decisions encoded here (2026-12-12, #1539):**
- **Baseline.** The go/no-go baseline is features off on Showdown, the same policy as today's loop, compared like for like (the `showdown` arm of `--arm mc`, same config, plan and pool). The speed-up is decisions per host-core-hour (the gate) with the decisions per GPU-allocated-hour the ArmReport defines reported beside it; there is no per-GPU-hour figure for the CPU baseline.
- **Damage-aware.** The first window includes the damage-aware seat, so the native damage-aware seat (MC-DA, PR #665) must be admitted first: a 200,000-decision admission (`native-seat-admission.yml`, 16 shards of 12,750) at the new pin, after the new native probe ledger. The workflow takes no ref input: it runs the commit it is dispatched on, so push the commit as a branch (or tag) and run `gh workflow run native-seat-admission.yml --ref <branch or tag>` (the workflow file and the code are both that ref's; `native-campaign.yml` and `dataset-rebind.yml` work the same way, and only people who can push can dispatch them). The preconditions refuse to start without that admission record.
- **Audit mode (2026-12-14, #1685).** The window counts the native audit in the steady-state sampled mode (ADR-032 section 5.4), not the full first-generation one. The plan carries it: `audit_mode` in `config/throughput/mc-window.json` (`sampled:13`, every 13th game of the plan, about 7.7%, a margin over the 5% floor; a prime stride, so it shares no factor with the plan's two-seat alternation; the window plan is format `mc-window/3`). The shell exports the same value in `ARENEON_NATIVE_AUDIT` (`full`, `sampled:<stride>`; `off` is refused; unset means `full`, which the gate refuses against a sampled plan). The wave launcher writes `audit_stride` (0 is full), `audit_checked` and `audit_ms` from the play's tensor audit into every native run's ArmReport; `verdict` voids a window whose runs audited in another mode than the plan's, audited nothing, or (sampled) checked fewer than max(5%, 1,024) of the audit-eligible decisions (native games, audited seats; the ADR-032 section 5.4 floor, `audit_min_share_permille` and `audit_min_decisions` in the plan). Full audit stays for admission and correctness runs: set `audit_mode` to `full` in a reviewed plan edit (a new plan hash) and export `ARENEON_NATIVE_AUDIT=full`; its time (`audit_ms`, where the runs carry it) is reported apart from the gate. A change of the plan, the audit mode included, is a new plan hash (printed by `preconditions` and `verdict`; journal it). The floor is over the decisions the audit could check (`audit_eligible`: the native games' decisions of the audited seats, read from the Episodes by the audit's own seat filter), not the games routed to Showdown. The stride is trusted from `ARENEON_NATIVE_AUDIT`, which the launcher passes to the play and records; the gate checks the shell's value and the verdict the recorded one, but no record proves the play read it. The plan hash identifies the plan at verdict time (printed by `verdict`); the runs do not carry it. The sampling is every 13th game by plan index (`index % stride`); the plan orders the self-play games, then each baseline's block, alternates the policy's seat with the game's parity in baseline games, and draws teams from a hash, so a prime stride shares no factor with the seat alternation.
- **Shadow.** By native re-simulation (the accepted ADR-032 erratum, "L5a-4" in `docs/architecture/native-loop.md`): the replay compares both seats' channels and request hashes, so a divergence visible in neither seat's channel is not seen by it.
- **Plan format `mc-window/4` (cold and warm generations).** The generation plan is `config/throughput/mc-window-generations.json` (`mc-window/4`; `config/throughput/mc-window.json` stays `mc-window/3`, which still parses and is judged as before). A native run is one cold generation and six warm ones (`generations`), each with at least `min_native_games_per_generation` (1,280) natively played games; the native threads are swept over two points, the Showdown baseline over game processes 4 and 6, `repeats` (3, odd, so every setting has a median run) runs each, and a setting with more runs than `repeats` voids the window. `min_games` and `min_decisions` bind the total of a run's warm generations. Every generation's battle shadow checks at least max(`shadow_min_share_permille` of its native games, `shadow_min_games`) games with no difference (the share is at most 1000), and its audit is sampled. A run is void when any of these fails or when its report cannot be true (more native games than games, more shadow games than native games, more audited than eligible decisions, or any native, shadow or audit count on a Showdown run). `seat_shadow` sets the seat shadow explicitly (`rate_ppm`, `seed`), `restart_hours` is how often a long run restarts its loop, `shared_improvements` names what both arms share, and `planned_run_generations` is the real run's length. The generation report holds only the counts and times of each generation: the Rust workers (`native_workers`), the seat shadow and the threads and processes used are not in it. They are checked against the plan by the launcher and the preconditions, not by the verdict.
  The verdict (`evaluateGenerationWindow`, over the per-generation reports of every run, the same for the runs in any order) chooses each arm's best setting once, by the median warm rate over its repeats, and uses those two settings for every ratio and for K1. It prints four native-over-Showdown ratios in decisions per host-core-hour: the warm generations, all generations, the amortised ratio and the cold generation alone. The amortised ratio is given at one window's own generations (cold plus warm), at each length in `amortised_generations` and at `planned_run_generations` (per-generation CPU is the cold CPU, the warm CPU per generation for the rest and one cold fixed CPU per restart, over the generations). The cold fixed CPU is the cold generation's CPU less the median warm CPU per game (over the warm generations, exact fractions, the mean of the middle two for an even count) times the cold games, the cold fixed wall time likewise (rounded up to a whole ms); native runs are held to `cold_fixed_cpu_ms_max` and `cold_fixed_wall_ms_max`, which bound the cold fixed wall, not the cold generation's whole wall time. K1 passes when the warm ratio is at or above the floor, the amortised ratio at `planned_run_generations` is at or above `amortised_floor_permille` (9.5x) and both ceilings hold. Every floor and ceiling is decided on exact decisions and CPU ms by whole-number cross-multiplication (the median is the middle run of an odd count); the printed ratios and rates are floored for display only. The launcher plays the runs and `verdict` reads them (below).

  **Running a window of generations (`mc-window/4`).** One run is one `mc-generations.ts` call (arm, setting, repeat); it starts ONE `play-generation.ts --session` process, detached (its own process group and session), sends it one request per generation (the first is the cold one; 7 in all), alternating two checkpoints (A on odd requests, B on even ones), and writes one JSON record. The window's generations are numbered after the run directory's last committed generation (`generations/gNNNNNN`), so the play takes each as the next one. The native arm gets the native flags, the plan's `native_workers` Rust workers and the setting as its thread count; the Showdown arm gets the setting as its game processes. The audit mode is the plan's (`ARENEON_NATIVE_AUDIT` is set for the session from it), and the seat shadow is the damage-aware configuration's: that file (named by `--damage-aware-config` in the service or wave host command) must set `shadow_rate_ppm` to the plan's rate and `shadow_seed` to the plan's seed as a string of lower-case hexadecimal digits (the seat reads the seed as a string and refuses a number: the plan's seed 1 is `"1"`). The service command must not name a checkpoint (`--preview`, `--battle`): each request names its own pair. It must carry `--slots` with the plan's `service_slots` (512): the preconditions and the launcher refuse a command with another count or none, because the worker's own default is 64. The two checkpoints are generations `GEN_A` and `GEN_B` of the run directory (`generations/gNNNNNN/records/{preview,battle}.json`): lineage checkpoints of one run, stored, not the same pair, and made under the `--config` given (their `run_config_hash` is the SHA-256 of that file's JCS bytes). A generation is the config's `generation.games`, which must be at least `min_native_games_per_generation`.

```bash
node packages/team-dataset/scripts/mc-generations.ts --arm native-wave --setting 4 --run-id mc-t4-r1 --out .tmp/mc/out --work-dir .tmp/mc/work/t4-r1 \
  --config .tmp/mc/config.json --run-dir .tmp/mc/run --engine-data $ED --worker-python .venv/bin/python --ids-python .venv/bin/python \
  --backend-ledger .tmp/native-ledger.jsonl --checkpoint-a <GEN_A> --checkpoint-b <GEN_B>        # exit 0: record written; 1: the run is void; 2: usage or a rule refused
node packages/team-dataset/scripts/mc-generations.ts --arm showdown --setting 6 --run-id mc-gp6-r1 ...                 # the same flags, the baseline arm
node packages/team-dataset/scripts/mc-generations.ts --arm native-wave --setting 4 --run-id cost-t4 --full-audit-cost ...   # a separate run: full audit, the plan's full_audit_cost_generations
```

  Each generation's CPU is read from the live process tree: the session and every member of its session or descendant of it (service, Rust workers, policy workers, shards; utime, stime and the reaped children's cutime and cstime), taken when the tree holds still (three readings agree on its members, each by pid, start time and parent; a tree that never holds still voids the run). The boundaries are contiguous: the reading and clock at the end of a generation (just after its `generation_end`) are the start of the next, so work the session does after `generation_end` of one generation lands in the next. The cold generation counts from the session's start. A native generation also pays what the real loop pays before each play: its standing, built as the driver builds it: one `native_standing --serve` process for the whole run reads and checks the root ledger once (in the cold generation) and builds only the per-generation parts for each generation; its CPU (read from its process entry, start included in the cold generation) and time are inside the generation, and it is ended before the reaped total is read. The Showdown arm's real loop builds nothing per generation outside the play, so it pays nothing more; the two policy-id lookups (one process per checkpoint, before the session starts, the same for both arms) are the only work not counted, because the real loop computes them in-process. Games, native games, decisions, shadow games and differences (any difference, reference error, count mismatch, missing seat report or shadow check that sampled no game counts as a difference) and the audit come from the generation's own files; a count that is missing or not a whole number voids the run. The session's end after the last boundary is the run's `teardown` (`cpu_ms`, `wall_ms`), reported in the record and never part of a generation or a gate. The generations' CPU and the teardown must agree with the CPU the launcher reaped for the whole run within the plan's tolerance (`cpu_tolerance_permille` of it, or `cpu_tolerance_floor_ms`, whichever is larger); otherwise the run is void. A run is also void when the session dies or ends a generation with a non-zero code, a generation cannot be read or prepared, a generation takes longer than the plan's `generation_timeout_minutes`, the tree's CPU goes down, or a process of the session is left behind at its exit. A void run ends the whole session (its group and every other process of its session) before the launcher returns. The record is `OUT/<run id>/generation-run.json` (the shape `verdict` reads, with `teardown`), or `generation-void.json` with the reason; the cost run's is `generation-cost-run.json`. `preconditions` with an `mc-window/4` plan also takes `--run-dir`, `--checkpoint-a` and `--checkpoint-b` and checks the rules above; the launcher refuses to start on the same rules. The plan's tolerance, cost-run length and timeout are fields of `config/throughput/mc-window-generations.json` (a new plan hash).

  `mc-window.ts verdict OUT` with an `mc-window/4` plan reads those records: a void record makes the window void (exit 3, the reasons listed), otherwise it prints the generation verdict and, apart and unjudged, the full-audit cost run.
- **Floor.** `10x` decisions per host-core-hour over the baseline is the M-C floor and `20x` the target (ADR-031, restated in ADR-032 section 8, K1 and gate G-e: "M-C floor 10x, target 20x"; below the floor after two optimisation rounds is kill criterion K1). The number is data in `config/throughput/mc-window.json` (`floor_permille` 10,000).

**Proposed for the owner to confirm (not in the ADRs or the harness docs as a value; this is the `mc-window/3` plan, the `mc-window/4` plan sweeps two thread points):** the sweep is `--native-threads 1,2,4,6,8` (the ticket's protocol; the harness default is 1 to 8), the baseline `--game-processes 4,6`, 3 repeats, at least 2,000 games (28,000 decisions) per run; and the reference baseline of the ratio is the faster of the two baseline medians (the strictest reading). A different choice is an edit of `mc-window.json`, reviewed, before the window.

**1. Preconditions.** In this order; each is checked by the gate in step 1.6, which lists every failure and exits 1 (it starts nothing).

1.1 Stop l1 by PID, never by name (no `pgrep -f`, no `pkill -f`). The l1 main run's queue PID is in `.tmp/main/queue.pid` (the queue is `.tmp/main/queue-main-300.sh`, l1's single lineage from g200 to g300); stop the queue and then each training process it left, each by its own PID, and wait until they are gone:

```bash
cat .tmp/main/queue.pid                                    # the queue's PID: L1PID
ps -eo pid,ppid,etime,cmd --sort=start_time | grep -E 'areneon_ml|play-generation|queue-main'   # read the list; the PIDs of l1's own processes
kill -TERM <pid> ...                                       # each, by number; then repeat the ps until none is left
```

1.2 Main at a commit with every M-C slice, the pins as ledgers and admissions name them, the module and the wave host's extension built (in CI, never locally) from them:

```bash
git pull --ff-only && git status --short && git submodule status      # clean; vendor/pokemon-showdown and vendor/ninjask at the pins
make showdown                                                         # the pinned Showdown build
scripts/fetch-native-module.sh "$(git rev-parse HEAD)"                # .tmp/ninjask (needs gh and jq; with no run of that commit it dispatches native-module.yml on a branch whose head is it); its build.json names the pinned fork commit, clean
ls .tmp/loop-py/python/areneon_loop_py.abi3.so .tmp/loop-py/build.json   # the same fetch installed the wave host's extension from the CI artifact (native-module.yml builds it); build.json names the commit
```

1.3 The ledgers and the damage-aware admission, for those pins: the full-tier battle ledger (the 400,000-battle ledger `c50d7fe3`, Release `native-battle-ledger-c50d7fe32bcd`, #1684; the config's `backends` entry names `admission_hash` `c50d7fe32bcd4ab471f05d5efa716a40bd48ce6a87cf9e980374a23ce82b742d`) from the Release asset (held to the committed routing form), the committed native probe ledger, and the admission record of the damage-aware seat (`seat-record.json` of the `native-seat-admission-<sha8>` artifact of the 200,000-decision run, kept at `.tmp/mc/seat-record.json`):

```bash
node packages/team-dataset/scripts/native-campaign-ledger-asset.ts fetch \
  --form config/backends/gen9championsvgc2026regmd.native-battle.routing.a2eddd7d-aec85fc1-44ad8558bd3a.jsonl --out .tmp/native-ledger.jsonl   # prints admission_hash
gh run download <native-seat-admission run id> --name native-seat-admission-<sha8> --dir .tmp/mc/seat      # then: cp .tmp/mc/seat/seat-record.json .tmp/mc/seat-record.json
```

1.4 The run config and the generation-0 checkpoints, as in the M-A section above, with these differences: features off (no `candidate_features` or `opponent_sheet` in `model.encoder.options`), `generation.games` of at least 2,000, and the baseline games include the damage-aware seat (required by the gate; `{"actor": "damage-aware", "policy_id": "damage-aware@v3", "games": N}` beside the random-legal and actor-rule entries), the `backends` entry of the ledger of step 1.3 (exactly one `battle-native` entry, tier `full`, `routing_format` 2, its backend format and commit and its `admission_hash` those of the full ledger given to `--battle-ledger`; the gate checks it). The checkpoints P and B are printed by the generation-0 `run` of the M-A section; the same config, plan and pool go to both arms. Put them at `.tmp/mc/config.json` and `.tmp/mc/run`.

1.5 The machine: nothing else running, the GPU yours (display memory is allowed, no process of WSL may hold the GPU, utilisation at most 5%, the #637 rule), at most 6 game processes, at least 3 GB of RAM free (the harness's own start gate is stricter: 8 GiB, load average at most 1.0, no swap growth). Export the audit mode in the shell that will also start the harness, so the gate and the arms see the same value:

```bash
export ARENEON_NATIVE_AUDIT=sampled:13  # the plan's audit_mode (config/throughput/mc-window.json); the gate refuses any other value
```

1.6 The gate. It refuses (exit 1, each failure printed, nothing started) unless: the checkout is clean `main` with every slice of the plan in its history; the submodules equal the pinned Showdown and fork commits; `.tmp/ninjask/build.json` names the pinned fork commit, clean; the wave extension is built; the battle routing form and the full ledger name the same pins, the full tier and the same corpora, and the ledger's admission hash, recomputed from its lines, is the form's; the run config's one `generation.backends` entry is of that full ledger (kind, tier, routing format 2, backend format and commit, admission hash); the probe ledger is at those pins; the damage-aware admission record passes the admission tool's own `differential-native-seat.ts verify` at those pins (hash, probe ledger, the engine's form table `fixtures/showdown/<format>/form-table.json` (`--form-table`; a record admitted without it is refused, #1687), zero differences, 200,000 decisions, the native probe took part) and its backend commit is in the checkout's history; `throughput-bench.ts guard` passes; the l1 PID is gone; at most 6 game processes; at least 3 GB free; no other run, training, test or benchmark process (the harness's busy patterns); the config is features-off with enough games and damage-aware@v3 among its baseline games (so until the wiring below lands the gate refuses, on purpose); the shell's audit mode (`ARENEON_NATIVE_AUDIT`, unset means full) is the plan's. The l1 check proves the queue's PID is gone; l1's other processes are caught by the no-other-work check, not by PID.

```bash
node packages/team-dataset/scripts/mc-window.ts preconditions --config .tmp/mc/config.json --battle-ledger .tmp/native-ledger.jsonl \
  --seat-admission .tmp/mc/seat-record.json --module-root .tmp/ninjask --wave-extension-dir .tmp/loop-py/python --l1-pid <L1PID>      # exit 0 only if every check says ok; the last line is JSON for the journal
```

Journal the output, `uptime`, `/proc/meminfo` and `nvidia-smi` before the first arm.

**2. Standing preparation, outside the measured tree** (`--prepare-only`; the `ARENEON_NINJASK_*` exports of step 3 are needed for the arms, not here). The standing and the policy ids are processes whose CPU would be counted in the arm and would scale with the thread count, so they are made first, once per thread count (`--prepare-only`), and the arms receive them as `--standing` and the two ids:

```bash
ED=fixtures/showdown/gen9championsvgc2026regmc/engine-data.json
P=<preview id>; B=<battle id>                                # from the generation-0 run
IDS=$(PYTHONPATH=$PWD/ml:$PWD/packages/schema/python:$PWD .venv/bin/python -s -P -m areneon_ml.loop.play_ids --config .tmp/mc/config.json --engine-data $ED --preview $P --battle $B)
POLICY=$(echo "$IDS" | jq -r .policy_id); ENC=$(echo "$IDS" | jq -r .encoder_version)
for T in 1 2 4 6 8; do
  node packages/team-dataset/scripts/native-wave-arm.ts --prepare-only --native-wave --native-threads $T --work-dir .tmp/mc/work/$T \
    --config .tmp/mc/config.json --run-dir .tmp/mc/run --preview $P --battle $B --engine-data $ED --worker-python .venv/bin/python --ids-python .venv/bin/python \
    --backend-ledger .tmp/native-ledger.jsonl --policy-id "$POLICY" --encoder-version "$ENC"
done
```

**3. The arms.** A smoke first (a few minutes, beside nothing else, to see both arms valid and to time them): the same command with `generation.games` 24 and `--repeats 1 --mode non-idle --nice 19 --native-threads 2 --game-processes 4 --out .tmp/mc/smoke` (the gate of step 1.6 refuses a smoke config: for the smoke, rely on the harness's own `guard`). The window itself is one harness invocation: the features-off Showdown baseline arm (`mc-gp4-rN`, `mc-gp6-rN`) and the M-C native-wave arm (`mc-t1-rN` to `mc-t8-rN`, the sweep), 3 repeats, interleaved so that round r runs the baseline then the sweep and round r + 1 the sweep then the baseline. That is 7 points of 3 runs each: 21 runs. The run time is not measured yet (M-A took about 55 minutes an arm at one game process; the smoke gives the native figure): size the window from the smoke and tell the owner before starting.

```bash
node packages/team-dataset/scripts/throughput-bench.ts run --arm mc --out .tmp/mc/out --run-id mc --repeats 3 --wait-idle-minutes 10 --gpu \
  --native-threads 1,2,4,6,8 --game-processes 4,6 \
  --config .tmp/mc/config.json --run-dir .tmp/mc/run --preview $P --battle $B --engine-data $ED \
  --worker-python .venv/bin/python --ids-python .venv/bin/python \
  -- node packages/team-dataset/scripts/native-wave-arm.ts --native-wave --native-threads {threads} --arm-report {report} --work-dir .tmp/mc/work/{threads}-{run} \
  --standing .tmp/mc/work/{threads}/native-state.json --policy-id "$POLICY" --encoder-version "$ENC" \
  --config .tmp/mc/config.json --run-dir .tmp/mc/run --preview $P --battle $B --engine-data $ED --worker-python .venv/bin/python --ids-python .venv/bin/python \
  --backend-ledger .tmp/native-ledger.jsonl --gpu \
  --wave-host-command '["env","PYTHONPATH=<repo>/ml:<repo>/packages/schema/python:<repo>/.tmp/loop-py/python",".venv/bin/python","-m","areneon_ml.native_play.wave_host","--dex","<repo>/.tmp/ninjask/data/format/gen9championsvgc2026regmc.json","--root","<repo>","--run-dir",".tmp/mc/run","--preview","<P>","--battle","<B>","--engine-data","<repo>/fixtures/showdown/gen9championsvgc2026regmc/engine-data.json","--damage-aware-config","<repo>/.tmp/mc/damage-aware.json"]'
```

`<repo>`, `<P>` and `<B>` are written out (the host command is a JSON list, not expanded by the shell). The wave host takes the GPU, so its interpreter is the CUDA torch of the owner's local `ml/gpu-env/.venv/bin/python` (the repository's `.venv` is CPU torch, which would run the host on the CPU): write that path for the host's `.venv/bin/python` in the JSON list; the config's `learner.device` is `cpu` (generation 0 and the ids need no GPU). `ARENEON_NINJASK_PYTHON`, `ARENEON_NINJASK_DATA` and `ARENEON_NINJASK_PYTHONPATH` are exported as in the M-A command (the play inherits them); the audit's digest process is the launcher's default (`ARENEON_AUDIT_COMMAND` is built from `--ids-python`, the config and the engine data). The harness refuses to start unless the guard passes (exit 3) and waits up to 10 minutes for it. The host takes the GPU by default (`--device cuda`); its R-inv environment gate writes `inference-env.json` per attempt.

**3a. The same window with Rust game workers.** The native arm can play through one per-GPU inference service (`areneon_ml.native_play.service`) and N Rust game workers (`areneon-wave-worker`) instead of the one in-process wave host. The worker count is the plan's `native_workers` in `config/throughput/mc-window.json` (a whole number: `0` is the in-process host above, `1` to `999` is the service with that many workers per run); it is part of the plan and its hash, the same for every native run of the window, and `preconditions` and `verdict` print the plan hash. Pick the count to fit the cores the machine leaves free beside the service and the GPU process (the harness measures whatever is chosen); set it, review the edit, and run the window with the same count in the harness:

1. The worker is installed by the same fetch as the extension (`scripts/fetch-native-module.sh`): `.tmp/loop-py/bin/areneon-wave-worker`, with `.tmp/loop-py/build.json` naming the fork commit it was built for. `preconditions` (with the same `--wave-extension-dir .tmp/loop-py/python`) refuses a worker that is missing, not executable, or of another fork commit than `.tmp/ninjask/build.json` and the pin.
2. Export the service command in the shell that starts the gate and the harness: a JSON list, the program and its fixed arguments. The play adds `--run-id`, `--workers`, `--environment-dir` and `--stdio-base` itself. `--worker-bin` must be the installed worker (the gate checks it), and the interpreter is the CUDA torch's, as for the host. This form is for a run without `--native-profile`: with a profile, leave out `--run-dir`, `--preview` and `--battle` (the play adds them), or the launcher refuses the command:

```bash
export ARENEON_WAVE_SERVICE_COMMAND='["env","PYTHONPATH=<repo>/ml:<repo>/packages/schema/python:<repo>/.tmp/loop-py/python","ml/gpu-env/.venv/bin/python","-m","areneon_ml.native_play.service","--worker-bin","<repo>/.tmp/loop-py/bin/areneon-wave-worker","--dex","<repo>/.tmp/ninjask/data/format/gen9championsvgc2026regmc.json","--root","<repo>","--run-dir",".tmp/mc/run","--preview","<P>","--battle","<B>","--engine-data","<repo>/fixtures/showdown/gen9championsvgc2026regmc/engine-data.json","--damage-aware-config","<repo>/.tmp/mc/damage-aware.json"]'
```

   A run with `sheet_regimes` also needs `"--open-dex","<repo>/.tmp/ninjask/data/format/<open format>.json"` in the command. A run whose encoder reads `opponent_sheet` also needs `"--sheet-config","<file>"`: write the file once per run config with `node packages/team-dataset/scripts/native-sheet-config.ts --config <config> --out <file>`. The workers refuse to start without it.
   A run whose encoder reads `candidate_features` needs two things. Its config names the probe's ledger: a `probe-native` entry after the battle entry in `generation.backends`, with the admission hash of a ledger committed under `config/backends`. And its service command needs `"--features-config","<file>"`: write the file once per run config with `node packages/team-dataset/scripts/native-features-config.ts --config <config> --ninjask-data <repo>/.tmp/ninjask/data --out <file>`. The run is refused before its first game when the file is missing or was written for another config or checkout. `--pinned-processes N` (default 1) sets how many Showdown probe processes each worker may start; it changes the speed, never a row. A game whose rows a worker cannot build is played on Showdown instead: the attempt starts again without it, and the generation's native summary lists it under `unfeatured`, with the number of games by cause. These games, the games sent to Showdown for a wrong list and the skipped games together may be at most one in a hundred of the plan; more is treated as a defect and fails the attempt.

   The service keeps its start-up checks in `.tmp/rinv-cache` and a later service with the same code, weights, device and pool adopts them (about half the start-up time). `ARENEON_RINV_CACHE=<dir>` or `--rinv-cache <dir>` in the command picks another directory; `ARENEON_RINV_CACHE=` (empty) turns it off.

3. Run step 1.6 and step 2 as before, then step 3 with `--native-workers N` on the harness and `--native-workers {workers}` on the launcher, and no `--wave-host-command` (the launcher reads the service command from the environment and refuses to start without it):

```bash
node packages/team-dataset/scripts/throughput-bench.ts run --arm mc --out .tmp/mc/out --run-id mc --repeats 3 --wait-idle-minutes 10 --gpu \
  --native-threads 1,2,4,6,8 --native-workers N --game-processes 4,6 \
  --config .tmp/mc/config.json --run-dir .tmp/mc/run --preview $P --battle $B --engine-data $ED \
  --worker-python .venv/bin/python --ids-python .venv/bin/python \
  -- node packages/team-dataset/scripts/native-wave-arm.ts --native-wave --native-threads {threads} --native-workers {workers} --arm-report {report} --work-dir .tmp/mc/work/{threads}-{run} \
  --standing .tmp/mc/work/{threads}/native-state.json --policy-id "$POLICY" --encoder-version "$ENC" \
  --config .tmp/mc/config.json --run-dir .tmp/mc/run --preview $P --battle $B --engine-data $ED --worker-python .venv/bin/python --ids-python .venv/bin/python \
  --backend-ledger .tmp/native-ledger.jsonl --gpu
```

The host-core time counts the service process (role `wave_service`), every worker process (role `wave_worker`) and all their threads, with the launcher, the play and the engine's processes; `throughput-bench.ts profile` lists the CPU by role. Each native run's ArmReport and record carry `native_workers`, the verdict voids a run whose count is not the plan's, and the verdict text states the count. A harness `--native-workers` that differs from the plan's `native_workers` is only found at the verdict (the window is then void), so give both the same number. The gate and the harness's idle check treat a running service or worker as other work, so nothing of an earlier run may be left over.

The damage-aware baseline plays natively: the wave path routes `damage-aware@v3` games to the native host (`native_actors` of `playNativeGeneration`, set by `native-run.ts`; every other path keeps the router's default actors), `native-wave-request.ts` maps `damage-aware@v3` to seat code 3 (MC-DA, #665), and the wave host takes the seat's configuration, which names the admission record, with `--damage-aware-config` (it refuses a plan that seats the damage-aware without one). The host command above carries it; write the file once, after step 1.3 (the pins and the paths are written out, the file is local):

The seat's configuration carries `form_table`, so a declared Mega Evolution is named by the engine's forme table and answered natively where the ledger admits its entities (#1687); a configuration without the key is refused, because every Mega query would go to the pinned probe. The admission record must have been made with `--forms` (the `native-seat-admission` workflow does), because the record binds the table's SHA-256 and the seat refuses a record whose table differs. A record also names the other tables the seat read (`seat_tables_sha256`), and the seat refuses it when one of them has changed since; `node packages/team-dataset/scripts/differential-native-seat.ts tables` prints the hash of this checkout. A record made before that names none and is still read.

```bash
SEAT=$(jq -r .record.backend.backend_commit .tmp/mc/seat-record.json)
jq -n --arg root "$PWD" --arg backend "$SEAT" --arg probe "$(jq -r .fork_commit .tmp/ninjask/build.json)" --arg sd "$(git rev-parse HEAD:vendor/pokemon-showdown)" \
  --arg ledger "$(ls $PWD/config/backends/*.native-probe.admission.a2eddd7d-aec85fc1.jsonl)" --arg adm "$PWD/.tmp/mc/seat-record.json" \
  '{root:$root, backend_commit:$backend, probe_commit:$probe, showdown_commit:$sd, probe_bin:($root+"/.tmp/ninjask/target/release/ninjask-probe"),
    probe_dex:($root+"/.tmp/ninjask/data/format/gen9championsvgc2026regmd.json"), mechanics:($root+"/config/mechanics/gen9championsvgc2026regmd.json"),
    ledger:$ledger, admission:$adm, form_table:($root+"/fixtures/showdown/gen9championsvgc2026regmd/form-table.json"),
    pinned:{program:"node",args:[($root+"/packages/showdown-bridge/scripts/probe-service.ts")]},
    legality:{program:"node",args:[($root+"/packages/showdown-bridge/scripts/legality-service.ts")]}}' > .tmp/mc/damage-aware.json
```

**4. Collecting the ArmReports and the ratio.** Each arm leaves its `record.json` under `.tmp/mc/out/<run id>/`; the native arm's ArmReport (the launcher's) is read into it. The gate reads them all:

```bash
node packages/team-dataset/scripts/throughput-bench.ts summarise .tmp/mc/out       # median and range per arm and point, void runs listed apart
node packages/team-dataset/scripts/throughput-bench.ts profile .tmp/mc/out         # the phase split: engine, probes, reducer and encoder, policy, sampler
node packages/team-dataset/scripts/mc-window.ts verdict .tmp/mc/out                # the ratio and the verdict; exit 0 go, 1 no-go, 3 void or incomplete
```

`verdict` takes the best native point (the thread count with the highest median decisions per host-core-hour), divides it by the faster of the two baseline medians (`--game-processes` 4 and 6), and compares the quotient with the floor 10x and the target 20x of `config/throughput/mc-window.json`. It also prints the ratio against each baseline and the native and baseline decisions per GPU-hour where the records carry one (reported, not gated). A **go** is at or above 10.00x; a **no-go** is below it (then the owner re-decides under K1 after two optimisation rounds, from the phase split); neither is given for a void or incomplete window.

**5. Voids.** A window is void, and no verdict is given, when any run of it is void or breaks the protocol: **any shadow difference or reference error** (a native run's ArmReport carries `shadow_differences`, `shadow_reference_errors` and `shadow_count_mismatches` of the generation's shadow check, `shadow_unsampled` (1 when no shadow check ran or it sampled no game) and `seat_shadow_differences`, `seat_shadow_reference_errors` and `seat_shadow_missing_reports` (damage-aware seats the request seated that no `seat_reports` entry came back for) of the damage-aware seats' own shadow, read by the launcher from the summary and the host's `seat_reports`; any above 0, or missing, voids the window: missing evidence is never clean and the reason names the run; ADR-032 names no minimum shadow rate for the seat, so only the zero counts are gated and MC-DA still refuses a rate of 0), a guard failure (at the start the harness exits 3; during a run a memory, swap or other-run breach voids that run), **any tensor audit mismatch** (the attempt is voided and the generation takes the canary path, so no first attempt commits and the launcher leaves no report), **any shadow divergence** (the launcher refuses to write a report), a crash or non-zero exit, an aborted run, a process left behind, a run under 2,000 games or 28,000 decisions, a native run audited in another mode than the plan's or with no audited decision, a non-idle run, or runs that differ in pool, config, commit or engine pin. A point with fewer than 3 valid runs makes the window incomplete. Recording a void: do not delete anything; rename the output directory (`mv .tmp/mc/out .tmp/mc/out-void-<n>`), journal on #1539 the `verdict` text (it lists each run and its reason, e.g. `mc-t4-r2: void (arm_failed)`), the guard output, the audit mode and what you suspect; fix the cause (a mismatch is a bug to file against the native path, not a reason to loosen the audit) and start again from step 1 on a fresh `--out`.

**6. Afterwards.** Restart l1 (it resumes from its last committed generation; the queue is the owner's local script):

```bash
cd <the main checkout> && setsid nohup bash .tmp/main/queue-main-300.sh > .tmp/main/queue-300.out 2>&1 &   # then check .tmp/exp-status.log; the queue resumes from its last committed chunk
```

Journal on #1539, as one note: the `preconditions` output, the `verdict` text, `summarise` and `profile`, the machine state (`uptime`, `/proc/meminfo`, `nvidia-smi`), the commit and both pins, the ledger and admission hashes, the audit mode, the config's file SHA-256 and `run_config_hash`, the thread and process counts, and any void windows with their reasons. The raw records stay under `.tmp/mc/out` (local; weights, runs and logs are never published).

#### Running the generation window

This is the order of commands for the window of generations (plan `config/throughput/mc-window-generations.json`, format `mc-window/4`): one preflight, one full-audit cost run, then every measured run, then the verdict. It assumes the preconditions of the M-C window above are met: the pinned engine and native builds, the ledgers and the damage-aware admission, the two generations of checkpoints, `ARENEON_NATIVE_AUDIT=sampled:13` and `ARENEON_WAVE_SERVICE_COMMAND` exported in the shell that runs every command below. Run from the main checkout on `main`, with its own `.venv` and `node_modules`.

**The machine.** The window measures CPU time per decision, so nothing else may run: no training, test run, build, benchmark or second window, nothing from another session, no process of WSL holding the GPU (utilisation at most 5%), at most 6 game processes, at least 8 GiB of RAM free. Do not run local Rust builds. The guard that decides this is the harness's own (`throughput-bench.ts guard`): load average at most 1.0, CPU at most 7% busy, no swap growth, no other run of any kind. It runs in the preflight and again before every run, so a run that starts on a busy host is void with the guard's reason, and a leftover process of the run before it is named by it. The one-minute load average of a finished run takes about two minutes to fall under 1.0: start the next run after that.

**The files.** Copy `config/training/public-gpu16-window.json` to `.tmp/mc/config.json` and fill in the placeholders (`seeds.run_key`, `team_dataset`). It is the public training config with the generation scaled by 6: `generation.games` 1,536 (the plan needs at least 1,280 natively played games in each generation, and a few games are routed to Showdown) and each baseline count 6 times the training config's (384 and 384), so the game mix, the baseline share included, is the training loop's; nothing else differs. The two generations of checkpoints (`GEN_A`, `GEN_B`) must be made under that file: their `run_config_hash` is held to its hash. The damage-aware configuration named by `--damage-aware-config` in the service command carries the plan's seat shadow: add `shadow_rate_ppm` 100000 and `shadow_seed` `"1"` (a string: the seat reads it as hexadecimal, and the plan's seed 1 is written `"1"`):

```bash
jq '. + {shadow_rate_ppm: 100000, shadow_seed: "1"}' .tmp/mc/damage-aware.json > .tmp/mc/damage-aware.tmp && mv .tmp/mc/damage-aware.tmp .tmp/mc/damage-aware.json
```

**The service slots.** Add `"--slots","512"` to the service command's list (the plan's `service_slots`); the preflight and `mc-generations.ts` refuse a command whose `--slots` differs or is missing.

**1. Preflight.** One command checks everything the window needs before it can start, and lists each failed rule by name (exit 0 only if all hold; it starts nothing): the checkout and slices, the pins, the engine at the pinned commit and built, the native probe and its format export, the wave extension, the wave worker (its SHA-256 and fork commit, printed and put in the last JSON line), the ledgers and the damage-aware admission, the two checkpoints (stored, one lineage, `run_config_hash` equal to the config's hash), the seat shadow in the damage-aware configuration, the generation size, the service command (no checkpoint in it), the audit mode, a visible GPU, free RAM, no other work and an idle host.

```bash
node packages/team-dataset/scripts/mc-window.ts preconditions --plan config/throughput/mc-window-generations.json \
  --config .tmp/mc/config.json --battle-ledger .tmp/native-ledger.jsonl --seat-admission .tmp/mc/seat-record.json \
  --module-root .tmp/ninjask --wave-extension-dir .tmp/loop-py/python --l1-pid <L1PID> \
  --run-dir .tmp/mc/run --checkpoint-a <GEN_A> --checkpoint-b <GEN_B>
```

Journal the output with `uptime`, `/proc/meminfo` and `nvidia-smi`. Fix every `FAIL` line and run it again; do not start a run while one is left.

**1b. The cold-start preflight.** One short native run (the plan's cold generation and one warm one, about six minutes) measures the cold fixed CPU the window holds to `cold_fixed_cpu_ms_max`, and fails when it is above 90% of that ceiling, so a window that would miss it is never started. It takes the flags of one `mc-generations.ts` run (with `COMMON` from step 2), plus `--warm N` (warm generations, 1 by default) and `--max-permille P` (the share of the ceiling allowed, 900 by default):

```bash
node packages/team-dataset/scripts/mc-cold-preflight.ts --arm native-wave --setting 2 --run-id cold-preflight --work-dir .tmp/mc/work/cold-preflight $COMMON   # exit 0: under the limit; 1: above it, or void
rm -rf .tmp/mc/work/cold-preflight
```

It prints the fixed CPU against the limit and the run's start-up breakdown (below). Do not start the window on exit 1: the breakdown says where the cold start went.

**2. The full-audit cost run.** One native run with every decision audited, to say what the audit costs (reported apart, never judged). It plays the plan's `full_audit_cost_generations` (5) generations. Put the flags every run shares in a shell variable once:

```bash
ED=fixtures/showdown/gen9championsvgc2026regmc/engine-data.json
COMMON="--out .tmp/mc/out --config .tmp/mc/config.json --run-dir .tmp/mc/run --engine-data $ED --worker-python .venv/bin/python --ids-python .venv/bin/python --backend-ledger .tmp/native-ledger.jsonl --checkpoint-a <GEN_A> --checkpoint-b <GEN_B>"
node packages/team-dataset/scripts/mc-generations.ts --arm native-wave --setting 4 --run-id cost-t4 --work-dir .tmp/mc/work/cost-t4 --full-audit-cost $COMMON
```

**3. The measured runs.** One command per arm, setting and repeat: 3 repeats of the native arm at 2 and 4 threads (`mc-t2-r1` to `mc-t4-r3`) and of the Showdown baseline at 4 and 6 game processes (`mc-gp4-r1` to `mc-gp6-r3`): 12 runs. Odd repeats play the baseline first, even repeats the native arm first. A run is one detached session that plays 7 generations (one cold, six warm) and alternates the two checkpoints. The loop starts a run only when the idle guard passes (it checks every 20 s and stops the whole loop after 15 minutes, so the load of the run before can fall), and runs one at a time, never two at once. A run that is void is run once more; if that is void too the loop stops:

```bash
idle() { for _ in $(seq 45); do node packages/team-dataset/scripts/throughput-bench.ts guard >/dev/null 2>&1 && return 0; sleep 20; done; return 1; }
measured_runs() {
  for R in 1 2 3; do
    ORDER="showdown native-wave"; [ $((R % 2)) -eq 0 ] && ORDER="native-wave showdown"
    for ARM in $ORDER; do
      for S in $([ $ARM = showdown ] && echo "4 6" || echo "2 4"); do
        ID=$([ $ARM = showdown ] && echo mc-gp$S-r$R || echo mc-t$S-r$R)
        for TRY in 1 2; do
          idle || { echo "the host did not become idle within 15 minutes: stopping before $ID"; return 1; }
          node packages/team-dataset/scripts/mc-generations.ts --arm $ARM --setting $S --run-id $ID --work-dir .tmp/mc/work/$ID $COMMON && break
          [ $TRY = 2 ] && { echo "$ID is void twice (see .tmp/mc/out/$ID): stopping"; return 1; }
        done
      done
    done
  done
}
measured_runs
```

Each run leaves one file in `.tmp/mc/out/<run id>/`:

- `generation-run.json`: the run's measurements, one record per generation (games, native games, decisions, CPU and wall time of the process tree, shadow and audit counts), the teardown and the start-up breakdown (`startup`). This is what the verdict reads.
- `generation-void.json`: the run's id and the reason it has no measurement. The reason names the rule that broke (not idle before the run, a session that died or took too long, an unreadable generation, a shadow difference, a CPU total that does not agree, a process left behind). When the session's output did not close after its processes were ended, the reason also says so and lists the session pids still present: look for them with `ps`.
- `generation-cost-run.json`: the full-audit cost run's record (reported apart in the verdict).

If `mc-generations.ts` itself is ended (Ctrl-C, a kill, a crash), it does not end the play session it started: on a machine of your own, look for processes that are left (`ps -eo pid,sid,args | grep -E 'play-generation|native_play|wave-worker'`, and `nvidia-smi`) and end them before the next run.

The exit code of `mc-generations.ts` is 0 for a record, 1 for a void run and 2 when a rule refused it before anything started (a usage error, a checkpoint or config rule; nothing is written).

**A void run.** A void window gives no verdict, so a void run is run again, alone, with the same command and the same `--run-id` (the loop above does it once). Running an id again replaces whatever record that id left, a good one included, so never repeat an id whose `generation-run.json` you want to keep. The guard runs first, so wait until the host is idle again. If the reason names a leftover process, end it by its pid and check with the preflight. A run that is void twice for the same reason is a finding to journal, not something to retry.

**4. The verdict.** After all 12 runs hold a `generation-run.json` (and no `generation-void.json`):

```bash
node packages/team-dataset/scripts/mc-window.ts verdict .tmp/mc/out --plan config/throughput/mc-window-generations.json   # exit 0: K1 pass; 1: not passed; 3: void or incomplete
```

It prints the four native-over-Showdown ratios in decisions per host-core-hour (warm generations, all generations, amortised, cold generation alone), each arm's best setting (by the median over its repeats, chosen once and used for every ratio), the cold generation's fixed cost against its ceilings, each native run's start-up breakdown, and the full-audit cost run apart.

**The start-up breakdown.** Every run's record says where its cold start went, so a missed ceiling needs no profiled rerun. `startup.roles` gives the CPU of each process role in the cold generation and the median over the warm ones: `service` (the inference service), `wave_worker` (the Rust game workers), `play` (the play process, with whatever it reaped: the per-generation digest service, policy worker and battle server end inside a generation), `standing` (the standing server) and `other`; the cold less the warm is that role's share of the start-up. `startup.phases` gives the cold generation's phases, summed per process, as each process timed them: `service` `start` (interpreter and imports), `networks`, `init` (graphs and rings), `environment` (R-inv or its cached result), `spawn`, and the reload gate's `gate_probe`, `gate_rinv_pool`, `gate_rinv` and `gate_cross`; `standing` `start`, `root_ledger` and `build`; `play` `start` and `pool_load`. A native play also writes the phases of every generation: `wave` (until the slowest worker is done), `wave_first_worker` (until the first one is), `writing`, `stream`, `audit_floor`, `rescore`, `shadow` and `native_generation` (all of it), with the shorter ones between them; these may overlap, so their times do not add up. Its last two lines for a generation are `generation_unnamed`, the time in which none of its phases ran, and `generation`, everything from the request to the last file. The training loop writes its own as process `loop` when the variable is set, with the same two lines at the end; `play_standing`, `play_session` and `play_stage` are the parts of its `play`. CPU is each whole process's, wall time the phase's own; both are whole milliseconds. The processes write the phases to `<work-dir>/phases.jsonl` (the launcher names it in `ARENEON_PHASE_LOG`; a process started outside a run writes none). Its last reading is the K1 pass rule, printed as:

> K1: warm ratio at or above the floor 10.000x (target 20.000x); amortised ratio at 200 generations at or above 9.500x; ceilings hold: pass.

K1 passes when the warm ratio is at least 10x, the amortised ratio at the planned run length (200 generations) is at least 9.5x, and every native run's cold fixed CPU (at most 60,000 ms) and cold fixed wall time (at most 180,000 ms) are within their ceilings. A window with a void run is void (exit 3, the reasons listed), and one with a setting that has fewer than 3 runs is incomplete (exit 3): run what is missing and ask again. Journal the preflight output, the verdict text, the machine state and the plan hash the verdict prints.
