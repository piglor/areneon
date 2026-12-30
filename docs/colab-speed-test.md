# The speed test on Colab

`notebooks/speed-test.ipynb` measures how many more decisions per core-hour the native arm makes than the Showdown arm,
on a rented Colab machine. Both arms run on the same machine in the same session, so the ratio holds whatever the
processor is. Synthetic data only, from the public repository and its public Releases.

The games are the mix a training run plays. Half of the self-play games have open team sheets and half closed ones, the
network reads the opponent's sheet in both, and the baseline games are always closed: of a generation's 768 games, 256
are open. The native arm audits a sample of its decisions, as a long run does.

Besides the opponent's sheet the network reads candidate matchups, recent history and history facts, in both arms and in
the training loop (`model.encoder.options` of `config/training/colab-speed-test-inputs-2.json`). Damage features are not
included, so training with them will be slower than this test shows.

The numbers belong to the machine they were measured on. Compare the two arms of one run; never compare a figure with one
from another machine or from an earlier local window. The result is a measurement, not a window verdict: a verdict needs
every setting of its plan, and this test compares one setting per arm.

## Running it

1. Open the notebook in Colab by the link you were given. It has the form
   `https://colab.research.google.com/github/piglor/areneon/blob/COMMIT/notebooks/speed-test.ipynb`, with a commit in place
   of `COMMIT`. Do not open it from a branch: the notebook there may be another version.
2. Runtime > Change runtime type: **L4**, high RAM on. Another GPU is refused.
3. Runtime > View resources: note your compute unit balance.
4. Runtime > Run all. Allow Google Drive when asked. Keep the browser tab open. It takes about 3.5 hours.
5. When it ends, copy the block between `=== RESULT JSON BEGIN ===` and `=== RESULT JSON END ===` and send it back with
   the unit balance before and after.

**If you see an error and no result block, end the runtime yourself** (Runtime > Disconnect and delete runtime), or it keeps
costing units.

To try the setup alone first, set `SMOKE_ONLY = True` in the first cell: install and smoke, about 30 minutes, nothing
measured.

`COMMIT` and `MODULE` in the first cell belong together: do not change them.

| parameter | default | what it does |
| --- | --- | --- |
| `SMOKE_ONLY` | `False` | stop after the smoke |
| `USE_DRIVE` | `True` | keep each finished run in `MyDrive/areneon-speed-test`, so a later session goes on |
| `MAX_HOURS` | `4.0` | nothing starts that would finish later than this; one hour after it the result so far is printed and the runtime is ended, once Drive has the results or has not answered for 20 minutes |
| `PARALLEL_CHECKS` | `False` | the training loop runs a generation's check against Showdown and its re-score at the same time, not one after the other |
| `CHECK_PROCESSES` | `1` | the training loop divides each of the two checks into this many parts and runs each part in its own process; more parts need more memory |
| `DISCONNECT_AT_END` | `True` | end the runtime once the result is in Drive, so it stops costing units |

## What it plays

One native setting (2 threads, 3 workers) against one Showdown setting (4 game processes, the one that makes more decisions
per core-hour), in three pairs of runs. Beside every pair one more native run plays the same games, in which each worker plays
its open and its closed games at the same time instead of one kind after the other. It shows whether that is faster on a GPU;
the ratio against Showdown does not use it. It comes after the pair, so a session that ends early has whole pairs; in the
second pair it comes first when there is time, so a slow drift of the machine does not always count against the same way.

A run is one cold and one warm generation of 768 games, a third of a training run's, so that three pairs fit into one session.
What a generation costs whatever its size weighs more then, so in a real run the ratio may be higher or lower. Both arms of a
pair play the same games and every pair plays others, so the interval over the pairs covers the machine's noise and the choice
of games. The order inside a pair alternates, so a slow drift of the machine does not favour one arm.

Before the pairs, two generations of the real training loop run on the same inference service, with the learner between
them. They make the weights the arms play with and show what a training generation costs on this machine. After
the first pair, one Showdown run plays that pair's games with 6 game processes: that is usually Showdown's fastest setting on
the clock. After the pairs, if there is time, one more native run plays the first pair's games with 6 engine threads:
two for each worker instead of one.

| step | expected time |
| --- | --- |
| fetch, checks, install | 15 to 25 minutes |
| smoke, with the check of the GPU's memory | 8 to 15 minutes |
| two generations of the training loop | 23 minutes |
| three pairs of runs | 42 minutes each: 15 for each of the two native runs, 12 for the Showdown one |
| the Showdown run with 6 processes | 10 minutes |
| the native run with 6 threads | 15 minutes |
| **in all** | **about 3.5 hours** |

Install and smoke are estimates. The other times are what an earlier version of this test took on an L4 with 12 vCPUs, so a
faster native arm makes this one a little shorter; the native run with 6 threads is taken to last as long as one with 2. If
the machine is slow, whatever would pass the time limit is left out, which can be the whole third pair, and the result says
so: two pairs give a ratio with a wide interval, one pair gives no interval.

### The check of the GPU's memory

The learner and the inference service share the GPU. The first work on it, inside the smoke's training step, is the largest
minibatch the learner can meet: every decision in it has 530 candidates, the most a turn can have. The service, the weights, the
optimiser and as much memory as the learner's store may hold are on the card meanwhile. The learner can take a minibatch in
parts; the check tries parts of 64, 128 and 256 decisions, and running out of memory is an answer, not a failure. It also times
each size on the smoke's few decisions.

The test trains with parts of 64. It starts only if they leave at least 2,048 MiB on the card. That limit is chosen, not
measured.

## Cost

Google publishes no fixed unit rate, so both figures here are estimates:

- users report about 1.5 to 1.7 units an hour for an L4;
- our own earlier L4 runs cost about 2 to 4 units for 30 to 45 minutes, which is 4 to 5 an hour.

For 3.5 hours that is 5 to 18 units; budget up to 20, which is 4 hours at the higher rate. The balance before and after gives
the real number. Another GPU is refused: it would cost more an hour, and its figures would not describe the setup the test is
made for.

## Which machines it accepts

It refuses to start, before installing anything, on fewer than 8 vCPUs, less than 28 GiB of memory, less than
22 GiB of it free, less than 40 GiB of free disk, no GPU or another one than an L4, a GPU driver older than CUDA 12.6, a
wrong pin, or when a file of the install cannot be downloaded. A refused runtime ends by itself after a minute, because
nothing was measured on it yet; open the link again with the right one.

- **12 vCPUs or more** (what users report for a high-RAM L4): as planned.
- **8 to 11 vCPUs**: the same settings run and give a valid ratio, with a caution. The Showdown arm keeps more cores busy
  than the native arm, so on a small machine its processes share physical cores more, which costs it processor time and can
  make the ratio look better than on a larger machine. The notebook prints a note, and the result records the vCPU count.

It also stops when more than 1% of the native arm's games are routed to Showdown. The expected share is 0.

## If the session ends early

Open the notebook again and choose Run all. Finished pairs are read back from Drive and are not played again. A pair is
only ever two runs of one machine: when a new session gets another machine, a half-finished pair starts again. The weights
are never stored in Drive, so a new machine makes them again. Without Drive, results last as long as the runtime.

## If a step fails

After every pair the result so far is printed between `=== RESULT SO FAR BEGIN ===` and `=== RESULT SO FAR END ===`, so there is
a block to copy even when the session is lost later.

The steps after a failed one are left out, the result block is still printed with everything that was finished, the reason
(`stopped_by`) and what is known of it (`failure`: the program's exit status and last output, how long it ran, how far the
training loop came, the GPU's memory, free disk and memory). The logs are copied to a folder `failed-...` beside the results
in Drive before anything is deleted. Then the runtime ends if the results are in Drive. Without Drive the runtime stays, because the finished
runs are only there: end it yourself with Runtime > Disconnect and delete runtime. Run all again goes on from the last
finished run; an installation that stopped half way is made again.

## What comes back

The result is also saved in Drive as `MyDrive/areneon-speed-test/<commit>-<plan>/result.json`, beside one file per
finished run. The runtime ends from a timer a few minutes after the last cell, so that the download can arrive: run no cell
meanwhile, and check afterwards that it is disconnected.

- `ratio`: native over Showdown, decisions per core-hour. The main number is `warm` (the warm generations); apart from it, `cold` (the first one) and
  `amortised` (a run of `amortised_generations` generations with its restarts). Each has the mean of the pairs and a 95%
  interval (`low`, `high`) over the pairs. The interval does not cover another machine, other weights, another size of
  generation, or the step from these generations to a run of `amortised_generations`.
- `clock`: games per hour on the clock, with the cores that were busy, for the native arm with 2 and with 6 threads and for
  Showdown with 4 and with 6 processes, and the faster native setting against the faster Showdown one. A setting outside
  the pairs is timed once, on the first pair's games. Fewer processor seconds per decision does not mean sooner
  done: the native arm keeps few cores busy, so it can win on processor time and still be slower on the clock.
- `both_regimes_together`: the native run with both kinds of games at the same time against the one with one kind after the
  other. `games_per_hour` and `decisions_per_core_hour` are ratios over the pairs, above 1 when together is better; `pairs` has them
  one by one, and which run came first.
  `policy_requests` is how many batches the workers sent to the inference service in a warm generation, and
  `workers_peak_mib` the highest memory of all workers added up. There is only `refused`, with the reason, when the runs were
  not recorded with their setting or the workers did not send fewer batches together.
- `routed_share_ppm`: the largest share of native games that Showdown played, in parts per million.
- `arms`: per arm, over the warm generations, `decisions_per_core_hour` (with
  `cold_decisions_per_core_hour` apart), `cpu_ms_per_decision`, `cpu_ms_per_game`,
  `games_per_hour`, `mean_busy_cores` and `warm_role_cpu_ms` (CPU per generation by process role).
- `native_threads`: the native arm with 2 and with 6 engine threads on the same games, when the extra run was played.
- `native_profile`: the settings file of the native arm and of the training loop (`config/native-play/colab-l4-v4.json`; the
  extra run has its own), and how this machine differs from the one it was made for. A difference is a warning.
- `native_timers`: seconds per native generation of the audit's digests and of building the played sheet blocks again. That
  is only a part of what the opponent's sheet costs; this test does not measure the full cost.
- `native_phases`: the mean seconds, GPU use and, where it was noted, processor use (`cpu_percent`) of each phase of a warm native generation: `start`, `pool_load`, the games
  (`wave`, and in it `waiting_for_slowest_worker`, the time after the first worker was done), `writing`, `stream`,
  `audit_floor`, `rescore` and `shadow` (the check against Showdown), and the shorter ones beside them: `setup`, `reload` (the
  service takes the new weights and checks them), `served_weights`, `read_standing`, `standing`, `start_helpers`, `plan`,
  `route`, `rows_shadow` (a sample of the damage rows computed again), `rows_missing` (damage rows of games that left none), `settle` (the ledger takes the shadow's answer), `drop_spool`, `files`, `close_helpers`,
  `write_summary` and `close_workers`. `native_generation` is the play itself and `generation` everything the play process does
  for a generation. The two with `_unnamed` are the part of each in which none of these phases ran, and `outside` is what the
  run took beyond `generation`. Phases overlap, so they do not add up to the whole.
- `bad_phase_lines`: lines of the phase log that could not be read. More than 0 means that a phase may be missing.
- `learner`: the two training generations. `seconds` has each phase (`play`, `load`, `train`, `seal`, `write`) and, for the
  second one, the whole `wall` time and the `waiting` no phase covers. `audit` is the full audit of a run's first
  generations and its milliseconds. `phases` and `play_phases` are the same generations phase by phase, with the GPU's use in
  each. `cpu_percent` is the use of all processors
  of the machine together in the same time, from 0 to 100, whatever ran on them. `load_seconds` splits the load into `validate`, `reduce` and `encode`: seconds added up over the load workers, so they
  can pass the load's own time. `gpu` is the GPU use meanwhile, with the inference service resident: mean and highest
  percent, highest memory. `memory` is what PyTorch had allocated and reserved at most, and what every process on the
  card held when the training ended. **The training seconds are no figure for a real run**: the learner takes its minibatches in
  small parts here, and a real run may take larger ones and be faster.
  `parallel_checks` says whether the training loop ran its checks at once. To see what that saves, compare the second
  generation's `checks` in `play_phases` of a run with `PARALLEL_CHECKS = True` with `rescore` plus `shadow` (and `rows_shadow`, with damage rows) of a run
  without it, on the same kind of GPU and processor. The runs of the pairs are played without it in both cases.
  `check_processes` says into how many parts each of the checks was divided (1: not divided).
- `learner_micro_batch`: the decisions in a part of a minibatch. A result without this field was made with whole minibatches:
  its training seconds are not directly comparable, and its arms played with other weights.
- `memory_check`: for each size of the parts, `allocated_mib` and `reserved_mib` at the largest minibatch, `others_mib` (what
  everything else held on the card), `left_mib`, whether it `fits`, and `decisions_per_second` on the smoke's decisions, which
  counts every pass over a decision.
- `regimes` and `policy_requests`, in each native run: the setting it was recorded with (`apart` or `together`) and the
  batches its workers sent in each generation.
- `rescore`, in each native run, in `learner` and, for the extra run with more threads, in `more_threads_rescore`: what the
  re-score of each generation saw. It scores a sample of the decisions again, one at a time. `decisions` are all of the
  generation's, `sampled` those scored again, `differing` those that took another action, `max_prior_diff_ppm` the largest
  difference of a probability and `bound_ppm` its limit, both in parts per million, and `ms` the time.
- `sheets`, in each run: games per generation with open and with closed team sheets. Their processor time cannot be told
  apart, because one process plays both.
- `machines`: processor, vCPUs, main memory in all and available at the start, GPU, driver; `runs`: every generation's counts and the machine's stolen time
  (`steal_permille`) and GPU use during the run (`gpu`: mean and highest percent, highest memory);
  `void`: runs that were played again, with the reason; `void_attempts`: of each generation of such a run, the attempts that
  were played, whether a safety check of the games (`canary_failed`), the native host (`host_failed`, only from older runs: such a failure now ends the run) or the check against
  Showdown (`shadow_differences`) failed, and why the run left native play (`left_native`).
- `encoder_options`: what the network reads besides the public model's inputs.
- `pins`: the commits of the native module, the native engine and Showdown, the ledger, and the engine table that was
  used.
- `notes`: what to know beside the ratio, also printed above the block: what the interval covers, whether the pairs come
  from different machines, and a warning for any run in which other users of the machine took 2% or more of its processor
  time.
