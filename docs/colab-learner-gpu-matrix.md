# Measuring the learner step per GPU on Colab

`notebooks/learner-gpu-matrix.ipynb` times the production learner step on a rented Colab GPU for a matrix of
settings, so the gain of each setting is read per GPU type before choosing a machine. The code under test is the
repo's own `Learner.train`. The data are synthetic: the committed random-play corpus of the active format,
repeated, and freshly initialised, seeded networks. No trained weight, real team, key or private file is used,
and nothing is downloaded but the repo commit and the pinned Python packages.

## The default: the run we mean to train

`PROFILE = "production"` measures the network of the M-D plan under the training settings of the committed run config
`config/training/colab-speed-test-inputs.json`: two fresh networks, learning rate 30 micro, no anchor and no teacher examples.

| Case | What it answers |
| --- | --- |
| micro-batch 256, CUDA graphs off | the baseline of this profile |
| micro-batch 256, graphs on | the setting for a card with 24 GB or more |
| micro-batch 128 and 64, graphs on | what a card with less memory would give |

Three equivalence pairs follow: the update against itself, against its graph replay, and against micro-batch 64.

**The rule, fixed before the run.** A GPU is enough for the rental when micro-batch 256 with graphs fits in its memory
(`status` `ok`) and its pair says `bit_identical`, or, when the GPU does not repeat even the plain update to the bit, when
the two updated policies agree as closely as the plain update agrees with itself. Between GPUs that pass, compare
decisions per second with the price per hour.

The other profiles below use the settings of the older M-C lineage: a shared network, an anchor and teacher examples.
Never compare their figures, or those of earlier runs, with `production`.

## What the other profiles measure

| Setting | Values | Notes |
| --- | --- | --- |
| Micro-batch | 64, 128, 256, 512 | decisions per forward and backward pass |
| Teacher-fetch workers | `LOADERS` (default 1, 2, 4) | CPU processes reading the teacher examples |
| Teacher cache | on, off | on: encoded examples are read from a cache built once and timed on its own |
| Precision | fp32, TF32, bf16 autocast | **measurement only**: the learner's default does not change |

The first case of every run is the baseline (micro-batch 64, no teacher cache, fp32, the most workers). Every other
case reports its speed-up over it. The profiles are `quick` (6 cases), `standard` (18) and `full` (32); `graphs` is described below.

It also runs the **equivalence pairs**: one update from identical weights, data and seeds under two settings, and
how far apart the two updated networks end (64 vs 256, 64 vs 512, fp32 vs bf16, fp32 vs TF32), so the accuracy
effect of a faster setting is measured, not assumed.

## CUDA graphs and larger minibatches

`PROFILE = "graphs"` (7 cases) measures the learner's CUDA graph replay (`Learner(..., cuda_graphs=True)`, off by
default) on the network the production M-D plan trains, whatever `MODEL` says: model `production-md`, the training
sizes with the encoder options of `config/training/colab-speed-test-inputs.json`, the file the speed test trains with.
What the network reads is listed there and nowhere else. Its sheet blocks are synthetic: for each example the opponents the channel previewed get a
predicted sheet under a belief source, with ids of the engine data and parts per million derived from the Episode
and request (`scripts/learner_benchmark.py`, `with_sheets`). The setting is the production one: micro-batch 256,
teacher cache, fp32, in three cases: graphs off (the baseline of this profile), graphs on for the micro-batch steps
alone (`-stepgraphs`, `Learner(..., cuda_graphs=True, graph_scoring=False)`) and graphs on for the steps and the
no-gradient scoring passes (`-graphs`, the learner's default once graphs are on). The difference between the last two
rows is what capturing the scoring passes adds. With graphs on, each micro-batch's forward, loss and backward is
captured once per input shape and replayed afterwards, and so is each chunk of the scoring passes (the frozen
log-probabilities and values, the anchor's log-probabilities and the teacher's frozen cross-entropy), from the
second time its shape is seen; no shape is padded, so a replay runs the same kernels on the same shapes as the eager
path. Each graphs row reports `graph_stats`: `captures` (step shapes captured), `replays`, `eager` (steps run
eagerly: after a capture failed), `step_evictions` (shapes dropped to make room, least recently replayed
first; a dropped shape is captured again when it returns), `score_captures`, `score_replays`, `score_eager` and
`score_evictions` (the same for the scoring chunks; a shape seen once runs eagerly) and `failure` (the error type of a capture that failed, `OutOfMemoryError` when the
device ran out of memory during one; the learner then runs eagerly). Its two equivalence pairs are the eager update
against itself, which shows whether the GPU repeats an update to the bit at all, and the eager update against the
replay of the steps and the scoring passes; `bit_identical: true` on the second means the graphs change no training
number.

Every row also reports `teacher_fetch_detail`, what the profiled run's teacher fetch spent its time on: the Python
garbage collections that ran inside it (`gc_collections` per generation and `gc_seconds`), the process CPU seconds
it used (`cpu_seconds`; well below the phase's own seconds means it waited, for example on reads) and the objects the
collector tracked as it began (`tracked_objects`). Set them beside the row's `teacher_fetch` phase seconds.

The same profile times minibatch 512 and 1024, each as one micro-batch, graphs off and on. A minibatch change alters
the learning dynamics (fewer optimiser steps per update, as `optimiser_steps_per_iteration` and `minibatch_size` in
each row show), so these rows are speed only, not quality, and have no equivalence pair. The production minibatch
stays 256.

## Running it

1. Open the notebook in Colab (File > Open notebook > GitHub > `piglor/areneon`, `notebooks/learner-gpu-matrix.ipynb`).
2. Runtime > Change runtime type: **L4**. For a comparison, repeat the whole run on another GPU type afterwards.
3. Runtime > View resources: note your compute unit balance.
4. Runtime > Run all. Allow Google Drive when asked. Keep the browser tab open.
5. When it ends, copy the block between `=== RESULT JSON BEGIN ===` and `=== RESULT JSON END ===` and send it back with the
   unit balance before and after.

The first cell pins the commit under test (`87ae6a90ef1e4b5827c004079434b6d6c50b983c`) and holds the settings. `SMOKE_ONLY = True` stops
after the check with a tiny network. `BUDGET_MINUTES` (default 60) stops new cases from starting; skipped ones are listed
under `not_run`.

A tiny network goes through every case first. If one of them fails there, the notebook stops before it measures.

**Time and cost, estimated:** about an hour on an L4 with the setup, 2 to 5 units. An A100 costs several times more an hour.
The first real run replaces these figures.

**If the session ends early,** open the notebook again on the same GPU type and choose Run all. Finished cases are read back
from `MyDrive/areneon-learner-matrix`, in a folder of their own for each commit, GPU type and set of settings.

## Reading the JSON

The notebook prints one block between `=== RESULT JSON BEGIN ===` and `=== RESULT JSON END ===` and downloads the
same text as `learner-gpu-matrix.json`. Paste either back.

- `environment`: GPU name and memory, driver, torch and CUDA versions, CPU count, commit.
- `environment.engine_table`: the table the encoder's input was made from (file, version, SHA-256). Compare only figures
  made with the same one.
- `baseline`, `best`: the baseline case and the case with the highest decisions per second.
- `cases`: one row per case, named `mb<micro-batch>-lp<workers>-<cache|nocache>-<precision>`, then
  `-minibatch<N>` for a minibatch override, `-<model>` for a model other than the run's, and `-graphs` with CUDA
  graphs on (`-stepgraphs` for the micro-batch steps alone):
  `status` (`ok`, `out_of_memory`, `unsupported` or `skipped_time_budget`), `decisions_per_second`,
  `median_seconds` (one generation-sized set), `peak_memory_gib`, `speedup_vs_baseline`, and `phase_share` and
  `phase_seconds` (the step breakdown: teacher fetch, frozen scoring, forward and loss, backward, copy,
  optimiser, other; taken from a separate synchronised run, so read them as shares), `minibatch_size`,
  `optimiser_steps_per_iteration`, `cuda_graphs`, `graph_scoring`, `graph_stats` and `teacher_fetch_detail`.
- `teacher_cache_build_seconds`: the one-time cost of building the cache.
- `equivalence`: per pair, `bit_identical` (every updated parameter equal to the bit),
  `parameter_max_abs_element`, `policy_kl_mean` and `policy_kl_max` (how far apart the two updated policies are on
  held-out decisions), `top1_agreement`, `parameter_relative_max`, `value_mse`, and `update_moved_policy_kl_mean`
  (how far one update moves the policy, to set the difference against). A difference far below the update's own
  movement, with top-1 agreement near 1, means the setting is equivalent for training.
- `raw`: the unabridged record.

The synthetic games are shorter than real ones, so the seconds are a floor for the same machine; compare GPUs by
the ratios and the step breakdown. `unsupported` means the GPU lacks the precision (TF32 needs an Ampere or newer
GPU), and `out_of_memory` means that case does not fit; both are results.

## From a checkout

```bash
python -m scripts.learner_production_benchmark --matrix quick --out matrix.json
python -m scripts.learner_production_benchmark --matrix standard --budget-seconds 3600 --out matrix.json
python -m scripts.learner_production_benchmark --matrix production --out matrix.json
```

`production` measures the M-D network under the training settings of `config/training/colab-speed-test-inputs.json` (two fresh
networks, no anchor, no teacher examples). The other profiles use the older M-C lineage's settings, and every result names
its `recipe` (`md` or `lineage`): never compare figures of the two.

`--matrix-loaders` and `--matrix-placement` set the worker counts and the data placement; the other options of the
benchmark (`--decisions`, `--iterations`, `--warmup`, `--profile-runs`, `--probe`) apply.
