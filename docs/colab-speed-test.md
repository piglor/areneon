# The speed test on Colab

`notebooks/speed-test.ipynb` measures how many more decisions per core-hour the native arm makes than the Showdown arm,
on a rented Colab machine. Both arms run on the same machine in the same session, so the ratio holds whatever the
processor is. Synthetic data only, from the public repository and its public Releases.

The numbers belong to the machine they were measured on. Compare the two arms of one run; never compare a figure with one
from another machine or from an earlier local window. The result is a measurement, not a window verdict: a verdict needs
every setting of its plan, and this test plays one setting per arm.

## Running it

1. Open the notebook from GitHub in Colab (File > Open notebook > GitHub, `piglor/areneon`, `notebooks/speed-test.ipynb`).
2. Runtime > Change runtime type: **L4**, high RAM on.
3. Runtime > View resources: note your compute unit balance.
4. Runtime > Run all. Allow Google Drive when asked. Keep the browser tab open.
5. When it ends, copy the block between `=== RESULT JSON BEGIN ===` and `=== RESULT JSON END ===` and send it back with
   the unit balance before and after.

To try the setup alone first, set `SMOKE_ONLY = True` in the first cell: install and smoke, about 30 minutes, nothing
measured.

| parameter | default | what it does |
| --- | --- | --- |
| `SMOKE_ONLY` | `False` | stop after the smoke |
| `USE_DRIVE` | `True` | keep each finished run in `MyDrive/areneon-speed-test`, so a later session goes on |
| `MAX_HOURS` | `3.0` | no new pair of runs starts when it would finish later than this |
| `DISCONNECT_AT_END` | `True` | end the runtime once the result is in Drive, so it stops costing units |

## What it plays

One native setting (2 threads, 3 workers) against one Showdown setting (4 game processes, the stronger baseline), in three
pairs of runs. A run is one cold and one warm generation of 2,304 games. Both arms of a pair play
the same games and every pair plays others, so the interval over the pairs covers the machine's noise and the choice of
games. The order inside a pair alternates, so a slow drift of the machine does not favour one arm.

| step | expected time |
| --- | --- |
| fetch, checks, install | 15 to 25 minutes |
| smoke | 5 to 10 minutes |
| two pairs of weights | 20 to 40 minutes |
| three pairs of runs | 25 to 45 minutes each |

These times are estimates; the first real run replaces them. If the machine is slow, the time limit leaves the third pair
out and the result says so: two pairs give a ratio with a wide interval, one pair gives no interval.

## Cost

Google publishes no fixed unit rate, so both figures here are estimates:

- users report about 1.5 to 1.7 units an hour for an L4;
- our own earlier L4 runs cost about 2 to 4 units for 30 to 45 minutes, which is 4 to 5 an hour.

Budget up to 15 units for 3 hours. The balance before and after gives the real number. An A100 costs several times more an
hour and helps little, because the test counts processor time.

## Which machines it accepts

It refuses to start, before installing anything, on fewer than 8 vCPUs, less than 24 GiB of memory or 40 GiB of free disk,
no GPU, or a wrong pin.

- **12 vCPUs or more** (what users report for a high-RAM L4): as planned.
- **8 to 11 vCPUs**: the same settings run and give a valid ratio, with a caution. The Showdown arm keeps more cores busy
  than the native arm, so on a small machine its processes share physical cores more, which costs it processor time and can
  make the ratio look better than on a larger machine. The notebook prints a note, and the result records the vCPU count.

It also stops when more than 1% of the native arm's games are routed to Showdown. The expected share is 0.

## If the session ends early

Open the notebook again and choose Run all. Finished pairs are read back from Drive and are not played again. A pair is
only ever two runs of one machine: when a new session gets another machine, a half-finished pair starts again. The weights
are never stored in Drive, so a new machine makes them again. Without Drive, results last as long as the runtime.

## What comes back

- `ratio`: native over Showdown, decisions per core-hour. The main number is `warm` (the warm generations); apart from it, `cold` (the first one) and
  `amortised` (a run of `amortised_generations` generations with its restarts). Each has the mean of the pairs and a 95%
  interval (`low`, `high`) over the pairs.
- `routed_share_ppm`: the largest share of native games that Showdown played, in parts per million.
- `arms`: per arm, over the warm generations, `decisions_per_core_hour` (with
  `cold_decisions_per_core_hour` apart), `cpu_ms_per_decision`, `cpu_ms_per_game`,
  `games_per_hour`, `mean_busy_cores` and `warm_role_cpu_ms` (CPU per generation by process role).
- `learner`: seconds per generation of the learner's phases (`play`, `load`, `train`) on this GPU, and the GPU use while
  the weights were made (`gpu`).
- `machines`: processor, vCPUs, memory, GPU, driver; `runs`: every generation's counts and the machine's stolen time
  (`steal_permille`) and GPU use during the run (`gpu`: mean and highest percent, highest memory);
  `void`: runs that were played again, with the reason.
- `notes`: what to know beside the ratio, also printed above the block: what the interval covers, whether the pairs come
  from different machines, and a warning for any run in which other users of the machine took 2% or more of its processor
  time.
