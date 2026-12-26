# Two questions about the learner, on Colab

`notebooks/learner-paths.ipynb` answers two questions on one rented L4. Synthetic data only, from the public repository and its
public Releases. The rules by which the answers are read stand in `config/experiments/learner-paths-one-gpu.json`. They were
fixed before any run, and the notebook prints them before it measures anything.

1. **Should the learner that shares its parts be the recommended default?** `--learner-shared-parts` scores a turn's real
   candidates alone and computes each different action once. Both learners train on the games of one played generation, in parts
   of 64, 128 and 256 decisions, today's learner also with CUDA graphs; the fastest setting of each side is then timed on all games. The answer is yes when
   the new one is faster, repeats bit for bit, reserves no more memory and agrees with today's gradients.
2. **Does it pay to encode finished games while others are still played?** The training loop runs four times on the same games:
   without the early loader, twice with it, and without it again. The answer is yes when load and play together get shorter in
   both pairs and play takes at most 5% longer.

An answer can also be "not decided": when something was not measured, or when the machine itself moves more than the limit.
The generations have 384 games, fewer than a training run's, so the seconds are not those of a real run. Never compare them
with another machine's.

## Running it

1. Open the notebook in Colab by the link you were given. It has the form
   `https://colab.research.google.com/github/piglor/areneon/blob/COMMIT/notebooks/learner-paths.ipynb`, with a commit in place of
   `COMMIT`. Do not open it from a branch: the notebook there may be another version.
2. Runtime > Change runtime type: **L4**, high RAM on. Another GPU is refused.
3. Runtime > View resources: note your compute unit balance.
4. Runtime > Run all. Allow Google Drive when asked. Keep the browser tab open. It takes about 90 minutes.
5. When it ends, copy the block between `=== RESULT JSON BEGIN ===` and `=== RESULT JSON END ===` and send it back with the
   unit balance before and after.

**If you see an error and no result block, end the runtime yourself** (Runtime > Disconnect and delete runtime), or it keeps
costing units.

`COMMIT` and `MODULE` in the first cell belong together: do not change them.

| parameter | default | what it does |
| --- | --- | --- |
| `SMOKE_ONLY` | `False` | every step with a quarter of the games: a check of the setup, nothing measured |
| `USE_DRIVE` | `True` | save each finished step in `MyDrive/areneon-speed-test`, so its result is not lost; a new runtime still starts from the beginning |
| `MAX_HOURS` | `1.9` | a step that would finish later is left out, and one that still runs then is stopped; half an hour later the result so far is printed and the runtime is ended, once Drive has the results or has not answered for 20 minutes |
| `DISCONNECT_AT_END` | `True` | end the runtime once the result is in Drive, so it stops costing units |

## Running it without a browser

A program that runs the cells in order on a Colab machine needs two parameters changed: `USE_DRIVE = False`, because Drive asks a
person, and `DISCONNECT_AT_END = False`. Everything to keep is then in one folder beside the clone,
`speed-test-results/learner-paths-<commit>-<config>-<machine>/`: one file for each finished step, `void-<step>.json` with the reason
for each that has no result, the logs of a failed install, and at the end `result.json`, the same block that is printed.

**With `DISCONNECT_AT_END = False` the notebook never ends the machine.** The program that started it has to: allow it
`MAX_HOURS` and another hour, and end it in every case, or it keeps costing units.

## What it runs

| step | expected time |
| --- | --- |
| fetch, checks, install | 15 to 25 minutes |
| two generations of the training loop | 13 minutes |
| both learners on the games of the second one | 20 minutes |
| the loop three times more: twice with the early loader, once without | 12 minutes each |

All of these are estimates. When the time runs short, the later runs of the loop are left out, so the first question is
answered first.

## Cost

Google publishes no fixed unit rate. In December 2026 our account showed 2.73 units an hour for an L4. At that rate 90 minutes cost
about 4 units, and the 2.4 hours after which the notebook ends the runtime about 7. A runtime that another program ends after
2.9 hours costs at most about 8.

## Which machines it accepts

An L4 with at least 8 vCPUs, 28 GiB of memory, 22 GiB of it free and 40 GiB of free disk. A refused runtime ends by itself after a
minute, because nothing was measured on it yet.

## If something fails

A step that fails does not stop the others: its reason and its last output are in the block under `without_result`. If the
install fails, the block says why under `stopped_by`, and its log is kept in Drive beside the results.
