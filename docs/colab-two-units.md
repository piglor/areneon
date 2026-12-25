# Two play units on one GPU, on Colab

`notebooks/two-units-one-gpu.ipynb` answers three questions on one rented L4. Synthetic data only, from the public
repository and its public Releases. A play unit is one call of the generation launcher: a play process, its workers and an
inference service of its own.

1. **Does a second unit on the same GPU pay?** Two units play at the same time, each with half of the processors. Their
   decisions per second together are divided by those of one unit with all processors.
2. **How many seconds of a generation's play stay when it has fewer games?** One unit plays 768, 384 and 192 games. The line
   through the three times gives the seconds that would be left with no games at all.
3. **Does a unit play the same games beside another one?** The first unit of the pair plays the same games as the unit of 384
   games alone, and every record of a game is compared byte for byte.

The numbers belong to the machine they were measured on. Never compare a figure with one from another machine.

## Running it

1. Open the notebook in Colab by the link you were given. It has the form
   `https://colab.research.google.com/github/piglor/areneon/blob/COMMIT/notebooks/two-units-one-gpu.ipynb`, with a commit in
   place of `COMMIT`. Do not open it from a branch: the notebook there may be another version.
2. Runtime > Change runtime type: **L4**, high RAM on. Another GPU is refused.
3. Runtime > View resources: note your compute unit balance.
4. Runtime > Run all. Allow Google Drive when asked. Keep the browser tab open. It takes about 80 minutes.
5. When it ends, copy the block between `=== RESULT JSON BEGIN ===` and `=== RESULT JSON END ===` and send it back with
   the unit balance before and after.

**If you see an error and no result block, end the runtime yourself** (Runtime > Disconnect and delete runtime), or it keeps
costing units.

`COMMIT` and `MODULE` in the first cell belong together: do not change them, nor `REGIMES`.

| parameter | default | what it does |
| --- | --- | --- |
| `SMOKE_ONLY` | `False` | every step with an eighth of the games: a check of the setup, nothing measured |
| `USE_DRIVE` | `True` | keep each finished step in `MyDrive/areneon-speed-test`, so a later session goes on |
| `MAX_HOURS` | `2.0` | a step that would finish later is left out, and one that still plays then is stopped; half an hour later the result so far is printed and the runtime is ended, once Drive has the results or has not answered for 20 minutes |
| `DISCONNECT_AT_END` | `True` | end the runtime once the result is in Drive, so it stops costing units |

## What it plays

| step | expected time |
| --- | --- |
| fetch, checks, install | 15 to 25 minutes |
| two small generations of the training loop, which make the networks | 5 to 10 minutes |
| one unit, 768 games | 15 minutes |
| two units at the same time, 384 games each | 14 minutes |
| one unit, 384 games | 12 minutes |
| one unit, 192 games | 9 minutes |
| **in all** | **about 80 minutes**, 14 more if the pair is repeated |

These are estimates: the parts were timed apart, on an L4, and never in this combination. Every step is a cold and a warm
generation, and only the warm one is read.

The launcher plays only with networks made under the same run config. So one small training run makes them, and every size
plays with a copy whose records name that size's config. Each copy carries a marker file. It holds no run config and no
learner state, so neither the training loop nor the results archive takes it for a run. All of them are deleted at the end.

## How the result is read

The limits stand in `config/experiments/two-units-one-gpu.json` and were set before any run.

- **The second unit:** below 1.2 times one unit's decisions per second, one unit for each GPU stays; from 1.2 to 1.6 it is
  useful, but has to be measured on the machine meant for production; from 1.6 on, several units for each GPU are the first
  choice. When the range crosses a limit, the pair plays once more if there is time, and else the answer is "not decided".
- **The seconds that stay:** they are given with a 95% range. When the range is wider than 100 seconds, or when its two ends
  lead to different answers, the result is "not decided".
- **The same games:** one differing record, a missing one, or a failed check of a service means that units may not share a GPU.

## Cost

Google publishes no fixed unit rate. Users report about 1.5 to 1.7 units an hour for an L4; our own earlier runs cost 4 to 5
an hour. For 80 minutes that is 2 to 7 units, and at most 13 for the 2.5 hours after which the runtime is ended.

## Which machines it accepts

An L4 with at least 8 vCPUs, 28 GiB of memory, 22 GiB of it free and 40 GiB of free disk. A refused runtime ends by itself after
a minute, because nothing was measured on it yet.

## If something fails

A step that fails does not stop the others: its reason and the last lines of its log are in the block under
`without_result`. If the install or the networks fail, the block says why under `stopped_by`, and the logs are kept in Drive
beside the results. Open the notebook again and choose Run all to go on: finished steps are not played again.
