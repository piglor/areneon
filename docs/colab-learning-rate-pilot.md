# The learning-rate pilot on Colab

`notebooks/learning-rate-pilot.ipynb` finds out which of two settings of the learner the sheet experiment uses. It trains
the same network with each of them on a rented Colab machine, 20 generations of 768 games each. Then both play the same
scripted player on the same teams. Synthetic data only, from the public repository and its public Releases.

What is played and the rule that decides stand in `config/experiments/learning-rate-pilot.json`, fixed before the first
game:

- **`steady`**: the learning rate stays at 30 micro, with 4 passes over each generation's games.
- **`rising`**: the learning rate climbs from 30 to 150 micro over 10 generations, with 2 passes.
- After every generation a check looks for a network that has collapsed. A setting that collapses is out.
- After generations 10 and 20 each network plays 1,000 games against the scripted player.
- A setting wins when it leads by at least 2 standard errors at generation 20. Without such a lead `steady` is used.

The pilot answers which setting to use. It does not say how strong the experiment's networks will be.

## Running it

1. Open the notebook in Colab by the link you were given. It has the form
   `https://colab.research.google.com/github/piglor/areneon/blob/COMMIT/notebooks/learning-rate-pilot.ipynb`, with a commit
   in place of `COMMIT`. Do not open it from a branch: the notebook there may be another version.
2. Runtime > Change runtime type: **L4**, high RAM on. Another GPU is refused.
3. Runtime > View resources: note your compute unit balance.
4. Runtime > Run all. Allow Google Drive when asked: the pilot does not start without it. Keep the browser tab open.
5. When it ends, look at the lines above the result block.
   - `THE PILOT IS FINISHED.`: copy the block between `=== RESULT JSON BEGIN ===` and `=== RESULT JSON END ===` and send it
     back with the unit balance before and after.
   - `THE PILOT IS NOT FINISHED.`: open the same link again, on the same day or later, and choose Run all. It goes on where
     it stopped.

**If you see an error and no result block, end the runtime yourself** (Runtime > Disconnect and delete runtime), or it keeps
costing units.

To try the setup alone first, set `SMOKE_ONLY = True` in the first cell: it installs everything and plays a few games with
both settings. Nothing is decided by it.

`COMMIT` and `MODULE` in the first cell belong together: do not change them.

| parameter | default | what it does |
| --- | --- | --- |
| `SMOKE_ONLY` | `False` | stop after the smoke |
| `SECOND_SEED` | `False` | train both settings once more from another start, which about doubles the time and the cost |
| `USE_DRIVE` | `True` | keep the pilot in `MyDrive/areneon-learning-rate-pilot`; without it a session that ends loses everything |
| `MAX_HOURS` | `10.0` | the pilot pauses after this time; one hour later the runtime is ended, whatever hangs |
| `DISCONNECT_AT_END` | `True` | end the runtime once the result is in Drive, so it stops costing units |

## Time and cost

Nobody has measured this pilot yet. From the estimates of the speed test, 40 generations would take **about 7 to 12 hours**,
so plan for two sessions. The seconds of every generation are in the result, so after the first session the rest can be
worked out.

Google publishes no fixed unit rate for an L4. Reports and our own earlier runs lie between 1.5 and 5 units an hour, which is
10 to 60 units for the pilot. To limit the cost of one session, set `MAX_HOURS` lower: only the generation that was being
played is lost.

## What is in your Drive meanwhile

A session can end at any time, so after every generation the notebook writes a packed copy of the training to
`MyDrive/areneon-learning-rate-pilot`. **These copies hold the networks being trained.** There are at most two for each
setting. When a setting is finished the notebook deletes its copies; only small files with results stay.

- Leave the folder alone until the pilot is finished.
- If you decide not to finish it, delete the folder yourself and empty the bin.
- The notebook asks for 5 GiB free in Drive before it starts.

## Which machines it accepts

It refuses to start, before installing anything, on another GPU than an L4, fewer than 8 vCPUs, less than 28 GiB of memory,
less than 22 GiB of it free, less than 40 GiB of free disk, a wrong pin, or a Drive that is not connected or has less than
5 GiB free. A refused runtime ends by itself a few minutes later, because nothing is lost with it.

## If a step fails

The steps after it are left out, the block is still printed with everything that was finished and the reason (`stopped_by`),
and the runtime ends once Drive has the results. Send the block back also then. Run all again goes on from the last finished
generation.

## What comes back

The result is also saved in Drive as `result.json`, beside the results of each setting.

- `verdict`: the setting to use (`winner`), whether it learned enough to start with (`start`), and `why`. There is no winner
  while the pilot is not finished.
- `runs`: for each setting and seed whether it is `finished` or `out` and why, its `hours`, its `scores` in the matches with
  their standard errors, and one row for each generation. `columns` names the figures of a row.
- `variants`: the two settings, as declared.
- `machines`: the machine of every session. `pins`: the commits of the native module, the native engine and Showdown, and the
  ledger.
- `notes`: what the result does not say.
- `stopped_by` and `stop_details`: why it stopped, when it did.
