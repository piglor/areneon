# Practice games at Team Preview on Colab

`notebooks/preview-practice.ipynb` tests whether playing 128 practice games before choosing a Team Preview beats the frozen
network's own choice. Synthetic data only. What it plays and how the result is judged is in `docs/preview-practice-plan.md`.

## Before the first run

Make the file with the network and the evaluation teams on your own machine. It plays nothing and takes seconds:

```bash
uv run --no-sync python scripts/preview_practice.py pack --run-dir RUN_DIR --datasets DATASETS_DIR
```

`RUN_DIR` holds `run-config.json` and `checkpoints/`. `DATASETS_DIR` holds the evaluation datasets the design names. The
command packs only the two checkpoints the design names, the run config and those datasets, each with its SHA-256, into
`.tmp/preview-practice-weights.zip` (about 90 MB). It uploads nothing.

Then make a folder `areneon-preview-practice` in your own Google Drive and upload the file there. Keep it private.

## Running it

1. Open the notebook from GitHub in Colab (File > Open notebook > GitHub, `piglor/areneon`, `notebooks/preview-practice.ipynb`).
2. Runtime > Change runtime type: **L4**. The GPU is not used; that machine is picked for its 12 processor cores.
3. Runtime > View resources: note your compute unit balance, and put the units per hour it shows in `UNITS_PER_HOUR`.
4. Runtime > Run all. Allow Google Drive. Keep the browser tab open.
5. At the end, answer whether to delete the uploaded weights. Send back the lines the result cell prints and the unit balance
   before and after.

To try the setup alone first, set `SMOKE_ONLY = True`. That needs no upload: a tiny random network plays a few games.

| parameter | default | what it does |
| --- | --- | --- |
| `SMOKE_ONLY` | `False` | only check the setup |
| `MAX_HOURS` | `10.0` | this session plays no longer than this |
| `UNITS_PER_HOUR` | `5.0` | counts the units; the default is cautious |
| `DISCONNECT_AT_END` | `True` | end the runtime, and its cost, at the end |

## Time and cost

These are estimates; the notebook prints a real one after the first minutes.

| step | expected time |
| --- | --- |
| checks and install | 10 to 20 minutes |
| 41,600 games | 3 to 6 hours |

Users report 1.7 to 1.9 units an hour for an L4, which makes 6 to 12 units. At 5 an hour it would be about 30. Colab does not
tell a notebook its balance, so the notebook counts hours times `UNITS_PER_HOUR` over all sessions and plays nothing more
once that reaches 50 units.

## Which machines it accepts

It refuses to start, before installing anything, on fewer than 8 vCPUs, less than 20 GiB of memory or 15 GiB of free disk, on a
missing or damaged upload, or on a file that holds another network.

## If the session ends early

Open the notebook again and choose Run all. Finished games are read back from Drive and are not played again; at most the last
few minutes are lost. No score is shown before every game is played.

If a game process fails, the notebook says so and stops. Run all goes on from the finished games.

## What comes back

- The verdict in words: pass, stop, in between or invalid, with the gain and its interval in points of win rate.
- One JSON block: `gain` (the main number), `gain_by_half`, `gain_by_rounds`, `gain_of_the_top_choice`, `fallbacks`,
  `forfeits`, `opponent_draws` (how many drawn opponents were refused), `hidden_set_check`, `sessions`, and
  `speed_of_this_machine_only`.
- `speed_of_this_machine_only` says how many of the timed decisions finished within 60 seconds. It measures the Colab machine
  and nothing else.

## Deleting the weights

The last cell asks once every game is played. "Delete" removes the file from the Drive folder; Google keeps it in the bin for 30
days unless you empty it. Without an answer within 10 minutes the file stays, and the runtime ends. The runtime's own copy is
always deleted.
