# Practice games at Team Preview on Colab

`notebooks/preview-practice.ipynb` tests whether playing 128 practice games before choosing a Team Preview beats the frozen
network's own choice. Synthetic data only. What it plays and how the result is judged is in `docs/preview-practice-plan.md`.

## First: a smoke run

Open the notebook in Colab by the link you were given. It has the form
`https://colab.research.google.com/github/piglor/areneon/blob/COMMIT/notebooks/preview-practice.ipynb`, with a commit in place of
`COMMIT`. Colab may warn that the notebook comes from GitHub. Pick an **L4** runtime (Runtime > Change runtime type), set
`SMOKE_ONLY = True` in the first cell and choose Runtime > Run all. It installs everything and plays 52 games with a tiny random
network. It needs no upload and no Drive. Expect about 25 minutes and 1 unit (up to 2 at the highest rate
we have seen). It ends with a result block that says `"smoke_only":true`; its numbers mean nothing. Then end the runtime
yourself (Runtime > Disconnect and delete runtime).

It does not test Drive, the delete question or the automatic end of the runtime: those exist only in the full run.

## Then: the file with the network

If you were given a ready `preview-practice-weights.zip` with its SHA-256, upload that one and skip the command below.

Make the file with the network and the evaluation teams on your own machine. It plays nothing and takes seconds:

```bash
uv run --no-sync python scripts/preview_practice.py pack
```

Run it in your clone of the repository. It reads the training run from `.tmp/runs/l1/public-l1-lineage-001` and the evaluation
teams from `.tmp/datasets`; `--run-dir` and `--datasets` name other places. It packs only the two checkpoints the design names, the
run config and those datasets, each with its SHA-256, into
`.tmp/preview-practice-weights.zip` (about 90 MB). It uploads nothing.

Then make a folder `areneon-preview-practice` in your own Google Drive and upload the file there. Keep it private.

## The full run

1. Open the same link again, with `SMOKE_ONLY = False`.
2. Runtime > Change runtime type: **L4**. The GPU is not used; that machine is picked for its 12 processor cores.
3. Runtime > View resources: note your compute unit balance, and put the units per hour it shows in `UNITS_PER_HOUR`.
4. Runtime > Run all. Allow Google Drive. Keep the browser tab open.
5. At the end, the notebook asks whether to delete the uploaded weights. **Click "Keep them" if you will run the label experiment
   (`docs/colab-preview-labels.md`) next: it needs the same file and asks again when it is finished.** Without
   an answer within 10 minutes the file stays.
6. Send back the lines the result cell prints and the unit balance before and after.

| parameter | default | what it does |
| --- | --- | --- |
| `DESIGN` | `"preview-practice"` | what is played: `"preview-practice-schedule"` is the shorter version that drops weak choices early (`docs/preview-practice-schedule-plan.md`, 28,800 games). It needs a link whose `COMMIT` line has that file |
| `SMOKE_ONLY` | `False` | only check the setup |
| `MAX_HOURS` | `10.0` | this session plays no longer than this |
| `UNITS_PER_HOUR` | `5.0` | counts the units; the default is cautious |
| `FOLDER` | `None` | your Google Drive; elsewhere, a folder that holds the packed file |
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

## On a rented machine without Colab

The same notebook runs on any Linux machine with Python 3.12, root and the limits below. On 48 processors the games take about 1
to 2 hours (an estimate). Copy the packed file into a folder there, clone the repository, and run this from an empty folder:

```bash
sudo apt-get install -y python3-venv git
sudo python3 -m venv env
sudo env/bin/python PATH_TO_CLONE/tests/scripts/run_notebook.py PATH_TO_CLONE/notebooks/preview-practice.ipynb \
  'FOLDER="/path/to/folder"' UNITS_PER_HOUR=0.1
```

`PATH_TO_CLONE` is a clone at the commit of the link. The results go to that folder. `UNITS_PER_HOUR=0.1` keeps the count of Colab
units out of the way. The same command goes on
after a stop. Delete the packed file and the machine when you have the result.

## Which machines it accepts

It refuses to start, before installing anything, on fewer than 8 vCPUs, less than 20 GiB of memory or 15 GiB of free disk, on a
missing or damaged upload, or on a file that holds another network.

## If the session ends early

Open the notebook again and choose Run all. Finished games are read back from Drive and are not played again; at most the last
few minutes are lost. Use the same link: a newer version of the notebook may start from zero. It then says that it found older games,
which are kept, not counted and not deleted. No score is shown before every game is played.

## When something fails

| what fails | what the notebook does | the runtime |
| --- | --- | --- |
| fetching the commit or a check in the first two cells | stops there with the reason; nothing goes to Drive yet | **keeps costing units until you end it** (Runtime > Disconnect and delete runtime) |
| the install, a game process or the result step | prints the last lines of what failed, copies the finished games and the log to Drive, skips the rest | ends by itself |
| one copy to Drive | says so, plays on and tries again two minutes later | goes on |
| 15 copies in a row (half an hour), or the last copy | stops the games, tries the last copy for 5 more minutes, then offers the complete file as a download | waits 20 minutes for the download, then ends by itself. **Check that it did,** or end it by hand |
| you stop a cell yourself | makes a last copy; later cells do not run | **keeps costing units until you end it** |

Drive gets at most 10 minutes to finish at the end, and the last cell never keeps the runtime longer than 45 minutes. "Ends by
itself" needs `DISCONNECT_AT_END = True`, the default. What was printed stays in the browser tab. Run all goes on from the
finished games.

After a failure the result cell prints a block too, between the same two marker lines: `failure` with the last lines of the command
that failed, its exit status, its minutes and the step's name, and `finished_units_kept`, the finished units counted in the Drive
folder. It holds no score. **Copy it back.** The whole log is `failed-DATE-TIME/session.log` in the run's Drive folder. The smoke has
no Drive folder, so its log stays on the runtime, in `preview-practice/session.log`.

A single game that cannot be played to its end does not stop the run. It is counted, and `docs/preview-practice-plan.md` says what it
means for the result.

## What comes back

- The verdict in words: pass, stop, in between or invalid, with the gain and its interval in points of win rate.
- One JSON block: `gain` (the main number), `gain_by_half`, `gain_by_rounds`, `gain_of_the_top_choice`, `fallbacks`,
  `forfeits`, `incidents`, `opponent_draws` (how many drawn opponents were refused), `hidden_set_check`, `sessions`, and
  `speed_of_this_machine_only`.
- `speed_of_this_machine_only` says how many of the timed decisions finished within 60 seconds. It measures the Colab machine
  and nothing else.

## Deleting the weights

The last cell asks once every game is played. "Delete" removes the file from the Drive folder; Google keeps it in the bin for 30
days unless you empty it. Without an answer within 10 minutes the file stays, and the runtime ends. The runtime's own copy is
always deleted.
