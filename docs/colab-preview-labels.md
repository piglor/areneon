# Teaching Team Preview from tried choices on Colab

`notebooks/preview-labels.ipynb` plays 48,000 label games with a frozen network, trains a separate Team Preview network on them and
tests it. Synthetic data only. What it does and how the result is judged is in `docs/preview-labels-plan.md`.

**Run it only after the result of the practice experiment (`docs/colab-preview-practice.md`) is posted.**

## First: a smoke run

Open the notebook in Colab by the link you were given. It has the form
`https://colab.research.google.com/github/piglor/areneon/blob/COMMIT/notebooks/preview-labels.ipynb`, with a commit in place of
`COMMIT`. Pick an **L4** runtime (Runtime > Change runtime type), set `SMOKE_ONLY = True` in the first cell and choose Runtime > Run all. It installs everything, makes the real teams and runs every
step with a tiny random network. It needs no upload and no Drive. Expect about 40 minutes and 1 to 2 units (up to 4 at the highest
rate we have seen). Then end the runtime yourself (Runtime > Disconnect and delete runtime).

It does not test Drive, the delete question or the automatic end of the runtime.

## Then: two files

1. `preview-practice-weights.zip` with the network. If it is still in the Drive folder `areneon-preview-practice`, leave it there. If
   not, make it again as `docs/colab-preview-practice.md` says.
2. `preview-labels-inputs.zip` (about 5 MB). If you were given it with its SHA-256, upload that one. It holds the finished test's games, and the hashes of all earlier teams. Make it on your own
   machine, in your clone of the repository:

```bash
uv run --no-sync python scripts/preview_labels.py pack
```

It reads `.tmp/preview-opponent-test` and `.tmp/datasets`, writes to `.tmp/` and uploads nothing. Upload the file to a folder
`areneon-preview-labels` in your own Google Drive.

## The full run

1. Open the same link again, with `SMOKE_ONLY = False`.
2. Runtime > Change runtime type: **L4**. The games use its 12 processor cores, the training its GPU.
3. Runtime > View resources: note your compute unit balance, and put the units per hour it shows in `UNITS_PER_HOUR`.
4. Set `PRACTICE_RESULT_IS_POSTED = True`. The notebook refuses to start without it.
5. Runtime > Run all. Allow Google Drive. Keep the browser tab open.
6. At the end, answer whether to delete the uploaded files. Send back the lines the result cell prints and the unit balance before
   and after.

| parameter | default | what it does |
| --- | --- | --- |
| `SMOKE_ONLY` | `False` | only check the setup |
| `PRACTICE_RESULT_IS_POSTED` | `False` | your confirmation that this experiment may start |
| `MAX_HOURS` | `12.0` | this session plays no longer than this |
| `UNITS_PER_HOUR` | `5.0` | counts the units; the default is cautious |
| `FOLDER` | `None` | your Google Drive; elsewhere, a folder that holds both files |
| `DISCONNECT_AT_END` | `True` | end the runtime, and its cost, at the end |

## Time and cost

These are estimates; the notebook prints a real one after the first minutes of each step.

| step | expected time |
| --- | --- |
| checks and install | 15 to 25 minutes |
| teams | 5 to 10 minutes, again in every session |
| 48,000 label games | 3 to 6 hours |
| training six networks | under 1 hour |
| G1 and G2 | 10 minutes |
| two matches, 10,000 games | 1 hour |

That is 5 to 8 hours and 10 to 15 units at the 1.7 to 1.9 units an hour that users report for an L4, or about 40 at 5 an hour. A
failed gate ends it earlier. The notebook counts hours times `UNITS_PER_HOUR` over all sessions. It checks the count, and
`MAX_HOURS`, before every step, ends a game or training step that runs into the limit, and stops at 80 units.

## If the session ends, or something fails

Finished games and steps are in the Drive folder. Open the notebook again and choose Run all: it goes on from there.

| what fails | what the notebook does | the runtime |
| --- | --- | --- |
| fetching the commit or a check in the first two cells | stops there with the reason; nothing goes to Drive yet | **keeps costing units until you end it** (Runtime > Disconnect and delete runtime) |
| the install or any later step | prints the last lines of what failed, copies what is finished and the log to Drive | ends by itself |
| one copy to Drive | says so, plays on and tries again two minutes later | goes on |
| saving a finished step or a trained network | tries again for 5 minutes, then stops with the reason | ends by itself |
| 15 copies in a row (half an hour), or the last copy | stops, tries the last copy for 5 more minutes, then offers the complete file as a download | waits 20 minutes for the download, then ends by itself. **Check that it did,** or end it by hand |
| you stop a cell yourself | keeps what is finished; later cells do not run | **keeps costing units until you end it** |

After a failure the result cell prints a block too, between the same two marker lines: `failure` with the last lines of the command
that failed, its exit status, its minutes and the step's name, and `finished_units_kept`, the finished units of each part counted in
the Drive folder. **Copy it back.** The whole log is `failed-DATE-TIME/session.log` in the run's Drive folder. The smoke keeps it on
the runtime, in `preview-labels-smoke/`.

Finished games belong to the notebook that played them. Go on with the same link: a newer notebook starts the experiment again,
says that it found older games, and leaves them where they are.

Drive gets at most 10 minutes to finish at the end, and the last cell never keeps the runtime longer than 45 minutes. "Ends by
itself" needs `DISCONNECT_AT_END = True`, the default.

## Which machines it accepts

It refuses to start, before installing anything, on fewer than 8 vCPUs, less than 20 GiB of memory or 25 GiB of free disk, or on a
missing, damaged or wrong upload.

It starts one game process for each processor, or fewer when the free memory is short, and prints how much each one needed.

## Games on a rented machine, training on Colab

The games need processors and the training a GPU, so they can run in different places. On a rented Linux machine with 48 processors,
root and Python 3.12, put both files into one folder and run this from an empty folder:

```bash
sudo apt-get install -y python3-venv git
sudo python3 -m venv env
sudo env/bin/python PATH_TO_CLONE/tests/scripts/run_notebook.py PATH_TO_CLONE/notebooks/preview-labels.ipynb \
  'FOLDER="/path/to/folder"' UNITS_PER_HOUR=0.1 PRACTICE_RESULT_IS_POSTED=true
```

Without a GPU it stops after the label games and says so. Copy its folder `run-...` into `areneon-preview-labels` in your Drive and run
the notebook in Colab: it goes on with the training. The run's folder has the same name in both places as long as the notebook is the
same.

## What comes back

- The verdict in words, with what it means.
- One JSON block: `training` (errors per pass, the learning curve, every network), `g1`, `g2`, `g3` and `blind` as far as they were
  played, `sessions` and `code`.

## Deleting the weights

The networks this notebook trained are deleted from your Drive folder and from the runtime when the experiment is finished. The last
cell then asks about the two uploaded files. Without an answer within 10 minutes they stay.

**Everything deleted from Drive, the trained networks too, stays in the Drive bin for 30 days** unless you empty it.
