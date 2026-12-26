# The learning-rate pilot on Colab

`notebooks/learning-rate-pilot.ipynb` helps to find out which of two settings of the learner the sheet experiment uses. One
session on a rented Colab machine trains one setting, 20 generations of 768 games, and prints one result block. Run it once
for each setting and send both blocks back; they are compared afterwards. Synthetic data only, from the public repository and
its public Releases.

What is played and the rule that decides stand in `config/experiments/learning-rate-pilot.json`, fixed before the first
game:

- **`steady`**: the learning rate stays at 30 micro, with 4 passes over each generation's games.
- **`rising`**: the learning rate climbs from 30 to 150 micro over 10 generations, with 2 passes.
- After every generation a check looks for a network that has collapsed. A setting is out when the same network has an alarm
  in two generations in a row, or has one at generation 20. Numbers that are not finite end it at once. A single earlier
  alarm is only reported.
- A setting is also out when the updates of its Battle network are too large 3 generations in a row: more than 60% of them
  clipped, or a KL divergence above 0.2. A value that is not a finite number counts as above the limit.
- If both settings are out, there is no winner.
- After generations 10 and 20 the network plays 1,000 games against a scripted player. Both settings play the same teams from
  the same seats. The games they train on differ.
- With more than 1% forfeits or more than 10% ties in a match of a setting that is still in, there is no verdict.
- A lead of at least 2 standard errors at generation 20 wins, whatever the scores are. When both settings were also trained
  with the second seed, the leader has to lead with each seed.
- Without such a lead, and with a setting above 85% of the points there, generation 10 decides in the same way: so close to
  the top a match can hardly separate two networks.
- If a setting is above 85% at generation 10 too, or no lead is found, `steady` is used.
- The experiment starts with the winner only if it gained at least 2 standard errors from generation 10 to 20, or is above
  85% at generation 20.

The two sessions may get different machines with the same kind of GPU: only points are compared, never time. The pilot answers which setting to use. It
does not say how strong the experiment's networks will be.

## Running it

1. Open the notebook in Colab by the link you were given. It has the form
   `https://colab.research.google.com/github/piglor/areneon/blob/COMMIT/notebooks/learning-rate-pilot.ipynb`, with a commit
   in place of `COMMIT`. Do not open it from a branch: the notebook there may be another version.
2. To be safe, choose File > Save a copy in Drive and go on in the copy. Colab then saves the printed text with it.
3. Runtime > Change runtime type: **L4**, high RAM on. An **A100** is accepted too if you set `GPU = "A100"` in the first
   cell. **Both settings have to run on the same kind of GPU**: blocks of different ones are not compared.
4. Runtime > View resources: note your compute unit balance.
5. In the first cell set `SETTING = "steady"`, or `"rising"` in the other session.
6. Runtime > Run all. Keep the browser tab open.
7. When it ends, copy the block between `=== RESULT JSON BEGIN ===` and `=== RESULT JSON END ===` and send it back with the
   unit balance before and after.

**THE RUNTIME ENDS BY ITSELF 60 MINUTES AFTER THE BLOCK. COPY THE BLOCK BEFORE YOU CLOSE THE TAB.** So you can start it and go
to sleep. The block should stay in the open tab when the runtime has ended, but Colab's documentation does not promise that.
The copy of step 2 is the safeguard.

**If you see an error and no result block, end the runtime yourself** (Runtime > Disconnect and delete runtime), or it keeps
costing units.

To try the setup alone first, set `SMOKE_ONLY = True` in the first cell: it installs everything and plays a few games. Nothing
is decided by it.

| parameter | default | what it does |
| --- | --- | --- |
| `SETTING` | `"steady"` | the setting this session trains: `"steady"` or `"rising"` |
| `GPU` | `"L4"` | the GPU this runtime has: `"L4"` or `"A100"`; another one than named here is refused, and both settings need the same |
| `SECOND_SEED` | `False` | train this setting once more, from another start; useful only for both settings |
| `SMOKE_ONLY` | `False` | stop after the smoke |
| `KEEP_PROGRESS_IN_DRIVE` | `False` | see "Keeping the progress in Drive" |
| `MAX_HOURS` | `10.0` | the training stops after this time; if it hangs, the block is printed one hour later |
| `KEEP_RUNTIME` | `False` | `True`: the runtime does not end by itself, and costs units until you end it |
| `WITHOUT_BROWSER` | `False` | see "Running it without a browser" |
| `MICRO_BATCH` | `64` | the learner takes each minibatch in parts of this many decisions, to stay within the GPU's memory; it changes only the rounding of the weights and the speed, but blocks with different numbers are not compared |

`MICRO_BATCH`, `COMMIT` and `MODULE` belong together: do not change them.

## Running it without a browser

A program that runs the cells in order on a rented machine sets `WITHOUT_BROWSER = True` and `GPU`, and leaves
`KEEP_PROGRESS_IN_DRIVE` off, because Drive asks a person. Everything to keep is then beside the clone: the finished steps in
`pilot-results/`, the logs of a stop in `pilot-results/evidence/`, and the printed block as `learning-rate-pilot.json`. None of
them holds a network or a game. After a stop the program that runs the cells ends with an error.

**With `WITHOUT_BROWSER = True` the notebook never ends the machine.** The program that started it has to: allow it `MAX_HOURS`
and an hour and a half more, and end it in every case, or it keeps costing money. The networks are not fetched, so a machine
that is lost costs the whole setting.

## Time and cost

**Estimated, not measured:** 1.5 to 6.5 hours for one setting, with its matches. After generation 2 the notebook prints when it
expects to end, and stops there if the setting would not fit into `MAX_HOURS`.

Google publishes no fixed unit rate for an L4. Reports and our own earlier runs lie between 1.5 and 5 units an hour, which is
about 2 to 33 units for one setting, plus up to 5 for the last hour before the runtime ends. End it yourself once you have the
block (Runtime > Disconnect and delete runtime) to save that hour. For an A100 neither the units
an hour nor the pilot's speed were measured, and the settings of the play it uses there are not tuned.

## Keeping the progress in Drive

By default nothing goes to your Drive, and Drive is not even connected. If the session is cut off, this setting starts from the
beginning; the other setting's result is not touched.

With `KEEP_PROGRESS_IN_DRIVE = True`:

- **What is stored:** packed copies of the training of this setting, after every generation. **They hold the networks being
  trained.** They lie in `MyDrive/areneon-learning-rate-pilot`, in your own private Drive. The notebook shares nothing.
- **What it gives:** a session that is cut off costs about one generation. Open the same link again, with the same settings in
  the first cell, and choose Run all.
- **When it is deleted:** the notebook deletes the copies when the setting is finished. Drive keeps deleted files in its bin
  until you empty it, and the notebook cannot do that for you. If you never finish the setting, delete the folder yourself.
- It needs 5 GiB free in Drive and does not start without them.
- The runtime also ends when Drive has not confirmed the last files. The copies are written in turn over two files, so an
  earlier whole copy is still there.

## What stays on the machine

The networks that are trained, the games and the logs stay on the rented machine and are deleted with the runtime. What leaves
it is the result block, which holds figures, the pins, facts about the machine and, after a stop, the end of the log. Copies of
the network go to your own Drive only with `KEEP_PROGRESS_IN_DRIVE = True`, which is off by default.

## Which machines it accepts

It refuses to start, before installing anything, on another GPU than `GPU` names, fewer than 8 vCPUs, less than 28 GiB of memory,
less than 22 GiB of it free, less than 40 GiB of free disk, or a wrong pin. The block then says why, and the runtime ends 60
minutes later: end it yourself and choose the right one.

## If a step fails

The steps after it are left out. The block is still printed, with what was finished, the reason (`stopped_by`) and the last
lines of the log (`log`), and the runtime ends 60 minutes later. The whole logs, the times of each phase and the GPU's use are
copied to `pilot-results/evidence` on the machine, without networks or games. Send the block back also then. While the runtime
lasts, Run all goes on from the last finished generation.

## What comes back

- `setting`, `seed`, `finished`, `out`: what was trained, whether it is finished, and why it is out if it collapsed.
- `scores`: for the matches after generations 10 and 20, the points of every pair of games, the wins, losses, ties and
  forfeits of each side, and the mean number of turns.
- `generations`: one row of figures for each generation, with the names in `columns`.
- `alarms`: every alarm of the check for a collapsed network, also those that ended nothing.
- `rescore`: for each generation, what the second scoring of a sample of its decisions saw: `sampled`, `differing` (another
  action), and the largest difference of a probability with its limit, in parts per million.
- `pins` and the hashes of the declaration and the evaluation teams: blocks are only compared when these are the same.
- `machine`: the machine of this session.
- `micro_batch`: the parts the learner took its minibatches in.
- `native_profile`: the settings of the play, which belong to the kind of GPU.
- `memory_check`: what the learner's largest minibatch needed of the GPU's memory in the smoke, for each size of its parts, and
  what was left. With too little left the training does not begin.
- `failed_starts`: every start of the training loop that failed, also one that a later start made good: the exit status, the last
  it wrote, the generation and phase it was in, the GPU's memory, and the free disk and main memory.
- `failed_smoke_starts`: the same for the smoke before the training. After such a start the training does not begin, also when a
  later start made it good: the reason comes first. To try it again, begin with a new runtime.
- `stopped_by`, `stop_details`, `log`, `files_kept`: why it stopped, when it did, and the names of the logs that were kept.

There is no verdict in one block. The two blocks, each saved as a file, are compared with:

```bash
python3 -m scripts.learning_rate_pilot compare steady.json rising.json
```
