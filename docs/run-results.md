# Keeping the results of a rented run

A rented machine can disappear, so every committed generation of a run is copied to a private results bucket as soon as
it exists. Public runs only: a run that names public or own teams (`public_teams`, `private_pool`), or whose lineage starts with `private-`, is refused.

## The machine's credential

The owner makes it; it goes into the environment of the push command only. The run is another process, started without
it. It should be a temporary R2 credential limited to

- the results bucket and the prefix `results/<run_key>/`;
- the actions `PutObject`, `GetObject`, `HeadObject` and `ListObjectsV2`.

Every command below asks the bucket to delete a key that never exists, and refuses to go on unless that is refused
(`delete_allowed`). A bucket lock on `results/` is a second barrier.

The variables are `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_ENDPOINT_URL` and
`AWS_DEFAULT_REGION=auto`. One on a command line is refused.

## On the machine

Check the credential before the run starts. `--run-dir` may be the directory of the fetched inputs, which holds the run
config as well:

```bash
node packages/team-dataset/scripts/run-archive.ts check --run-dir .tmp/inputs/my-run --bucket <results bucket>
```

Then push beside the run, in a second terminal:

```bash
node packages/team-dataset/scripts/run-archive.ts push --run-dir .tmp/runs/my-run --bucket <results bucket> \
  --follow --until-generation 200
```

Give the run's last generation: it ends when that is in the bucket with the watchdog's judgement of it and the run has ended, or when the watchdog has stopped the run and everything committed is
there. While it follows a run it writes `<run-dir>.push/heartbeat.json` with the time and what is failing, if anything.
A failed upload is reported and tried again; it never touches the run. Without `--follow` it pushes what is
committed now and ends. It can be stopped and started at any time; a second one beside it is refused (`push_running`).

`<run-dir>.push/state.json` says how far the bucket goes (`confirmed_generation`): that generation and every one before
it were read back from the bucket with the right hashes. If a confirmed index later is gone from the bucket or is
another one, the push says `confirmed_lost`, removes the file and ends: nothing counts as confirmed any more.

## Without the games

`push --without-games` stores everything a run needs to go on, and none of the games it trained on: the decisions (`stream.jsonl`), the
Episodes (`episodes/`) and the records of refused games (`refused-games/`) stay on the machine and are lost with it. Say
it at the first push. It then holds for the run: every later `push` and `release` from this directory, and from every
directory the run is pulled to, does the same without being told (`<run-dir>.push/without-games.json`).

The index of each generation names the files left out, with their hashes, and says how many games had been refused. `pull`
writes that list to `<out>.left-out.json`. Keep it beside the run: the loop accepts that exactly these files are missing, and goes on counting
the refused games against their limit. Any other missing or changed file is still refused.

| Refusal | Meaning |
| --- | --- |
| `games_needed` | The run has `ppo.search_distill`, which reads the games of earlier generations again |
| `games_rule_changed` | Generations of this run are stored with their games already |
| `games_file_unknown` | A generation holds a file that is not known to be free of games. Nothing of that generation is stored |

The rule must be there from the start. If a first push with the games was broken off before it said that generation 0 is in
the bucket, some parts of it can lie there all the same: give such a run a new `seeds.run_key`.

Two things are not covered. The games of an evaluation are stored as always by `push-evaluations` and `release`. And
`--prune-keep` (`docs/run-watchdog.md`) deletes the older decisions and Episodes from the machine, where such a run has the
only copy: copy them first if you want to keep them.

What needs the games cannot be done with such a copy: replaying or inspecting them, and deleting the bucket's copy
(`copy_changed`).

## Two machines

A run belongs to the machine that claimed it last. A claim is a small numbered file in the bucket, written once. The first `push`
on a machine makes one, and so does

```bash
node packages/team-dataset/scripts/run-archive.ts claim --run-dir .tmp/inputs/my-run --for .tmp/runs/my-run --bucket <results bucket>
```

which a new machine gives before it pulls the run (`scripts/continue_run.py` does it for you). Only this command takes a run over from
another machine: a `push` or `release` from a copy without a claim, such as a pulled run at home, stores nothing and says `not_claimed`. So
does `push-evaluations`: results stored from a copy would make the machine's own next results be refused. Leave such results at home, or, if no machine
plays the run any more, give `claim` first. `--run-dir` is a directory with the
run config, `--for` is where the run is or will be. The machine keeps its claim in `<run-dir>.claim.json`; the same command given
again changes nothing.

The push looks for a higher claim in every round and before every index. When there is one, it stores nothing more, says `superseded`
and ends with exit code 3. The watchdog then stops the run on that machine. What the bucket holds stays good either way: a
generation is stored once, and the next one names it.

To take a run back to a machine that was replaced, move everything named `<run-dir>*` on it away and give the one command of
`docs/rented-run.md` there, or `claim`, the pull and the start. The other machine then stops.

## What is stored

Under `results/<run_key>/`, every object written once:

- `generations/g000012.json`, the index of a generation, written last. It lists every file with its size and SHA-256,
  the parts, and the hash of the index before it.
- `watch/000003.json`: what the watchdog knew, the hours used and the stop included. A new one is written when
  something changes and at least every 15 minutes of the run. The records form a chain, so a missing or changed one
  shows.
- `stops/000003.json`: the first record with a stop, a second time. When both were read back, the push says so in
  `<run-dir>.push/stop-stored.json`.
- `stops/<sha256>.json`: the file of an accepted stop that holds the output of a check made by hand.
- `evaluations/progress-000000.json`: the results of the run's evaluations, see below.
- `claims/000002.json`: which machine goes on with the run, see "Two machines".
- `parts/<sha256>`: the generation's files joined in path order, cut every 128 MiB and compressed with zstd.

An archive holds the generation's directory, the checkpoints it names, the run config, the generation's metrics and
native summary, the records of a warm start, and the native event log and every JSON record in the run's `native/`
directory as they were while the generation was the newest one. The push keeps a copy of those at the time, and a
run started with `--keep-records` (the start command adds it) keeps its own in `<run-dir>.records/` until they are in the
bucket. So the push may start late or be down for a while. Without either copy a run cannot go on from that generation.

Before anything of a generation is stored, every file of it is searched for a home directory and for the name of the
machine's user, also where they are written with JSON escapes. A run that names one is refused (`record_personal`). Only
the numbers in the weight files are left out. The accounts `root`, `ubuntu`, `debian`, `admin`, `user` and `runner` name
nobody; do not run as a user whose name is an ordinary word of the records, such as `battle`. A record in `native/`
larger than 16 MiB is refused as `record_too_large`.

A run directory with any other file is refused as `run_file_unknown`, because a rebuilt run would lack it. This includes
a run with imitation (`ppo.imitation`), whose teacher set is imported into `teacher/`: such a run cannot be archived yet.

A generation of 2,304 games takes about 270 MB in the bucket and 2.4 GB on disk: 27 GB in the bucket for 100
generations, which a pull downloads once. 170 MB of the 270 are the learner's state and 58 MB the two checkpoints.
Every generation trains both networks, so the checkpoints are new ones each time and nothing is stored twice; the
checkpoint of a network that is no longer trained would be stored again with every generation, about 29 MB each time. Searching
a generation for names takes about 20 seconds.

## Results of evaluations

The match results of `python -m areneon_ml.loop progress` stand beside the run, not in it. Store them when an evaluation has
finished:

```bash
node packages/team-dataset/scripts/run-archive.ts push-evaluations --run-dir .tmp/runs/my-run --bucket <results bucket>
```

With `--follow` it goes on, and stores each result by itself about two minutes after its last change, until it is ended or
another machine has claimed the run. The one command of `docs/rented-run.md` starts it as a service. The plateau matches wait until
the run has ended. A battle campaign that is ended every hour (`docs/rented-run.md`) is stored early in its pauses of 300 seconds; an upload that is not
through after 240 is cut off and tried again in the next one. A dataset that cannot be read yet is tried ten times, a minute
apart, and again when it changes. What the command refuses it says once in its log, so `release` is still the question to ask before a machine goes.

It stores `<run-dir>.progress/`, `<run-dir>.progress-<word>/` and `<run-dir>.plateau/`, each with its log of looks, and reads
them back. **Results in any other directory are not found**, so give `--progress-dir` such a name. A second call stores
only what is new. It is refused while an evaluation is running, when one was begun and did not finish, or when results
that were stored before are gone or changed. A pull brings all of them back beside the run.

**Real teams are never stored.** Every record, game and look must be of this run and synthetic, and the team dataset must be
the run's own. For an evaluation with `--eval-dataset-dir`, name that dataset as well: `--evaluation-dataset <dir>`, here
and for `release`. It is read and must be synthetic. Anything else, or anything that cannot be read, is refused as
`evaluation_private` and nothing of it is stored.

The game records show both sides' hidden information. They are for the owner's eyes only.

**The battle campaign of the run's pair** (`<run-dir>.campaign/`) is stored by the same command, and `release` asks for it as
well. It is stored however it ended, passed or not: its `files.json` says how, and names every file to keep. One that ended at
its limit or was stopped is stored as far as it is, and again when it went on. The logs are not stored. Every battle must be of
this run's pair, and both its teams of the run's own dataset, which is read for this. Only a campaign that passed can ever be
evidence for a battle ledger.

`release` refuses while a campaign is playing. One that could still go on is given up only with `--give-up-campaign`; `--anyway`
is not enough for that. A pull brings the campaign back, a slim one too: 50,000 battles take about 300 MB at home.

## Giving up the machine

When the run has ended, in this order:

1. Ask whether the machine may go:

   ```bash
   node packages/team-dataset/scripts/run-archive.ts release --run-dir .tmp/runs/my-run --bucket <results bucket>
   ```

   It pushes what is left and then reads it back: the stop, every committed generation, the results of the
   evaluations and the newest record of the hours used. If anything is missing it says what would be lost and ends with exit code 1. Then keep the machine, look
   at why the push fails (an expired credential, for example), and ask again. `--anyway` gives the machine up with the
   losses it lists. On a machine that was replaced it stores nothing and says `superseded` ("Two machines" above). It also names every other directory `<run-dir>.*` beside the run: `not stored: ...`. The generation that was still being played is always lost.
2. At home, pull the run and look at it.
3. Destroy the machine and its disks at the provider, and look that no snapshot is left. **Nothing technical stops you
   from doing this earlier**: the provider knows nothing of step 1.
4. Revoke the machine's credential.

A machine whose run has stopped goes on costing money until step 3.

## Getting a run back

At home, or on a new machine that goes on with the run, with a credential that may only read:

```bash
node packages/team-dataset/scripts/run-archive.ts pull --run-key <run_key> --out runs/my-run --bucket <results bucket>
```

It rebuilds every generation in a fresh directory and checks everything: the chain of indexes, every part, every file,
the run config against the hash the indexes name, the sheet configuration (made again from the config), and at the end
the loop's own `provenance` export (`--python` names the Python that has `areneon_ml`, default `.venv/bin/python`). Run
it from a checkout at the run's commit. A run whose newest pair may not be adopted (`loop adoptable` says why) comes back
all the same: the command warns, and the export in `<out>.pull/` is marked as no evidence for adoption. A run whose
`backend-events.jsonl` holds a wrong line or a broken chain does not come back (`provenance_failed`) until the log is repaired; a torn
last line is only a warning. The directory appears only when all of it passed. It
may not exist before, and neither may `<out>.pull`, `<out>.push` or `<out>.watch` from an earlier pull: `output_exists`
names the one that is in the way. Beside it, `<out>.pull/` holds
the provenance export and `receipt.json`, which names every object that was checked.

`<out>.watch/` holds what the watchdog knew: the hours used so far go on, and a run that was stopped is refused here as
well until the stop is accepted (`docs/run-watchdog.md`). The accepted stops come back with their causes, and with the output of
a check made by hand if its stored file still has the right hash; otherwise without it, and `scripts.sheet_experiment report`
then asks for that check again: make it by hand once more (`docs/checkpoint-health.md`), and the report reads its file. When those records are missing, or do not hold together, the
pull is refused (`watch_missing`, `watch_invalid`).

| Option | Meaning |
| --- | --- |
| `--read-only` | Only to look at the run: the watchdog's records are not needed, and the watchdog refuses to start the run. The loop's own command does not look at this: do not start it there |
| `--slim` | Only what is worth keeping at home: records, reports, metrics, the event log and the last generation's two checkpoints, without learner states, streams, Episodes and older checkpoints. For 40 generations of 2,304 games an estimated 180 MB instead of 100 GB |
| `--to-go-on` | For a new machine that goes on with the run: older generations come without learner states, streams and Episodes, which the run does not read again. Every file that comes is checked as always. The export in `<out>.pull/` is not made, and such a copy is no ground to adopt from or to delete the bucket's copy: those need a pull without it |
| `--to-generation N` | Go back to generation N. Needed when the newest one was archived without the run's records (`records_missing`); the message names the newest generation that has them |

A slim copy is only to keep and to read. Its receipt says `"slim": true`, no resume, evaluation, adoption, push or delete accepts it, and
`provenance` was not checked; every file it has was. The watch records are in `<out>.pull/watch/`. Keep the full run in
the bucket for as long as it may still be needed.

To go on with the run on a new machine, set the machine up at the same commit (`docs/run-host.md`), fetch the inputs,
`claim` the run ("Two machines" above), pull, and start the run again with the same options and the same limits file. `push` then goes on from the next
generation. With `--to-generation` do not claim it, and push to another, empty results bucket: the generations after N are already in this
one, and nothing there is ever replaced.

## Deleting the results from the bucket

**First end the machine** (or at least its push): what it stores after the pull is not at home. Then, from the pulled
directory, with the owner's own credential, never on the rented machine:

```bash
node packages/team-dataset/scripts/run-archive-delete.ts --run-dir runs/my-run --bucket <results bucket>
```

This is a dry run. It checks everything and prints how many parts, indexes, stops and watch records would go, of which
generations, and everything that stands against it (`refusals`, exit code 1). Add `--delete` to delete.

The bucket may hold the last copy, so a delete is refused unless all of it is at home:

| Refusal | Meaning |
| --- | --- |
| `receipt_missing`, `listing_changed`, `index_changed` | The bucket is not what this pull saw. Pull again, into a new directory |
| `copy_partial`, `copy_read_only`, `copy_slim` | The pull was made with `--to-generation`, `--read-only` or `--slim`. Pull again without it |
| `copy_changed` | A file of a generation was lost or changed since the pull. Delete from the bucket before pruning the local copy |
| `records_changed` | The event log or a native record is not what the archive holds. Older versions of the records are in `<run-dir>.pull/records/` |
| `evaluation_changed` | The results of an evaluation beside the run are not all that the bucket holds |
| `watch_changed` | The hours used or the stop in `<run-dir>.watch/` are not the newest ones in the bucket. Delete before accepting a stop or going on with the run |
| `parts_gone` | The bucket holds no parts, and no delete from this directory took them |

Objects a bucket lock still protects are counted as `kept`; run it again once the lock has ended. An interrupted delete
is run again as it is; `<run-dir>.pull/deleting.json` lets it go on.

After a delete, only the newest state of the watchdog is at home (`<run-dir>.watch/`), not the history of the older watch
records.
