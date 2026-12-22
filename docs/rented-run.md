# Checklist: training runs on a rented machine

From "what to rent" to "machine given back", in order. The example is an experiment of **four public runs of 40
generations** (two arms, two seeds each). Tick every line; when a command refuses, stop there and read its message.
Steps marked **[owner]** need money or a credential, and nobody else does them.

This has not been done on a real rented machine yet. Do the whole list once with one short run (2 or 3 generations)
before the real ones.

**Not decided yet**, marked `<...>` below: the games of a generation (2,304 is a working figure: 1,536 self-play and
2 x 384 baseline games), the encoder inputs, the exact start options, and the evaluation teams of the final matches.
Every arm shares every input except the one the experiment is about.

## 1. Decide, before renting

| Value | How to choose it |
| --- | --- |
| `COMMIT` | One full commit hash for all runs. It needs a native module Release (`docs/colab-native-profile.md`) |
| `GAMES` | All games of one generation in the run configs, baselines included |
| `K` | Runs side by side. 1 means one after the other |
| Hours | The most hours one run may take (`max_hours`), and the most the whole rental may take |
| Money | The most the whole rental may cost: hours times the hourly price, storage and traffic included |
| Provider | Open. It must offer the machine below, a hard limit on runtime or spending, and disks that are really deleted |

**What to rent:** Linux x86-64, glibc 2.35 or newer (Ubuntu 22.04 or later), an NVIDIA GPU with its driver installed.

| | One run | Four side by side |
| --- | --- | --- |
| vCPUs | 12 | 36 |
| Memory | 20 GiB | 56 GiB |
| GPU memory | 16 GB | 60 GB on one GPU |
| Disk for 40 generations of 2,304 games | 172 GiB | 597 GiB |

With K = 1 the four runs still share one disk: without pruning it needs the 597 GiB too. With `--prune-keep` (step 5) one
run's 172 GiB is enough.

**In the bucket** a run takes about 11 GB, four runs about 44 GB. That is under 1 USD a month at 0.0185 USD per GB and
month, which is an assumption: look at the current price.

**At home** you keep a slim copy, about 180 MB a run: the records, reports, metrics, event log, watch records and the
last generation's two checkpoints. A full copy takes about 100 GB a run and is not needed. The full data stays in the
bucket until you decide.

- [ ] The table above is filled in, and the machine fits it.

## 2. Prepare at home

- [ ] **[owner]** Two private buckets without a public address: one for inputs, one for results. A bucket lock on
  `results/` for as long as you want to be safe from a mistake.
- [ ] One run config per run, each with its own `seeds.run_key`, and `team_dataset.path` set to
  `.tmp/inputs/<run_key>/dataset`. Everything the arms are meant to share is the same in all of them.
- [ ] One limits file per run (`docs/run-watchdog.md`), with `max_hours` and `max_generations` 40.
- [ ] The start options of the runs are written down (`docs/training-run.md`), and are the same for every run of an arm.
- [ ] The config hashes, the decision rule and the evaluation teams are recorded before the first game.
- [ ] The evaluation teams `<not decided: which dataset, and how each set of matches gets its own pairs>` can be brought to
  the machine, and their dataset hash is written down.
- [ ] **[owner]** For each run, with a credential that may write the inputs bucket, from a checkout at `COMMIT`:

  ```bash
  node packages/team-dataset/scripts/run-inputs.ts publish --run-config <run_key>.json --dataset-dir <dataset> \
    --commit "$COMMIT" --bucket <inputs bucket>
  ```

  Write down the manifest hash it prints. It is the only proof that the machine gets what you published.

## 3. Rent and set up

- [ ] **[owner]** Rent the machine. At once, set the provider's own limit on runtime or spending. Log in by ssh key only,
  and open no other port.
- [ ] Use an account like `ubuntu` or `root`. An account with your own name in it makes the push refuse to work.
- [ ] Check the machine, then install:

  ```bash
  COMMIT=<full commit hash>
  curl -fsSLO "https://raw.githubusercontent.com/piglor/areneon/$COMMIT/scripts/setup-run-host.sh"
  bash setup-run-host.sh --commit "$COMMIT" --dir ~/areneon --generations 40 --games <GAMES> --runs <K> \
    --ledger <first 12 digits of the ledger's hash> --check-only
  # nothing refused? The same command again without --check-only
  ```

  If it refuses the machine, give the machine back now.

## 4. Bring the inputs and the credentials

- [ ] Copy the limits files to `~/areneon` as `limits-<run_key>.json` (`scp`).
- [ ] **[owner]** Make two temporary credentials per run, with the shortest life that will do:
  - inputs: read only, `runs/<run_key>/inputs/` of the inputs bucket;
  - results: `PutObject`, `GetObject`, `HeadObject` and `ListObjectsV2` only, `results/<run_key>/` of the results bucket.
- [ ] **[owner]** Put each into a file of its own on the machine, outside the checkout. Type or paste it in an editor, never
  on a command line:

  ```bash
  install -m 600 /dev/null ~/inputs-<run_key>.env    # and ~/results-<run_key>.env
  nano ~/inputs-<run_key>.env
  # AWS_ACCESS_KEY_ID='...'  AWS_SECRET_ACCESS_KEY='...'  AWS_SESSION_TOKEN='...'  AWS_ENDPOINT_URL='...'
  # AWS_DEFAULT_REGION='auto'          one to a line
  ```

- [ ] In every shell from here on:

  ```bash
  cd ~/areneon
  NODE_BIN=$(.venv/bin/python -c 'import json; print(json.load(open(".tmp/run-host/installed.json"))["node_bin"])')
  export PATH="$NODE_BIN:$PATH"
  RUN=<run_key>
  with() ( set -a; . "$1"; set +a; shift; "$@" )      # a credential for one command only
  ```

- [ ] Fetch the inputs, then delete that credential file:

  ```bash
  with ~/inputs-$RUN.env node packages/team-dataset/scripts/run-inputs.ts fetch --run-key "$RUN" \
    --out ".tmp/inputs/$RUN" --bucket <inputs bucket> --manifest-hash <the hash of step 2>
  rm ~/inputs-$RUN.env
  ```

- [ ] Check the results credential. It must answer `"delete_denied":true`; with `delete_allowed`, make another one:

  ```bash
  with ~/results-$RUN.env node packages/team-dataset/scripts/run-archive.ts check \
    --run-dir ".tmp/inputs/$RUN" --bucket <results bucket>
  ```

## 5. Start a run

- [ ] Check the start, then start it. It goes on when the ssh link drops:

  ```bash
  export ARENEON_NINJASK_PYTHON=$PWD/.venv/bin/python ARENEON_NINJASK_DATA=$PWD/.tmp/ninjask/data \
    ARENEON_NINJASK_PYTHONPATH=$PWD/.tmp/ninjask/python
  START=(ml/gpu-env/.venv/bin/python -m areneon_ml.loop.watchdog --limits "limits-$RUN.json"
    --config ".tmp/inputs/$RUN/run-config.json" --run-dir ".tmp/runs/$RUN" --generations 40
    --backend-ledger .tmp/native-ledger.jsonl --worker-python .venv/bin/python <the other start options>)
  "${START[@]}" --check-only
  nohup setsid "${START[@]}" > ".tmp/start-$RUN.log" 2>&1 &
  ```

- [ ] Start its push at once. Without it the run stops by itself after a few generations:

  ```bash
  until [ -e ".tmp/runs/$RUN/run-config.json" ]; do sleep 1; done
  with ~/results-$RUN.env nohup setsid node packages/team-dataset/scripts/run-archive.ts push --run-dir ".tmp/runs/$RUN" \
    --bucket <results bucket> --follow --until-generation 40 > ".tmp/push-$RUN.log" 2>&1 &
  ```

- [ ] With K above 1, do the same for the next run. With K = 1, start the next run when this one has ended and step 7
  allows it. All runs stay on this machine: the final matches need them.

To free the disk while the run plays, add `--prune-keep 2` to the start. It deletes only what the results bucket has
(`docs/run-watchdog.md`).

## 6. Watch it

- [ ] After generation 2: its time is near the prediction. The hours of all runs times the price still fit the money.
  If not, stop (below).
- [ ] Every day, on the machine:

  ```bash
  cat ".tmp/runs/$RUN.watch/watch.json"          # heartbeat_unix is fresh, push_silent is null, used_seconds
  tail -n 3 ".tmp/runs/$RUN.watch/watchdog.log" ".tmp/push-$RUN.log"
  head -c 200 ".tmp/runs/$RUN.push/state.json"   # confirmed_generation goes up
  ```

- [ ] **[owner]** Before the results credential ends, make a new one, put it into `~/results-$RUN.env`, end the push with
  `kill <pid>` (in `.tmp/runs/$RUN.push/heartbeat.json`) and start it again.

| What you see | What to do |
| --- | --- |
| `stop.json` is there | The watchdog stopped the run; the cause is in it. **The machine goes on costing money.** Decide now: go on (rename it to `accepted-stop-1.json`, start again) or go to step 7 |
| `push_silent` has a reason | Read the push's log, start the push again |
| The heartbeat is older than five minutes | Start the same watchdog command again; the run goes on from its last whole generation |
| The machine is gone | Rent another, do steps 3 and 4, pull the run with the results credential (the command of step 10 without `--slim`, `--out .tmp/runs/$RUN`), then step 5 |

To stop a run yourself: `kill <the watchdog's process number>` (`pid` in `watch.json`). At most the generation being
played is lost.

## 7. End a run

- [ ] The machine must say that it may go. `"release":true` with no losses is the only good answer:

  ```bash
  with ~/results-$RUN.env node packages/team-dataset/scripts/run-archive.ts release --run-dir ".tmp/runs/$RUN" --bucket <results bucket>
  ```

- [ ] Do this for every run. Keep the runs on the machine until step 8 is done.

## 8. Play the final matches, on the machine

They are too heavy for the PC at home, so they are played here, before the machine goes.

- [ ] Every run reached generation 40, and step 7 allowed each of them. If a run was lost with another machine, pull it
  onto this one first (the command of step 10 without `--slim`, `--out .tmp/runs/<run_key>`).
- [ ] The evaluation teams are on the machine, and their dataset hash is the one of step 2.
- [ ] For each pair of runs. **This line is a draft and has not been tried**; the final one comes with the run plan:

  ```bash
  ml/gpu-env/.venv/bin/python -m areneon_ml.loop progress --run-dir ".tmp/runs/<first run>" --generation 40 \
    --versus-run-dir ".tmp/runs/<second run>" --versus-generation 40 --run-games <games> --allow-pruned \
    --eval-dataset-dir <evaluation teams> --eval-dataset-hash <hash> --progress-dir ".tmp/matches/<name>" \
    --engine-data <engine data> --worker-python .venv/bin/python
  ```

  It also plays sampled matches and matches against scripted players, so it takes longer than the games asked for.
- [ ] Look at the result by the recorded rule. A fault, or more forfeits than the rule allows, means playing the whole set
  again, and that needs the machine.
- [ ] Take the results home. **They are not in the bucket**, and nothing else has them:

  ```bash
  cd ~/areneon/.tmp && tar -cf matches.tar matches runs/*.plateau* && sha256sum matches.tar   # on the machine
  scp <machine>:areneon/.tmp/matches.tar . && sha256sum matches.tar                      # at home: the same hash
  ```

## 9. Give the machine back

- [ ] **[owner]** At home, the slim copy of **every** run is there (step 10), and `matches.tar` has the right hash.
- [ ] **[owner]** Destroy the machine at the provider. Nothing technical stops you from doing this too early: the
  provider knows nothing of steps 7 and 8.
- [ ] **[owner]** Delete its disks, and look that no snapshot, image or backup is left.
- [ ] **[owner]** Revoke every temporary credential.
- [ ] **[owner]** Look at the provider's bill a day later: nothing is counting any more.

## 10. At home

- [ ] Pull a slim copy of each run, from a checkout at `COMMIT`, with a credential that may only read. Nothing here is heavy:

  ```bash
  node packages/team-dataset/scripts/run-archive.ts pull --run-key "$RUN" --out "runs/$RUN" --bucket <results bucket> --slim
  ```

- [ ] Keep the checkpoints private.
- [ ] **[owner]** Later, when the full data is not needed any more: the delete accepts only a full copy, so make one where
  there is room, and follow "Deleting the results from the bucket" in `docs/run-results.md`.
