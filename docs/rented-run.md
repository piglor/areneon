# Checklist: training runs on a rented machine

From "what to rent" to "machine given back", in order. The example is an experiment of **four public runs of 40
generations** (two arms, two seeds each). Tick every line; when a command refuses, stop there and read its message.
Steps marked **[owner]** need money or a credential, and nobody else does them.

This has not been done on a real rented machine yet. Do the whole list once with one short run (2 or 3 generations)
before the real ones.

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
| Disk for 40 generations of 2,304 games | 182 GiB in all | 637 GiB in all |

With K = 1 the runs still share one disk, so without pruning it needs the 637 GiB too. `--prune-keep` (step 6) needs
far less, but the setup asks for the full plan it is given: give it one run's plan then.

**At home** a pulled run takes 2.4 GB for each generation of 2,304 games: about 100 GB a run. In the bucket it is about
11 GB a run.

- [ ] The table above is filled in, and the machine fits it.
- [ ] A test shows that home has the free disk for at least one pulled run.

## 2. Prepare at home

- [ ] **[owner]** Two private buckets without a public address: one for inputs, one for results. A bucket lock on
  `results/` for as long as you want to be safe from a mistake.
- [ ] One run config per run, each with its own `seeds.run_key`, and `team_dataset.path` set to
  `.tmp/inputs/<run_key>/dataset`. Everything the arms are meant to share is the same in all of them.
- [ ] One limits file per run (`docs/run-watchdog.md`), with `max_hours` and `max_generations` 40.
- [ ] The start options of the runs are written down (`docs/training-run.md`), and are the same for every run of an arm.
- [ ] For an experiment: the config hashes, the decision rule and the evaluation teams are recorded before the first game.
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
  cd ~/areneon; export PATH="$(jq -r .node_bin .tmp/run-host/installed.json 2>/dev/null || .venv/bin/python -c \
    'import json; print(json.load(open(".tmp/run-host/installed.json"))["node_bin"])'):$PATH"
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
  allows it.

To free the disk while the run plays, add `--prune-keep 2` to the start (`docs/run-watchdog.md`).

## 6. Watch it

- [ ] After generation 2: its time is near the prediction. The hours of all runs times the price still fit the money.
  If not, stop (below).
- [ ] Every day, on the machine:

  ```bash
  cat ".tmp/runs/$RUN.watch/watch.json"          # heartbeat_unix is fresh, push_silent is null, used_seconds
  tail -n 3 ".tmp/runs/$RUN.watch/watchdog.log" ".tmp/push-$RUN.log"
  cat ".tmp/runs/$RUN.push/state.json" | head -c 200    # confirmed_generation goes up
  ```

- [ ] **[owner]** Before the results credential ends, make a new one, put it into `~/results-$RUN.env`, end the push with
  `kill <its process number>` and start it again.

| What you see | What to do |
| --- | --- |
| `stop.json` is there | The watchdog stopped the run; the cause is in it. **The machine goes on costing money.** Decide now: go on (rename it to `accepted-stop-1.json`, start again) or go to step 7 |
| `push_silent` has a reason | Read the push's log, start the push again |
| The heartbeat is older than five minutes | Start the same watchdog command again; the run goes on from its last whole generation |
| The machine is gone | Rent another, do steps 3 and 4, pull the run into `.tmp/runs/$RUN` with a credential that may read `results/<run_key>/` (`docs/run-results.md`), then step 5 |

To stop a run yourself: `kill <the watchdog's process number>` (`pid` in `watch.json`). At most the generation being
played is lost.

## 7. End a run

- [ ] The machine must say that it may go. `"release":true` with no losses is the only good answer:

  ```bash
  with ~/results-$RUN.env node packages/team-dataset/scripts/run-archive.ts release --run-dir ".tmp/runs/$RUN" --bucket <results bucket>
  ```

- [ ] Do this for every run. After it, nothing on the machine is needed any more.

## 8. Give the machine back

- [ ] **[owner]** At home, pull at least the shortest run and see that it passes (step 9), before the machine is gone.
- [ ] **[owner]** Destroy the machine at the provider. Nothing technical stops you from doing this too early: the
  provider knows nothing of step 7.
- [ ] **[owner]** Delete its disks, and look that no snapshot, image or backup is left.
- [ ] **[owner]** Revoke every temporary credential.
- [ ] **[owner]** Look at the provider's bill a day later: nothing is counting any more.

## 9. At home, afterwards

- [ ] Pull each run, from a checkout at `COMMIT`, with a credential that may only read:

  ```bash
  node packages/team-dataset/scripts/run-archive.ts pull --run-key "$RUN" --out "runs/$RUN" --bucket <results bucket>
  ```

- [ ] Play the evaluation by the recorded rule (`docs/training-run.md`, section 4), only with runs that reached
  generation 40. Keep the weights private.
- [ ] **[owner]** Only when the pulled copy is safe: delete the run from the bucket, first as a dry run
  (`docs/run-results.md`, "Deleting the results from the bucket"). Do it before pruning the copy at home.
