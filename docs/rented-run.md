# Checklist: training runs on a rented machine

From "what to rent" to "machine given back", in order. The example is an experiment of **four public runs**
(two arms with two seeds each). Tick every line; when a command refuses, stop there and read its message.
Steps marked **[owner]** need money or a credential, and nobody else does them.

This has not been done on a real rented machine yet. Do **the trial** (below) first: four short runs without any bucket, about
two hours, that show whether the list works and what the real runs cost. A CI job rehearses the parts that need no GPU: a bare
Ubuntu machine, a tiny run under the watchdog that is killed and goes on, and its results through a stand-in for the bucket.

**Only synthetic teams may ever be on a rented machine**: in the runs, in the evaluations, in rehearsals. Your own or any
other real teams never go there. (A run that its owner allows with a start permit is described in `docs/own-teams.md`, and is
not one of this list.) The tools refuse what is not proven synthetic, but they see only what they are given.

**The size of a run is decided**: 2,304 games in a generation (`GAMES`; 1,536 self-play and 2 x 384 baseline games) and 40
generations (`GENERATIONS`), the same for every run. The figures on this page are for that size.

**The encoder inputs** are `candidate_matchup`, `recent_history`, `history_facts` and the damage numbers. Every arm shares every
input except the one the experiment is about.

## Before anything is rented

- [ ] `COMMIT` is ready. In a checkout at that commit, on any computer:

  ```bash
  python3 -m scripts.run_host --ready --ledger <first 12 digits of the ledger's hash>
  ```

  `"ready": true` is the only good answer, and under it are the trial's first commands, whole, to paste on the machine. `module_release_missing` means that the two workflows of
  `docs/colab-native-profile.md` ("One-time per commit") have not run for this commit: about 45 minutes. **Rent nothing before
  it says ready.**
- [ ] **[owner]** The provider offers an image with **NVIDIA driver 580 or newer** (CUDA 13.0) and Ubuntu 22.04 or later. Many
  images still have an older driver. With one of those the setup says so in its first seconds, and the machine goes back.

## The trial

Four short runs, two generations each, on the machine you mean to rent for the real ones. It needs no bucket and no credential:
the training teams are public and synthetic, and only small records go home. **The weights stay on the machine and are deleted
with it.** If you want to keep them, copy them home with `scp` before you destroy the machine; never put them into a Release.

The trial does not test the whole of a rising learning rate: it ends after two generations, and the rate rises until generation 11.
The first of the real runs does that (step 5).

Nothing below has to be filled in, except the learning rate and the address of your machine in the last command. The runs have up to 2,304 games per generation and need
a GPU with 24 GB or more.

- [ ] **[owner]** Rent the machine and set the provider's own limit on runtime or spending to the most the trial may take. Log in by
  ssh key. Nothing in this project ends the rent. On Google Cloud set every line of the table in `docs/run-host.md`: the driver, the
  login name and the date at which the machine is deleted.
- [ ] Set it up, about half an hour: paste the block that `--ready` printed (above). If it refuses the machine, give the machine back
  now.
- [ ] Make the runs' files. `trial-sheet` reads the opponent's sheet, and plays open and closed games from the start: a real
  run plays its closed games only later, and they are the slower ones. `trial-control` plays closed games only. Both
  have 2,304 games per generation; `trial-sheet-small` and `trial-control-small` are the same with 768. A part of a generation's time
  does not depend on the number of games, so one size cannot tell what the other costs. `<NAME>` is the
  learning rate that won the pilot, `steady` or `rising` (`config/experiments/learning-rate-pilot.json`):

  ```bash
  cd ~/areneon
  .venv/bin/python -m scripts.trial prepare --learning-rate <NAME>
  { lscpu; uptime; nvidia-smi; } > .tmp/trial/machine.txt
  ```

  The runs start with the settings of `config/experiments/start-settings-l4-v3.json`, which is for one L4. For another card add
  `--start-settings FILE`. The trial's result names them, and the experiment is then declared with the same ones.
  `config/experiments/start-settings-l4-v4.json` has the same settings plus `--regimes-together`: games with open and with closed team
  sheets are then played at the same time. The games and the weights stay the same. It is not measured with damage rows yet, so try it before a long run.
  `config/experiments/start-settings-l4-v5.json` adds `--needed-trap-scenarios` to those: the check that rebuilds the opponent sheet
  blocks then plays fewer Showdown battles ([native loop](architecture/native-loop.md)). It still rebuilds and compares every block.
  `config/experiments/start-settings-l4-v6.json` adds `--rows-check-threads 4` to those: the check of the damage rows starts earlier
  ([training run](training-run.md)). It is not measured on an L4 yet.
  `config/experiments/start-settings-l4-v7.json` adds `--train-beside-checks`, `--train-before-stream` and `--hand-over-early`: the update
  starts when the last game is finished. Do not use it in a run before it is measured on an L4.
  `config/experiments/start-settings-l4-v8.json` has the settings of v7, and inference graphs of 128 rows. Rounding differs, so take it
  for a new run only, and not before whole rounds are measured on an L4.
  `config/experiments/start-settings-l4-v9.json` adds `--writer-threads` to those: each writer of finished games has a thread of its own
  ([training run](training-run.md)). It changes no byte. Do not use it in a run before whole rounds are compared on an L4.

- [ ] First see whether the learner has room on the card beside the inference service. This plays and trains one generation of a run
  that is thrown away, with `scripts/learner_memory_check.py`:

  ```bash
  .venv/bin/python -m scripts.trial memory 2>&1 | tee .tmp/trial/memory.log | tail -n 1
  ```

  `enough room`: go on. `NOT ENOUGH ROOM`: do not start the trial with these settings; `prepare` it with others. The check
  has no time limit of its own: end it with Ctrl-C when it has run for an hour. After another
  `prepare`, runs that have already begun do not count: `start` and `result` refuse them and say what to move away.

- [ ] Start the first run, and look at the first lines. `refused` means that nothing runs. A run ends by itself after two hours, a
  small one after one:

  ```bash
  cd ~/areneon
  nohup setsid .venv/bin/python -m scripts.trial start trial-sheet >> .tmp/trial/trial-sheet.log 2>&1 &
  sleep 60; tail -n 5 .tmp/trial/trial-sheet.log
  ```

- [ ] While its **first** generation plays, kill the training loop once and see that nothing keeps the GPU: the list must be empty
  and the memory almost 0. The watchdog starts the run again by itself after half a minute. The second generation is the one that is
  timed, so do not touch that one:

  ```bash
  cd ~/areneon
  pkill -9 -f '^[^ ]*python[^ ]* -m areneon_ml.loop run '; sleep 20
  ps -eo pid,args | grep -E '[a]reneon_ml|[p]lay-generation|[w]ave-worker' | grep -v loop.watchdog
  nvidia-smi --query-gpu=memory.used --format=csv
  sleep 30; .venv/bin/python -m scripts.run_status
  ```

- [ ] Look from time to time, until it says `FINISHED` or `STOPPED`:

  ```bash
  cd ~/areneon
  .venv/bin/python -m scripts.run_status
  ```

  Then play the other three, **one after the other**: look at each in the same way, and start the next when it has finished:

  ```bash
  cd ~/areneon
  nohup setsid .venv/bin/python -m scripts.trial start trial-control >> .tmp/trial/trial-control.log 2>&1 &
  sleep 60; tail -n 5 .tmp/trial/trial-control.log
  ```

  ```bash
  nohup setsid .venv/bin/python -m scripts.trial start trial-sheet-small >> .tmp/trial/trial-sheet-small.log 2>&1 &
  sleep 60; tail -n 5 .tmp/trial/trial-sheet-small.log
  ```

  ```bash
  nohup setsid .venv/bin/python -m scripts.trial start trial-control-small >> .tmp/trial/trial-control-small.log 2>&1 &
  sleep 60; tail -n 5 .tmp/trial/trial-control-small.log
  ```

- [ ] Time one collapse check here, while nothing else runs. The real runs make one after every generation, on one CPU core beside the
  play; the timed generation had one too, so its seconds include what the check takes from the play:

  ```bash
  { time OMP_NUM_THREADS=1 .venv/bin/python -m areneon_ml.inspector.checkpoint_health --run-dir .tmp/runs/trial-sheet \
      --generation 2; } 2>&1 | tee .tmp/trial/collapse-check.txt
  ```

- [ ] Ask what the whole experiment would cost here, in the size and with the number of seeds that are declared for it
  in the owner's private limits file. **That file is not in the repository**: copy it to the machine by hand, to
  `.tmp/ops/e1-budget.json` in the checkout. Without it, or with a malformed one, no trial is judged and no run of the experiment starts.
  `scripts/run_budget.py` describes its fields. Do not publish the logs of these runs: hours beside shares allow an estimate of the limits. 12 hours for setup, final matches and the campaign are added, which is a guess, and the hours this machine has run:

  ```bash
  cd ~/areneon
  .venv/bin/python -m scripts.trial result | tee .tmp/trial/result.json
  ```

  `verdict` is `go` when the cost is no more than the sum above which the owner is asked again, and the hours no more than the
  experiment may take; the exit code is then 0. `hours` and `cost` count every run of every seed. The result names neither limit. For another number of
  seeds add `--seeds 1`. `"estimated": true` marks a size with another number of games than the trial played: its
  time is calculated from the two it played. The time of a generation is that of the second. The first five compare every decision with the
  check's own and are slower: a trial run played to generation 7 also gives `later_seconds`, and the generations after the fifth then count
  with that. `machine` says how long this machine has run. If the experiment will use a
  machine with another price, give that one with `--price` and this one's with `--trial-price`. The
  price is 1.03 USD an hour, one L4 on demand; if yours is another, add it, as in `--price 0.69` or `--price google-g2-standard-12-spot` (the names are in
  `config/run-host/prices.json`, each with the day it was read). For another size add it, as in `--size 1536x40`.
- [ ] **[owner]** After `stop` nothing goes on before you have decided again.
  **Do not start the real runs on this machine** after a trial run that ended without a second generation, or a kill step that left
  something behind.
- [ ] Only if you were asked for it: measure a small part of what the 12 hours are for. **This block has not been tried yet:**

  ```bash
  cd ~/areneon
  TABLE=$(sed -n 's/.* --engine-data \([^ ]*\) .*/\1/p' .tmp/trial/trial-sheet.log | head -n 1)
  export PATH="$(python3 -c 'import json; print(json.load(open(".tmp/run-host/installed.json"))["node_bin"])'):$PATH"
  { time node packages/team-dataset/scripts/evaluation-teams.ts --training .tmp/trial/train-md-v1 --out .tmp/evaluation-teams
    time ml/gpu-env/.venv/bin/python -m areneon_ml.loop progress --run-dir .tmp/runs/trial-sheet --generation 2 \
      --versus-run-dir .tmp/runs/trial-control --versus-generation 2 --games 20 --run-games 20 \
      --eval-dataset-dir .tmp/evaluation-teams/eval-sheet-policy-1 \
      --eval-dataset-hash 172a0cd67e04cc1112f03f9b1827da59c69705d84f44586ffecfc51e92cc3007 \
      --engine-data "$TABLE" --worker-python .venv/bin/python
    time .venv/bin/python -m areneon_ml.loop.pair_campaign --run-dir .tmp/runs/trial-sheet --generation 2 \
      --engine-data "$TABLE" --estimate-only; } 2>&1 | tee .tmp/trial/sample.log
  ```

- [ ] Take the small records home. At home, with the address of your machine (the user is `root` at some providers):

  ```bash
  ssh ubuntu@<address> 'cd areneon && tar -cz .tmp/trial/*.json .tmp/trial/*.txt .tmp/trial/*.log .tmp/runs/*/metrics .tmp/runs/*/native \
    .tmp/runs/*.watch' > trial.tar.gz
  tar -tzf trial.tar.gz | head
  ```

- [ ] **[owner]** Destroy the machine and its disks (step 11), or go on with step 2 on the same one. It is gone when the provider's lists
  of machines and of disks are both empty and the bill has stopped growing a day later. A finished run does not end the costs.

| In the records | What it says |
| --- | --- |
| `metrics/g000002.json` | `phase_ms`: the time of each phase; `tensor_audit`: what the audit checked and cost; `profile`: where the time went |
| `native/g000002.json` | `native_games`, `routed_games` (played on Showdown) and `shadow_games` |
| `native/profile.json` | The settings, the machine and the service's command |
| `trial/*.log`, `trial/machine.txt` | The exact start command; the processor and the load before the start |

The tensor audit checks every decision until five clean generations are done, so the later generations of a real run are a
little cheaper than the timed one.

## 1. Decide, before renting

| Value | How to choose it |
| --- | --- |
| `COMMIT` | One full commit hash for all runs, and `--ready` said yes to it (above) |
| `GAMES` | 2,304: all games of one generation in the run configs, baselines included |
| `GENERATIONS` | 40, for every run |
| `K` | Runs side by side. 1 means one after the other |
| Hours | The most hours one run may take (`max_hours`), and the most the whole rental may take: the runs, the final matches and the 50,000 battles of step 9, whose hours are known only after a sample |
| Money | The most the whole rental may cost: hours times the hourly price, storage and traffic included |
| Provider | Google Cloud. Planned is one L4 (`g2-standard-12`); a G4 (`g4-standard-48`) if its test shows that it is cheaper per game. You make the machine by hand on Google's website, with the table in `docs/run-host.md` |

**What to rent:** Linux x86-64, glibc 2.35 or newer (Ubuntu 22.04 or later), an NVIDIA GPU with driver 580 or newer installed.

| | One run | Four side by side |
| --- | --- | --- |
| vCPUs | 12 | 36 |
| Memory | 20 GiB | 56 GiB |
| GPU memory | 16 GB | 60 GB on one GPU |
| Disk for 40 generations of 2,304 games | 172 GiB | 597 GiB |

With K = 1 the four runs of two seeds still share one disk: without pruning it needs the 597 GiB too. With `--prune-keep` (step 5) one
run's 172 GiB is enough.

**In the bucket** a run takes about 11 GB, the four runs of two seeds about 44 GB. That is under 1 USD a month at 0.0185 USD per GB and
month, which is an assumption: look at the current price.

**At home** you keep a slim copy, an estimated 180 MB a run: the records, reports, metrics, event log, watch records,
match results and the last generation's two checkpoints. The chosen run's copy also has its 50,000 battles, about 300 MB. It is only to keep and to read: neither a training run nor an
evaluation can go on from it. Those need a full copy, about 100 GB a run. The full data stays in the
bucket until you decide.

- [ ] The table above is filled in, and the machine fits it.

## 2. Prepare at home

- [ ] **[owner]** Two private buckets without a public address: one for inputs, one for results. A bucket lock on
  `results/` for as long as you want to be safe from a mistake.
- [ ] The run configs and their limits, made at home after the trial, in a checkout at `COMMIT` that has been set up
  (`make setup`). `result.json` is what the trial's last command printed:

  ```bash
  .venv/bin/python -m scripts.sheet_experiment write --ledger <first 12 digits of the ledger's hash> \
    --games <GAMES> --generations <GENERATIONS> --seeds <A> --trial-result result.json --learning-rate <NAME>
  ```

  One seed gives two runs. A second one, as in `--seeds <A> <B>`, gives four: it costs the same hours again and shows whether the answer holds for other starting weights. **Decide it now**: it is not
  added after a look at the results. `<NAME>` is the learning rate the trial ran at; another is refused, because its times are others.

  Under `.tmp/sheet-experiment/` there are then, for each run, `<run_key>.json` and `limits-<run_key>.json`: two arms, `sheet` and
  `control`, with each seed, alike in everything the arms are meant to share. `declaration.json` beside them lists the
  config hashes, the evaluation teams of each match, and which values nobody has tested. With other than 40 generations it asks for
  `--judged-generation` and `--open-only` too: they are chosen before the start, never after a look at results. A run may use
  1.25 times the hours that the trial's speed predicts, and no run is stopped for a plateau.

  **The whole experiment has a limit of money and hours**, in the private file `.tmp/ops/e1-budget.json`. The files are not
  written when the trial's result is over it. Above the sum at which the owner is asked again they are written only with the
  owner's yes: `--owner-agreed <USD> "where the yes is written down"`. `declaration.json` keeps where, and the hash of the limits file, but no amount.

  **What stops one of these runs, and what is only reported.** The declaration holds the rule, and the start check reads it, so the
  machine needs that file too (step 4). Files written before the rule was decided are refused: write them again with another `--out`.

  | Stops the run and ends the comparison | Only reported |
  | --- | --- |
  | The same network, Preview or Battle, has an alarm of the collapse check in two generations in a row, or one at the last generation | Any other alarm of that check, for example one at generation 1 only: it stands in `watchdog.log` |
  | A number of a network or of the training that is not finite | |
  | The Battle network's clip fraction above 60%, or its KL above 0.2, in three generations in a row | Values below that, or above it for one or two generations, and Preview's values at any height: they stand in each generation's `train-report.json` |
  | More than 2% forfeits in a generation, or a generation whose files cannot be read | |

  Stops for the hours, the disk, the results push or the speed end that run only; it can go on when their cause is dealt with, except after
  its hours are used up. When the collapse check could not be made (`collapse_unchecked`), make it by hand
  with the command that stands at the end of `watchdog.log`, and then accept the stop: the acceptance reads what that command wrote,
  and is refused when it is of another checkpoint or shows a collapse by the rule above. A refused stop ends the comparison.

  The clip fraction and the KL of the Preview network are only reported: at no height do they stop a run.

  All the configs say `"experiment_arm": true`. Leave it so:

  - The runs start from new networks, so no pair of their own exists yet that the native engine could have been checked with. The
    ledger is therefore a provisional one, and a run is refused on it unless its config says that it is an experiment.
  - It turns off one thing: the check that a long run makes with its own networks before it goes on. The audits and the
    comparison with Showdown stay on, and the first difference ends native play.
  - The price is that no network of these runs can be taken over into a production run, which starts from new networks anyway. The runs
    are there to compare two arms.
- [ ] For another experiment, write the files yourself: each config with its own `seeds.run_key`, `team_dataset.path` set to
  `.tmp/inputs/<run_key>/dataset`, and the hashes that move with the code (64 zeros by hand) filled in with
  `node packages/team-dataset/scripts/run-config-sources.ts --config <config> > <run_key>.json`; and one limits file per run
  (`docs/run-watchdog.md`).
- [ ] The start options of the runs are written down (`docs/training-run.md`), and are the same for every run. For the sheet
  experiment they stand in `declaration.json` as `start_settings`: every start takes them from there, and one with other settings
  is refused.
- [ ] The config hashes, the decision rule and the evaluation teams are recorded before the first game.
- [ ] The two sets of evaluation teams, one for each pair of runs, need nothing from you: the machine makes them itself in
  step 8, from `config/evaluation/sheet-policy-teams.json`. That file is at `COMMIT`, and the runs train on the dataset it
  names.
- [ ] **[owner]** For each run, with a credential that may write the inputs bucket, from a checkout at `COMMIT`:

  ```bash
  node packages/team-dataset/scripts/run-inputs.ts publish --run-config <run_key>.json --dataset-dir <dataset> \
    --commit "$COMMIT" --bucket <inputs bucket>
  ```

  Write down the manifest hash it prints. It is the only proof that the machine gets what you published.

  To start the run with one command later, on this machine or on a new one ("With one command" in step 5), publish the way it is
  started too: add this to the end of the command. After `--` come the start options of step 5 without `--config`, `--limits`, `--run-dir`
  and `--generations`. `--declaration` is for a run of the sheet experiment only.

  ```bash
    --generations <GENERATIONS> --limits limits-<run_key>.json --declaration declaration.json \
    -- --native-play <name> --learner-micro-batch 64
  ```

  For a run of the sheet experiment leave out what comes after `--`, and the `--` too: the start takes it from the declaration.

## 3. Rent and set up

- [ ] **[owner]** Rent the machine. At once, set the provider's own limit on runtime or spending. Log in by ssh key only,
  and open no other port. Nothing in this project ends the rent, so without that limit only you do. On Google Cloud set every line
  of the table in `docs/run-host.md`; its time limit is by date.
- [ ] Use a normal account like `ubuntu`; `root` only if the provider gives nothing else. With your own name as the
  account name the push refuses to work wherever a file names it.
- [ ] Check the machine, then install:

  ```bash
  sudo apt-get update && sudo apt-get install -y ca-certificates git curl make xz-utils
  COMMIT=<full commit hash>
  curl -fsSLO --retry 5 --retry-all-errors --retry-delay 10 "https://raw.githubusercontent.com/piglor/areneon/$COMMIT/scripts/setup-run-host.sh"
  bash setup-run-host.sh --commit "$COMMIT" --dir ~/areneon --generations <GENERATIONS> --games <GAMES> --runs <K> \
    --ledger <first 12 digits of the ledger's hash> --check-only
  # nothing refused? The same command again without --check-only
  ```

  If it refuses the machine, give the machine back now. `release_unreachable`, `fetch_failed`, `download_failed` and
  `install_failed` are not about the machine: give the same command again.

## 4. Bring the inputs and the credentials

- [ ] Copy the limits files to `~/areneon` as `limits-<run_key>.json` (`scp`).
- [ ] For the sheet experiment also `declaration.json`, to `~/areneon/.tmp/sheet-experiment/`. No run of the
  experiment starts without it, or with a config that it does not record: after a new `write`, copy the new one over the old.
- [ ] **[owner]** Make three temporary credentials per run, with the shortest life that will do. The first two are for the
  machine, the third stays at home:
  - inputs: read only, `runs/<run_key>/inputs/` of the inputs bucket;
  - results: `PutObject`, `GetObject`, `HeadObject` and `ListObjectsV2` only, `results/<run_key>/` of the results bucket;
  - home: read only, `results/<run_key>/` of the results bucket. Step 10 uses it; make it only then if it would end before.
- [ ] **[owner]** Put each into a file of its own, outside the checkout: the first two on the machine, the third at home
  as `~/home-<run_key>.env`. Type or paste it in an editor, never
  on a command line:

  ```bash
  install -m 600 /dev/null ~/inputs-<run_key>.env    # and ~/results-<run_key>.env
  nano ~/inputs-<run_key>.env
  # AWS_ACCESS_KEY_ID='...'  AWS_SECRET_ACCESS_KEY='...'  AWS_SESSION_TOKEN='...'  AWS_ENDPOINT_URL='...'
  # AWS_DEFAULT_REGION='auto'          one to a line
  ```

  Write nothing else into it, and no `export` before a name. The commands below refuse any other file. They name the line,
  and never show what is in it.

- [ ] In every shell from here on:

  ```bash
  cd ~/areneon
  NODE_BIN=$(.venv/bin/python -c 'import json; print(json.load(open(".tmp/run-host/installed.json"))["node_bin"])')
  export PATH="$NODE_BIN:$PATH"
  RUN=<run_key>
  with() { python3 -m scripts.with_credentials "$@"; }      # a credential for one command only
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

- [ ] For the sheet experiment: **the control run with seed A goes first and alone, up to generation 12**, whatever the learning rate.
  A rising rate reaches its last value in generation 11, and the trial did not get that far. For this run put 12 in place of
  `<GENERATIONS>` in the start and in the push below. When it has ended, `.venv/bin/python -m scripts.sheet_experiment report` must not
  say that the comparison is over, that a run was not checked or that no other run may start. Then start it and its push again with the real `<GENERATIONS>`: it
  goes on from generation 12, and the other runs follow. If `watchdog.log` has an alarm of the collapse check at generation 12, start the
  others only when generation 13 is judged. **Look only at the safety stops then: play no match and compare no
  strength**, for the rule of the experiment allows one look, at the end. `start_run` refuses every other run before the first
  has generation 12, and holds every run back while another one has a stop that was not accepted.
- [ ] For the sheet experiment: **play all its runs on one machine, or on one after the other, never on two at the same time.** Two
  machines do not see each other's hours or stops. The private limits file is on the machine, the same one the declaration was written with. Each start prints which share of the budget is used and what the run may still take, and is
  refused when that does not fit. **Every hour counts from the setup of the machine on**, also when nothing plays. The hours of the
  trial's machine are in `declaration.json`. **On a further machine, for example after a Spot machine was taken away, write
  down first how long all machines before it ran**, from the provider's bill, the trial's too:

  ```bash
  .venv/bin/python -m scripts.sheet_experiment elsewhere --hours <H>
  ```

  A run that came from another machine does not start before that. From 90% on, `watchdog.log` and `scripts.run_status` warn.
  The check looks at the run it starts, so keep hours free for the final matches yourself. **It ends neither a run nor the
  rental**: where the provider works with prepaid credit, load no more than the budget allows; where it has a limit on runtime,
  set it; and delete the machine when the work is done.
- [ ] Check the start, then start it. It goes on when the ssh link drops:

  ```bash
  START=(.venv/bin/python -m scripts.start_run --config ".tmp/inputs/$RUN/run-config.json" --native-play <name>
    --limits "limits-$RUN.json" --run-dir ".tmp/runs/$RUN" --generations <GENERATIONS> --learner-micro-batch 64)
  "${START[@]}" --check-only
  nohup setsid "${START[@]}" > ".tmp/start-$RUN.log" 2>&1 &
  ```

  **For a run of the sheet experiment leave out `--native-play <name>` and `--learner-micro-batch 64`**: `start_run` takes both kinds of
  setting from the declaration and refuses others. For any other run, `--native-play` names a settings file of `config/native-play/`, which makes the native games fast. One made for another
  machine can be used; the run then warns that its speed was not measured here. `--learner-micro-batch` is 64 beside the
  inference service of a native run; 256 only where the memory check showed that it fits. On an L4 give `--learner-profile config/learner/colab-l4-shared-v1.json` in its place, after the
  memory check of `docs/training-run.md` ("The learner's settings in one file"). What you choose stays the same for the whole
  run. Everything else, `start_run` finds by itself.
- [ ] See that it started. This waits two minutes at most and shows what the start said; `refused` there means that nothing
  runs, so stop here and read why:

  ```bash
  for _ in {1..120}; do [ -e ".tmp/runs/$RUN/run-config.json" ] && break; sleep 1; done
  tail -n 5 ".tmp/start-$RUN.log"; ls ".tmp/runs/$RUN/run-config.json"
  ```

- [ ] Start its push at once. Without it the run stops by itself after a few generations:

  ```bash
  with ~/results-$RUN.env nohup setsid node packages/team-dataset/scripts/run-archive.ts push --run-dir ".tmp/runs/$RUN" \
    --bucket <results bucket> --follow --until-generation <GENERATIONS> > ".tmp/push-$RUN.log" 2>&1 &
  ```

  The first push also claims the run for this machine.

- [ ] With K above 1, do the same for the next run. With K = 1, start the next run when this one has ended and step 7
  allows it. All runs stay on this machine: the final matches need them.

### With one command

When the inputs were published with the way the run is started (step 2), this does the fetch of step 4 and all of step 5. It
needs the two credential files of step 4 and nothing else from there. Afterwards delete `~/inputs-<run_key>.env`:

```bash
cd ~/areneon
RUN=<run_key>
.venv/bin/python -m scripts.continue_run --run-key "$RUN" --manifest-hash <the hash of step 2> \
  --inputs-bucket <inputs bucket> --results-bucket <results bucket>
```

It fetches the inputs if they are not here and claims the run for this machine. If the results bucket holds a part of the run and this machine has none, it
pulls it. Then it checks the start and starts three services, which start again after a crash and when the
machine restarts: the run, its push, and one that stores the results of evaluations. Give the same command

- on the first machine;
- **on a new machine, when the old one is gone** (after step 3, with new credentials);
- after a restart, if the services did not come back.

`--generations 12` ends the run earlier; give the command again without it to go on. `--no-service` starts nothing and prints the three
commands, for a machine without systemd. When the results credential was renewed:
`systemctl --user restart areneon-push-$RUN areneon-evaluations-$RUN`.

Evaluations with their own teams (step 8): add `--evaluation-dataset .tmp/evaluation-teams/eval-sheet-policy-1` and the same with
`-2`, as the sets of step 8 are named. They may be made later. Without them the results of such evaluations are not stored by themselves.

**To stop the run for good.** This ends the work, not the rent: the machine costs money until its owner destroys it at the
provider. The same holds when the run stops at a limit or is finished.

```bash
.venv/bin/python -m scripts.stop_run --run-key "$RUN"
```

It ends the run and the push, stores what was finished, and says when that is done. Nothing starts again by itself then, also not when
the machine restarts. The one command goes on with the run later.

**Only one machine may play a run, the one that claimed it last.** If the old machine is still there or comes back, its push sees the
new claim within a minute, stores nothing more and ends. Its watchdog then stops the run with the cause `superseded`. The new machine is
not disturbed. The old one goes on costing money until you destroy it. The command also refuses to go on where the bucket is
ahead of this machine.

After a stop of the watchdog it does not go on by itself: accept the stop first (step 6). This command has not run on a rented
machine yet; try it on a trial run.

### By hand

These notes are for a run started with the steps above "With one command". A watchdog that dies is not started again then. To have that done for you, start the same line as a systemd service or, in a
container, in a loop: "Run it under a supervisor" in `docs/run-watchdog.md`.

To free the disk while the run plays, add `--prune-keep 2` to the start. It deletes only from generations that
the results bucket has. Of a run pushed `--without-games` the bucket has no games, so their only copy goes (`docs/run-watchdog.md`).

## 6. Watch it

- [ ] After generation 2: its time is near the prediction. The hours of all runs times the price still fit the money.
  If not, stop (below).
- [ ] Every day, on the machine:

  ```bash
  cat ".tmp/runs/$RUN.watch/watch.json"          # heartbeat_unix is fresh, push_silent is null, used_seconds
  tail -n 3 ".tmp/runs/$RUN.watch/watchdog.log" ".tmp/push-$RUN.log"
  journalctl --user -u "areneon-push-$RUN" -n 3   # instead of push-$RUN.log, after the one command
  head -c 200 ".tmp/runs/$RUN.push/state.json"   # confirmed_generation goes up
  ```

- [ ] **[owner]** Before the results credential ends, make a new one, put it into `~/results-$RUN.env` and start the
  push again. After the one command: `systemctl --user restart areneon-push-$RUN`. By hand: end the push with `kill <pid>` (in
  `.tmp/runs/$RUN.push/heartbeat.json`) and give its command again.

| What you see | What to do |
| --- | --- |
| `stop.json` is there | The watchdog stopped the run; the cause is in it. **The machine goes on costing money.** Decide now: go on with the command that `.venv/bin/python -m scripts.run_status` prints, once the cause is dealt with, or go to step 7 |
| The stop's cause is `superseded` | Another machine went on with the run. Destroy this one; nothing on it is needed. If that was a mistake, see "Two machines" in `docs/run-results.md` |
| `push_silent` has a reason | Read what the push says (above) and start it again, as when a credential is renewed |
| The machine was restarted, also by the provider | Started with the one command: both come back by themselves; if not, give it again. Started by hand: start the push again (step 5), it never comes back by itself. Start the watchdog command again too, unless a systemd service does it |
| The heartbeat is older than five minutes | After the one command: `systemctl --user restart areneon-run-$RUN`. By hand: start the same watchdog command again. The run goes on from its last whole generation |
| The machine is gone | Rent another, do step 3, make new credentials and give the one command of step 5. Without it: do steps 3 and 4, pull the run there: the command of step 10 with `--to-go-on` in place of `--slim`, with `--out .tmp/runs/$RUN` and the new machine's results credential, `~/results-$RUN.env`. Then step 5 |

To stop a run yourself: after the one command, `.venv/bin/python -m scripts.stop_run --run-key "$RUN"` (step 5). Started by hand:
`kill <the watchdog's process number>` (`pid` in `watch.json`). If your own supervisor starts it again, end that first. At most the
generation being played is lost.

**Is a run that went on elsewhere still the same run?** Nothing is lost: it starts from the exact weights, optimiser state
and random numbers of its last stored generation, and refuses to start when their hash is not the stored one. After that the
numbers need not be the same to the last bit: another machine, and also the same GPU at another time, may round a little
differently. (Only on the same kind of machine with the same software, and with everything on the processor, are they the
same.) The run is still valid, but the hashes of its later generations are no proof of anything. Compare these instead:

- the run config's hash and the hash of the state it went on from: equal;
- the next generation's seeds and teams: equal. What happens in the games may differ;
- the losses, KL and game lengths in the train reports and metrics: about as far apart as those of two runs that went on from
  the same state.

## 7. End a run

**The end of a run is not the end of the rent.** The machine costs money until its owner destroys it at the provider, or until the
limit set there in step 3 does.

- [ ] After a stop by the watchdog, after the last generation and after `scripts.stop_run` the push has ended by itself. After
  you stopped a run by hand it goes on waiting: end it with `kill <pid>`, the number in `.tmp/runs/$RUN.push/heartbeat.json`. Otherwise the next command
  says `push_running`.
- [ ] The machine must say that it may go. `"release":true` with no losses is the only good answer:

  ```bash
  with ~/results-$RUN.env node packages/team-dataset/scripts/run-archive.ts release --run-dir ".tmp/runs/$RUN" --bucket <results bucket>
  ```

- [ ] Do this for every run. Keep the runs on the machine until step 8 is done.

## 8. Play the final matches, on the machine

They are too heavy for the PC at home, so they are played here, before the machine goes.

- [ ] For the sheet experiment: `.venv/bin/python -m scripts.sheet_experiment report` says that every match may be played. A run that was
  stopped because its training or its games went wrong ends the comparison of all of them, also when somebody accepted that stop.
  A collapsed network is such a stop. `CAUSE NOT KNOWN` means that the file of an accepted stop does not name its cause, as after a
  pull with an older checkout: read it in the run's stored stops (`results/<run_key>/stops/` in the bucket) and judge it by the table of step 3 before a match is played.
- [ ] Every run reached generation `GENERATIONS`, and step 7 allowed each of them. If a run was lost with another machine, pull it
  onto this one first (the command of step 10 without `--slim`, `--out .tmp/runs/<run_key>`).
- [ ] Make the evaluation teams, in a few minutes. The command refuses a set whose hash is not the one in the reviewed file,
  and teams that a run trained on:

  ```bash
  node packages/team-dataset/scripts/evaluation-teams.ts --training ".tmp/inputs/$RUN/dataset" --out .tmp/evaluation-teams
  ```

  If it failed halfway, remove `.tmp/evaluation-teams` before you try again: the command refuses a directory that is there.

  | Set | For | Directory | Hash |
  | --- | --- | --- | --- |
  | 1 | the pair of runs with seed A | `.tmp/evaluation-teams/eval-sheet-policy-1` | `172a0cd67e04cc1112f03f9b1827da59c69705d84f44586ffecfc51e92cc3007` |
  | 2 | the pair of runs with seed B | `.tmp/evaluation-teams/eval-sheet-policy-2` | `23db4770dd90be6ef08b5290e0412d08e1355b86af50a7fca448b2d8bad56cb5` |
- [ ] The engine-data table of the runs, for the commands of this step and of step 9:

  ```bash
  TABLE=$(sed -n 's/.* --engine-data \([^ ]*\) .*/\1/p' ".tmp/start-$RUN.log" | head -n 1); ls "$TABLE"
  ```

- [ ] For each pair of runs. **This line is a draft and has not been tried** on a rented machine. The
  results go to `<first run>.progress/`. Leave them there: the next step finds only directories beside the run named
  `<run>.progress`, `<run>.progress-<word>` (small letters and digits) and `<run>.plateau`.

  ```bash
  ml/gpu-env/.venv/bin/python -m areneon_ml.loop progress --run-dir ".tmp/runs/<first run>" --generation <GENERATIONS> \
    --versus-run-dir ".tmp/runs/<second run>" --versus-generation <GENERATIONS> --run-games <games> --allow-pruned \
    --eval-dataset-dir <directory of its set> --eval-dataset-hash <hash of its set> \
    --engine-data "$TABLE" --worker-python .venv/bin/python
  ```

  It also plays sampled matches and matches against scripted players, so it takes longer than the games asked for.
- [ ] Look at the result by the recorded rule. A fault, or more forfeits than the rule allows, means playing the whole set
  again, and that needs the machine: with `--progress-dir ".tmp/runs/<first run>.progress-again"`.
- [ ] The results are stored by themselves about two minutes after the match has ended, if the run was started with the one command
  and its `--evaluation-dataset`: `journalctl --user -u areneon-evaluations-$RUN -n 20` says so. A match that was cut off
  starts again from its beginning on a new machine. If they were not stored, do it by hand, for the first run of **each** pair:

  ```bash
  RUN=<first run>
  with ~/results-$RUN.env node packages/team-dataset/scripts/run-archive.ts push-evaluations --run-dir ".tmp/runs/$RUN" \
    --bucket <results bucket> --evaluation-dataset .tmp/evaluation-teams/eval-sheet-policy-1 \
    --evaluation-dataset .tmp/evaluation-teams/eval-sheet-policy-2
  ```

  It reads both sets and stores nothing (`evaluation_private`) unless all of them are synthetic.
- [ ] Ask `release` again, now for **every** run. It refuses while an evaluation is not stored:

  ```bash
  RUN=<run_key>
  with ~/results-$RUN.env node packages/team-dataset/scripts/run-archive.ts release --run-dir ".tmp/runs/$RUN" \
    --bucket <results bucket> --evaluation-dataset .tmp/evaluation-teams/eval-sheet-policy-1 \
    --evaluation-dataset .tmp/evaluation-teams/eval-sheet-policy-2
  ```

  Read every line that begins with `not stored:`. It names a directory beside the run that goes with the machine.

  Only if storing does not work, copy the results by hand (`scp -r <machine>:areneon/.tmp/runs/<first run>.progress .`,
  and the file `<first run>.progress.looks.jsonl` beside it).

## 9. Play the chosen pair's part of the native campaign, on the machine

Only for the run whose pair was chosen by the matches: its last generation plays 50,000 battles that show whether the native
engine may be used further (`docs/native-pair-campaign.md`). Its weights are here, so it is played here.

- [ ] See what it costs. This plays a small sample, prints the hours and ends. It refuses to start when any variable with a name
  like a secret is set (`TOKEN`, `SECRET` and so on), not only the bucket's: then `unset` it in this shell.

  ```bash
  RUN=<the chosen run>
  CAMPAIGN=(.venv/bin/python -m areneon_ml.loop.pair_campaign --run-dir ".tmp/runs/$RUN" --generation <GENERATIONS> --engine-data "$TABLE")
  "${CAMPAIGN[@]}" --estimate-only
  ```

- [ ] **[owner]** The hours times the price still fit the money, and the provider's own limit is late enough. Raise it if not.
  **The estimate is a guess from a few battles** and was never compared with a long run: give `--max-hours` well above it, and
  look after a while how far the campaign is. If the limit is too low it ends unfinished, and you start it again.
- [ ] Play it. It stops when the hours are used up:

  ```bash
  nohup setsid "${CAMPAIGN[@]}" --max-hours <hours> > ".tmp/campaign-$RUN.log" 2>&1 &
  tail -f ".tmp/campaign-$RUN.log"       # Ctrl-C ends only the looking
  ```

  **On a Spot machine** the battles are safe only when the command ends, so end it every hour and go on. This has not been
  tried on a rented machine. The pause gives the service time to store what there is.
  Do not shorten it, and give `release` or `push-evaluations` by hand only when the loop has ended:

  ```bash
  ( trap '' HUP; while timeout 1h "${CAMPAIGN[@]}" --max-hours <hours>; [ $? = 124 ]; do sleep 300; done ) \
    > ".tmp/campaign-$RUN.log" 2>&1 < /dev/null &
  ```

  A new machine gets them back with the one command, and the same campaign command goes on.

  When the log says that it is not finished, or the machine restarted, give the same command again: it goes on. When the pair
  did not pass or the engines differ, more hours do not help. That is a result as well, and it is stored like any other.
- [ ] It is stored like the matches, or by hand with the command of step 8. Ask `release` once more for this run. `release` refuses while the campaign
  is playing. If it could still go on and you want to end it here, add `--give-up-campaign`: what there is stays in the bucket.

## 10. Pull slim copies, at home

- [ ] Pull a slim copy of each run, from a checkout at `COMMIT`, with the home credential of step 4. Nothing here is heavy:

  ```bash
  RUN=<run_key>
  with() { python3 -m scripts.with_credentials "$@"; }
  with ~/home-$RUN.env node packages/team-dataset/scripts/run-archive.ts pull --run-key "$RUN" --out "runs/$RUN" --bucket <results bucket> --slim
  ```

- [ ] Keep the checkpoints private. The files in `<run>.progress/*/games/` show both sides' hidden information: they are for
  your eyes only, never an input of a policy or of training.
- [ ] For each run it printed `"slim":true`, and `runs/<first run>.progress/` has the match results.

## 11. Give the machine back

- [ ] **[owner]** Step 10 is done for **every** run.
- [ ] **[owner]** Destroy the machine at the provider. Nothing technical stops you from doing this too early: the
  provider knows nothing of steps 7 to 9.
- [ ] **[owner]** Delete its disks, and look that no snapshot, image or backup is left.
- [ ] **[owner]** Revoke every temporary credential.
- [ ] **[owner]** Look at the provider's bill a day later: nothing is counting any more.

## 12. Later

- [ ] **[owner]** When the full data is not needed any more: the delete accepts only a full copy, so make one where
  there is room, and follow "Deleting the results from the bucket" in `docs/run-results.md`.
