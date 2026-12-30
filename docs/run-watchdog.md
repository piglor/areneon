# Running under declared limits: the watchdog

`python -m areneon_ml.loop.watchdog` starts a training run and stops it on limits written down before it starts. Use it
for every run on a rented machine, in place of `python -m areneon_ml.loop run`. It handles single-lineage runs on generated
teams, and runs on the project owner's own teams ([below](#a-run-on-the-owners-teams)).

## The limits file

One JSON file per run, whole numbers only. Every key is required and there are no defaults.

```json
{
  "format": "run-limits/1",
  "run_key": "<the run config's seeds.run_key>",
  "max_hours": <hours the run may use>,
  "max_generations": <generations the run may reach>,
  "calibration_generation": 2,
  "calibration_seconds": <predicted seconds of one generation>,
  "calibration_permille": 1300,
  "clip_ppm": 600000,
  "kl_ppm": 200000,
  "forfeit_ppm": 20000,
  "collapse_generations": [1],
  "disk_used_permille": 900,
  "max_unpushed_generations": 3,
  "plateau_every": 25,
  "plateau_games": 200,
  "plateau_score_ppm": 520000,
  "plateau_results": 2
}
```

| Stop | When |
| --- | --- |
| `max_hours` | All starts of the run on this machine together have used the hours |
| `superseded` | Another machine claimed the run, and the push ended because of it ("Two machines" in `docs/run-results.md`). The run cannot go on here |
| `disk` | The disk is fuller than `disk_used_permille` |
| `no_progress` | Three starts in a row brought no new committed generation. The fault of each is in `watchdog.log` |
| `run_refused` | The run refused its own config (exit code 3). Set it right before you accept the stop |
| `backlog` | More than `max_unpushed_generations` committed generations are not confirmed in the results bucket, by the state file `<run-dir>.push/state.json`. A run whose results are not pushed needs a number above its generations |
| `calibration` | `calibration_generation` took longer than the prediction times `calibration_permille`. If its metrics were lost, the next generation is held to it |
| `calibration_unchecked` | Two generations have no metrics to tell the time by |
| `clip_fraction`, `approx_kl` | The Battle network's value is above the limit in three generations in a row |
| `non_finite_loss` | A value of the train report is NaN or infinite |
| `forfeits` | More than `forfeit_ppm` of a generation's games were forfeits |
| `wrong_lists` | The native engine offered a wrong list of switches in at least 3 games of the run, and in more than 1 in 10,000 of the games it was given (below) |
| `trap_contradiction` | A run started with `--needed-trap-scenarios`: a trapping scenario that was to be left out showed a flag. The run is not tried again. Start it without that setting, or find out first why the engine's data were wrong ("Leaving out trapping scenarios" in `docs/architecture/native-loop.md`) |
| `collapse` | A network has collapsed at one of `collapse_generations` (`docs/checkpoint-health.md`; how many alarms that takes is below). A warm-started run is noted, not stopped |
| `collapse_unchecked` | That check could not be made. The end of `watchdog.log` has the command that makes it by hand; a run of the sheet experiment is accepted only with its output |
| `unreadable_generation` | A file of a committed generation is missing or not what it should be |
| `plateau` | Every `plateau_every` generations the newest pair plays its own pair from as many generations before; `plateau_results` scores in a row are under `plateau_score_ppm` (520000 is 52%) |
| `plateau_unchecked` | Two of those matches in a row gave no score |

**Wrong lists.** A game in which the native engine offers a wrong list is played on Showdown instead, so its fault does not reach the training
("A game with a wrong list of switches" in `docs/architecture/native-loop.md`). One such game is only reported: a line with `ALERT` in `watchdog.log`, and the count of the whole run
in `watch.json` and in the output of `scripts.run_status`. The numbers of the stop are the same for every run and stand in
`config/run-host/refused-games-limit.json`, not in the limits file. The stop comes after the commit of the generation that goes over them. Before you accept it, play a kept record
again with `packages/team-dataset/scripts/compare-refused-game.ts` to see where the engine is wrong. Only a person can accept it: neither the watchdog nor a new start does. After that the count starts again from
that generation; `watch.json` and `scripts.run_status` go on showing the total of the whole run beside it. A run that plays on
Showdown is not stopped for this.

The count is read from the records in the generations. If one that a generation's manifest names is not there, for example after a copy to another
machine that was not whole, `watchdog.log` says `generation N: its refused games: its manifest or some records are missing`, and the records that
are there still count. Copy the missing files there and start again. In a generation that is judged for the first time, a missing record stops the run
(`unreadable_generation`).

The plateau match is played beside the run, on the CPU and at the lowest priority, over `plateau_games` games (an even
number: every team pair from both seats). Its records are ordinary progress records in `<run-dir>.plateau/`. A match
that gives no score is noted in `watch.json` and `watchdog.log`; a second one in a row stops the run. `plateau_every` above `max_generations` turns it off.
It uses the run's own validation teams, each in two games. When they are too few, the limits file can name another dataset of generated
teams by its hash, `"plateau_teams_hash"`, and the start gives its directory with `--plateau-teams DIR`. A start is refused when that directory
has no such dataset (`plateau_teams_missing`) or fewer validation teams than `plateau_games` (`plateau_teams_few`), or when
only the option is given (`plateau_teams_not_declared`). The start does not compute the hash: another dataset of generated teams in that
directory is refused when the first match is played, and a second match without a score stops the run.

The first alarm of the collapse check stops the run, unless the limits file has one more entry, `"collapse_alarms_in_a_row": 2`.
Then the same network, Preview or Battle, needs an alarm in two generations in a row, whichever alarm it is, or one at the last of
`collapse_generations`. Any other alarm is only reported: it stands in `watchdog.log` as "an alarm, no stop". Numbers that are not
finite still stop the run at once. With this entry `collapse_generations` lists every generation from its first to its last.

`clip_ppm` and `kl_ppm` are in parts per million: 600000 is a clip fraction of 60%, 200000 an approximate KL of 0.2. They are there
to stop a run whose updates have got out of hand, not to judge a learning rate. A run that learned well for hundreds of
generations had a KL of 0.03 to 0.07 and a clip fraction of up to 43%, so tighter limits than these would have stopped it.

## Start a run

On a machine `scripts/setup-run-host.sh` has set up, in its checkout:

```bash
.venv/bin/python -m scripts.start_run --config my-run.json --native-play <name> \
  --limits limits.json --run-dir .tmp/runs/my-run --generations 200 \
  <the other options of the watchdog and of `loop run`, see docs/training-run.md>
```

`start_run` fills in what the machine and the run config already say, prints the whole command and becomes the watchdog:
the interpreters and Node, the engine-data table of the run's format, and for a run with a native engine the ledger, the
native module, the inference service's command and `--native-profile config/native-play/<name>.json`. It needs no
variable from your shell. `--config`, `--limits` and `--run-dir` are read from the directory you call it in. Leave `--native-play` out for a run without a native engine. A run with a damage-aware opponent
is refused: its seat record is not part of the setup.

**A declared run needs no settings on this line.** For a run of the sheet experiment, and for one of a declaration in `config/production/`,
`start_run` takes the native engine's settings file, the learner's settings and the way the checks run from the field `start_settings` of
the declaration. What you type all the same has to say the same. Any other option than `--generations`, `--prune-keep`, `--check-only` and `--profile` is
refused, so runs that are compared, and one run before and after a stop, cannot differ in them.

Add `--check-only` to check the start without starting. A start is refused, with every broken rule listed, when:

- the limits file is incomplete, names another run, changed since the first start, or allows fewer generations;
- the run learns at a rate at which new networks of its format and size collapsed;
- the run key is still the placeholder, the lineage is private, the run is a population run, or the team dataset is not
  labelled `synthetic`;
- a credential is on the command line or in the environment: a variable with `SECRET`, `TOKEN`, `PASSWORD`,
  `CREDENTIAL`, `ACCESS_KEY`, `API_KEY` or `PRIVATE_KEY` as a part of its name. A run reads local files only and needs
  none. `AWS_REGION` and the like are fine;
- the checkout has changed files, is not at the commit `scripts/setup-run-host.sh` installed, or an installed native
  file or a ledger is not the recorded one;
- the run config names a native probe of another engine commit than the installed one (`probe_ledger_missing`);
- the run config names a native engine and the start would not play it fast (below);
- the run's options have `--no-memory-guard` (`memory_guard_off`): on a machine too small the run would then be killed
  after hours, not refused at the start. `--allow-no-memory-guard` allows it;
- the watchdog stopped this run before, another watchdog is watching it, or a process no watchdog started is running it.

**A native run needs `--native-profile`**, which `start_run` gives it. Without it and without `--native-wave` the native games take an older, much
slower path that no tensor audit checks. `loop run` itself accepts that only with `--unaudited-experiment`. The watchdog
refuses it before the run starts:

| Refusal | What the start has | What to do |
| --- | --- | --- |
| `native_play_slow` | Neither `--native-profile` nor `--native-wave` | Add `--native-profile config/native-play/<name>.json`; it switches `--native-wave` on. Only if you want the slow path, add `--allow-slow-native` to the watchdog's options and `--unaudited-experiment` to the run's; no pair of such a run may be adopted |
| `native_unaudited` | `--allow-slow-native` without `--unaudited-experiment` | Add it: `loop run` ends at once without it |
| `native_profile_missing` | `--native-wave` alone | Add `--native-profile`, or `--unmeasured-native-settings` to type the settings by hand |

The start looks at the dataset's label only. Its hash against the run config is checked by the game process, which
reads the whole dataset before the first game and fails the run when it is another one; for a run whose inputs came
from the inputs bucket, `run-inputs.ts fetch` has checked it before that as well.

The run's own output goes to `<run-dir>.watch/run.log`, and what the watchdog says to the terminal and to
`<run-dir>.watch/watchdog.log`.

## When the watchdog itself goes

What happens to the run:

- **The ssh link drops.** Nothing happens: the watchdog and the run go on without a terminal.
- **The watchdog dies** (killed, out of memory). The run notices within a second or so and ends: it is asked to, and
  after two minutes killed. The committed generations are whole.
- **It is started again** with the same command. It waits for the old run to end, then goes on from the last committed
  generation, with the hours already used.
- **The watchdog and the small process between it and the run die together.** Then the run does go on unwatched, until
  the next start. That start finds it, ends it (asked first, then killed), says so, and goes on from the last committed
  generation. It does this also when the start itself is then refused. Under systemd this case does not arise: the whole
  service is ended with its main process.
- **Anything else on the run**, such as a run started by hand, is never ended: the start is refused as
  `run_in_progress`. A left-behind run is known by the boot, the start time of its process and a mark in its
  environment, never by a process number alone.

When a start is refused as `run_in_progress` because of a play worker the last run left, the message names the process
group and what is in it, for example `process group 4711 still has: 4803 (python)`. Look at it, and if it is of the old
run, end the group and start again:

```bash
ps -eo pid,pgid,lstart,args | awk '$2 == 4711'     # what it is, and since when
kill -- -4711                                      # end the whole group; add -9 if it stays
```

A stop is written to disk before the run is ended, so a watchdog that dies while ending the run does not forget it: the
next start is refused as `run_stopped`.

`<run-dir>.watch/watch.json` is written about every 15 seconds and holds the time (`heartbeat_unix`). If it is older
than five minutes, the watchdog is gone or stuck:

```bash
find .tmp/runs/my-run.watch/watch.json -mmin +5     # prints the file when the heartbeat is stale
```

### A run that fails

When the run command fails (a helper that hangs, a dead inference service, a kill), nothing of the generation in flight is
committed. The watchdog says so in its log with the fault, the generation and the try, and starts the run again after 30
seconds. It does so in every way of starting it. A native host that dies in play is such a failure: the generation is played
natively again, never on Showdown.

- **Three starts without a new committed generation stop the run** (`no_progress`), whoever made the starts: the watchdog, a
  supervisor or a reboot. Every new generation gives three
  new tries, also when the start that made it fails afterwards, and so does an accepted stop.
- A start that you end in order does not count: `scripts.stop_run`, `kill`, a service that is stopped, a machine that shuts down.
  A machine that is gone without a signal counts as a crash if it comes back with its disk. On a new machine, which gets
  the run from the bucket, the count begins again.
- A run that refuses its own config is not tried again (`run_refused`, exit code 3). A fault of a file or the disk, or too little
  free memory, may pass, so it is tried again like the others.
- `max_hours` and the other limits count over all starts, the pauses included: another try never extends them.

### What the runs are doing

From home, without changing anything:

```bash
ssh ubuntu@<address> 'cd areneon && .venv/bin/python -m scripts.run_status'
```

It says for each run whether it plays, is finished or was stopped and why, its last generation, its hours and the last fault.
Below them are the hours since the machine started (in a container: since it was set up) and the least they cost at 1.03 USD an hour, one L4 on demand (`--price 0.69`, or the name of a
machine in `config/run-host/prices.json`, for another price). On a machine of the sheet experiment a line says which share of the
experiment's budget is used, with `WARNING` from 90% on. The watchdog says the same in its log at 90% and again when the budget is
used up. It does not stop the run for it, and nothing here ends the rental.
Exit code 1 means that nothing plays, so the machine costs money for nothing.

### Run it under a supervisor

A CI job plays a tiny run under each of the two, without a GPU: it kills the watchdog, then the training loop, and for the
service restarts the account's service manager as a reboot would. **Neither has run on a rented machine yet.** Before a
production run, try the one you use on a short run: kill the watchdog, and see that it is started again and the run goes on.

The watchdog starts a failed run again itself (above). So that a dead watchdog is started again without you, let systemd start
it. As
`~/.config/systemd/user/areneon-run.service`:

```ini
[Unit]
Description=Areneon training run
StartLimitIntervalSec=0

[Service]
WorkingDirectory=%h/areneon
ExecStart=%h/areneon/.venv/bin/python -m scripts.start_run <the options above>
Restart=on-failure
RestartSec=30
RestartPreventExitStatus=2 3 20 21
SuccessExitStatus=143
OOMPolicy=continue
TimeoutStopSec=300

[Install]
WantedBy=default.target
```

```bash
loginctl enable-linger "$USER"          # keep it going when you log out, and after a reboot
systemctl --user enable --now areneon-run
systemctl --user status areneon-run
```

Exit codes 20 (stopped), 21 (start refused), 2 (wrong command line) and 3 (the run refused its own config) are
never tried again. Everything else is a watchdog that died, and the watchdog itself counts those starts too. A service has a clean environment, so no credential of your shell reaches the run.

`OOMPolicy=continue` matters: without it systemd ends the service in order when the kernel kills one process of the run for its
memory. That would count as no failed try, and the run would be started again until its hours are used up.

A finished run starts nothing when its service starts again with the machine: the watchdog says so in its log and ends with 0. Ask
for more generations to go on.

A container without systemd can use a loop in its place. After a restart of the container, start it again yourself:

```bash
nohup setsid bash -c 'while true; do
  <the start command>; code=$?
  case $code in 0|2|3|20|21) exit $code ;; esac
  sleep 30
done' > /dev/null 2>&1 &
```

## Keeping the disk free

A generation of 2,304 games takes about 2.4 GB, nearly all of it bulk files that later generations do not need. With
`--prune-keep 2` the watchdog deletes them from every generation but the newest two:

- `stream.jsonl`, the training stream;
- `learner-<g>.safetensors`, the learner's state;
- everything under `episodes/`.

The manifest, the records, the reports, the metrics and the checkpoints stay. A generation is pruned only when the
results bucket holds it and the push is running without a failure at that moment (`docs/run-results.md`): without a push
nothing is ever deleted. A generation still to be judged, one that a plateau match reads, and those whose labels the
next generation trains on (`ppo.search_distill`) are kept. If anything goes wrong the pruning ends, the log says so, and
the run goes on.

A pruned run on the machine still plays, resumes and is pushed. What verifies every generation whole refuses it there:
`provenance`, adopting its checkpoints, and the delete from the bucket. For those, pull the run: `run-archive.ts pull`
brings everything back. It does not for a run pushed `--without-games`: the bucket never had its `stream.jsonl` and
`episodes/`, so what is pruned is gone.

The free disk `scripts/setup-run-host.sh` asks for is for a run that is not pruned. Give it `--prune-keep` too for one that is
(`docs/run-host.md`).

## After a stop

The committed generations are whole; the one in flight is dropped. Pruning apart, the watchdog writes only beside the
run directory, in `<run-dir>.watch/`: `watch.json` (the heartbeat, hours used, last generation judged, whether the calibration was
checked, and in `push_silent` why no push is taking the results away, if none is), the two logs, and `stop.json` (the
cause and counts).

The run ends at once; nothing is waited for. **A rented machine goes on costing money after a stop.** When no push is
running, the watchdog's log says `NO PUSH IS TAKING THIS STOP OFF THE MACHINE` with the reason. Then start the push
again, and follow "Giving up the machine" in `docs/run-results.md`.

To go on, read why it stopped, deal with the cause, and give the command that the end of `watchdog.log` and
`scripts/run_status.py` print. It accepts this one stop by its number and starts the run as it was started before (a container's
loop is not started with it). By hand: `.venv/bin/python -m scripts.start_run --accept-stop 1 --run-dir <run>` renames `stop.json`
to `accepted-stop-1.json` (the next one is number 2, and so on), and then the start command. After `max_hours` a run cannot go on, and after `superseded` not on this machine. The push stores that the stop was accepted. Never
delete the record or move it elsewhere: the watchdog counts the stops, and refuses the start as `stop_not_accepted`.

Never remove `<run-dir>.watch/` either: it holds the hours used. A run that has generations is not started without it:

| Refusal | What to do |
| --- | --- |
| `watch_state_missing` | If the run was played without a watchdog until now, add `--never-watched` once. Otherwise restore the directory, or pull the run again (`docs/run-results.md`) |
| `watch_state_lost` | The results push has stored more hours or stops of this run than the directory shows. Pull the run again |

Nothing on the machine can prevent somebody from removing all of these files together. The records in the bucket stay.

The exit code is 20 after a stop, 21 when the start was refused, 2 for a wrong command line, and the run's own code
otherwise.

The hours are counted in `watch.json`. A run pulled from the results bucket onto a new machine goes on with them;
otherwise the count starts again there. Also set the provider's own maximum runtime or budget limit.

## A run on the owner's teams

A run config with `private_pool` starts only when the limits file has one more entry, `"real_teams": true`. `scripts.production_run write` adds it.
A limits file without it refuses the config (`private_run`), and one with it refuses every other config (`real_teams_other`). The start also needs:

| Refusal | What is needed |
|---|---|
| `private_place` | the run directory below `private-data`, open to its owner only, with the run config in it |
| `owner_start` | the owner's start permit for this run, machine and time; a declared production run; and no held-out team on the machine. The line below says what does not fit |
| `engines_not_compared` | `engine-comparison.json` in the run directory, from `scripts.compare_engines` at this commit: 10,000 battles or more, none different |
| `stop_without_owner` | every accepted stop was accepted with `scripts.start_run --accept-stop N` and the owner's permit for stop N, not by renaming its record |

[Your own teams](own-teams.md#on-a-machine-without-your-terminal) has the steps. The watchdog makes the files of such a run readable for their owner only, and
does not repeat what the run printed before an error. No results push takes such a run, so `max_unpushed_generations` is above its number of
generations, and `--prune-keep` deletes nothing, so the machine's disk must hold what one session plays. A program that takes the generations home can change that:
it writes `RUN.push/state.json` and `heartbeat.json` as the push does, naming only generations that are home. All of them stay private, also `watchdog.log`; `scripts.private_status` prints what may be shown.
