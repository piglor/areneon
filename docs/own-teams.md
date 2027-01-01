# Your own teams

How to check your own teams and make a fixed copy of them. Then a run can train on them. You do all this yourself, in your own terminal, or let an AI
agent do it: every command here refuses an agent until you [allow it](#let-an-ai-agent-do-it).

It uses no network and no password. It prints only counts, file numbers, Pokemon numbers, line numbers and a fixed sentence for each
problem, so the output is safe to show to others. Everything it writes stays in `private-data/`, which git ignores.

## 1. Put one team in each file

```bash
mkdir -p private-data/teams
chmod 700 private-data
```

Save each team as a `.txt` file in `private-data/teams/`, in the form Showdown exports it. An example of a whole
file is `fixtures/teams/gen9championsvgc2026regmd/legal-synthetic.txt`.

- Leave one empty line between two Pokemon, and no title line above the team.
- Write the Stat Points on the line that starts with `EVs:`. Give every Pokemon all of its points: fewer than 64 counts as unfinished.
- Any file name will do. It is never printed.

## 2. Check them

```bash
node packages/private-team-store/scripts/own-teams.ts check
```

For example:

```text
Checked 150 files: 148 ready, 2 to fix.
  File 12, Pokemon 3: a move is not allowed, or there are too many moves.
  File 40, line 4: write the Stat Points on a line that starts with EVs:.
Different line-ups among the ready teams: 141.
  Files 7, 88 are alike (5 or more of the same Pokemon); they count as one line-up.
```

Teams that are alike are allowed. They only add less than different ones.

Files are numbered in name order. To see which file is number 12:

```bash
(cd private-data/teams && LC_ALL=C ls *.txt | sed -n 12p)
```

For the exact words of the rule a team breaks, run `node packages/showdown-bridge/scripts/team-inventory.ts`. Its output **does** show your
teams, on your screen only. Do not share it.

## 3. Make the snapshot

**Wait with this step until the project has settled where these teams are stored.** The private storage bucket is the place of record, and this
command makes a copy on this computer alone. Steps 1 and 2 can be done now.

A run names a snapshot, a fixed copy, so that the teams cannot change under it. This step needs the DuckDB tool, once:

```bash
pin=packages/team-dataset/scripts/duckdb-pin.json
mkdir -p .tmp/duckdb
curl --fail --location --output .tmp/duckdb/duckdb.zip "$(jq -r '.assets["linux-amd64"].url' $pin)"
echo "$(jq -r '.assets["linux-amd64"].zip_sha256' $pin)  .tmp/duckdb/duckdb.zip" | sha256sum --check --strict && unzip -o -q .tmp/duckdb/duckdb.zip -d .tmp/duckdb
```

Then:

```bash
DUCKDB_BIN=$PWD/.tmp/duckdb/duckdb node packages/private-team-store/scripts/own-teams.ts snapshot
```

It checks the files again and makes nothing unless every one is ready. The last lines say how the teams are used:

```text
Snapshot made: 150 new, 0 changed or back again, 0 taken out.
Teams in it: 150. For training: 120. Kept back for testing: 30. Too much like a test team to train on: 0.
Groups of teams that are alike: 110. The largest has 6 teams. Too large to be kept back: 0.
Snapshot hash: <64 characters>
Pool commitment: <64 characters>
```

Up to one team in five is kept back for testing, by chance. No run may train on those, nor on a team with five or more of the same Pokemon.
Teams that share five or more Pokemon are a group, and so is a chain of them. New teams go to one side together with their group, so that few
teams are lost for training. A Pokemon counts as the same one in every forme (Mega, regional, by ability or item):

- A team of an earlier snapshot never changes its side.
- New teams in the group of a test team are kept back too, even when one in five is reached.
- A group with more than one fifth of all your teams is never kept back as a whole; it trains. If one of its teams is a test team from
  before, that team stays one, and only the teams with five or more of its Pokemon cannot train.
Give the snapshot hash and the pool commitment to whoever sets up the run. They do not show your teams. The commitment is made with a secret
number in `private-data/pool-salt`: do not share or delete that file.

## 4. Train with them

You start such a run yourself, in your own terminal. An AI agent can write the run config, but it can start the run only when you have
[allowed it](#let-an-ai-agent-do-it).

The run config needs a `lineage_id` that starts with `private-`, a generated dataset (`team_dataset`) and the two values of step 3:

```json
"private_pool": {
  "data_class": "private",
  "snapshot_hash": "<snapshot hash>",
  "pool_commitment": "<pool commitment>",
  "share_permille": 150
}
```

`share_permille` is the share of seats that play one of your teams. [Public teams](public-teams.md) can be named beside it. The run directory
must be inside `private-data/` and open to you only:

```bash
mkdir -m 700 -p private-data/runs && mkdir -m 700 private-data/runs/my-run
uv run python -m areneon_ml.loop run --config CONFIG.json --run-dir private-data/runs/my-run --engine-data ENGINE_DATA.json --generations 10
```

Run the same command again to go on after a stop.

If the run uses the native battle engine, compare the engines on its teams first. Put the config into the run directory (`chmod 700`), then:

```bash
node packages/private-team-store/scripts/compare-engines.ts --config private-data/runs/my-run/CONFIG.json --ledger LEDGER.jsonl --processes 12
```

It prints counts and no team. When it exits with 1, a battle differed: do not start the run.

To play the run on another computer of yours without your test teams, write its training teams into one file. Do this on your own computer, in your own
terminal:

```bash
node packages/private-team-store/scripts/training-teams.ts --config private-data/runs/my-run/CONFIG.json
```

It writes `private-data/training-teams/<key>.json` and prints its place, its SHA-256 and counts. With this file at the same place on the other
computer, the run needs no snapshot there and plays with the same teams, yours and the public ones. Teams near a test team were left out when the
file was made. Once a run has played with the file, it goes on with this file only.

The file holds real teams. Do not put it on a rented or shared machine, and do not upload it, except as [the next part](#on-a-machine-without-your-terminal)
says. Delete it when the run has ended.

- A team that is nearly a test team is left out, whether that test team is yours or a public one. A public team that you have too counts as yours.
- Everything the run makes is private: do not publish its checkpoints or games.
- When it stops with an error, the reason is in `last-error.txt` in the run directory. It can quote a team, so do not paste it anywhere.
- It can use the native battle engine, but not split into shares.
- Test its networks only on the test teams of the snapshot it trained with. A test team of a later snapshot can be nearly a team it trained on.

### On a machine without your terminal

A production run on a rented or Colab machine has no terminal of yours. There it needs a **start permit** that you write on your own
computer. It counts for a run that a declaration in `config/production/` names, with its share of real teams, and for no other. It allows one run, with one config and one training teams file, on one machine until that machine restarts, for at most 14 hours.
An agent writes a permit only with this command and [within your yes](#rented-sessions-that-an-agent-starts), and a permit does not let an agent that works on the machine itself start anything. The held-out teams stay at home: where a team snapshot, your team files or their `pool-salt` are found, nothing starts by permit. So nothing does on
your own computer either; there you start runs in your terminal.

1. On the machine, read its number: `cat /proc/sys/kernel/random/boot_id`.
2. On your computer, in your own terminal:

   ```bash
   mkdir -m 700 -p private-data/permits
   uv run python -m areneon_ml.private.start_permit --config private-data/runs/my-run/CONFIG.json \
     --teams private-data/training-teams/KEY.json --machine NUMBER --out private-data/permits/session-1.json
   ```

3. Copy three files to the machine, into directories open to you only (`chmod 700`), each file `chmod 600`: the config into the run directory
   `private-data/runs/my-run`, the training teams to `private-data/training-teams/KEY.json`, and the permit to `private-data/start-permit.json`.
4. Compare the engines there. The run does not start without this record, and a new commit, config, ledger or teams file needs a new one:

   ```bash
   .venv/bin/python -m scripts.compare_engines --config private-data/runs/my-run/CONFIG.json
   ```

5. Start it with `scripts.start_run` ([the watchdog](run-watchdog.md)). Its limits file has `"real_teams": true`.

**To go on in a later session, on another machine,** take the run there too: the run directory and `private-data/runs/my-run.watch`, into the same
places. Then write a new permit.

The permit is checked when the run starts, at each new start after an error, and at each strength check and engine check beside the run. It does not
end a run that is playing, so end the session before the permit ends.

After a stop by the watchdog the run goes on only if you accept that stop: write a permit with `--accept-stop N`, where N is the number the
watchdog named, and give `scripts.start_run` the same `--accept-stop N`, beside the options of the start. A stop record that was renamed by hand does not count.

**To see how it goes**, use this command and nothing else. It prints numbers and fixed words, so its output may leave the machine:

```bash
.venv/bin/python -m scripts.private_status --run-dir private-data/runs/my-run
```

For a run whose networks read the opponent sheet, each of the last generations also has `sheet_cost`. Its times are milliseconds summed over all
threads, waiting for a processor included: not how much longer the generation took.

Treat everything else as holding your teams: the run directory, the directories beside it that begin with its name (`.watch`, `.plateau`,
`.push`, `.check-...`), and `private-data/tmp`. That includes every log.

**At the end, take the run home first.** No bucket has it: the networks are on this machine only.

1. Stop the watchdog, and wait until it has ended the run.
2. Copy everything below `private-data` home, except `training-teams`, `tmp`, the permit and names that begin with a dot.
3. At home, where the files now lie in the same places, let the script list what arrived, and copy the list to the machine. It holds names, sizes
   and hashes of files:

   ```bash
   .venv/bin/python -m scripts.end_private_session --run-dir private-data/runs/my-run --list > HOME.json
   ```

4. On the machine:

   ```bash
   .venv/bin/python -m scripts.end_private_session --run-dir private-data/runs/my-run --home HOME.json
   ```

If the run still plays, the script ends it first and waits until its processes are gone; that can take some minutes. What the run wrote since your
copy is then not home yet: copy, list and start the script again. It deletes nothing while another program has a file there open.

It deletes `private-data` only when every file is home as it is here, looks again after a moment whether something was written since, and prints how many files it deleted and how many are left. While one is
missing it deletes nothing and names the rounds that are not home. When the machine has no time left, add `--time-is-up`: then it ends the
run, deletes everything all the same, your teams first, and names the rounds that are lost. Files outside `private-data`, such as copies made for the transfer, are yours to
delete. If the provider ends the machine first, nobody can check that the files were deleted.

The permit prevents accidents. It does not stop a program that writes such a file itself.

### See how it goes

`progress` and `report` show it, on generated teams: [Follow such a run](public-teams.md#follow-such-a-run). For a run with your own teams they
run in your own terminal, with your start permit, or for an agent that you [allowed](#let-an-ai-agent-do-it). If one of them stops, the reason is in `last-error.txt` beside the reports. Do not paste it anywhere.

## Let an AI agent do it

By default every command that reads your teams refuses an AI agent. One command changes that. Run it once in your own terminal. It says what you
allow and asks for one yes:

```bash
uv run python -m areneon_ml.private.allow_agents
```

It allows agents two things: to read your teams and start commands and runs on them on this computer, and to
[start rented sessions](#rented-sessions-that-an-agent-starts) with your training teams. It writes `private-data/agent-permission.json`, which
counts for this checkout only. You can also tell your agent to do it: it then runs the command with `--owner-said-yes`. The program cannot check
that you said so. To take the permission back, delete that file. A run that is already playing goes on.

- **What an agent reads becomes part of the chat.** So it goes to the company that runs the AI model.
- Agents still may not write this permission unless you told them to, and they cannot let a run go on after a safety stop: while the watchdog's stop is open, an agent
  can neither start that run, nor start another run from one of its rounds, nor make its reports, nor write a permit for it. They also cannot
  start the team inventory, or use a command that holds a key.
- Your test teams stay kept back from training, and everything a run makes stays private, whoever starts it.
- The file prevents accidents and records your yes. It does not stop a program that writes the file itself.

### Rented sessions that an agent starts

An agent asks you before each run, and starts nothing without your yes to these limits: the card, the last round, the number of sessions, the
latest end, and the most units for all of them together. It then writes the start permit with the same command as you, and has to give your limits:

```bash
uv run python -m areneon_ml.private.start_permit --config private-data/runs/my-run/CONFIG.json \
  --teams private-data/training-teams/KEY.json --machine NUMBER --out private-data/permits/session-1.json --hours 13 \
  --gpu L4 --last-round 300 --sessions 4 --latest "2027-01-03 18:00" --most-units 140 --session-units 35
```

- `--session-units` is the most this one session may cost. The program does not read your account; what starts the machine has to end it in time.
- The command writes the limits and each session to `private-data/agent-sessions/my-run.json` of this checkout, wherever `--out` points. So start all
  sessions of a run from one checkout. It refuses a permit when a limit is missing or
  differs from your yes, when all sessions were started, when the permit would end after the latest end, and when the session could cost more
  than is left.
- One session at a time: each further one needs `--last-ended-well`, which says that the last session ended well and your team files are deleted
  on its machine. After a fault the agent has to ask you again.
- After another yes of yours the agent gives the new limits with `--new-yes`. The old ones stay in the file. Limits that are in the file already
  are refused, so say another latest end when you allow the same again.
- On the machine the permit counts only with that kind of card (`L4`, or `G4` for an RTX PRO 6000), and the run does not start with a later last round.
- From the machine an agent reads only what `scripts.private_status` prints.

The program cannot see whether you said yes, or whether a machine is gone. The file shows you afterwards what each agent said.

## Later changes

Add, change or remove files and run step 3 again. The new snapshot goes on from the last one, so a team stays on its side, training or testing.

- A changed team counts as a new team. The old one stays in the snapshot.
- A team whose file is gone stays too. To take such teams out, add `--retire-missing`.

The snapshot is on this computer only. Keep a backup of `private-data/` in a place of your own.

Do not delete the latest snapshot in `private-data/snapshots/`. Without it, the next one draws the test teams anew, and a team a network has
trained on could become a test team.
