# Your own teams

How to check your own teams and make a fixed copy of them. No run trains on that copy yet. You do this yourself, in your own terminal. The command
refuses to run for an AI agent.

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
Teams in it: 150. For training: 117. Kept back for testing: 30. Too much like a test team to train on: 3.
Snapshot hash: <64 characters>
```

About one team in five is kept back for testing, by chance. No run may train on those, nor on a team with five or more of the same Pokemon.
Give the snapshot hash to whoever sets up the run. It does not show your teams.

## Later changes

Add, change or remove files and run step 3 again. The new snapshot goes on from the last one, so a team stays on its side, training or testing.

- A changed team counts as a new team. The old one stays in the snapshot.
- A team whose file is gone stays too. To take such teams out, add `--retire-missing`.

The snapshot is on this computer only. Keep a backup of `private-data/` in a place of your own.

Do not delete the latest snapshot in `private-data/snapshots/`. Without it, the next one draws the test teams anew, and a team a network has
trained on could become a test team.
