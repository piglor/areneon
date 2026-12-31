# Public tournament teams

A run can train on whole teams that players published, beside the generated ones. This page says how a snapshot of such teams is made and
checked.

**A source needs the project owner's decision first.** Until it is recorded, do not download, store or read teams of that source.

## What a snapshot is

A directory `.tmp/public-teams/<snapshot hash>/` with two files: `manifest.json` (where the teams come from, the rules used) and
`teams.jsonl` (the teams). The hash names the content, so a snapshot is never edited: another choice is another snapshot.

- **The teams are other people's.** Every file is labelled `private`. A snapshot is never committed or published, and neither is anything
  made with it.
- **No player's name is stored.** The intake has no field for a name or a nickname. The source's own id of a team is kept, so that a request
  to delete it can be found.
- **Each source has a last day** (`delete_after`). After it the snapshot is refused. Delete it then.

## Make one

Write an intake file in `.tmp/`:

```json
{
  "format": "public-teams-intake/1",
  "data_class": "private",
  "format_id": "gen9championsvgc2026regmd",
  "sources": [{
    "source_id": "some-source",
    "url": "https://example.org/teams",
    "retrieved_on": "2026-12-26",
    "delete_after": "2027-12-26",
    "content_sha256": "<SHA-256 of what was read>",
    "terms": { "url": "https://example.org/terms", "sha256": "<SHA-256 of the terms as read>" },
    "grant_ref": "<the decision that admits this source>"
  }],
  "split": { "shared_species": 5, "holdout_ppm": 200000, "seed": "public-teams-1/split" },
  "completion": { "seed": "public-teams-1/spreads", "min_points": 64, "usage_table_hash": null },
  "teams": [{
    "source_id": "some-source",
    "item_id": "17",
    "result": { "placing": 3, "players": 64 },
    "sets": [{
      "species": "Incineroar", "item": "Sitrus Berry", "ability": "Intimidate", "nature": "Careful", "gender": null,
      "moves": ["Fake Out", "Flare Blitz", "Knock Off", "Parting Shot"],
      "stat_points": { "hp": 32, "atk": 2, "def": 0, "spa": 0, "spd": 32, "spe": 0 }
    }]
  }]
}
```

Write `null` for `terms` when the source has none, for `result` when it gives none, for `item` when nothing is held, and for `stat_points`
when they were not published. Then:

```bash
node packages/team-dataset/scripts/public-teams.ts build --intake .tmp/intake.json
```

It prints the snapshot's hash and counts, never a team. To see the counts again:

```bash
node packages/team-dataset/scripts/public-teams.ts report --snapshot HASH --format gen9championsvgc2026regmd
```

To delete a team, take it out of the intake, build again and delete the old snapshot.

## Teams without Stat Points

Many published teams have none. The engine calls them legal and would play them far too weak, so a set below `min_points` is completed or its
team is left out. The Stat Points come from the first of these that has any:

| Reported as | Taken from |
|---|---|
| `same_item` | published sets of the same species, nature and item |
| `same_nature` | published sets of the same species and nature |
| `usage` | a usage table (`--usage-table FILE`, its hash as `usage_table_hash`): spreads of the same species and nature, by weight |

In the first two, only the sets that share the most moves are asked. A seeded draw decides between the rest, so the same intake gives the same
snapshot. `sets` in the report counts them, `completed_teams` counts the teams with at least one. Such a team is not the one its player played:
say how many there are wherever a result with these teams is given.

## Training with a snapshot

Name it in the run config, beside the generated dataset (`team_dataset`), which stays the larger part:

```json
"public_teams": {
  "path": ".tmp/public-teams",
  "snapshot_hash": "<hash>",
  "share_permille": 300,
  "source_weights": [{ "source_id": "league-a", "weight": 4 }]
}
```

`path` is the directory that holds the snapshot's own one. `share_permille` is the share of seats that play a public team, drawn for each seat
on its own. `source_weights` is optional: a team of a source listed there is drawn that many times as often as one of a source that is not.
Sources are sorted and each has a training team in the snapshot. Held-out teams are never drawn, and teams with an ability of `excluded_abilities` are
left out. The start is refused when the snapshot is not the one named, when a source is past its last day, or when a public team is also in the
generated dataset. It cannot be combined with a population or with search labels.

**Such a run is private as a whole.** Every game it plays is labelled `private`, also one of two generated teams, and so are its training sets
and checkpoints. Do not publish any of them. A run on generated teams alone refuses these games, and this run refuses those of any other.

**It can be played on the native battle engine** in one process. A generation split into shares, over processes or machines, is for generated
teams only and is refused. The record kept of a game that the native engine played wrongly is private too: only the project owner plays it again,
in their own terminal, or an agent that they [allowed](own-teams.md#let-an-ai-agent-do-it).

What the native engine would play of such a run can be counted without playing a game. Take a run config that names both the snapshot and the
native engine, and the ledger it names:

```bash
node packages/team-dataset/scripts/mixed-pool-check.ts --config CONFIG.json --ledger LEDGER.jsonl
```

It prints counts for the run's first generation: the share of all games the native engine would play, the same share for the games with a
public team, the teams it cannot play at all (`not_admitted`), and the training teams with a completed spread. It exits with 1 when the first
share is below 99% (`--min-native-ppm`).

Before a run on these teams starts, compare the two engines on them:

```bash
node packages/team-dataset/scripts/compare-engines.ts --config CONFIG.json --ledger LEDGER.jsonl --processes 12
```

It plays 10,000 battles (`--battles`) between the training teams, half of them with open team sheets, on Showdown with scripted players, and
plays each again on the native engine. It prints counts, and for the first 20 battles that differ their number, the kind of difference and the
step. It exits with 1 when any battle differs: do not start the run then. Teams that the ledger does not admit are counted and left out, because
the run plays them on Showdown. Without a difference, at most about 3 battles in 10,000 differ, at 95% confidence, for battles of this kind. The
same config plays the same battles again. The native engine is named by the same environment variables as for a run,
and must be the pinned build, with its `build.json` beside it. Do not run it in CI: it
reads real teams.

The project owner's own teams can be added to such a run ([Your own teams](own-teams.md)).

### Follow such a run

`progress` and `report` work as for any run and measure the networks on the same generated teams. What they write is private too. It
must lie in a directory of its own that only you can read (`chmod 700`), below one called `private-data`, and outside the run's own directory:

```bash
.venv/bin/python -m areneon_ml.loop progress --run-dir RUN --generation 40 --engine-data ENGINE_DATA.json \
  --progress-dir private-data/reports/RUN.progress
.venv/bin/python -m areneon_ml.loop report --run-dir RUN --progress-dir private-data/reports/RUN.progress \
  --out private-data/reports/RUN.html
```

The page holds numbers and no real team. Keep it on the machine and on your own computer, and do not publish it. Such a run has no replay
pages (`inspect`, `replay`), no situational summary (`--situational`) and no comparison with another run (`--versus-run-dir`). For how it plays
real teams, test it on the held-out ones (below).

### Play it on another machine

A snapshot holds the held-out teams too. Another computer of yours that only trains does not need them. Write the training teams into one file, on the computer
that has the snapshot:

```bash
node packages/team-dataset/scripts/training-teams.ts --config CONFIG.json
```

The file is `training-teams/<key>.json` in the directory that `path` names, which must lie below one called `private-data`. The command prints its
place, its SHA-256 and how many teams it holds. Copy the file to the same place on the other machine, into directories that only you can read
(`chmod 700`), and leave the snapshot at home. A run that finds the file reads it and not the snapshot, and plays with the same teams. It is
refused when a public source is past its last day, and with another Showdown version or other settings for the teams.

Each generation played with the file names its SHA-256 in `training-teams.json`. From then on the run plays with this file only: it is refused when
the file is missing or another one.

The file holds real teams. Do not put it on a rented or shared machine, and do not upload it. Delete it when the run has ended. The one exception
is a run that also has the project owner's teams and that they allowed: [On a machine without your terminal](own-teams.md#on-a-machine-without-your-terminal).

## Teams held out for testing

Teams that share `shared_species` species belong to one group, and so does a chain of them. A group is held out whole or trains whole, so no
near-copy of a held-out team trains. At most `holdout_ppm` of the teams are held out. A group larger than that always trains, so a test
on the held-out teams says nothing about its line-ups. `not_covered_by_holdout` gives the number of such teams and their share of all teams: give
that share beside every result on held-out teams. Single teams out of such a group are not held out instead, because near-copies of them train and
the test would look better than it is. Stat Points are never taken from a held-out team.

The split belongs to the snapshot. Test a network on the held-out teams of the snapshot it was trained with: another snapshot may hold out
other teams.

## Test a network on them

```bash
.venv/bin/python -m areneon_ml.loop public-test --run-dir RUN --generation 40 \
  --opponent-run-dir OTHER_RUN --opponent-generation 40 \
  --engine-data ENGINE_DATA.json --snapshot-hash HASH --out .tmp/public-tests
```

The network plays the two scripted opponents and, when `--opponent-run-dir` names one, another run's network. Every pair of teams is played from
both seats, so both sides play the same teams. All games are on closed sheets. The pairs and the seeds follow from the snapshot: every network
plays the same games, and a rerun gives the same record. `--max-pairs` plays fewer.

`--side all` (the default) plays every team and `--side holdout` the held-out ones. A network that trained on public teams is
refused unless it is tested with `--side holdout` on the snapshot its run config names. One that trained on the project owner's teams is refused.

For each opponent and mode it prints a score (`score_ppm`: a win counts 1, a tie a half, 1000000 is all games won) with a 95% interval:

- `all_teams`: every team. `published_only`: the teams whose spreads were all published. The two kinds never play each other.
- `groups`: how many groups of alike teams took part. Alike teams give alike results, and the interval allows for it. With few groups or few
  pairs it is still too narrow.
- `not_covered_by_holdout`: see above. Give it beside a result on held-out teams.

For runs with several seeds, test each seed's network against the other arm's network of the same seed. The spread between the seeds is not in the
interval. The record in `--out` holds counts and group numbers, no team. Keep it local all the same.
