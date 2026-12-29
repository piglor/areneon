# May this learned pair play the native campaign?

A full-tier battle ledger needs a campaign in which a learned pair plays a quarter of the battles. A pair that hardly learned
plays like a random player and adds nothing. `python -m areneon_ml.loop.pair_tests` decides from three tests whether a pair
may play.

| Test | Passes when |
| --- | --- |
| T1, health | the checkpoint health check (`docs/checkpoint-health.md`) raises no alarm for the Preview or the Battle network |
| T2, strength | against its own generation 0, in sampled play, the one-sided 95% lower bound of its score is above the mark |
| T3, not random | how often it uses each move differs from random-legal play by at least the mark, while the scripted players stay below theirs among themselves |

The marks, the number of games and the steps per group are in `config/differential/native-check-rule.v3.json`
(`pair_tests`). They are not options of the command.

## Running it

The command plays no game. It reads what two other commands leave.

`docs/native-pair-campaign.md` has one command that does all of this, and then plays the pair's part of the campaign.

```bash
RUN=<run directory>; G=<generation>; ED=<engine-data table the run was trained with>

# T2: 400 games against generation 0, every pair of teams from both seats
python -m areneon_ml.loop progress --run-dir $RUN --generation $G --engine-data $ED --anchors 0 --anchor-games 400 \
  --progress-dir $RUN.pair-tests --node node --worker-python python

# T3: battles of the range the rule keeps for these tests (battle_ranges.pair_tests), until each group holds 30,000 steps
node packages/team-dataset/scripts/native-campaign.ts shard ... --pair-run-dir $RUN --pair-generation $G \
  --pair-python python --pair-engine-data $ED --shard 0/1 --from 900000 --battles 912000 --out t3.jsonl

python -m areneon_ml.loop.pair_tests --run-dir $RUN --generation $G --engine-data $ED \
  --progress-record $RUN.pair-tests/g<generation, six digits>/progress.json --shards t3.jsonl --out pair-tests.json
```

The campaign's own arguments (the native engine, the team pool) are in `docs/architecture/native-battle.md`. `--battles` is the
index after the last battle, so the command above plays 12,000. A battle's seed and teams follow from its index: the test range
is apart from the campaign's, so no battle the pair is judged on is one of the campaign. The scripted players of a pair's campaign
also draw seeds and teams of their own (`scripted_draws` of the rule), so none of their battles is one of a scripted campaign. A learned pair's battles are shorter
than scripted ones: 12,000 battles give it 3,000, about 30,000 steps. If a group has fewer steps than asked, the result says how
many it has, and T3 is not passed; play more of the range.

## The result

`--out` holds the figures (`pair-tests/1`, with the pair's policy id). **A campaign with a learned pair does not start
without it.** Give it to every shard and to the ledger step as `--pair-tests`, and to the `native-campaign` workflow as
`pair_tests`. They judge the figures again by the same rule, refuse those of another pair, and every battle's line names the file
it was played on by its hash. The command prints them too, with
`passed` and the tests `missed`.

The file is not signed. Each test in it names what it was computed from by SHA-256: `t1.report_sha256` is the health report, which
the command writes beside `--out` as `pair-tests.health.json`; `t2.record_sha256` is the evaluation's `progress.json`;
`t3.shards_sha256` are the shards. **Keep these files, and give them to the ledger step:**

```bash
node packages/team-dataset/scripts/native-campaign.ts ledger ... --pair-campaign files.json --pair-tests pair-tests.json \
  --pair-tests-health pair-tests.health.json --pair-tests-evaluation progress.json --pair-tests-shards t3.jsonl
```

A file with another hash is refused. The report's `pair_tests_sources` says for each test `checked` or `not_given`; a test that is
`not_given` rests on the results file alone, so the ledger stays provisional (`t1_files_checked`, `t2_files_checked` or
`t3_files_checked` is not met). The full tier needs all three `checked`.

| Exit status | Meaning |
| --- | --- |
| 0 | all three passed |
| 1 | at least one was not passed. A test that could not be measured is named on standard error, left out of the file, and not passed |
| 2 | the pair or the rule cannot be read |
| 3 | not passed, but the rule allows this very pair to play (below) |

A pair that misses a mark does not play the campaign, and the marks are not lowered for it.

## The one exception

The rule names one pair that may play although it misses T3's distance (`pair_exception`): its policy id, the figure that was
measured and the decision that allows it. It holds only for exactly this pair with exactly this figure, and only when nothing else
is missed. Any other pair is judged as before.

**T3 is still not passed**, and every place says so:

- the command prints T3 under both `missed` and `allowed`, with `passed` false, and ends with status 3;
- the campaign's log says "T3 is NOT passed";
- in the ledger's report `check_1.met` is false, the floor `t3_distance_ppm` is not met, and `check_1.exception` names the decision;
- a full ledger and its routing form carry `pair_exception`: the pair, the mark, the figure, the hash of the rule and the decision.
