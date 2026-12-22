# Playing a learned pair's part of the native campaign

A full-tier battle ledger needs a campaign in which a learned pair plays a quarter of the battles
(`docs/native-pair-tests.md`). `python -m areneon_ml.loop.pair_campaign` plays that quarter on the machine that already has the
pair's checkpoints, so that the weights stay there. The scripted battles are played elsewhere, by the `native-campaign` workflow.

It needs a machine set up with `docs/run-host.md`, and a run whose generation is committed. It reads the run directory and
writes beside it, into `<run-dir>.campaign/`. Take every credential out of the environment first: it refuses to start with one.

## Running it

First the time it will take. This plays a small sample, prints the hours and ends:

```bash
RUN=<run directory>; G=<generation>; ED=<engine-data table the run was trained with>
.venv/bin/python -m areneon_ml.loop.pair_campaign --run-dir $RUN --generation $G --engine-data $ED --estimate-only
```

Then all of it, with a limit in hours. It goes on only if the estimate fits, and it stops when the limit is used up. The hours
of every start count, the sample's too. `nohup` keeps it alive when the connection to the machine is lost:

```bash
nohup .venv/bin/python -m areneon_ml.loop.pair_campaign --run-dir $RUN --generation $G --engine-data $ED \
  --max-hours <hours> > $RUN.campaign.log 2>&1 &
tail -f $RUN.campaign.log
```

In a terminal the command also works without `--max-hours`: it then shows the estimate and waits for `yes`.

| Option | Meaning |
| --- | --- |
| `--max-hours H` | Do not ask; go on if the estimate fits, stop when H hours are used |
| `--estimate-only` | Play the sample, print the hours, end |
| `--processes N` | Battles at once (default: half the processors). The first start fixes it |
| `--member M` | The member of a population run |

## What it does

1. **Sample.** Some battles of every kind of player, at the load the campaign will have. They count for step 2.
2. **The pair's tests,** T1 to T3 in this order. It stops at the first one that is not passed.
3. **The campaign.** 50,000 battles of the pair, each compared between Showdown and the native engine.
4. **The list.** `files.json` names every file to save, with its size and SHA-256.

It stops at once when the two engines differ in a battle, or when a battle could not be played: the campaign does not pass
then, and more hours would be wasted.

**After an interruption** give the same command again. Whole battles are kept, and the rest is played. This holds for a used-up
limit (with a higher one), for Ctrl-C, and for a machine that restarted.

| Exit status | Meaning |
| --- | --- |
| 0 | done, or the estimate was printed |
| 1 | the pair did not pass, the engines differ, or a battle could not be played. More hours do not help |
| 2 | the request is wrong; the message says how |
| 3 | not finished; the same command goes on. After a failed process look into `<run-dir>.campaign/logs/` first |

## At the end

`DONE` and "These files must be saved" are printed when everything is complete. **Do not give the machine back before the files
are stored.** Everything in `<run-dir>.campaign/` is needed except `logs/` and `.lock`. No weights are in it. Expect about 300 MB.

The ledger step takes these files together with the scripted battles. Those must be played with the same `pair-identity.json`
and `pair-tests.json`:

```bash
node packages/team-dataset/scripts/native-campaign.ts ledger ... --pair-identity pair-identity.json --pair-tests pair-tests.json \
  --pair-tests-health pair-tests.health.json --pair-tests-evaluation progress/g<generation, six digits>/progress.json \
  --pair-tests-shards tests/shard-000.jsonl,... --shards <all shards of both parts>
```
