# Playing a learned pair's part of the native campaign

A full-tier battle ledger needs a campaign in which a learned pair plays a quarter of the battles
(`docs/native-pair-tests.md`). `python -m areneon_ml.loop.pair_campaign` plays that quarter on the machine that already has the
pair's checkpoints, so that the weights stay there. The scripted battles are played elsewhere, by the `native-campaign` workflow.

It needs a machine set up with `docs/run-host.md`, and a run whose generation is committed. It reads the run directory and
writes beside it, into `<run-dir>.campaign/`. Before it plays anything it refuses to start with

- a credential in the environment;
- a rule file that is not the committed one;
- less than 2 GiB of free disk;
- neither a terminal to ask in nor `--max-hours`;
- a `campaign.json` that cannot be read, because the hours used so far would be lost;
- a run without what T2 needs (below);
- another rule file, native module, dataset, evaluation dataset or `--processes` than the campaign was started with. To play the
  same pair under a newer rule, keep the old `<run-dir>.campaign/` under another name and start again.

After the sample it looks once whether a file names the machine's user or a home directory. Such a file could not be saved, so it
stops there and not after all hours are paid.

## Before a campaign

A new ledger names the comparing code and the engine builds of all its battles (see "What a ledger was made with"). So settle
this before the first battle, for the scripted part too:

1. **One commit for all battles.** Play every part at one commit of this repository. Make the ledger at that commit, or at a later one
   that changes no file of the source list (`config/differential/ledger-sources.v1.json`). Adding a build to the reviewed list (3) is
   such a change.
2. **No battles from before.** Battles whose lines name no comparing code (`sources_sha256`), or another one, cannot be continued,
   and make no ledger here. They can only be used at the commit they were played at.
3. **The engine builds on the reviewed list.** Add each build that exists already, such as the one on the learned pair's machine, to
   `config/differential/native-builds.v1.json` before the campaign starts, in a reviewed change:

   ```bash
   node packages/team-dataset/scripts/native-campaign.ts host   # on the machine that has the build: fork_commit and build_sha256
   ```

   The `native-campaign` workflow makes its own build in each run, so that one is not known before. Its shard lines name it
   (`build_sha256`). Add it when the shards are there: before the ledger step if that step runs with another build, and in any case
   before the ledger is merged. The list is not part of the comparing code, so a change of it does not end the campaign.

## Running it

First the time it will take. This plays a small sample, prints the hours and ends:

```bash
RUN=<run directory>; G=<generation>; ED=<engine-data table the run was trained with>
.venv/bin/python -m areneon_ml.loop.pair_campaign --run-dir $RUN --generation $G --engine-data $ED --estimate-only
```

**The estimate is a guess from a few battles.** It leaves out the start of every process, battles longer than the sample's, and
more battles if T3 needs them; a quarter is added for these. It has never been compared with a long run, so give a limit
above it and look at the hours again after a while.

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
| `--battles N` | The size of the whole campaign, scripted battles included (default: the rule's least, 200,000; at most 400,000). The pair plays a quarter |
| `--member M` | The member of a population run |
| `--eval-dataset-dir D`, `--eval-dataset-hash H` | Play T2 with the validation teams of another dataset than the run's own. The first start fixes it |

**What T2 needs.** Both are checked before the first battle:

- **Generation 0 whole**, with its learner state `learner-0.safetensors`. A run that is pruned while it plays loses that file:
  keep generation 0 apart from the start.
- **As many pairs of validation teams as half its games** (200 pairs). A dataset with fewer needs the option above. The set must be one that
  the run did not train on, and be chosen before any result is known. For the Regulation M-D training teams this makes a committed one,
  and prints its hash (it needs the training dataset, see `docs/training-run.md`):

  ```bash
  node packages/team-dataset/scripts/evaluation-teams.ts --config config/evaluation/rate-pilot-teams.json \
    --training <training dataset> --out .tmp/evaluation-teams
  ```

The campaign's own battles always use the run's dataset.

## What it does

First it asks the native engine once which teams of the dataset it refuses (`logs/refused-teams.json`), so that not every process
asks about every team again. Each process works out for itself what the answer depends on: the dataset, the native module, both
engine commits and the server program. It stops if the file was made with anything else. The ledger step does not use the file; it
asks the engine again.

1. **Sample.** Some battles of every kind of player, at the load the campaign will have. They count for step 2.
2. **The pair's tests,** T1 to T3 in this order. It stops at the first one that is not passed. The rule may allow one pair by name to miss T3's distance (`docs/native-pair-tests.md`): it plays on, and the log says that T3 is not passed.
3. **The campaign.** 50,000 battles of the pair, or a quarter of `--battles`, each compared between Showdown and the native engine.
4. **The list.** `files.json` says how the campaign ended and names every file to save, with its size and SHA-256.

It stops at once when the two engines differ in a battle, or when a battle could not be played: the campaign does not pass
then, and more hours would be wasted.

**After an interruption** give the same command again. Whole battles are kept, and the rest is played. This holds for a used-up
limit (with a higher one), for Ctrl-C, and for a machine that restarted.

**More battles.** A ledger may need more battles than the rule's least, for example when a rare ability was seen too seldom. Give a passed
campaign the same command with a larger `--battles`: its battles and tests are kept, and only the added battles are played. Until they
are all there the campaign is not passed. Asking for the estimate, or a no, leaves it as it was. Decide the number before you look at any
result but the counts of steps. **A difference in an added battle, or one that could not be played, ends the whole campaign:** a copy of
the smaller one is then no evidence either. The scripted battles and the ledger step need the same number. A campaign stored in the run
archive after it passed cannot be stored again when it is longer, so extend it first.

**A process that dies** while it plays battles (killed by a signal, as when Node itself crashes) is started again by the command,
up to three starts for each process. Its whole battles are kept and the others are played with the same seeds. The command ends as
`stopped` when a process dies a third time, when it ends with an error of its own, or when the half-written line of its last battle
does not show that the engines agreed in it.

| Exit status | Meaning |
| --- | --- |
| 0 | done, or the estimate was printed |
| 1 | the pair did not pass, the engines differ, or a battle could not be played. More hours do not help |
| 2 | the request is wrong; the message says how |
| 3 | not finished; the same command goes on. After a failed process look into `<run-dir>.campaign/logs/` first |

## At the end

Every end writes `files.json` and says what to do. **Do not give the machine back before the files are stored, also when the
campaign did not pass:** a difference between the engines is the most valuable result, and only these files show it.

| `state` in `files.json` | Meaning | The same command goes on |
| --- | --- | --- |
| `passed` | `DONE`: everything the rule asks of the pair is there | no, except to extend it with `--battles` |
| `difference` | the two engines differ in a battle; `campaign.json` has its number | no |
| `unplayable` | a battle could not be played; `campaign.json` has its number | no |
| `tests_failed` | T1, T2 or T3 is not passed, and the rule does not allow it for this pair | no |
| `rule_not_met` | too few battles or steps, or too many refused sheet blocks | no |
| `hours_used` | the limit in hours is used up | yes |
| `stopped` | a signal, a failed process, a test that could not be measured, or no yes to the estimate | yes |

There is no `files.json` while the command runs, or after the machine was cut off: start it again then.
Everything in `<run-dir>.campaign/` is to be saved except `logs/` and `.lock`. No weights are in it. A complete campaign has about
300 MB.

The ledger step takes these files together with the scripted battles. It needs `files.json` for that, takes only a campaign that
passed, and refuses a file the list does not name. Keep `campaign.json` beside `files.json`: it must say the same.
These checks are against mistakes. The files are not signed, so they do not stop somebody who changes them on purpose.

The scripted battles must be played with the same `pair-identity.json` and `pair-tests.json`:

```bash
node packages/team-dataset/scripts/native-campaign.ts ledger ... --pair-campaign files.json \
  --pair-identity pair-identity.json --pair-tests pair-tests.json \
  --pair-tests-health pair-tests.health.json --pair-tests-evaluation progress/g<generation, six digits>/progress.json \
  --pair-tests-shards tests/shard-000.jsonl,... --shards <all shards of both parts>
```

## What a ledger was made with

Every battle line names the comparing code (one hash over the files of `config/differential/ledger-sources.v1.json`) and the engine
build that played it. The ledger takes both over as `made_with`. The ledger step refuses:

- a battle recorded or compared by other code than its own checkout's. So play the whole campaign at one commit: after a change of a
  listed file, its battles cannot go on, and make a ledger only at a commit with the listed files as they were.
- a battle of an engine build that is neither the step's own nor in `config/differential/native-builds.v1.json`. For a part played on
  another machine, run `node packages/team-dataset/scripts/native-campaign.ts host` there and add its `fork_commit` and `build_sha256`
  to that list, in a reviewed change.

CI holds a new ledger to the same two before it is merged; every build in it must then be on the list. The same by hand:

```bash
node packages/team-dataset/scripts/native-campaign-ledger-asset.ts check-new --form <routing form>
```

A run does not check this. A ledger made before it names nothing and stays valid. A test follows the TypeScript imports of every
listed file: a file they load is on the list, or named in `packages/team-dataset/test/native-campaign-made-with.test.ts` with the
reason why it cannot change a ledger. A data file that is read by its path is not seen by that test: when the recording or the
comparison starts to read one, add it to the list in a new version.
