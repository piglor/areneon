# Playing one generation on several machines: the records

A generation's games can be split into shares that different machines play. This page describes the records those machines exchange. There are the formats with their readers and checks, the code that plays one share, and the code that puts the shares together. No command uses them yet, and a run on one machine writes none.

## The share order

A `ShareOrder` says what one attempt at one generation must play and check. There is one order for each generation and attempt. It is meant to be stored before any share is given out, only where nothing is stored; the stored order then holds, also for a machine that takes the run over.

| Field | Meaning |
| --- | --- |
| `run_key`, `run_config_hash` | The run. |
| `generation`, `attempt` | What is played. Both count from 1: generation 0 plays no game. |
| `pair` | The two checkpoints that play, and the committed generation they come from. |
| `plan_hash`, `games` | The generation's plan and how many games it has. A machine computes the plan itself. |
| `shares` | Into how many shares the games are split. |
| `code_commit` | The commit of this repository that plays and checks. |
| `play` | `native` or `showdown`, below. |
| `claim` | Optional: the number of the run's claim under which the order was written. For the record only. |

`play` of kind `native` names the backend's commit, the hash of the admission ledger as it stands for this attempt, the tensor audit (`full`, or `sampled` with a `stride`: the games whose index is a multiple of it) and `shadow_games`, the games to replay on Showdown. That sample is drawn once for the whole generation, so it does not depend on the number of shares. `play` of kind `showdown` holds nothing else.

**Shares.** Share `i` is every game whose index leaves `i` when divided by `shares` (`gamesOfShare`, `games_of_share`).

**Hash.** An order is stored as RFC 8785 (JCS) bytes. Its hash is the SHA-256 of those bytes without `claim`, so a new claim does not change it (`shareOrderHash`, `share_order_hash`).

**Not in it:** machine names, the number of machines, and which share a machine plays. `shares` enters no config hash, policy id, Episode or training stream.

## The share manifest

A `ShareManifest` is one finished share. The machine that played it writes the manifest last, so a manifest means that its share is complete. A share whose audit or host failed has none; one whose shadow found a difference has one, because the evidence is needed.

| Field | Meaning |
| --- | --- |
| `run_key`, `generation`, `attempt`, `share` | Which share this is; `share` counts from 0. |
| `order_hash` | The hash of the order that was followed. |
| `pair` | The two checkpoints the machine loaded. |
| `games` | The plan indices of the games `played` to an end, `forfeited` and `skipped`. |
| `parts` | Every file of the share but the manifest, with kind, format, path, size and SHA-256. |
| `environment` | What the numbers may depend on: processor model, its instruction sets and the one torch chose, the GPU with its driver and libraries (or `cpu`), torch and its settings. For native play also the graph configuration's hash and the passed row-invariance check. |
| `play` | `showdown`, or `native` with the tensor audit and the shadow replay. |

**Parts.** A part of kind `games` holds Episodes, game rows or training examples: bytes that two copies of a share must have in common. A part of kind `report` holds times, memory and other details that are never compared.

**Audit.** `audit` counts only what the order asked for: the decisions that could be compared (`eligible`), those that were (`checked`) and those that differed. A machine that compares more, for example all decisions in its first generation, gives those in `extra_audit`. Two copies need not agree on `extra_audit`, but a difference found there is still a failure.

**Shadow replay.** `replayed` lists the games that were compared, `reference_limit` those Showdown could not replay, `differing` those with a difference. A sampled game that was forfeited or skipped is in none of them.

## The share failure

A `ShareFailure` says that a share failed and by which `rule`; it names no value and no message. It is stored once for a share and attempt, and it is final: a copy of the share that is played later in the same attempt does not replace it. A machine that vanishes writes none.

| `rule` | Meaning | How the generation goes on |
| --- | --- | --- |
| `shadow_difference` | Showdown's replay of a game differs. | The attempt is void. The next one is played natively under the revised ledger, or on Showdown after differences in two generations in a row. |
| `tensor_difference`, `canary_failure` | A recomputed tensor, a privacy canary or an invariance check failed. | The attempt is void and native play ends for the run (`canary_failure` in the event log). The generation is played on Showdown. |
| `rows_difference` | A damage row is not the pinned probe's. | The same, and the earlier generations with native games are tainted. |
| `host_failure` | The native host crashed, hung or answered something invalid. | The generation stops and nothing of it is kept. The next start of the run plays it natively again. |
| `other` | Anything else. | The generation stops: somebody looks first. |

A failure counts whenever it arrives, also after its attempt was voided. A shadow difference is settled by whatever voided its attempt: the revised ledger, or a halt that came first.

## Reading them

| | TypeScript (`packages/showdown-bridge/src/`) | Python (`packages/schema/python/areneon_contracts/`) |
| --- | --- | --- |
| Order | `readShareOrder` in `share-order.ts` | `read_share_order` in `share_order.py` |
| Manifest | `readShareManifest` in `share-manifest.ts` | `read_share_manifest` in `share_manifest.py` |
| Failure | `readShareFailure` in `share-failure.ts` | the schema alone: `validate("share-failure", …)` |

Both languages check the schema (`packages/schema/contracts/v1/`) and then the same rules, and refuse the same samples (`fixtures/contracts/v1/`) with the same words:

- **Order:** every share holds a game, the pair comes from an earlier generation, and the shadow games are games of the plan, sorted, each once.
- **Manifest:** the paths are safe, sorted and differ ignoring case; there is a part of kind `games`; no game is listed twice; an audit compares no more decisions than there are; the shadow replays only games that were played to an end; the fields of the inference service are given for native play and only then.

A reader looks at one record alone.

## Playing a share

`playNativeShare` in `packages/team-dataset/src/native-share.ts` plays one share of an order with the native backend. It first computes the generation itself (`ownNativeOrder`) and refuses an order that says otherwise. The directory it is given must not exist yet, and a share that fails leaves nothing in it. A finished share holds:

| File | Format | Content |
| --- | --- | --- |
| `episodes/<hash>.json` | `episode/1` | Every Episode of the share's games. |
| `game-rows.jsonl` | `game-rows/1` | Every game of the share, in plan order. |
| `spool/<hash>.jsonl` | `training-spool/2` | The training examples of the native games. |
| `tensor-digests.jsonl` | `tensor-digests/1` | The recorded digests of the native games, so that more of them can be audited later. |
| `written-seats.jsonl` | `written-seats/1` | The native games' seats as their writers kept them: each decision's request and policy, and the counts of the opponent sheet. |
| `shadow-evidence.jsonl` | `shadow-evidence/1` | Each replayed game's comparison: counts by entity, the first difference, and the replay with forced draws. |
| `refused-games/<name>.json` | `refused-game/1` | The record of each game with a wrong list or a refused choice, when there is one (see `native-loop.md`). |
| `unfeatured-games.jsonl` | `unfeatured-games/1` | The games whose damage rows the host could not build, each with the rule that failed, when there is one. |
| `rescore-priors/` | `native-priors/2` (kind `report`) | The probabilities the host answered with for a sample of the decisions, when it leaves them: more than the re-score takes, which is 1% of the decisions (at least 256) and, with `--rescore-every-graph`, at least 32 from each inference graph used. |
| `features/` | `play-rows/1` (kind `report`) | The rows the seats played with, for a run that reads candidate features or an opponent sheet. |

It returns the lists of games, the audit counts and the shadow comparison, with the forced replay of each differing game. It decides nothing about the generation. The cap on skipped games is counted over the whole plan, so a share stops only when its own skips already exceed the generation's cap.

When the native engine offered a wrong list of switches in a game, the share is played again without it and Showdown plays the game. The record in `refused-games/` says so. The same happens to a game whose damage rows the host could not build; `unfeatured-games.jsonl` says so. Such a game is not audited and not replayed for the shadow, also when the order lists it as a shadow game.

`nativeShareManifest` in `share-manifest-writer.ts` makes the manifest of a finished share, and `playEnvironment` reads its environment from `inference-env.json`. It refuses a machine whose processor or GPU libraries are not known or whose row-invariance check did not pass. The number of workers and of cards is left out: units that differ in them play for the same run.

`playShowdownShare` plays a share of an attempt on Showdown; it leaves the Episodes and the rows. `shareFailure` makes the failure of a share that could not be finished well.

## A play unit and the exchange directory

A **play unit** is a play process that is given one share at a time (`playUnitTask` in `packages/team-dataset/src/native-unit.ts`). It is asked through the field `unit` of the state file of a native play: the order, the share, which time the share is given out, the run's standing in that attempt, and the exchange directory. A unit plays native shares with its own inference service, and a share on Showdown without one; then `python -m areneon_ml.native_play.machine` says what the machine is.

The first native share of a process is audited in full, whatever the order asks for; what goes beyond the order is reported in `extra_audit`.

The **exchange** (`localExchange` in `share-exchange.ts`) is a directory. Every record in it is written whole and only where nothing is stored:

| Path | Content |
| --- | --- |
| `orders/<generation>/<attempt>.json` | The share order. |
| `issues/<generation>/<attempt>/<share>/<n>.json` | The share was given out for the `n`-th time, counted from 0, and why. |
| `shares/<generation>/<attempt>/<share>/<n>/files/` | The files of that copy. |
| `shares/<generation>/<attempt>/<share>/<n>/manifest.json` | Its manifest, written last: the share is finished. |
| `failed/<generation>/<attempt>/<share>/<rule>.json` | The share failed, and by which rule. |
| `replays/<generation>/<attempt>/<share>/<n>.json` | Games replayed for the shadow after their share was finished. |

A unit that fails stores the failure before it ends. A unit that ends and left neither a share nor a failure is lost. When a share has two copies they must agree (`sameShare`), or the run stops.

## Several play units on one machine

A play process with `--session`, `--native-wave` and `--native-workers W` takes `--native-units N` (1 to 16; 1, the default, plays as before). It then plays no game itself. It starts N play units, gives them the shares of each attempt and puts the shares together (`playUnits` in `native-units.ts`). The committed files are the same bytes as without the flag, and N can be another number for every start of a run.

The training driver takes the same flag (`python -m areneon_ml.loop run --native-workers W --native-units N`) and passes it on. It refuses a machine with fewer GPUs than units, unless the service runs on the CPU, and its memory guard counts every unit.

- **Processes.** A unit is the same command with its own inference service, which lives as long as the run. `--native-threads` and `--native-workers` are for each unit; `--native-unit-threads` is for all of them and is divided.
- **Devices.** Unit `i` sees the GPU `i`. When `CUDA_VISIBLE_DEVICES` is a list, it sees the `i`-th of the list, and a list that is too short is refused. An empty value means that no unit has a GPU.
- **Processors** are divided evenly and a core is not shared by two units, when there is at least one processor for each.
- **A lost unit** is started again and its share is given out again. The fifth loss of one share in an attempt stops the run.
- **A unit that fails** has the whole attempt voided, after all shares of it are settled. When the generation goes on with Showdown, the units are started again without an inference service.
- **Files.** The exchange is in `<out>/units` while the generation is played and is removed with success. `inference-env.json` and `served-weights.json` are those of the lowest share that has them; units that served different weights stop the run. The native summary lists under `units` which unit played which share, how often it was given out and how long it took.

## Putting the shares together

`playNativeGeneration` in `native-generation.ts` takes a `ShareSource` as `shares`. It then plays no game itself: for each attempt it stores the order, waits until every share is finished or has failed, checks the finished ones and moves their files into the attempt's directory (`share-gather.ts`). Everything after that is the code of a generation played in one process, so the committed files are the same bytes for any number of shares and any order of arrival.

Settled there, over all games of the generation:

- the plan (each game once, with its seed) and the training stream in plan order;
- the cap on skipped games, for all games and for the native ones;
- the cap on skipped games and games sent to Showdown for a wrong list or for their damage rows, counted together;
- the least number of audited decisions: what the shares' samples lack is audited from the recorded digests;
- the sample of damage rows compared with the pinned probe, and the sample scored again at batch 1;
- the shadow: its sample is drawn after play, as in one process. When a sampled game was forfeited or skipped, another takes its place; if no share replayed that one, the source has it replayed (`replayShadowGames`). The report is joined from the shares' evidence, so a difference gives the same revised ledger for any number of shares.

**The source** (`ShareSource`) says how shares travel: it stores an order only where none is stored and hands back the stored one, collects the shares, lists the stored failures and has single games replayed. `playUnits` is the source for one machine. There is none yet that uses a bucket.

**Failures** are read before an order, after the shares have arrived and before the attempt can commit. Which of them still ask for something is worked out from the run's event log (`nextFollowUp`), so a machine that takes the run over comes to the same answer. A shadow difference is decided first, from its evidence; a halt that is also due follows at the next attempt number, before anything is played.

**A lost machine** changes no game. `issueShare` in `share-issues.ts` stores a record each time a share is given out (`first`, `lost` or `late`) and stops the run when one share is lost for the fifth time in one attempt.

Not written there: the generation's `inference-env.json`, and the time spent on opponent sheets (`sheet_blocks` is null).

## Checking an order and a share

`packages/team-dataset/src/share-checks.ts` holds the checks. Each refusal is a `ShareRefusedError` whose `rule` names the fault; the message quotes no path or value.

- **`checkOrder(order, own)`** compares an order with what a machine computed itself: run, attempt, checkpoints, plan, commits, engine and ledger. For native play every shadow game must be one that is played natively, and the sample must hold at least 5% of the native games and at least 64 (all of them when there are fewer): `shadow-game-not-native`, `shadow-sample-too-small`.
- **`checkShare(manifest, …)`** first checks the order in the same way. It then refuses a share of another order, attempt or checkpoint, from another environment (`other-processor` when only the processor differs), with a game missing or of another share, with less audited than the order asks for (`audit-incomplete`: under `full` every decision, under `sampled` at least one when a sampled game was played natively), or with a difference found by the audit, the extra audit or the shadow. The directory must hold exactly the listed files with their sizes and hashes, and every record must be labelled `synthetic`. A repeated game is refused by the reader.
- **`sameShare(a, b)`** says whether two copies agree on what they must have in common. It leaves out the parts of kind `report`, `extra_audit` and `r_inv`.

`checkShare` knows these formats of a part of kind `games` and refuses any other (`unknown-format`):

| Format | Content |
| --- | --- |
| `episode/1` | One Episode as JSON. |
| `training-spool/2` | A header line, then one training example per line. |
| `game-rows/1` | One played game per line: its row and the hashes of its Episodes. |
| `tensor-digests/1` | One native game per line: the digest recorded for each decision. |
| `written-seats/1` | One native game per line: what its writers kept of each seat. |
| `shadow-evidence/1` | A header line, then one replayed game per line. |
| `refused-game/1` | The record of one refused game. It must be of this run, generation, attempt and engine and of a native game of the share, otherwise the share is refused (`refused-game-foreign`). |
| `unfeatured-games/1` | One game per line: its place in the plan and the rule that failed. Each must be a native game of the share, otherwise the share is refused (`unfeatured-game-foreign`). |

With `differing`, `checkShare` hands back a share whose shadow found a difference, for the gatherer to decide. What only the whole generation can show is not checked here.
