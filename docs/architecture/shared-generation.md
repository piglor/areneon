# Playing one generation on several machines: the records

A generation's games can be split into shares that different machines play. This page describes the records those machines exchange. So far there are the formats with their readers and checks, and the code that plays one share. No command uses them yet, and a run on one machine writes none.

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

A `ShareManifest` is one finished share. The machine that played it writes the manifest last, so a manifest means that its share is complete. A share that failed has none.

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

## Reading them

| | TypeScript (`packages/showdown-bridge/src/`) | Python (`packages/schema/python/areneon_contracts/`) |
| --- | --- | --- |
| Order | `readShareOrder` in `share-order.ts` | `read_share_order` in `share_order.py` |
| Manifest | `readShareManifest` in `share-manifest.ts` | `read_share_manifest` in `share_manifest.py` |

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
| `features/` | `play-rows/1` (kind `report`) | The rows the seats played with, for a run that reads candidate features or an opponent sheet. |

It returns the lists of games, the audit counts and the shadow comparison, with the forced replay of each differing game. It decides nothing about the generation. The cap on skipped games is counted over the whole plan, so a share stops only when its own skips already exceed the generation's cap.

`nativeShareManifest` in `share-manifest-writer.ts` makes the manifest of a finished share, and `playEnvironment` reads its environment from `inference-env.json`. It refuses a machine whose processor or GPU libraries are not known or whose row-invariance check did not pass. The number of workers and of cards is left out: units that differ in them play for the same run.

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

What only the whole generation can show is not checked here: the least number of audited decisions, the cap on skipped games, and a shadow sample that shrank because sampled games were forfeited.
