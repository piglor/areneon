# Playing one generation on several machines: the records

A generation's games can be split into shares that different machines play. This page describes the record those machines exchange. So far only the format and its readers exist: no command writes or reads it yet, and a run on one machine writes none.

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

## Reading it

- TypeScript: `readShareOrder` in `packages/showdown-bridge/src/share-order.ts`.
- Python: `read_share_order` in `packages/schema/python/areneon_contracts/share_order.py`.

Both check the schema (`packages/schema/contracts/v1/share-order.schema.json`) and then the same rules: every share holds a game, the pair comes from an earlier generation, and the shadow games are games of the plan, sorted, each once. They refuse the same samples with the same words (`fixtures/contracts/v1/share-order/`).
