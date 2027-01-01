---
name: regenerate-fixtures
description: Use when re-capturing golden fixtures after a Showdown pin bump or engine-facing change, exporting engine-derived tables (engine data, team vocabulary, role sets, move classes, priors), generating synthetic team datasets, running the reducer sweep or the throughput harness, or deriving the Smogon usage prior. Holds the exact command lines.
---

# Regenerate fixtures, tables and datasets

Moved verbatim from the Commands section of `CLAUDE.md`. Review every diff before committing.

Reducer sweep (#919; reads a verified dataset, writes only to `--out`; the actor mixes include `uniform-all`, a sampler over every candidate pending ones included, which is what a random-initialised policy is; about 0.15 s per battle after a 30 s pool load; the check takes about 20 ms per request):

```bash
node packages/team-dataset/scripts/reducer-sweep.ts --config RUN_CONFIG.json --mix random-legal|pending-first|rule-vs-random|uniform-all|uniform-vs-random --battles 1100 [--start 0] [--run-key sweep-1] [--only-ability Illusion] [--only-move Transform,Copycat] --out OUT.jsonl
uv run python scripts/reducer_sweep.py OUT.jsonl...   # reducer and encoder at every request; each refusal kind with a count and its shortest example; exit 1 on any refusal (nothing is excluded; the Illusion `|replace|` is reduced, #851) and on an input that checked nothing; the play script exits 2 on an unknown flag, a missing value, an unknown mix or a `--battles` below 1; `--only-ability Illusion` plays only teams that hold the ability and ignores the config's `excluded_abilities` (the way to sweep Illusion battles); `--only-move a,b` plays only teams that hold one of the moves (names or ids; the Transform sweep of #938)
```

Throughput harness (decisions per host-core-hour of an arm; exact host CPU of the arm's whole process tree, the ADR-028 idle-machine guard, one `ThroughputRecord` per run; definitions and protocol in `docs/architecture/throughput.md`; a real baseline needs an idle machine, so run it only as the measurement tickets say):

```bash
node packages/team-dataset/scripts/throughput-bench.ts run --arm showdown --out OUT --config RUN_CONFIG.json --run-dir RUN --preview ID --battle ID --engine-data E --worker-python W --ids-python PY --game-processes 4,6 --repeats 3 [--mode non-idle --min-mem-gib 10 --nice 19]   # the play-generation.ts path exactly as the loop runs it, interleaved rounds
node packages/team-dataset/scripts/throughput-bench.ts run --arm command --out OUT --arm-id ID --arm-label TEXT --arm-report FILE -- COMMAND ARGS...   # any other arm: it writes an ArmReport
node packages/team-dataset/scripts/throughput-bench.ts run --arm ma --out OUT --config RUN_CONFIG.json --run-dir RUN --preview ID --battle ID --engine-data E --worker-python W --ids-python PY --backend-ledger LEDGER --ninjask-python PY312 --ninjask-data D --ninjask-pythonpath P --repeats 3   # M-A (#1539): native loop play (judge pending, full-tier routing, shadow sample) interleaved with the Showdown loop play on one plan; then `ratios OUT/*-sd-r* OUT/*-nat-r*` (docs/training-run.md)
node packages/team-dataset/scripts/throughput-bench.ts guard | verify RECORD... | summarise RECORD_OR_DIR...   # idle check now; contract reader; median and range per arm
python -m areneon_ml.loop.play_ids --config C --engine-data E --preview P --battle B   # the policy id and encoder version a direct play-generation.ts run needs
```

Re-capture golden fixtures and team verdicts (only after a deliberate Showdown pin bump or engine-facing change; review the diff):

```bash
node packages/showdown-bridge/scripts/capture-golden.ts
node packages/showdown-bridge/scripts/capture-choices.ts   # golden choice corpus; also after an enumerator change
node packages/showdown-bridge/scripts/capture-choice-channels.ts   # the player channel of each choice-corpus case (`fixtures/showdown/<format>/choice-channels/channels.json`, read by tests/ml/model/test_target.py); after capture-choices.ts or a pin bump
node packages/showdown-bridge/scripts/capture-samples.ts   # shared contract sample corpus; also after a contract change; needs `make sample-engine` (the frozen engine at the sample commit)
node packages/showdown-bridge/scripts/export-team-vocabulary.ts   # golden team vocabulary (about 10 s); also after a vocabulary-export change; run before capture-samples.ts, which reads it
node packages/showdown-bridge/scripts/export-role-sets.ts   # golden role-set table (ADR-020); after a pin bump or a role-set export change, once the team vocabulary is current
node packages/showdown-bridge/scripts/export-move-classes.ts   # golden move-class table (the move-use diagnostic); after a pin bump or a class-rule change
node packages/showdown-bridge/scripts/export-generator-prior.ts --commit <40 hex>   # config/opponent-model/<format>/generator-matched.<config_id>.json (ADR-025 §10); after a generator config change or a deliberate change of the proposal's draw rules (the commit of that code)
node packages/showdown-bridge/scripts/export-role-sets-prior.ts   # config/opponent-model/<format>/role-sets.fill-<config_id>.json (ADR-025 §2); after a role-set table, fill-prior or `role-sets-prior.ts` change; review the diff
node packages/showdown-bridge/scripts/capture-random-corpus.ts   # random-play channel corpus (needs a built engine); also after an engine-facing change
node packages/showdown-bridge/scripts/capture-open-regime-corpus.ts   # open-regime channel corpus `fixtures/showdown/gen9championsvgc2026regmcbo3/open-regime/` (ADR-027 slice 1: seeded A1 battles of the open-sheet format, one game each, on the random corpus's teams); after a pin bump, an engine-facing change or a change of the random corpus's first eight battles
node packages/showdown-bridge/scripts/capture-unavailable-corpus.ts   # channels with `|error|[Unavailable choice]` lines (pending-first play on the fixtures-v1 teams); then rewrite the reduced snapshots (tests/ml/reducer/test_unavailable.py)
node packages/showdown-bridge/scripts/capture-search-fidelity-corpus.ts [--states] [--extend] [--dataset DIR]...   # the targeted fidelity corpus `fixtures/showdown/<format>/search-fidelity/` (ADR-026 slice T); after a pin bump, an engine-facing change or an edit of its `targets.json`; DIR is a `generate` output whose dev split supplies teams (see its README); `--states` captures the second corpus `search-states/` instead; `--extend` keeps the committed battles and adds only what a short target still lacks (#1187)
node packages/showdown-bridge/scripts/capture-refused-status-battles.ts   # the battles with a foe whose status the damage probe refuses, `fixtures/showdown/<format>/held-berry/` and `asleep-in-terrain/`; after a pin bump or an engine-facing change
node packages/showdown-bridge/test/fidelity/report-cli.ts --json fixtures/showdown/<format>/search-fidelity/fidelity-report.json > fixtures/showdown/<format>/search-fidelity/fidelity-report.md   # the full fork-oracle fidelity report (ADR-026 slice F; about 5 minutes, test tooling); after a corpus, pin or record change (a test fails on a stale `inputs`), then edit `admitted` in the newest `config/search/world-writers.v<N>.<pin>.json` to the report's admissions
node packages/team-dataset/scripts/differential-report.ts [--part ID --parts DIR | --merge DIR]   # the differential harness's self-differential report `fixtures/showdown/<format>/differential/self-report.{json,md}` (ADR-030 G1: the pinned probe against itself over every query the feature builders issue on the committed corpora; about half an hour of probe work, `--part` per corpus in separate processes, then `--merge`); after a pin bump, a builder, probe, corpus or harness change (a test fails on stale `inputs`)
node packages/showdown-bridge/scripts/capture-projection-points.ts   # the battle-state projection points fixtures/showdown/<format>/projection/points.json (ADR-030 G4, read by tests/ml/projection); after a pin bump, a recorder change or a new spec record
node packages/team-dataset/scripts/differential-battle.ts --battles 2000 [--start 0] [--chunk 50] [--max-turns 100] [--dataset DIR] [--out FILE]   # the battle-level differential's size check (ADR-030 G2, docs/architecture/differential.md): a fresh corpus of seeded battles on generator-pool teams (dev and training, never validation) across uniform-all, random-legal and pending-first, each recorded as a `BattleTrace` on the unmodified engine and replayed with its draws forced; prints differences, entity and interaction-class counts, wall time and trace bytes per battle; writes nothing but --out; exit 1 on any difference
node packages/showdown-bridge/scripts/capture-illusion-battle.ts   # the Illusion battle (a Zoroark on both sides whose disguises break); then rewrite the reduced snapshots with `ARENEON_UPDATE_GOLDEN=1 uv run pytest tests/ml/reducer/test_illusion_battle.py --no-cov`
node packages/showdown-bridge/scripts/capture-fling-battle.ts   # the Fling of an item already gone (`-enditem` with no name, #1162); then rewrite the reduced snapshots with `ARENEON_UPDATE_GOLDEN=1 uv run pytest tests/ml/reducer/test_fling.py --no-cov`
node packages/showdown-bridge/scripts/capture-baton-pass-battle.ts   # the Baton Pass battles (stages passed on a `[from] Baton Pass` switch, #1099; a passed Substitute, #1102); then rewrite the reduced snapshots with `ARENEON_UPDATE_GOLDEN=1 uv run pytest tests/ml/reducer/test_baton_pass.py tests/ml/reducer/test_baton_pass_volatiles.py --no-cov`
node packages/showdown-bridge/scripts/mechanics-inventory.ts   # the mechanics coverage inventory, its weights report and docs/mechanics-inventory.md (#1465); after a pin bump or an export change; `--dataset DIR [--out FILE]` weights over fixtures-v1 + a generated dataset's dev and training splits, `--run-dir R --generations 100,101` run counts printed (read only, synthetic Episodes, never committed)
node packages/showdown-bridge/scripts/export-trap-effects.ts   # the abilities, items and moves that take part in trapping (`fixtures/showdown/<format>/trap-effects.json`); after a pin bump
node packages/showdown-bridge/scripts/export-volatile-copy.ts   # which volatiles a Baton Pass / Shed Tail hands over (`noCopy` in the engine's condition data, #1102); after a pin bump
node packages/showdown-bridge/scripts/export-shown-species.ts [format ...]   # the species the engine announces each species as (`fixtures/showdown/<format>/shown-species.json`; a hidden forme such as Greninja-Bond is shown as Greninja until a reveal), for the active format and every format named; after a pin bump. Then `node packages/showdown-bridge/scripts/native-belief-ref.ts` if the belief cases move
node packages/showdown-bridge/scripts/export-cosmetic-forms.ts [format ...]   # the cosmetic formes (Florges-Blue, Furfrou-Dandy, ...) the engine-data table has no row for (`fixtures/showdown/<format>/cosmetic-forms.json`: forme id to base species id); after the engine-data export and after a pin bump, for the active format and every format named
node packages/showdown-bridge/scripts/native-player-view-cases.ts   # the PlayerView reference cases (`fixtures/native-observation/player-view/cases.json`: mutation corpus, open-regime and omniscient logs, `playerChannel`'s verdict on each; ADR-033 A1, #1593); after a change of `checkChannel` or a corpus. The Rust validator (`crates/areneon-observe/src/player_view.rs`, `tests/player_view.rs`) must equal it. A crate change also needs `crate_trees` of `config/native-observation/bit-equality.json` set to `git rev-parse HEAD:crates/<crate>`
node packages/showdown-bridge/scripts/export-field-conditions.ts   # the side-condition and pseudo-weather ids the engine starts in the format's mod (`ml/areneon_ml/reducer/data/field-conditions.<format>.json`; the native observation core reads its capacities from it, ADR-033, #1592); after a pin bump
node packages/showdown-bridge/scripts/export-engine-data.ts # engine-data table + hash (ADR-010); after a pin bump
node packages/showdown-bridge/scripts/export-engine-data-2.ts # engine-data version 2 table + summary (ADR-010 erratum A4 item 7); after a pin bump or an export change
PYTHONPATH=.:packages/schema/python python -m scripts.derive_usage_prior --inputs config/opponent-model/<format>/smogon-chaos.<month>-<cutoff>.inputs.json --raw-dir .tmp/chaos --out config/opponent-model/<format>/usage-prior.<month>-<cutoff>.json [--report R.json] [--fallback]   # the Smogon usage prior (ADR-025 §2, #1120; `--fallback` #1209: fill the species the source lacks from the generator-matched prior); the raw files are downloaded by hand into the gitignored .tmp/chaos and checked against the input record's size and SHA-256
node packages/opponent-model/scripts/usage-prior-report.ts PRIOR.json   # the move design's largest deviation from a prior's stated marginals (derivation report)
```

Generate a synthetic team dataset (ADR-013; the pilot of 40,000 draws takes about a minute, then about 1 ms per draw; `pilot` records the pilot alone, `generate --pilot FILE` reuses it; output goes to the `--out` directory and is not committed unless it is a deliberate fixture):

```bash
node packages/team-dataset/scripts/generate.ts generate --config config/teams/gen9championsvgc2026regmc/generator.json --labels config/teams/gen9championsvgc2026regmc/labels.json --format gen9championsvgc2026regmc --out OUT_DIR --dataset-id ID --generation-key HEX64 --assignment-key HEX64 --dev 100 --validation 100 --training 1000 [--reference earlier/records.dev.jsonl ...]
node packages/team-dataset/scripts/sealed.ts <generate|reveal-hash|retire|verify> ...   # owner only, inside the isolated store (docs/runbooks/evaluation-store.md section 9)
node packages/team-dataset/scripts/duckdb-writer.ts write --dataset OUT_DIR --labels config/teams/gen9championsvgc2026regmc/labels.json --out SNAP_DIR --shard-key HEX64 --snapshot-id ID [--splits dev,validation] [--require-pinned]   # Parquet shards + snapshot.json (needs the DuckDB CLI: DUCKDB_BIN or PATH)
node packages/team-dataset/scripts/duckdb-writer.ts verify --snapshot SNAP_DIR/snapshot.json --shards SNAP_DIR --dataset OUT_DIR --labels ...   # shards back to the dataset's records, byte for byte
DUCKDB_BIN=... node packages/team-dataset/scripts/measure-shards.ts OUT_DIR SNAP_DIR [--split dev]   # write/read time and memory
node packages/team-dataset/scripts/check-team-labels.ts   # in make ts and CI: label sets and generator configs under config/teams/ against the pinned engine
```
