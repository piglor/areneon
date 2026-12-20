# Synthetic team datasets for gen9championsvgc2026regmd (dev and validation fixtures)

License: CC0 1.0 (see `fixtures/LICENSE`). Every team here is synthetic: drawn from the pinned engine's own data by a
seeded generator, never a real team.

## `fixtures-v1/`

The **dev** and **validation** splits as JSON Lines (124 teams each); the training split is generated in the same run
but is not committed.

| File | What it is |
| --- | --- |
| `teams-dev.jsonl`, `teams-validation.jsonl` | One `TeamRecord` per line, canonical (RFC 8785) form. |
| `manifest.json` | The `TeamDatasetManifest`: generator commit, config, label set and vocabulary hashes, version manifest, public keys, pilot counts and the quota plan of all three splits. |
| `hashes.json` | The sorted `record_hash` and `canonical_team_hash` lists of each committed split, and the manifest hash. |
| `pilot.json` | The recorded pilot (40,000 draws): the per-cell hit counts the plan was made from. |
| `coverage.json` | The coverage report: cells, strata and the teams each split holds. |
| `run.json` | The inputs of the run: dataset id, requested sizes, generator commit and the two **public** keys. |

Config `config/teams/gen9championsvgc2026regmd/generator.json` (uniform draws), label set
`config/teams/gen9championsvgc2026regmd/labels.json`. Every team passes the pinned engine's `TeamValidator`, round-trips
through `importPaste` and `exportPaste`, and carries labels equal to the labeller's output.

Regenerate with the active regulation set to this format:

```bash
node packages/team-dataset/scripts/fixtures.ts check          # reuses pilot.json
node packages/team-dataset/scripts/fixtures.ts check --full   # also reruns the pilot
node packages/team-dataset/scripts/fixtures.ts write --full   # remake the files (review the diff)
```

## `mixture-r-v1/`

The **dev** and **validation** splits (163 teams each) drawn by the mixture generator
`config/teams/gen9championsvgc2026regmd/generator.mixture-r.a2eddd7d.json` (role sets 700 per mille, uniform 300 per
mille): the teams the closed-sheet belief prior (`generator-matched.mixture-r-v1`) matches, and the set the prediction
quality harness plays by default. Same files as `fixtures-v1/`, plus `reference-hashes.txt` (the teams of `fixtures-v1`,
which it does not repeat). All pilot gates P1 to P4 pass; the training split is generated and not committed. Public keys
are the SHA-256 of `areneon/team-mixture-r-v1/generation` and `areneon/team-mixture-r-v1/assignment`.

```bash
node packages/team-dataset/scripts/generate.ts pilot --config config/teams/gen9championsvgc2026regmd/generator.mixture-r.a2eddd7d.json --labels config/teams/gen9championsvgc2026regmd/labels.json --format gen9championsvgc2026regmd --out .tmp/mixture-pilot.json --generation-key HEX64 [--without-proposal  (for .tmp/uniform-pilot.json)]
node packages/team-dataset/scripts/generate.ts generate <the same --config --labels --format> --out .tmp/datasets/mixture-r-v1 --dataset-id mixture-r-v1 --generation-key HEX64 --assignment-key HEX64 --dev 100 --validation 100 --training 100 --pilot .tmp/mixture-pilot.json --uniform-pilot .tmp/uniform-pilot.json --reference fixtures-v1/teams-dev.jsonl --reference fixtures-v1/teams-validation.jsonl --publish --generator-commit SHA
```

## `train-md-v1` (not committed)

The training pool of the format: the mixture `config/teams/gen9championsvgc2026regmd/generator.mixture-r.a2eddd7d.json`
(role sets 700 per mille, uniform 300 per mille, no usage table: there are no Smogon statistics for this regulation yet),
200 dev, 200 validation and 20000 training teams requested. Generate it with `generate.ts generate` as in
`docs/training-run.md`, with the public keys that are the SHA-256 of `areneon/team-train-md-v1/generation` and
`areneon/team-train-md-v1/assignment`.
