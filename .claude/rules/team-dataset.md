---
paths:
  - "packages/team-dataset/**"
  - "config/teams/**"
  - "config/opponent-model/**"
---
# Team datasets, generators and priors

- Generation is deterministic: seeds derive from HMAC of the generation key and a JCS preimage; the same commit, config, label set and keys give the same bytes. A change to what the proposal draws changes the generator golden digest and needs a new `generator_commit` and re-derived priors.
- Datasets are `synthetic` with a public key; sealed generation runs only in the isolated evaluation store and no key or sealed data is ever committed.
- Only `readDataset` results reach `trainingPool`; validation and evaluation-only datasets are refused as training data.
- Committed priors, usage tables and fixtures are hashed records: never edit one a run used; regenerate with the scripts in skill `regenerate-fixtures` and review the diff.
- Parquet, DuckDB and SQLite files are never committed (binary guard); DuckDB is a user-installed CLI, never a dependency.
- Optional config fields are minor changes: absent keeps every draw, fixture and hash.
- Keep package tests small (the real validator runs on thousands of draws).

Docs: `docs/architecture/team-dataset.md`, `evaluation-protocol.md`.
