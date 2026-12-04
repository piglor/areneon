---
paths:
  - "packages/opponent-model/**"
  - "packages/showdown-bridge/src/world-*.ts"
  - "packages/showdown-bridge/src/search-*.ts"
  - "packages/showdown-bridge/src/damage-aware-*.ts"
  - "packages/showdown-bridge/test/fidelity/**"
---
# Opponent belief, search and damage-aware baselines

- `belief()` is a pure function of the reader's opponent half at the request (never a fold of lines). Its input type has no field for the real opponent team, omniscient log, hidden verdicts, own half or seed (`test/privacy.test.ts`).
- Exact arithmetic only (BigInt `Ratio`s); no float, no `Math.floor/round/pow/...` in the package (a packaging test scans).
- The package is engine-free and imports no Node built-in; the bridge does not import it either. Composition roots in `packages/team-dataset` join them through structural ports.
- Every belief change that alters output bumps `BELIEF_FORMAT` and rewrites `fixtures/opponent-model/golden.json` deliberately; identity hashes (belief, damage-aware, search, feature set) then move and dependent vectors are recomputed (Python twins pinned).
- Every new consumer ships an invariance test (equal player channel, different unrevealed opponent fields, byte-identical output), a negative control handed the real team, and a canary scan.
- Search and world builder: the scenario world never changes the live battle; worlds are typed refusals, never repaired; a refused world is counted. Fidelity oracle code is test tooling, isolated by `fidelity-isolation.test.ts`.
- `damage-aware@v1` is unchanged bug-for-bug; fixes are new versions (new record file, new identity).
- Never edit a record a run has used; a new version is a new file.

Docs: `docs/architecture/opponent-model.md`, `opponent-sheet.md`, `damage-aware.md`, `search.md`, `search-distillation.md`, `team-preview.md`.
