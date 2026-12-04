# Package map

The full subsystem documentation lives in `docs/architecture/` (index: `docs/architecture/README.md`). Read the doc of the area you touch before changing it; this file holds only what every agent must hold in mind.

### Package map

One or two sentences per area; each links to its doc under `docs/architecture/`.

- [`contracts.md`](docs/architecture/contracts.md): `packages/schema` (JSON Schema contracts, generated TS types and pydantic models, `fixtures/contracts/` sample corpus) and `fixtures/`.
- [`showdown-bridge.md`](docs/architecture/showdown-bridge.md): `packages/showdown-bridge`: engine loading, rules/formats, request decoding, `runBattle` (A1), `enumerateCandidates`/`CloneJudge`, golden fixtures.
- [`observation-episodes.md`](docs/architecture/observation-episodes.md): `observation.ts`, `episode.ts`, `own-team-stats.ts`, `training-loader.ts`, `team-class.ts`: the privacy-critical path from a channel to training data.
- [`engine-data-vocabulary.md`](docs/architecture/engine-data-vocabulary.md): `engine-data.ts`, `team-vocabulary.ts`, `role-sets.ts`: hashed vocabularies derived from the pinned engine.
- [`policy-worker.md`](docs/architecture/policy-worker.md): `policy-protocol.ts`, `policy-worker.ts`, `policy-actor.ts` and `ml/areneon_ml/worker`.
- [`reducer-encoder.md`](docs/architecture/reducer-encoder.md): `ml/areneon_ml/reducer`, `model`, `checkpoint`: clean-room reducer, encoder (+ options), networks, checkpoints.
- [`mechanics-probe.md`](docs/architecture/mechanics-probe.md): `packages/showdown-bridge/src/mechanics-*.ts`: the engine reads every stat, speed and damage value; Areneon computes none, except the damage kernel for training games on admitted content (ADR-030).
- [`opponent-model.md`](docs/architecture/opponent-model.md): `packages/opponent-model` and the prior derivations: belief over the opponent from the player view, the sampler, evidence, usage priors, sheet block.
- [`opponent-sheet.md`](docs/architecture/opponent-sheet.md): ADR-027: opponent sheet block, builders, open/closed sheet regimes.
- [`damage-aware.md`](docs/architecture/damage-aware.md): `damage-aware@v1` to `v7`: inputs, actor, v2 over belief worlds, v3 engine choice location, v4 to v7 situational and success-chance scoring, identity and the opponent wiring.
- [`search.md`](docs/architecture/search.md): World facts, world builder and writers, fidelity oracle, search worlds, `SearchConfig`, the search actor.
- [`battle-state-tensors.md`](docs/architecture/battle-state-tensors.md): `battle-state-spec.ts`, `config/engine-state/`: the `BattleStateSpec` (ADR-030 step 5 groundwork): battle-state tensor fields with engine sources, visibility classes, projection rules and the encoder/reducer map; record v2 and G4's reference packer and projection (`ml/areneon_ml/projection`, `projection-points.ts`), bit-equal to the encoder; no engine yet.
- [`search-distillation.md`](docs/architecture/search-distillation.md): ADR-026 E2: search labellers, label stream, distillation.
- [`population.md`](docs/architecture/population.md): ADR-021: population loop, ladder, Bradley-Terry rating, copy and explore, health, PFSP.
- [`team-preview.md`](docs/architecture/team-preview.md): ADR-029: solver, hypothetical preview battle, payoff table, best-response gain.
- [`features.md`](docs/architecture/features.md): ADR-022: candidate feature builders, wire fields, encoder use and cost gates.
- [`damage-kernel.md`](docs/architecture/damage-kernel.md): `damage-kernel*.ts`, `config/backends/<format>.damage-kernel.{effects.json,admission.jsonl}`, `fixtures/backends/<format>/damage-kernel-targeted.json`, `differential-kernel.ts`: ADR-030 step 3's clean-room integer damage kernel behind the probe interface, training games only, admitted by byte-equality; not wired into any run yet.
- [`training-loop-learner.md`](docs/architecture/training-loop-learner.md): `ml/areneon_ml/learner`, `loop`: PPO learner, cloning, generation loop, run metrics, teacher data.
- [`league.md`](docs/architecture/league.md): `league-seed.ts`, `league-run-record.ts`.
- [`progress-evaluation.md`](docs/architecture/progress-evaluation.md): `ml/areneon_ml/progress`, `report`: progress evaluation, head to head, scripted h2h, diagnostics, dashboard.
- [`evaluation-protocol.md`](docs/architecture/evaluation-protocol.md): `evaluation-register.ts`, `evaluation-plan.ts`, `sealed*.ts`: records, register chain and sealed sets.
- [`team-dataset.md`](docs/architecture/team-dataset.md): `packages/team-dataset`: generator, records, shards, working database.
- [`private-teams.md`](docs/architecture/private-teams.md): `packages/private-team-store`, owner-session guard, private test: the owner-only path for real teams.
- [`inspector-replay.md`](docs/architecture/inspector-replay.md): `packages/public-state`, `replay-view`, `ml/areneon_ml/inspector`: offline inspection pages and replays.
- [`rules-store.md`](docs/architecture/rules-store.md): `packages/rules-store`, `rules-importer`, `db/`.
- [`repo-guards-ci.md`](docs/architecture/repo-guards-ci.md): `scripts/check_*.py`, `.github/workflows/ci.yml`.
- [`a2.md`](docs/architecture/a2.md): `packages/bot-client`, `server-lines.ts`, `session.ts`.
