# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

@AGENTS.md

The rules above (worktrees, Redmine, privacy, gates, commits) are binding. This file adds commands and the architecture you need before touching code.

## Commands

Clone with `--recurse-submodules`. Toolchain: Node 24 + pnpm 10, uv (Python 3.12). GNU Make ≥ 3.82.

```bash
make setup          # build pinned Showdown, uv sync, pnpm install, pre-commit install
make check          # every offline CI gate: python + ts + guards
make showdown       # rebuild vendor/pokemon-showdown (needed before any TS test)
make ninjask        # build vendor/ninjask (training play only; needs make showdown)
make ts             # pnpm lint && pnpm typecheck && pnpm test (vitest, coverage) + check-rules.ts
make python         # ruff check, ruff format --check, mypy, pytest (coverage)
make migrate-check  # migration parity suite; never rewrites a golden
make contracts      # contract schemas fit their ADR-008 profile; generated TS types and pydantic models have no drift
make contracts-update  # regenerate the TS types and pydantic models after a schema change (commit the result)
make guards         # team guards (PokePaste text, JSON data_class) + production licence allowlist
make db-up db-test  # rules store on a fresh local Postgres 18 (127.0.0.1:55432): roles, migrations, tests
make db-down        # remove that container
make importer-e2e   # importer image against a fresh db-up DB (RULES_DB_PORT / RULES_DB_COMPOSE_PROJECT for a second DB)
```

Other targets (`db-bootstrap-test`, `check-evaluation-store.sh`) and long forms: `docs/agents/commands-reference.md`.

Single tests. The coverage thresholds apply per file and fail on a subset, so run without coverage:

```bash
pnpm exec vitest run packages/showdown-bridge/test/runner.test.ts        # one file
pnpm exec vitest run packages/showdown-bridge/test/request.test.ts -t "forced switch"
uv run pytest tests/scripts/test_check_licenses.py --no-cov               # add ::test_name for one
```

Re-capture, export, generate and sweep command lines (golden fixtures, engine-derived tables, team datasets, reducer sweep, throughput harness, usage prior) live in the `regenerate-fixtures` skill (`.claude/skills/regenerate-fixtures/SKILL.md`). Re-run the golden fixtures after a change to the Showdown pin, request decoder or legal-choice enumeration.

TypeScript runs directly under Node's type stripping (`.ts` imports, `erasableSyntaxOnly`): no build step, no parameter properties, enums or namespaces.

## Architecture

### Layout

**Polyglot monorepo** (ADR-002): TypeScript in `packages/*` (pnpm workspace), Python in `scripts/`, `tests/`, `ml/areneon_ml` (policy worker, reducer, encoder, networks, learner, loop, progress evaluation, inspector) and the generated-contracts package `packages/schema/python` (uv workspace members), Rust in `crates/` once the first crate lands, `services/` later. `packages/schema` holds the JSON Schema contracts: the rules records (`rules/`, ADR-007) and the cross-language contracts (`contracts/v<N>/`, ADR-008), from which the TS types (`generated/ts/`) and the pydantic models (`python/areneon_contracts/models/`) are generated and checked in. `fixtures/` (CC0, synthetic or sanitized) is the only place for committed data; `config/` holds reviewed, versioned, hashed data (rules never live in code constants).

### Invariants every agent must hold

1. **The pinned engine is the only legality and mechanics authority** (ADR-003). Only `packages/showdown-bridge` talks to it; game rules and numeric values come from the engine or reviewed hashed records in `rules/` and `config/`, never code constants. `vendor/ninjask`: training play only. No AGPL code.
2. **Player perspective only.** Every policy, observation, encoder, belief, search or feature input is a pure function of one player's own channel (`PlayerChannel`), own team and the version manifest. Omniscient logs, hidden verdicts, the battle seed and the opponent's team never reach a model input, worker, checkpoint or Episode. Enforce by types, invariance tests with a negative control, and canaries.
3. **Privacy.** Every record has a `data_class`; real teams are never committed (private bucket and gitignored `private-data/` only; one exception in `AGENTS.md`); a team is `synthetic` only if its hash is in a verified synthetic set. Error messages on private paths state a rule, never a value.
4. **Determinism.** Seeded PRNGs only (never `Math.random`), RFC 8785 JCS for hashed records, integers (ppm) in contracts and anything hashed, no wall-clock in committed records.
5. **Identity and format constants.** Bump the relevant `*_FORMAT` constant when a value is computed differently for the same input; golden tests then fail until the fixture is rewritten and reviewed. Never edit a record a run has used (a new version is a new file). Never edit `packages/public-state/src/interpreter.cjs` for a feature: its hash moves every baseline, feature-set and belief identity.
6. **Contracts** are integers-only and closed (ADR-008 profile). A new optional field is a minor change and "absent keeps every byte and hash"; anything else is a new `schema_version`. TS reader and Python twin agree through `fixtures/contracts/`.
7. **Fail closed.** Unknown lines, fields, ids or shapes raise typed errors; document limits where they live.
8. **Coverage.** Every new line is covered (90% per file) or removed; hooks are never bypassed.

### Where to read more

- Subsystem docs (read the one for the area you touch): `docs/architecture/README.md`; area descriptions in `docs/agents/package-map.md`; full invariants in `docs/agents/invariants.md`.
- Path-scoped rules (load automatically when you touch matching files): `.claude/rules/`.
- Fixture, table and dataset regeneration commands: skill `regenerate-fixtures`.
- Long command forms: `docs/agents/commands-reference.md`.
