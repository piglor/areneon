# Contributing to Areneon

Thanks for your interest. Areneon is pre-alpha (Wave 1).

## Where work is tracked

- Engineering work, ADRs and experiments: Redmine, https://redmine.piglor.com/projects/areneon
- GitHub Issues: community bug reports and questions only.

## Ground rules

- **Never commit a real competitive team.** Private teams live in the private R2 bucket (ADR-015) and, on the owner's workstation, only under gitignored `private-data/` (staging and the verified local snapshot copy). Tokens for that bucket never enter the repository, a log, a chat or a command line; agents never run commands holding them. An AI agent works with private teams or starts a rented session with them only under the owner's recorded permission, and each such run only after the owner's yes to its limits (`docs/own-teams.md`). Private teams never reach a cloud worker (one exception in `AGENTS.md`), a public dataset or a published checkpoint or Episode. Public fixtures under `fixtures/` must be synthetic or sanitized and are CC0. A pre-commit hook and CI reject PokePaste-shaped files elsewhere; the only exemptions are exact paths listed in `.pokepaste-guard-allow`. A second guard (`scripts/check_data_class.py`, ADR-008) rejects committed JSON or JSONL labelled `"data_class": "private"`, and team-shaped JSON outside `fixtures/` (a set, or a Pokémon from a `|request|`) unless it is labelled `"data_class": "synthetic"` at its root. It also requires `"data_class": "synthetic"` on every team record and team manifest (ADR-013), and rejects JSON it cannot parse, so do not commit JSON with comments. `scripts/check_binary_files.py` rejects committed binary data (Parquet, DuckDB, age, or any file that is not UTF-8 text).
- **Do not copy AGPL code** (the Pokémon Showdown client, Champions Calc). Write independently.
- The pinned Showdown engine is the only authority on legality. Areneon code never declares a choice legal by itself.

## Setup

Requirements: Node 24 LTS, pnpm 10 through corepack (`corepack enable`: it installs exactly the `packageManager` version in `package.json` and refuses it unless its sha512 matches), [uv](https://docs.astral.sh/uv/) (installs Python 3.12), GNU Make ≥ 3.82 (macOS ships 3.81: `brew install make` and run `gmake`).

```bash
git clone --recurse-submodules https://github.com/piglor/areneon.git
cd areneon
make setup check   # build pinned Showdown, install everything, run every offline CI gate
```

`gitleaks` and `osv-scanner` run in CI. `make showdown` rebuilds the pinned engine in `vendor/pokemon-showdown` after a submodule update.

### Bumping the Showdown pin

The engine is the legality authority, so a pin bump is its own PR:

1. Move the submodule (`git -C vendor/pokemon-showdown checkout <sha>`; its URL in `.gitmodules` is the fork `piglor/pokemon-showdown`, so fetch the commit from there) and set `PINNED_SHOWDOWN_COMMIT` in `packages/showdown-bridge/src/engine.ts` to the same SHA.
2. `make showdown`, then `node packages/showdown-bridge/scripts/capture-golden.ts`.
3. Review every changed fixture under `fixtures/showdown/` and update the gap ledger records in `rules/gaps/`, then regenerate [docs/showdown-champions-gaps.md](docs/showdown-champions-gaps.md) with `node packages/showdown-bridge/scripts/gaps-doc.ts` (a test fails while the doc and the records differ).
4. Move the rules channel to the new build (ADR-007): set `hash` in `rules/channels/stable.json` to the output of `node packages/showdown-bridge/scripts/rules-hash.ts` and raise `seq` by 1. The rules snapshot includes the engine commit, so `node packages/showdown-bridge/scripts/check-rules.ts` (part of `make ts`) fails until you do.

### Changing the rules

Cross-language contracts (ADR-008) are JSON Schemas in `packages/schema/contracts/v<N>/`. Edit the schema, never the generated code: run `make contracts-update` and commit the schema with the regenerated TS types (`packages/schema/generated/`) and pydantic models (`packages/schema/python/areneon_contracts/models/`). `make contracts` (in `make ts`; CI runs the TS half in the typescript job and the Python half in the python job) refuses a schema outside its profile and any drift. After a contract change, also re-capture the shared sample corpus with `node packages/showdown-bridge/scripts/capture-samples.ts`. The samples are captured and checked against a frozen Showdown build at the commit in `fixtures/contracts/sample-engine.json`, not the live pin: build it once with `make sample-engine` (`make setup` and `make ts` do). Set `ARENEON_SAMPLE_ENGINE_DIR` to an absolute path to share one build between worktrees. The golden data the samples read (the synthetic team, the team vocabulary and its summary, the move classes, the engine-data v2 table) is likewise frozen in `fixtures/contracts/sample-inputs/`, each file under the SHA-256 in its `manifest.json`, together with the synthetic team pastes the samples read (`teams/`, copies of the pastes under `fixtures/teams/`) and the format id they are captured for (`format_id`): a bump of the live engine pin, a re-capture of the live golden fixtures and a switch of the active format leave the samples unchanged (the mechanics config they use is still read by that format id), and the files are edited only on purpose, with the manifest and a re-capture in the same change.

Areneon's own rules (supported formats, forbidden engine rules, regulation sources, the gap ledger) are JSON records in `rules/`, validated by the schemas in `packages/schema/rules/` (ADR-007). Never put them in code. Edit a record in a normal PR; `make ts` checks it against the pinned engine. To make the change live, also point `rules/channels/stable.json` at the new snapshot hash (from `scripts/rules-hash.ts`) and raise `seq` by 1, in the same PR or a later one. `rules/channels/` holds exactly one file per channel in the `channel` enum of `packages/schema/rules/v1/channel.schema.json`; adding a channel means adding it to that enum, and any other file fails the check.

## Commits and pull requests

- [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `chore:` …).
- Reference the Redmine issue: `Refs #<id>`.
- **Sign off every commit (DCO):** `git commit -s`. By signing off you certify the [Developer Certificate of Origin 1.1](https://developercertificate.org/). CI rejects commits without `Signed-off-by`.
- Keep coverage at ≥90% lines for `packages/*` and `services/*`. Code that cannot be covered should be removed, not exempted.

## How CI chooses its scope

`.github/workflows/ci.yml` has one required check, `ci`, which needs every job below. The vitest suite and the pytest suite run
in parallel shards, twelve and ten (`scripts/ci_shard.py`: a deterministic split; vitest files by their measured seconds in
`scripts/ci_vitest_weights.json`, a new file counts 15 s until the weights are refreshed from a full run's per-file times;
pytest files by their median seconds over several runs in `scripts/ci_pytest_weights.json`, a new file counts 17 s, refreshed
with `scripts/ci_pytest_weights.py`).
Every shard writes raw coverage; `ts-coverage` and `python-coverage` merge them and enforce the same thresholds as a
single run (vitest: per-file 90% lines, branches, functions and statements, `vitest.config.ts`; pytest: 90% total,
`pyproject.toml`). They also prove that every test file ran in exactly one shard: `scripts/ci_shard.py check` and
`check-vitest` compare what each shard listed and what the merged results report with the whole suite, so a file that is
in no shard, in two, or that reported nothing fails the job. Lint, types, the config checks against the pinned engine,
licences, the secret scan, the rules store, the importer image and the DCO check run on every run.

The `scope` job decides how much of the test suite a run needs (`scripts/ci_scope.py`, taken from the base branch so a
pull request cannot edit its own scope):

| Event | Scope |
| --- | --- |
| push to `main`, `workflow_dispatch`, `merge_group` | whole suite, every threshold on the whole suite |
| pull request from a `trunk-merge/*` branch (Trunk's test pull request) | whole suite |
| any other pull request | affected only, if every changed path is understood; else the whole suite |

An affected-only run tests the changed workspace packages and every package that depends on them (transitively, from the
`package.json` files), under per-file coverage thresholds on the changed packages' sources. It runs the Python suite only
when `tests/` or a package the Python tests read changed. It runs the **whole** suite when the changed-file list is
missing or empty, when the base branch has no scope script, or when a changed path is a shared root or unknown: lockfiles,
`package.json`, `pyproject.toml`, tsconfig, vitest and eslint config, the Makefile, `.github/`, `config/`, `rules/`,
`db/`, `docs/`, `evaluation/`, `fixtures/`, `ml/`, `scripts/`, `vendor/` (the Showdown and Ninjask pins) and
`packages/schema/`. Only licence, readme-style files and issue templates change nothing. `ci` accepts a skipped test job
only when the scope said not to run it, so a skipped suite cannot pass by accident.

The same script also decides which of the other jobs a pull request needs (#1530), from the changed paths alone: `python-static`
(`py_static`), `ts-static`, `rust`, `ninjask`, `database`, `importer-image` and `licences`. Each has a flag in the `scope`
outputs and a job condition on it. The map is `ROOT_FILE_JOBS`, `DIR_JOBS` and `package_jobs` in `scripts/ci_scope.py`.
Ninjask runs for every path but `docs/` (its source scans walk the whole tree); Rust for `crates/`, the Cargo files, `config/`,
`fixtures/`, `ml/`, `tests/` and the packages the native references depend on; the database jobs for `db/`, `rules/`,
`fixtures/rules-releases/` and the rules packages; the Python static job for Python files, `tests/`, `ml/` and
`packages/schema/`; the TypeScript static job for `packages/`, `config/`, `fixtures/`, `rules/` and `evaluation/`; the licence
job for any manifest, lockfile or image recipe. `.github/`, `vendor/`, `scripts/`, the Makefile, the toolchain files, the
lockfiles and any path the map does not list run every job, so a new top-level directory runs everything until it is mapped
(`tests/scripts/test_ci_job_scope.py` fails until it is). The secret scan, osv, the PokePaste guard and DCO read the whole tree
and always run. The light native sweep skips a pull request that changes only documentation, `db/`, `tests/`, `evaluation/` or
the packages the sweep does not read (`scripts/native_sweep_scope.py`). Only an ordinary pull request skips anything: pushes to
`main`, manual runs, the merge queue and Trunk's test pull requests get every flag `true` (the heavy sweep still follows the diff
of a test pull request). A base whose script predates a flag runs that job, and `ci` fails on a job that was skipped without its
flag saying so.

Every push to `main` has its own concurrency group (`ci-refs/heads/main-<sha>`), so a burst of merges never cancels a waiting
run. A push run whose commit is no longer the head of `main` (`git ls-remote origin refs/heads/main` in the `scope` job, decided
by `is_superseded` in `scripts/ci_scope.py`) is superseded: the `superseded` output is `true`, every flag is `false`, the
suite, the sweeps, the secret scan, osv and the PokePaste guard skip, and `ci` passes only if exactly those skipped. The merge
queue already tested that commit; the run on the latest commit of `main` runs the whole suite and saves the caches. A failed
lookup is not superseded.

A change to a shared root is checked on the whole suite before it merges. Every merge is also checked on the whole suite
on `main` and in the merge queue, where the thresholds apply to the full run; that is where a regression that an
affected-only pull request could not see would surface. The merge queue itself (Trunk or
GitHub's native one) is the owner's choice: the workflow handles `merge_group` and `trunk-merge/*` either way.

Caches: the pnpm store (`setup-node`), the uv cache (`setup-uv`, keyed by `uv.lock`), the built Showdown
(`.github/actions/showdown`, keyed by the submodule commit, `.nvmrc` and the Makefile), the pinned DuckDB tool
(`.github/actions/duckdb`, keyed by its pin file and re-verified against the pinned SHA-256 on every run), and the Ninjask
cargo registry and build directory (keyed by the fork's `Cargo.lock`).

The scope and shard scripts and the weights file (`scripts/ci_*`) are in `.github/CODEOWNERS`. That is advisory today: the repository ruleset does not require code-owner review.

To add a shard, change the matrix list and `PYTHON_SHARDS` / `TS_SHARDS` together; the merge jobs fail if the two disagree.

## Licence

By contributing you agree your contributions are licensed under Apache-2.0 (code) or CC0-1.0 (fixtures).
