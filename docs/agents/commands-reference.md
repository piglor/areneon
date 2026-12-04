# Command reference: long-form make targets

Full descriptions of the make targets whose one-line summaries in `CLAUDE.md` are shortened (`make ninjask`, `make migrate-check`, the evaluation-store check, `make db-bootstrap-test`, `make importer-e2e`). Moved verbatim from `CLAUDE.md`.

```bash
make ninjask        # build vendor/ninjask, the Areneon fork of Ninjask (training play only; cargo --locked; the package under .tmp/ninjask/python, its formats exported from vendor/pokemon-showdown into .tmp/ninjask/data and held to the fork's provenance; needs make showdown): docs/architecture/ninjask.md
make migrate-check  # the migration parity suite (#1466, docs/runbooks/migration.md): every golden, parity and differential check in dependency order, a summary of what drifted; never rewrites a golden (`MIGRATE_ARGS=--recapture` rewrites and lists changed files; `--only ID`, `--list`); run green on the current pin before a pin bump (#1103) or a new backend (#1457)
scripts/check-evaluation-store.sh --store DIR --owner USER  # owner only: read-only isolation checks of the evaluation store (docs/runbooks/evaluation-store.md)
make db-bootstrap-test  # bootstrap.sql on its own throwaway Postgres: refuses missing/blank passwords, sends none outside its CREATE ROLE
make importer-e2e   # build the importer image, import the recorded releases into a fresh db-up DB twice (commit, then no-op); db-up again before db-test
RULES_DB_PORT=55433 RULES_DB_COMPOSE_PROJECT=areneon-e2e make importer-e2e  # the same beside the default DB (db-up/db-test/db-down honour both too)
```
