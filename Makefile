SHELL := /bin/bash
.SHELLFLAGS := -euo pipefail -c
.PHONY: native-loop-ninjask native-loop-py native-loop-worker native-loop-py-check native-loop-py-teams native-loop-py-smoke native-observation-harness native-observation-sweep setup showdown sample-engine ninjask migrate-check check python ts contracts contracts-update guards team-guard licences licences-selftest db-up db-down db-test db-bootstrap-test importer-image importer-e2e rust rust-lint rust-cover rust-cover-shard rust-cover-merge rust-tail rust-deny

# One-time setup for a clean clone.
setup: showdown sample-engine
	uv sync
	pnpm install
	uv run pre-commit install

# Build the pinned reference engine (ADR-003). Install scripts stay off:
# the sim needs no native add-ons, and vendored packages run no code here.
showdown:
	git submodule update --init vendor/pokemon-showdown
	cd vendor/pokemon-showdown && npm ci --ignore-scripts --no-audit --no-fund && node build

# Build the frozen engine the contract samples are captured at (fixtures/contracts/sample-engine.json): a separate shallow
# checkout of the sample commit from the submodule's own remote, built like `make showdown`. It never touches
# vendor/pokemon-showdown, so a pin bump does not move it. One variable names the build: ARENEON_SAMPLE_ENGINE_DIR (an absolute path), read by this target and by the TypeScript loader.
SAMPLE_ENGINE_DIR ?= $(or $(ARENEON_SAMPLE_ENGINE_DIR),.tmp/sample-engine/pokemon-showdown)
sample-engine:
	sha=$$(node -p "JSON.parse(require('fs').readFileSync('fixtures/contracts/sample-engine.json','utf8')).showdown_commit"); \
	url=$$(git config -f .gitmodules submodule.vendor/pokemon-showdown.url); \
	if [ ! -f "$(SAMPLE_ENGINE_DIR)/dist/sim/index.js" ] || [ "$$(git -C "$(SAMPLE_ENGINE_DIR)" rev-parse HEAD 2>/dev/null)" != "$$sha" ]; then \
	  mkdir -p "$(SAMPLE_ENGINE_DIR)" && cd "$(SAMPLE_ENGINE_DIR)" && \
	  git init -q && git fetch -q --depth=1 "$$url" "$$sha" && git checkout -q -f --detach FETCH_HEAD && \
	  npm ci --ignore-scripts --no-audit --no-fund && node build; \
	fi

# Build the vendored CPU-native training-play engine, the Areneon fork of Ninjask (#1531). Pokemon Showdown stays the
# referee and the only authority on legality (ADR-003); this engine plays training games only, and no evaluation path
# may import it (packages/showdown-bridge/test/ninjask-pin.test.ts scans for that). Host-side and --locked: Cargo.lock
# pins and checksums every crate and comes from crates.io only (the test checks it), the engine crate has no build
# script (its dependencies do: docs/architecture/ninjask.md), and nothing comes from PyPI. The cdylib is the Python
# extension (the crate's `python-module` feature, abi3), so the package is assembled by a copy: the fork's python/ninjask
# plus the library as _core.abi3.so, under .tmp/ninjask/python (put it on PYTHONPATH). The toolchain is the fork's
# rust-toolchain.toml (rustup installs it on first use). Before anything of the fork is built, its supply-chain
# invariants are checked (packages/showdown-bridge/test/ninjask-tree.test.ts: no build.rs, no .cargo, no [patch], crates.io
# with checksums only), the assembled package is made from nothing (a file of an older commit cannot linger), and the
# fork's pools/ (real public player teams, in its older commits only; nothing here reads them) is kept out of the working tree (sparse checkout).
# The package has no Showdown beside it (it is not a source checkout), so its game data is exported here, from THIS
# repository's pinned Showdown (`make showdown` first, or NINJASK_REFEREE=<a built checkout at the pin>), into
# .tmp/ninjask/data/format/, and held to the fork's refsim/PROVENANCE.json (sizes and hashes of the bundled formats).
# Load it with NINJASK_DATA=.tmp/ninjask/data (or ninjask.dex(id, data_dir=...)); the engine refuses an export of another
# commit. Not part of `make setup` or `make check`: an opt-in tool.
NINJASK_OUT ?= $(CURDIR)/.tmp/ninjask
NINJASK_REFEREE ?= $(CURDIR)/vendor/pokemon-showdown
ninjask:
	git submodule update --init vendor/ninjask
	git -C vendor/ninjask sparse-checkout set --no-cone '/*' '!/pools/'
	ARENEON_REQUIRE_NINJASK=1 pnpm exec vitest run packages/showdown-bridge/test/ninjask-tree.test.ts
	test "$$(tr -d '[:space:]' < vendor/ninjask/refsim/SHOWDOWN_COMMIT)" = "$$(git ls-tree HEAD vendor/pokemon-showdown | cut -f1 | cut -d' ' -f3)"
	cd vendor/ninjask && CARGO_TARGET_DIR=$(NINJASK_OUT)/target cargo build --release --locked --features python-module
	# The native probe process (the declared-state layer, #1534): the backend's tests drive it, so CI builds it with the module.
	cd vendor/ninjask && CARGO_TARGET_DIR=$(NINJASK_OUT)/target cargo build --release --locked --bin ninjask-probe
	test -n "$(NINJASK_OUT)"
	rm -rf "$(NINJASK_OUT)/python/ninjask"
	mkdir -p $(NINJASK_OUT)/python/ninjask
	cp -r vendor/ninjask/python/ninjask/. $(NINJASK_OUT)/python/ninjask/
	cp $(NINJASK_OUT)/target/release/libninjask.so $(NINJASK_OUT)/python/ninjask/_core.abi3.so
	test -f $(NINJASK_REFEREE)/dist/sim/index.js || { echo "no built Showdown at $(NINJASK_REFEREE): run make showdown (or set NINJASK_REFEREE)" >&2; exit 1; }
	mkdir -p $(NINJASK_OUT)/data/format
	for f in $$(node -p "Object.keys(require('./vendor/ninjask/refsim/PROVENANCE.json').export.formats).join(' ')"); do \
		NINJASK_SHOWDOWN=$(NINJASK_REFEREE) node vendor/ninjask/refsim/export_format.js $$f > $(NINJASK_OUT)/data/format/$$f.json.part; \
		mv $(NINJASK_OUT)/data/format/$$f.json.part $(NINJASK_OUT)/data/format/$$f.json; \
	done
	python3 vendor/ninjask/scripts/repin.py provenance check-data $(NINJASK_OUT)/data
	# The open-sheet formats of the rules records (`team_sheets: open`) are exported the same way, for the native games of a run with sheet_regimes. The
	# fork's provenance record holds its bundled formats only; an export of any other format names the engine's pin and the engine refuses another one.
	for f in $$(node -p "require('fs').readdirSync('rules/formats').map((n) => require('./rules/formats/' + n)).filter((r) => r.team_sheets === 'open').map((r) => r.format_id).join(' ')"); do \
		NINJASK_SHOWDOWN=$(NINJASK_REFEREE) node vendor/ninjask/refsim/export_format.js $$f > $(NINJASK_OUT)/data/format/$$f.json.part; \
		mv $(NINJASK_OUT)/data/format/$$f.json.part $(NINJASK_OUT)/data/format/$$f.json; \
	done
	# The build record the native campaign checks (docs/architecture/native-battle.md): the fork commit the module and the probe were built
	# from, and whether that checkout was clean. `make ninjask` starts with `git submodule update`, so the build is of the gitlink commit.
	node -e "const {execFileSync:x}=require('child_process');const g=(...a)=>x('git',['-C','vendor/ninjask',...a],{encoding:'utf8'}).trim();process.stdout.write(JSON.stringify({fork_clean:g('status','--porcelain')==='',fork_commit:g('rev-parse','HEAD')})+'\\n')" > $(NINJASK_OUT)/build.json

# Migration parity suite (#1466, docs/runbooks/migration.md): every golden,
# parity and differential check in dependency order, a summary of what drifted.
# Never rewrites a golden; MIGRATE_ARGS=--recapture rewrites and lists them.
# Needs the built engine (make showdown) and the installed toolchain.
migrate-check:
	uv run --locked python -m scripts.migrate_check $(MIGRATE_ARGS)

# Every CI gate that works offline (gitleaks and osv-scanner run in CI).
# CI calls the same targets, so the two cannot drift.
check: python ts guards rust

# The G-a harness and the Ninjask engine adapter (outside the root workspace; ADR-032 L2). Needs vendor/ninjask checked out
# (`make ninjask`) at 63b78909 or later, the batch API (gitlink bump #447): build it once after that bump.
native-loop-ninjask:
	cargo build --release --locked --manifest-path crates/areneon-loop-ninjask/Cargo.toml --examples

# The Python host extension of the native loop (ADR-032 L3b, `crates/areneon-loop-py`; outside the root workspace like the
# adapter, and it needs `make ninjask` first). `native-loop-py-check` is fmt, clippy (the producer rule of #1593 is its
# clippy.toml) and the crate's tests; the tests that play on the real engine need the format export and a team pool
# (`make ninjask native-loop-py-teams`, then ARENEON_NINJASK_DATA and ARENEON_LOOP_TEAMS) and fail without them when
# ARENEON_REQUIRE_NINJASK=1. `native-loop-py` builds the extension module, a plain copy of the cdylib as
# `areneon_loop_py.abi3.so` under .tmp/loop-py/python (put it on PYTHONPATH; CPython 3.12 or later, no PyPI tool),
# and `native-loop-py-smoke` imports it and plays a plan through the exported calls.
LOOP_PY_OUT ?= $(CURDIR)/.tmp/loop-py
LOOP_PY_FORMAT := $(shell node -p "require('./config/regulation/active.json').format_id")
LOOP_PY_MANIFEST = crates/areneon-loop-py/Cargo.toml

native-loop-py-check:
	cargo fmt --manifest-path $(LOOP_PY_MANIFEST) --check
	CARGO_TARGET_DIR=$(LOOP_PY_OUT)/target cargo clippy --locked --manifest-path $(LOOP_PY_MANIFEST) --all-targets --features python -- -D warnings
	CARGO_TARGET_DIR=$(LOOP_PY_OUT)/target cargo test --locked --no-fail-fast --manifest-path $(LOOP_PY_MANIFEST)

native-loop-py:
	CARGO_TARGET_DIR=$(LOOP_PY_OUT)/target cargo build --release --locked --manifest-path $(LOOP_PY_MANIFEST) --lib --features python
	rm -rf $(LOOP_PY_OUT)/python
	mkdir -p $(LOOP_PY_OUT)/python
	cp $(LOOP_PY_OUT)/target/release/libareneon_loop_py.so $(LOOP_PY_OUT)/python/areneon_loop_py.abi3.so

# The Python-free game worker (ADR-034 section 1, `areneon-wave-worker` of the same crate): no PyO3, a plain binary at
# .tmp/loop-py/bin/areneon-wave-worker. `native-loop-py` builds `--lib` so the extension never links into it.
native-loop-worker:
	CARGO_TARGET_DIR=$(LOOP_PY_OUT)/target cargo build --release --locked --manifest-path $(LOOP_PY_MANIFEST) --bin areneon-wave-worker
	rm -rf $(LOOP_PY_OUT)/bin
	mkdir -p $(LOOP_PY_OUT)/bin
	cp $(LOOP_PY_OUT)/target/release/areneon-wave-worker $(LOOP_PY_OUT)/bin/areneon-wave-worker

# Two synthetic teams of the committed fixtures, packed by the pinned Showdown's own `Teams.pack` (`teams.txt`) and as its
# set JSON (`team-sets.json`, the encoder's input) (`make showdown` first).
native-loop-py-teams:
	mkdir -p $(LOOP_PY_OUT)
	node -e 'const {Teams}=require("./vendor/pokemon-showdown/dist/sim");const fs=require("fs");const d="fixtures/teams/"+process.argv[3]+"/";const t=["legal-synthetic.txt","legal-opponent.txt"].map((f)=>Teams.import(fs.readFileSync(d+f,"utf8")));fs.writeFileSync(process.argv[1],t.map((s)=>Teams.pack(s)).join("\n")+"\n");fs.writeFileSync(process.argv[2],JSON.stringify(t))' $(LOOP_PY_OUT)/teams.txt $(LOOP_PY_OUT)/team-sets.json $(LOOP_PY_FORMAT)

native-loop-py-smoke:
	PYTHONPATH=$(LOOP_PY_OUT)/python python3 crates/areneon-loop-py/smoke/smoke.py $(NINJASK_OUT)/data/format/$(LOOP_PY_FORMAT).json $(LOOP_PY_OUT)/teams.txt

# The root Cargo workspace (crates/, ADR-032): the first-party Rust gates of AGENTS.md. The toolchain is
# rust-toolchain.toml's and the dependencies are Cargo.lock's (--locked). The sampler test compares against
# the Python worker, so python3 is required (ARENEON_REQUIRE_PYTHON). Coverage is the per-crate line floor.
# The root Cargo workspace gate in three parts (CI runs them as separate steps, so the slow TypeScript reference of the row gate
# can be made beside the first one): `make rust` is all three, in this order.
rust: rust-lint rust-cover rust-tail

rust-lint:
	cargo fmt --all --check
	cargo clippy --locked --all-targets --workspace -- -D warnings

rust-cover:
	ARENEON_REQUIRE_PYTHON=1 cargo llvm-cov --locked --workspace --fail-under-lines 90 --json --summary-only --output-path target/llvm-cov-summary.json
	python3 scripts/check_rust_coverage.py target/llvm-cov-summary.json --min 90

# One shard of the coverage run (CI shards it over runners: SHARD=1..3, `python3 -m scripts.rust_cover check` proves the
# shards partition the workspace's test targets) and the merge of the shards' lcov files in LCOV: the same floors as rust-cover.
rust-cover-shard:
	ARENEON_REQUIRE_PYTHON=1 python3 -m scripts.rust_cover shard $(SHARD)

rust-cover-merge:
	python3 -m scripts.rust_cover merge $(LCOV) --min 90

rust-tail:
	cargo check --locked -p areneon-observe-core --target thumbv7em-none-eabi
	cargo run --locked -q -p areneon-observe --bin bit-equality -- check --offline

# The native observation bit-equality harness over the real references (ADR-033 A0): each reference against itself and a
# planted difference in every comparison, then the release identity file's staleness check. Needs `make setup` (uv, node,
# the built Showdown). CI runs the sweeps with it from #1591; A0 only wires the seam.
native-observation-harness:
	cargo test --locked -p areneon-observe --test self_run --test legality_gate -- --ignored
	cargo run --locked -q -p areneon-observe --bin bit-equality -- check

# The CI sweeps of the native observation path (ADR-033 section 3, #1591) on this checkout: MODE=light (default) or heavy.
# CI runs them (.github/workflows/native-sweep.yml); locally this needs `make setup`, the built harness binary and a
# machine with the minutes to spare (light: up to 15, heavy: up to 3 hours).
MODE ?= light
native-observation-sweep:
	cargo build --locked --release -p areneon-observe --bin bit-equality
	python3 -I scripts/native_observation_sweep.py $(MODE) --commit "$$(git rev-parse HEAD)"

# Supply chain of the root lock (needs the advisory database, so network): CI runs it with a pinned cargo-deny.
rust-deny:
	cargo deny --locked --all-features check

python:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy
	uv run pytest

ts: showdown sample-engine
	pnpm lint
	pnpm typecheck
	pnpm test
	node packages/showdown-bridge/scripts/check-rules.ts
	node packages/showdown-bridge/scripts/evaluation-register.ts heads-check --dir evaluation/register-heads
	node packages/team-dataset/scripts/check-team-labels.ts
	node packages/showdown-bridge/scripts/check-mechanics-config.ts
	node packages/showdown-bridge/scripts/check-damage-aware-config.ts
	node packages/showdown-bridge/scripts/check-outcome-config.ts
	$(MAKE) contracts

# Contract schemas (ADR-008): every schema in packages/schema/contracts/ must
# fit its profile, and the checked-in generated TS types and pydantic models
# must match a fresh run of the pinned generators. contracts-update rewrites them.
contracts:
	node packages/schema/scripts/contracts.ts
	uv run --locked python scripts/contract_models.py

contracts-update:
	node packages/schema/scripts/contracts.ts --write
	uv run --locked python scripts/contract_models.py --write

guards: team-guard licences

# Team guards: PokePaste text outside fixtures/, JSON that is or may be
# private team or game data (ADR-008 data_class), and committed binary data
# files (Parquet, SQLite, DuckDB, age, including armored and base64-wrapped
# forms; ADR-013, ADR-014).
team-guard:
	git ls-files -z | xargs -0 uv run --no-project python scripts/check_no_pokepaste.py
	git ls-files -z | xargs -0 uv run --no-project python scripts/check_data_class.py
	git ls-files -z | xargs -0 uv run --no-project python scripts/check_binary_files.py

licences:
	pnpm -r licenses list --prod --json | uv run --no-project python scripts/check_licenses.py
	uv run --locked python scripts/python_licences.py | uv run --no-project python scripts/check_licenses.py
	uv run --locked python -m scripts.check_cuda_separation

# Proves `make licences` fails on an injected AGPL dependency (pnpm and Python)
# and, through the CUDA separation guard (ADR-010 §5.2), on an injected
# nvidia-* package, on a scratch copy. CI-only: it needs network, so `make check` does not run it.
licences-selftest:
	scripts/licences-selftest.sh

# The rules store (ADR-007) on a local Postgres 18 container bound to
# 127.0.0.1, never the Coolify database. db-up starts it fresh, bootstraps the
# roles and runs the migrations with the pinned dbmate; db-test needs it up.
# RULES_DB_PORT and RULES_DB_COMPOSE_PROJECT move it, e.g. to run the e2e
# beside the default one; db-test and the e2e follow through RULES_DB_HOST.
RULES_DB_PORT ?= 55432
RULES_DB_COMPOSE_PROJECT ?= areneon-rules-db
RULES_DB_HOST := 127.0.0.1:$(RULES_DB_PORT)
export RULES_DB_PORT RULES_DB_COMPOSE_PROJECT RULES_DB_HOST
DB_COMPOSE := docker compose -p $(RULES_DB_COMPOSE_PROJECT) -f db/compose.yaml
DBMATE := docker run --rm --network host -v "$(CURDIR)/db:/db:ro" \
	ghcr.io/amacneil/dbmate:2.36.0@sha256:520c740c6e0ad73fde2cd1ea7e2b779aaf789d22aca8858f87a478e7094535fb \
	--no-dump-schema --migrations-dir /db/migrations
# Throwaway passwords for the local container only (on Coolify: secrets).
LOCAL_ROLE_ENV := -e RULES_MIGRATOR_PASSWORD=local-migrator -e RULES_IMPORTER_PASSWORD=local-importer \
	-e RULES_READER_PASSWORD=local-reader

db-up:
	$(DB_COMPOSE) down -v --remove-orphans
	$(DB_COMPOSE) up -d --wait
	$(DB_COMPOSE) exec -T $(LOCAL_ROLE_ENV) postgres psql -U postgres -d areneon -v ON_ERROR_STOP=1 -f - < db/bootstrap.sql
	$(DBMATE) --url "postgres://rules_migrator:local-migrator@$(RULES_DB_HOST)/areneon?sslmode=disable&search_path=rules" migrate

db-down:
	$(DB_COMPOSE) down -v --remove-orphans

db-test:
	pnpm --filter @areneon/rules-store test

# db/bootstrap.sql sends no role password to the server except in its own
# CREATE ROLE (#799). Uses its own throwaway container on a scratch Docker
# network, with no published port, so it does not need or touch db-up's.
db-bootstrap-test:
	scripts/bootstrap-secrets-test.sh

# The rules importer image (#768): `local` is the production image, `e2e` adds
# a stand-in gh replaying recorded GitHub answers. importer-e2e imports the
# recorded releases into a fresh db-up database twice (commit, then no-op);
# it leaves rows behind, so run db-up again before db-test.
IMPORTER_IMAGE := areneon-rules-importer

importer-image:
	docker build -f packages/rules-importer/Dockerfile -t $(IMPORTER_IMAGE):local .
	docker build -f packages/rules-importer/Dockerfile --target e2e -t $(IMPORTER_IMAGE):e2e .

importer-e2e: importer-image db-up
	packages/rules-importer/scripts/e2e.sh $(IMPORTER_IMAGE)
