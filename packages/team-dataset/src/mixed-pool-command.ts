// What `scripts/mixed-pool-check.ts` reads: the run config's own pool, its declared routing and the ledger it names.

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { admissionHash, readAdmissionLines } from "@areneon/differential";
import type { FormTable } from "@areneon/differential/battle";
import { newStanding, type Standing } from "@areneon/native-engine-bridge";
import { battleBackendOf, type Engine, interimPoolSource, readFormTable, readTrainingRunConfig, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { datasetPoolSource } from "./loop-pool.ts";
import { type MixedPoolCheck, mixedPoolCheck } from "./mixed-pool-check.ts";
import { sheetRouteData } from "./native-sheet-route.ts";
import { publicPool, readPublicTeams } from "./public-teams.ts";

const ROOT = fileURLToPath(new URL("../../..", import.meta.url));

export interface MixedPoolReport extends MixedPoolCheck {
  /** Public training teams with at least one spread that their player did not publish, and all of them. */
  completed_public_teams: { completed: number; training_teams: number };
}

/** What a run config says of the native engine: the standing of the ledger it names, and the table of forms. */
export function nativeStanding(config: TrainingRunConfig, ledgerText: string, engine: Engine): { standing: Standing; forms: FormTable } {
  const backend = battleBackendOf(config);
  if (backend === undefined) throw new Error("the run config declares no native battle backend");
  const ledger = readAdmissionLines(ledgerText, { showdown_commit: engine.commit });
  if (admissionHash(ledger) !== backend.admission_hash) throw new Error("the ledger is not the one the run config names");
  const { routing_format, tier } = backend;
  const standing = newStanding(ledger, "native", routing_format === undefined || tier === undefined ? undefined : { routing_format, tier, experiment_arm: config.experiment_arm === true });
  const forms = readFormTable(JSON.parse(readFileSync(join(ROOT, "fixtures/showdown", config.format_id, "form-table.json"), "utf8")), { showdown_commit: engine.commit, format_id: config.format_id });
  return { standing, forms };
}

export function mixedPoolCommand(input: { config: unknown; ledger: string; engine: Engine; today: string }): MixedPoolReport {
  const config = readTrainingRunConfig(input.config);
  if (config.private_pool !== undefined) throw new Error("this check never reads the owner's teams: take private_pool out of a copy of the config");
  const named = config.public_teams;
  if (named === undefined) throw new Error("the run config names no public teams");
  const { engine, today } = input;
  const { standing, forms } = nativeStanding(config, input.ledger, engine);
  const sheet = sheetRouteData(config);
  const pool = datasetPoolSource(interimPoolSource, () => today)(engine, config);
  const snapshot = readPublicTeams({ engine, format_id: config.format_id, root: named.path, snapshot_hash: named.snapshot_hash, today });
  const training = new Set(publicPool(snapshot, "training", config.generation.excluded_abilities).hashes);
  const teams = snapshot.teams.filter((team) => training.has(team.hash));
  return {
    ...mixedPoolCheck({ config, pool, standing, forms, sheet }),
    completed_public_teams: { completed: teams.filter((team) => team.row.spreads.some((spread) => spread !== "published")).length, training_teams: teams.length },
  };
}
