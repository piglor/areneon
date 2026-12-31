// What stands between the loop and the owner's teams. In this order: no agent session without the owner's permission, a run config that names them, a run directory
// that is a private one (owner only, mode 0700, below `private-data/`), and only then the snapshot, which is read from the same
// `private-data/snapshots/`. The driver has checked the owner's terminal before it starts this.

import { readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { AGENTS_WITH_OWN_TEAMS, assertGuardedChild, assertPrivateRoot, type Engine, interimPoolSource, loadEngine, type PoolSource, privateDataRoot, readTrainingRunConfig } from "@areneon/showdown-bridge";
import { snapshotPoolSource, type TrainingTeamsRequest, trainingTeamsSource } from "@areneon/team-dataset";
import { PrivatePoolRefusal } from "./private-pool.ts";
import { privateRunPool } from "./private-run-pool.ts";

export interface PrivateRunPorts {
  readonly env?: Readonly<Record<string, string | undefined>>;
  readonly engine?: () => Engine;
  readonly today?: string;
}

/** The pool source of a private run whose loop script was started with `argv` (its `--config` lies in the run directory). */
export async function privateRunSource(argv: readonly string[], base: PoolSource, ports: PrivateRunPorts = {}): Promise<PoolSource> {
  assertGuardedChild(ports.env ?? process.env, AGENTS_WITH_OWN_TEAMS);
  const path = argv[argv.indexOf("--config") + 1];
  if (!argv.includes("--config") || path === undefined) throw new PrivatePoolRefusal("not_named");
  const config = readTrainingRunConfig(JSON.parse(readFileSync(path, "utf8")));
  if (config.private_pool === undefined) throw new PrivatePoolRefusal("not_named");
  const runDir = assertPrivateRoot(dirname(resolve(path)));
  const engine = (ports.engine ?? loadEngine)();
  const root = privateDataRoot(runDir);
  const today = ports.today ?? new Date().toISOString().slice(0, 10);
  // A machine without the held-out teams has the training teams in a file of their own, and no snapshot.
  const stored = trainingTeamsSource(root, config, base, () => today);
  return stored ?? privateRunPool({ engine, config, snapshotsDir: join(root, "snapshots"), base, today });
}

/** What the owner's training teams file is made from: both whole snapshots, never an earlier file. The caller has asked for the owner's session. */
export async function ownTrainingTeams({ config, config_path, engine, today }: TrainingTeamsRequest): Promise<{ pool: PoolSource; root: string }> {
  const root = privateDataRoot(assertPrivateRoot(dirname(resolve(config_path))));
  return { pool: await privateRunPool({ engine, config, snapshotsDir: join(root, "snapshots"), base: snapshotPoolSource(interimPoolSource, () => today), today }), root };
}
