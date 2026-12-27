// What the two `scripts/training-teams.ts` do: write the training teams of a run config into one private file (`training-teams-file.ts`).
// They print counts, hashes and the file's place, never a team.

import { existsSync, mkdirSync, readFileSync } from "node:fs";
import { basename, dirname } from "node:path";
import { parseArgs } from "node:util";
import { assertPrivateRoot, type Engine, loadEngine, OwnerSessionError, type PoolSource, PrivateRootError, readTrainingRunConfig, type TrainingRunConfig, writePrivateFile } from "@areneon/showdown-bridge";
import { snapshotPoolSource } from "./loop-pool.ts";
import { readPublicTeams } from "./public-teams.ts";
import { sha256Of, TrainingTeamsError, trainingTeamsPath, trainingTeamsText } from "./training-teams-file.ts";

export interface TrainingTeamsRequest {
  readonly config: TrainingRunConfig;
  readonly config_path: string;
  readonly engine: Engine;
  readonly today: string;
}

export interface TrainingTeamsPorts {
  /** The pool as the snapshots give it, and the directory that holds them. The owner's asks for their session first. */
  readonly source: (asked: TrainingTeamsRequest) => Promise<{ pool: PoolSource; root: string }>;
  readonly owners: boolean;
  readonly engine?: Engine;
  readonly today?: string;
  readonly out?: (text: string) => void;
  readonly err?: (text: string) => void;
}

const USAGE = "--config CONFIG.json";

/** The snapshots of a run on public teams alone; the file goes beside them. */
export const publicTrainingTeams =
  (interim: PoolSource): TrainingTeamsPorts["source"] =>
  ({ config, today }) => (config.public_teams === undefined ? Promise.reject(new TrainingTeamsError("no_real_teams")) : Promise.resolve({ pool: snapshotPoolSource(interim, () => today), root: config.public_teams.path }));

/** The exit code: 0 for a file that is there with these bytes, 2 when none was made. */
export async function trainingTeamsMain(argv: readonly string[], ports: TrainingTeamsPorts): Promise<number> {
  const { out = console.log, err = console.error, today = new Date().toISOString().slice(0, 10) } = ports;
  let reason = "failed; the reason is withheld because it can name a team";
  try {
    const { values } = parseArgs({ args: [...argv], options: { config: { type: "string" } } });
    if (values.config === undefined) throw new UsageProblem(USAGE);
    const config = readTrainingRunConfig(JSON.parse(readFileSync(values.config, "utf8")));
    if ((config.private_pool !== undefined) !== ports.owners) throw new UsageProblem(ports.owners ? "this config does not name the owner's teams" : "this config names the owner's teams: they make the file with their own command");
    const engine = ports.engine ?? loadEngine();
    const { pool: source, root } = await ports.source({ config, config_path: values.config, engine, today });
    const pool = source(engine, config);
    const named = config.public_teams;
    const days = named === undefined ? [] : readPublicTeams({ engine, format_id: config.format_id, root: named.path, snapshot_hash: named.snapshot_hash, today }).manifest.sources.map((one) => one.delete_after);
    const text = trainingTeamsText(engine, config, pool, days.sort()[0] ?? null);
    const path = trainingTeamsPath(root, config);
    assertPrivateRoot(dirname(dirname(path)));
    if (!existsSync(dirname(path))) mkdirSync(dirname(path), { mode: 0o700 });
    assertPrivateRoot(dirname(path));
    if (!existsSync(path)) writePrivateFile(dirname(path), basename(path), text);
    else if (readFileSync(path, "utf8") !== text) throw new UsageProblem("another file is there for this config: move it away first");
    const components = (pool.private ?? []).map(({ source: whose, count, share_permille, left_out = 0 }) => ({ source: whose, training_teams: count, left_out, share_permille }));
    out(JSON.stringify({ file: path, sha256: sha256Of(text), components, delete_after: days[0] ?? null }, null, 2));
    return 0;
  } catch (error) {
    if (error instanceof UsageProblem || error instanceof OwnerSessionError || error instanceof PrivateRootError || error instanceof TrainingTeamsError) reason = error.message;
    err(`training-teams: ${reason}`);
    return 2;
  }
}

class UsageProblem extends Error {}
