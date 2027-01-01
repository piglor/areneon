// The team pool of a run on the owner's own teams: the generated teams, the public ones the config names, and the training teams of the
// owner's snapshot (its verified local copy, the config names its hash). The held-out teams of both snapshots never join, and neither does a
// team that is nearly one of them: they share five of six species, whichever source each is from. Such teams are counted
// (`PrivateComponent.left_out`), never named. A public team that the owner has too is the owner's: it is left out of the public part, so it is
// not drawn twice as often.
//
// The held-out teams have to be here to compare with, so this is for the machine that holds both whole snapshots.

import { dirname } from "node:path";
import { type Engine, type PokemonSet, type PoolSource, type PrivateTeamRecord, type TrainingPool, type TrainingRunConfig, withoutTeams } from "@areneon/showdown-bridge";
import { type LineUp, lineUp, nearCopy, readPublicTeams } from "@areneon/team-dataset";
import { type ActiveRecordsError, readSnapshotRecords } from "./active-records.ts";
import { OWN_TEAM_RULES } from "./own-team-check.ts";
import { playedLineUps } from "./played-line-up.ts";
import { poolCommitment, readPoolSalt } from "./pool-commitment.ts";
import { loadPrivatePool, PrivatePoolRefusal, withPrivatePool } from "./private-pool.ts";

export interface PrivateRunPoolInput {
  readonly engine: Engine;
  readonly config: Pick<TrainingRunConfig, "format_id" | "private_pool" | "public_teams"> & { readonly generation: Pick<TrainingRunConfig["generation"], "excluded_abilities"> };
  readonly snapshotsDir: string;
  /** The generated teams with the public ones the config names (`datasetPoolSource`). */
  readonly base: PoolSource;
  /** Today's date: a public snapshot past its last day is refused. */
  readonly today: string;
}

async function snapshotRecords(engine: Engine, formatId: string, snapshotsDir: string, snapshotHash: string): Promise<PrivateTeamRecord[]> {
  try {
    return await readSnapshotRecords({ engine, formatId, snapshotsDir, snapshotHash });
  } catch (error) {
    throw new PrivatePoolRefusal((error as ActiveRecordsError).code);
  }
}

/** Read the owner's snapshot once and return the pool source of the run. Every refusal of the owner's part is a fixed code. */
export async function privateRunPool({ engine, config, snapshotsDir, base, today }: PrivateRunPoolInput): Promise<PoolSource> {
  const named = config.private_pool;
  if (named === undefined) throw new PrivatePoolRefusal("not_named");
  const { mod } = engine.sim.Dex.formats.get(config.format_id);
  const excluded_abilities = config.generation.excluded_abilities;
  const read = { engine, format_id: config.format_id, snapshotsDir, snapshot_hash: named.snapshot_hash };
  const records = await snapshotRecords(engine, config.format_id, snapshotsDir, named.snapshot_hash);
  if (poolCommitment(readPoolSalt(dirname(snapshotsDir)), records) !== named.pool_commitment) throw new PrivatePoolRefusal("commitment_differs");
  const own = await loadPrivatePool({ ...read, excluded_abilities, holdout: "exclude" });
  // Retired ones too: a held-out team that was taken out may come back, and it is held out again then.
  const lineUps: LineUp[] = records.filter((record) => record.holdout).map(playedLineUps(engine, config.format_id));
  if (config.public_teams !== undefined) {
    const snapshot = readPublicTeams({ engine, format_id: config.format_id, root: config.public_teams.path, snapshot_hash: config.public_teams.snapshot_hash, today });
    lineUps.push(...snapshot.teams.filter((team) => team.row.holdout).map((team) => lineUp(engine, mod, team.sets)));
  }
  const near = (team: readonly PokemonSet[]): boolean => {
    const mine = lineUp(engine, mod, team);
    return lineUps.some((other) => nearCopy(mine, other, OWN_TEAM_RULES.shared_species));
  };
  const owners = new Set(own.hashes);
  const empty = (): Error => new PrivatePoolRefusal("source_empty");
  const withoutOwners = (pool: TrainingPool): TrainingPool => withoutTeams(pool, (_, index) => owners.has(pool.hashes[index] as string), empty);
  const joined = withPrivatePool((e, request) => withoutOwners(base(e, request)), own, named.share_permille);
  return (e, request) => {
    const pool = joined(e, request);
    return withoutTeams(pool, (_, index) => near(pool.teams[index] as PokemonSet[]), empty);
  };
}
