// The private team pool of the generation loop (ADR-015 erratum E1, item 3): the
// active records of ONE pinned snapshot, read from its verified local copy
// (`private-data/snapshots/<hash>/`) through the one snapshot check
// (`readPrivateSnapshot`), each team normalised through the pinned validator on
// a copy (as `datasetTeamPool` does), sorted by canonical team hash and kept with
// its hold-out flag. `withPrivatePool` joins it to the synthetic pool a run
// already has, as a second component: the bridge cannot import this package, so
// the result is an ordinary `PoolSource` for `runGenerationCli`. The staged
// directory is never a source (it has no hold-out flag). Nothing here writes a
// file; every refusal is a fixed code and at most a 1-based team position, never
// text of a lower layer, a paste or a team field.

import {
  type Engine,
  importPaste,
  joinPrivateComponent,
  type JoinRefusal,
  type PokemonSet,
  type PoolSource,
  resolveFormat,
  teamHash,
  validateTeam,
} from "@areneon/showdown-bridge";
import { type ActiveRecordsError, readActiveRecords } from "./active-records.ts";

export const PRIVATE_POOL_REFUSALS = {
  source_unreadable: "the team source cannot be read",
  snapshot_unverified: "the snapshot does not verify against the pinned engine and rules",
  source_empty: "the team source holds no team",
  team_invalid: "a team is not legal in the format",
  share_invalid: "the share is not a whole number of permille from 1 to 1000",
  pool_has_private_component: "the pool already has a component of the owner's teams",
  synthetic_overlap: "a private team is also in the synthetic pool",
  not_named: "the run config names no snapshot of the owner's teams",
  salt_unreadable: "the pool salt cannot be read or is not 64 hex digits",
  commitment_differs: "the training teams are not the ones the run config commits to",
  private_overlap: "a private team is also among the public ones",
} as const;
export type PrivatePoolRefusalCode = keyof typeof PRIVATE_POOL_REFUSALS;

export class PrivatePoolRefusal extends Error {
  readonly code: PrivatePoolRefusalCode;
  readonly position: number | undefined;
  constructor(code: PrivatePoolRefusalCode, position?: number) {
    super(`private-pool: ${code}${position === undefined ? "" : ` ${position}`}`);
    this.name = "PrivatePoolRefusal";
    this.code = code;
    this.position = position;
  }
}

/** The active teams of one snapshot, in the order an index names them (canonical team hash), played form. */
export interface PrivatePool {
  snapshot_hash: string;
  /** Normalised by the pinned validator, the form a battle starts with. */
  teams: readonly PokemonSet[][];
  /** `teamHash` of each played form, the key `known_synthetic` would hold for a synthetic team (and never holds for these). */
  hashes: readonly string[];
  /** Each team's hold-out flag, as the snapshot's reader recomputed it. */
  holdout: readonly boolean[];
}

export interface LoadPrivatePoolInput {
  engine: Engine;
  format_id: string;
  /** The `private-data/snapshots` directory holding the verified local copies. */
  snapshotsDir: string;
  snapshot_hash: string;
  /** The run config's `generation.excluded_abilities`: a team holding one is left out, as in the synthetic pool. */
  excluded_abilities?: readonly string[];
  /**
   * No default. A TRAINING pool must say "exclude": the hold-out teams stay out of every training pool (training on a
   * hold-out team is forbidden). "include" is for a reader that measures on them.
   */
  holdout: "include" | "exclude";
}

/** Read and verify the pinned snapshot's local copy and build its pool. */
export async function loadPrivatePool(input: LoadPrivatePoolInput): Promise<PrivatePool> {
  const { engine, format_id, snapshotsDir, snapshot_hash } = input;
  let active;
  try {
    active = await readActiveRecords({ engine, formatId: format_id, snapshotsDir, snapshotHash: snapshot_hash });
  } catch (error) {
    throw new PrivatePoolRefusal((error as ActiveRecordsError).code);
  }
  const format = resolveFormat(engine, format_id);
  const excluded = new Set(input.excluded_abilities ?? []);
  const kept: { canonical: string; played: string; sets: PokemonSet[]; holdout: boolean }[] = [];
  let position = 0;
  for (const record of active) {
    if (input.holdout === "exclude" && record.holdout) continue;
    position++;
    // The reader has round-tripped the paste, so it imports; validateTeam normalises the sets in place: this is the copy the battle plays.
    const sets = importPaste(engine, record.paste);
    if (!validateTeam(engine, format, sets).valid) throw new PrivatePoolRefusal("team_invalid", position);
    if (sets.some((set) => excluded.has(set.ability))) continue;
    // The record's own canonical hash (checked against its paste by the reader): the order does not depend on how the validator normalises.
    // (Active records have distinct canonical hashes: the reader's record-set check.)
    kept.push({ canonical: record.canonical_team_hash, played: teamHash(sets), sets, holdout: record.holdout });
  }
  if (kept.length === 0) throw new PrivatePoolRefusal("source_empty");
  // Branch-free comparator: which of a < b, a > b or a = b the engine asks about depends on its sort, so a ternary chain is covered only sometimes.
  kept.sort((a, b) => Number(a.canonical > b.canonical) - Number(a.canonical < b.canonical));
  return { snapshot_hash, teams: kept.map((k) => k.sets), hashes: kept.map((k) => k.played), holdout: kept.map((k) => k.holdout) };
}

/**
 * The synthetic pool a run already has plus the private one as a second component. `share_permille` is the share of seats that
 * draw from the private component (`league-team-source/1`). `known_synthetic` is the synthetic pool's, untouched, so `stampTeam`
 * makes every private team `private`; a private team that is also in that set is refused, never stamped synthetic.
 */
export function withPrivatePool(synthetic: PoolSource, pool: PrivatePool, share_permille: number): PoolSource {
  if (!Number.isInteger(share_permille) || share_permille < 1 || share_permille > 1000) throw new PrivatePoolRefusal("share_invalid");
  // The rules are the bridge's, the same for every private component; the refusals keep this package's own codes.
  const refuse = (code: JoinRefusal, position?: number): Error => new PrivatePoolRefusal(code, position);
  return (engine, request) => joinPrivateComponent(synthetic(engine, request), { source: "owner", snapshot_hash: pool.snapshot_hash, teams: pool.teams, hashes: pool.hashes, share_permille, holdout: pool.holdout }, refuse);
}
