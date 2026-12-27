// The training teams of a run in one private file, for a machine that must not hold a held-out team.
//
// A run on real teams reads whole snapshots, and the held-out teams have to be there to keep near copies of them out. This file is made where the
// snapshots lie, from the finished pool: the teams that train, each component's share, weights and counts, and nothing else. On the other machine it
// stands in for the snapshots, and gives the same pool.
//
// The file names what decides a pool (`poolKey`), not the run, so any run with those settings can use it. Refusals are fixed words.

import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { assertPrivateRoot, type Engine, type GenerationTeamPool, jcs, joinPrivateComponent, type Json, type PokemonSet, type PoolRequest, type PoolSource, privateCount, type PrivateComponent, recordHash, resolveFormat, teamHash, validateTeam } from "@areneon/showdown-bridge";

/** Goes up when a rule that keeps teams out of a pool changes (the near copies of held-out teams): a file made by the old rule is then refused. */
export const TRAINING_TEAMS_FORMAT = "training-teams/1";
/** The directory of these files, below the one that holds the snapshots' directories. */
export const TRAINING_TEAMS_DIR = "training-teams";

export const TRAINING_TEAMS_REFUSALS = {
  no_real_teams: "the run config names no real teams",
  held_out: "the pool holds a held-out team",
  unreadable: "the file cannot be read",
  bad_value: "the file does not have the form this version writes",
  other_pool: "the file was made for other settings than the run config's",
  other_engine: "the file was made with another Showdown version",
  expired: "a source is past its last day",
  team_invalid: "a team is not legal in the format",
  pool_differs: "the file does not give the pool it was made from",
} as const;
export type TrainingTeamsRefusal = keyof typeof TRAINING_TEAMS_REFUSALS;

export class TrainingTeamsError extends Error {
  override name = "TrainingTeamsError";
  readonly code: TrainingTeamsRefusal;
  constructor(code: TrainingTeamsRefusal) {
    super(`training teams: ${TRAINING_TEAMS_REFUSALS[code]}`);
    this.code = code;
  }
}

type StoredComponent = Omit<PrivateComponent, "count" | "holdout"> & { readonly teams: PokemonSet[][]; readonly hashes: string[] };

interface TrainingTeams {
  format: typeof TRAINING_TEAMS_FORMAT;
  data_class: "private";
  pool_key: string;
  showdown_commit: string;
  /** The first last day of its public sources, `YYYY-MM-DD`; null without public teams. */
  delete_after: string | null;
  components: StoredComponent[];
  /** Of the whole pool, the generated teams too. */
  pool_sha256: string;
}

const refuse = (code: TrainingTeamsRefusal): never => {
  throw new TrainingTeamsError(code);
};
const plain = (value: unknown): Json => JSON.parse(JSON.stringify(value)) as Json;
const poolHash = ({ teams, hashes, private: components = [] }: GenerationTeamPool): string => recordHash(plain({ teams, hashes, components }));

/** The settings of a run config that decide its team pool, as one hash; where the public snapshot lies is not one. */
export function poolKey({ format_id, team_dataset, public_teams, private_pool, generation }: PoolRequest): string {
  const { path: _path, ...named } = public_teams ?? { path: "" };
  return recordHash(plain({ format_id, dataset_hash: team_dataset?.dataset_hash ?? null, excluded_abilities: generation.excluded_abilities, public_teams: named, private_pool: private_pool ?? null }));
}

/** Where the file for `config` lies, as a whole path; `root` holds the snapshots' directories and may be relative, as in a run config. */
export const trainingTeamsPath = (root: string, config: PoolRequest): string => resolve(root, TRAINING_TEAMS_DIR, `${poolKey(config)}.json`);

/** The file's text for a finished pool of `config`. */
export function trainingTeamsText(engine: Engine, config: PoolRequest, pool: GenerationTeamPool, delete_after: string | null): string {
  const { private: components } = pool;
  if (components === undefined) return refuse("no_real_teams");
  if (components.some((component) => component.holdout.length !== component.count || component.holdout.includes(true))) refuse("held_out");
  let start = pool.teams.length - privateCount(pool);
  const stored = components.map(({ count, holdout: _none, ...component }): StoredComponent => {
    const [from, to] = [start, (start += count)];
    return { ...component, teams: pool.teams.slice(from, to), hashes: pool.hashes.slice(from, to) };
  });
  const file: TrainingTeams = { format: TRAINING_TEAMS_FORMAT, data_class: "private", pool_key: poolKey(config), showdown_commit: engine.commit, delete_after, components: stored, pool_sha256: poolHash(pool) };
  return `${jcs(plain(file))}\n`;
}

export const sha256Of = (text: string): string => createHash("sha256").update(text).digest("hex");

const KEYS = ["components", "data_class", "delete_after", "format", "pool_key", "pool_sha256", "showdown_commit"];

function parsed(text: string): TrainingTeams {
  let raw: TrainingTeams;
  try {
    raw = JSON.parse(text) as TrainingTeams;
    // The bytes are the writer's own, so there is no second form of a file and no doubled key.
    if (`${jcs(raw as unknown as Json)}\n` !== text || JSON.stringify(Object.keys(raw).sort()) !== JSON.stringify(KEYS)) return refuse("bad_value");
  } catch {
    return refuse("bad_value");
  }
  if (raw.format !== TRAINING_TEAMS_FORMAT || raw.data_class !== "private" || !Array.isArray(raw.components)) refuse("bad_value");
  return raw;
}

/** `generated` with the teams of the file: the pool it was made from, or a refusal. */
export function joinTrainingTeams(engine: Engine, config: PoolRequest, text: string, generated: GenerationTeamPool, today: string): GenerationTeamPool {
  const file = parsed(text);
  if (file.pool_key !== poolKey(config)) refuse("other_pool");
  if (file.showdown_commit !== engine.commit) refuse("other_engine");
  if (file.delete_after !== null && !(today <= file.delete_after)) refuse("expired");
  const format = resolveFormat(engine, config.format_id);
  let pool = generated;
  try {
    for (const { teams, hashes, ...component } of file.components) {
      for (const [index, team] of teams.entries()) {
        if (!validateTeam(engine, format, structuredClone(team)).valid || teamHash(team) !== hashes[index]) refuse("team_invalid");
      }
      pool = joinPrivateComponent(pool, { ...component, teams, hashes, holdout: teams.map(() => false) }, () => new TrainingTeamsError("pool_differs"));
    }
  } catch (error) {
    throw error instanceof TrainingTeamsError ? error : new TrainingTeamsError("bad_value");
  }
  return poolHash(pool) === file.pool_sha256 ? pool : refuse("pool_differs");
}

/**
 * The pool source of a run whose training teams lie in a file below `root`; undefined when there is none, and the snapshots are read. `generated`
 * gives the pool without real teams.
 */
export function trainingTeamsSource(root: string, config: PoolRequest, generated: PoolSource, today: () => string): PoolSource | undefined {
  const path = trainingTeamsPath(root, config);
  if (!existsSync(path)) return undefined;
  assertPrivateRoot(dirname(path));
  return (engine, request) => {
    const { public_teams: _public, private_pool: _owners, ...rest } = request;
    let text: string;
    try {
      text = readFileSync(path, "utf8");
    } catch {
      return refuse("unreadable");
    }
    return joinTrainingTeams(engine, request, text, generated(engine, rest), today());
  };
}
