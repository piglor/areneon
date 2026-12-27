// The generation loop's team pool from a generated, verified dataset (ADR-010
// section 1, ADR-013). The bridge cannot import this package, so the loop's
// script (`scripts/play-generation.ts`) hands `datasetPoolSource` to
// `runGenerationCli`.
//
// Nothing is taken on trust: the directory goes through `readDataset`, its
// manifest hash must be the one the run config names, and `trainingPool` takes
// only the dev and training records and refuses validation duplicates. The
// `known_synthetic` set is built from the positional hash of the teams in the
// pool and nothing else, so no other team can be stamped synthetic through it.
//
// The team a battle starts with is the one the engine's validator normalises
// the paste's sets to (a set that names a Mega forme starts as its base forme
// with the base ability; the runner plays that normalised copy). The pool
// holds that form, because it is the team the player's own Team Preview
// request shows, which an observation is checked against. The stamp is by the
// hash of that form, derived from a verified record by the engine, never given.

import {
  type Engine,
  GenerationError,
  type GenerationTeamPool,
  importPaste,
  joinPrivateComponent,
  type PoolRequest,
  type PoolSource,
  type PokemonSet,
  resolveFormat,
  syntheticTeamHashes,
  type TeamRecord,
  teamHash,
  validateTeam,
} from "@areneon/showdown-bridge";
import { datasetHash, drawTrainingTeam, readDataset, takeJudgedTeam, trainingPool } from "./dataset-reader.ts";
import { evaluationDatasetHashes } from "./evaluation-teams.ts";
import { loadFixtureInputs } from "./fixtures.ts";
import { publicPool, readPublicTeams } from "./public-teams.ts";
import { trainingTeamsSource } from "./training-teams-file.ts";

/** The loop's dataset pool with what the inspector lists beside it (read-only facts; the pool is the same value). */
export interface DatasetPoolDetail {
  pool: GenerationTeamPool;
  /** The dataset's own hash (the one the run config names, checked). */
  dataset_hash: string;
  /** Records the dataset offers the loop (dev and training), before the excluded abilities. */
  records_before: number;
  /** The record each pool team (by its played-form team hash) came from. */
  records: ReadonlyMap<string, TeamRecord>;
}

/** The pool a run config's `team_dataset` names, sorted by team hash so an index names the same team everywhere. */
export function datasetPoolDetail(engine: Engine, config: PoolRequest): DatasetPoolDetail {
  const named = config.team_dataset;
  if (named === undefined) throw new GenerationError("the run config names no team dataset");
  const dataset = readDataset(named.path, loadFixtureInputs(engine, config.format_id, named.path));
  if (datasetHash(dataset) !== named.dataset_hash) throw new GenerationError("the dataset's hash is not the one the run config names");
  return poolOf(engine, config, dataset, named.dataset_hash);
}

/**
 * The pool of a dataset directory the caller does not yet know the hash of (a campaign names its pool by directory): one `readDataset`
 * and the hash it computes, returned with the pool. The refusals are `datasetPoolDetail`'s (evaluation-only, validation, forged records).
 */
export function readPoolDetail(engine: Engine, config: PoolRequest, path: string): DatasetPoolDetail {
  const dataset = readDataset(path, loadFixtureInputs(engine, config.format_id, path));
  return poolOf(engine, config, dataset, datasetHash(dataset));
}

function poolOf(engine: Engine, config: PoolRequest, dataset: ReturnType<typeof readDataset>, hash: string): DatasetPoolDetail {
  if (dataset.manifest.evaluation_only !== undefined) throw new GenerationError("the dataset is evaluation-only (ADR-020 section 7) and cannot supply a training pool");
  if (evaluationDatasetHashes().has(hash)) throw new GenerationError("the dataset is one of the recorded evaluation sets (config/evaluation) and cannot supply a training pool");
  const pool = trainingPool([dataset], engine);
  const format = resolveFormat(engine, config.format_id);
  const excluded = new Set(config.generation.excluded_abilities);
  const byHash = new Map<string, PokemonSet[]>();
  const origin = new Map<string, TeamRecord>();
  for (let index = 0; index < pool.records.length; index++) {
    const record = drawTrainingTeam(pool, index);
    // readDataset already round-tripped the paste, checked both hashes and had the validator accept it.
    // The reader's judgement of this very record, when it kept one; else the engine judges and normalises it here.
    let played = takeJudgedTeam(record, format.formatId);
    if (played === undefined) {
      played = importPaste(engine, record.paste);
      validateTeam(engine, format, played);
    }
    if (!played.some((set) => excluded.has(set.ability))) {
      const key = teamHash(played);
      byHash.set(key, played);
      origin.set(key, record);
    }
  }
  const hashes = [...byHash.keys()].sort();
  if (hashes.length === 0) throw new GenerationError("the team pool is empty after the excluded abilities");
  const result = { teams: hashes.map((hash) => byHash.get(hash) as PokemonSet[]), hashes, known_synthetic: syntheticTeamHashes(hashes) };
  return { pool: result, dataset_hash: hash, records_before: pool.records.length, records: origin };
}

/** The pool a run config's `team_dataset` names, sorted by team hash so an index names the same team everywhere. */
export const datasetTeamPool = (engine: Engine, config: PoolRequest): GenerationTeamPool => datasetPoolDetail(engine, config).pool;

/**
 * The training side of the snapshot of public teams a run config names, as a private component of `base`. A held-out team cannot come here:
 * `publicPool` gives one side only. The excluded abilities are left out as in the dataset pool.
 */
export function withPublicTeams(engine: Engine, config: PoolRequest, base: GenerationTeamPool, today: string): GenerationTeamPool {
  const named = config.public_teams;
  if (named === undefined) return base;
  const snapshot = readPublicTeams({ engine, format_id: config.format_id, root: named.path, snapshot_hash: named.snapshot_hash, today });
  const { teams, hashes, sources } = publicPool(snapshot, "training", config.generation.excluded_abilities);
  const weights = new Map(named.source_weights?.map((entry) => [entry.source_id, entry.weight]));
  for (const source of weights.keys()) if (!sources.includes(source)) throw new GenerationError("source_weights names a source without a training team in the snapshot");
  return joinPrivateComponent(
    base,
    {
      source: "public", snapshot_hash: named.snapshot_hash, teams, hashes, share_permille: named.share_permille, holdout: teams.map(() => false),
      ...(weights.size === 0 ? {} : { weights: sources.map((source) => weights.get(source) ?? 1) }),
    },
    (code, position) => new GenerationError(`public teams: ${code}${position === undefined ? "" : ` ${position}`}`),
  );
}

/** The pool without real teams: the dataset pool when the config names a dataset, else the interim pool. */
const generatedSource =
  (interim: PoolSource): PoolSource =>
  (engine, config) => (config.team_dataset === undefined ? interim(engine, config) : datasetTeamPool(engine, config));

/** The generated teams with the public ones of the snapshot the config names. */
export const snapshotPoolSource =
  (interim: PoolSource, today: () => string): PoolSource =>
  (engine, config) => withPublicTeams(engine, config, generatedSource(interim)(engine, config), today());

/**
 * The port for `runGenerationCli`: the generated teams with the public ones the config names. A machine without the held-out teams has the training
 * teams in a file of their own (`training-teams-file.ts`), which is read in place of the snapshot. The owner's teams come through their own source.
 */
export const datasetPoolSource =
  (interim: PoolSource, today: () => string = () => new Date().toISOString().slice(0, 10)): PoolSource =>
  (engine, config) => {
    const { public_teams: named, private_pool: owners } = config;
    const stored = named === undefined || owners !== undefined ? undefined : trainingTeamsSource(named.path, config, generatedSource(interim), today);
    return (stored ?? snapshotPoolSource(interim, today))(engine, config);
  };
