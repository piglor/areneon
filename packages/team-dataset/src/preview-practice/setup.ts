// What one game-playing process holds: the pinned engine, the frozen pair behind its policy worker, the datasets' teams and the belief of
// each half. Everything is checked against the design before a game: the engine's commit, the datasets' hashes, the policy id, and (by the
// worker's handshake) the checkpoint ids, the encoder and the engine data.

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { engineDataHash, loadEngine, loadRulesSnapshot, type PokemonSet, policyId, readEngineDataAny, readTrainingRunConfig, resolveFormat } from "@areneon/showdown-bridge";
import { readerSha256 } from "../../../public-state/src/index.ts";
// Named by module: the older checkout this driver also runs in does not export the names of these modules from the package's index.
import { goldenTeamVocabulary } from "../../../showdown-bridge/src/golden.ts";
import * as engineDataTables from "../../../showdown-bridge/src/engine-data.ts";
import { frozenPairClient, pairFeatureSetup } from "../../../showdown-bridge/src/progress-cli.ts";
import { createOpponentTeams } from "../opponent-teams.ts";
import { datasetValidationPool } from "../progress-pool.ts";
import type { Chooser } from "./decision.ts";
import { type BaseDesign, type PairIds, PracticeError } from "./design.ts";
import type { Pair } from "./games.ts";

export interface SetupFiles {
  /** Holds `run-config.json` and `checkpoints/`. */
  readonly run_dir: string;
  /** The same for the opponent pair, when it lies elsewhere. */
  readonly opponent_run_dir?: string;
  /** Holds one directory per dataset id. */
  readonly datasets_dir: string;
  /** The Python of the policy worker. */
  readonly python: string;
}

/** A design may name a second pair that plays the other seat, and a pair that is blind to the opponent at Team Preview. */
export interface PlayedDesign extends BaseDesign {
  readonly opponent_pair?: PairIds & { readonly blind_to?: readonly string[] };
}

export interface Setup<D extends PlayedDesign = PlayedDesign> {
  readonly design: D;
  /** The teams of each half by canonical hash, as the validator completes them. */
  readonly teams: ReadonlyMap<string, readonly PokemonSet[]>;
  readonly choosers: ReadonlyMap<string, Chooser>;
  start(): Promise<void>;
  close(): Promise<void>;
}

const ROOT = join(import.meta.dirname, "../../../..");
const json = (file: string): unknown => JSON.parse(readFileSync(file, "utf8")) as unknown;

/**
 * The engine-data table of a format, in the version the format plays with. The older checkout this driver also runs in has no such record
 * and no function that reads one: its tables are version 1.
 */
export function engineDataFile(format_id: string, tables: { readonly engineDataPath?: (format_id: string) => string } = engineDataTables): string {
  return tables.engineDataPath?.(format_id) ?? join(ROOT, "fixtures/showdown", format_id, "engine-data.json");
}

export function openSetup<D extends PlayedDesign>(design: D, files: SetupFiles): Setup<D> {
  const { pair, format_id, opponent_pair } = design;
  const engine = loadEngine();
  if (engine.commit !== design.showdown_commit) throw new PracticeError("the engine is not at the design's commit");
  const config = readTrainingRunConfig(json(join(files.run_dir, "run-config.json")));
  if (config.format_id !== format_id) throw new PracticeError("the run config is of another format than the design");
  const features = pairFeatureSetup(engine, config);
  if (features === undefined) throw new PracticeError("the pair reads no candidate features: this driver is for one that does");
  const engineData = engineDataFile(format_id);
  const engine_data_hash = engineDataHash(readEngineDataAny(json(engineData)));
  const open = (ids: PairIds, run_dir: string) => {
    const policy_id = policyId({ preview: ids.preview, battle: ids.battle }, "sample", {}, features.statement.feature_set_hash);
    if (policy_id !== ids.sample_policy_id) throw new PracticeError("the policy id is not the design's");
    const client = frozenPairClient({
      python: files.python,
      runDir: run_dir,
      pair: { preview: ids.preview, battle: ids.battle },
      encoderVersion: ids.encoder_version,
      engineDataFile: engineData,
      engineDataHash: engine_data_hash,
      max_line_bytes: config.generation.max_line_bytes,
      handshake_timeout_ms: 300_000,
      features: features.statement,
    });
    return { client, policy_id, features: features.configs };
  };
  const main = open(pair, files.run_dir);
  const other = opponent_pair === undefined ? undefined : open(opponent_pair, files.opponent_run_dir ?? files.run_dir);
  const opponent: Pair | undefined = other === undefined || opponent_pair?.blind_to === undefined ? other : { ...other, blind_to: opponent_pair.blind_to };
  const vocabulary = goldenTeamVocabulary();
  const manifest = resolveFormat(engine, format_id, loadRulesSnapshot(engine.commit)).manifest;
  const teams = new Map<string, readonly PokemonSet[]>();
  const choosers = new Map<string, Chooser>();
  for (const { half, dataset_id, dataset_hash, prior } of design.halves) {
    const pool = datasetValidationPool(engine, { ...config, team_dataset: { path: join(files.datasets_dir, dataset_id), dataset_hash } });
    for (const team of pool.teams) teams.set(team.canonical_team_hash, team.sets);
    choosers.set(half, {
      ...main,
      ...(opponent === undefined ? {} : { opponent }),
      engine,
      format_id,
      max_turns: config.generation.max_turns,
      vocabulary,
      belief: createOpponentTeams({ engine, vocabulary, reader_sha256: readerSha256(), manifest, arm: prior }),
    });
  }
  // A team with an excluded ability (Illusion) is not in the pool, so a matchup that names one stops here.
  if (design.matchups.some((m) => !teams.has(m.own) || !teams.has(m.foe))) throw new PracticeError("a matchup names a team its dataset does not hold");
  const clients = [main.client, ...(other === undefined ? [] : [other.client])];
  return {
    design,
    teams,
    choosers,
    start: async () => {
      await Promise.all(clients.map((client) => client.start()));
    },
    close: async () => {
      await Promise.all(clients.map((client) => client.close()));
    },
  };
}
