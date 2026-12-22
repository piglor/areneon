// What one game-playing process holds: the pinned engine, the frozen pair behind its policy worker, the datasets' teams and the belief of
// each half. Everything is checked against the design before a game: the engine's commit, the datasets' hashes, the policy id, and (by the
// worker's handshake) the checkpoint ids, the encoder and the engine data.

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { engineDataHash, loadEngine, loadRulesSnapshot, type PokemonSet, policyId, readEngineDataAny, readTrainingRunConfig, resolveFormat } from "@areneon/showdown-bridge";
import { readerSha256 } from "../../../public-state/src/index.ts";
// Named by module: the older checkout this driver also runs in does not export these three from the package's index.
import { goldenTeamVocabulary } from "../../../showdown-bridge/src/golden.ts";
import { frozenPairClient, pairFeatureSetup } from "../../../showdown-bridge/src/progress-cli.ts";
import { createOpponentTeams } from "../opponent-teams.ts";
import { datasetValidationPool } from "../progress-pool.ts";
import type { Chooser } from "./decision.ts";
import { type PracticeDesign, PracticeError } from "./design.ts";

export interface SetupFiles {
  /** Holds `run-config.json` and `checkpoints/`. */
  readonly run_dir: string;
  /** Holds one directory per dataset id. */
  readonly datasets_dir: string;
  /** The Python of the policy worker. */
  readonly python: string;
}

export interface Setup {
  readonly design: PracticeDesign;
  /** The teams of each half by canonical hash, as the validator completes them. */
  readonly teams: ReadonlyMap<string, readonly PokemonSet[]>;
  readonly choosers: ReadonlyMap<string, Chooser>;
  start(): Promise<void>;
  close(): Promise<void>;
}

const ROOT = join(import.meta.dirname, "../../../..");
const json = (file: string): unknown => JSON.parse(readFileSync(file, "utf8")) as unknown;

export function openSetup(design: PracticeDesign, files: SetupFiles): Setup {
  const { pair, format_id } = design;
  const engine = loadEngine();
  if (engine.commit !== design.showdown_commit) throw new PracticeError("the engine is not at the design's commit");
  const config = readTrainingRunConfig(json(join(files.run_dir, "run-config.json")));
  if (config.format_id !== format_id) throw new PracticeError("the run config is of another format than the design");
  const features = pairFeatureSetup(engine, config);
  if (features === undefined) throw new PracticeError("the pair reads no candidate features: this driver is for one that does");
  const policy_id = policyId({ preview: pair.preview, battle: pair.battle }, "sample", {}, features.statement.feature_set_hash);
  if (policy_id !== pair.sample_policy_id) throw new PracticeError("the policy id is not the design's");
  const engineDataFile = join(ROOT, "fixtures/showdown", format_id, "engine-data.json");
  const client = frozenPairClient({
    python: files.python,
    runDir: files.run_dir,
    pair: { preview: pair.preview, battle: pair.battle },
    encoderVersion: pair.encoder_version,
    engineDataFile,
    engineDataHash: engineDataHash(readEngineDataAny(json(engineDataFile))),
    max_line_bytes: config.generation.max_line_bytes,
    handshake_timeout_ms: 300_000,
    features: features.statement,
  });
  const vocabulary = goldenTeamVocabulary();
  const manifest = resolveFormat(engine, format_id, loadRulesSnapshot(engine.commit)).manifest;
  const teams = new Map<string, readonly PokemonSet[]>();
  const choosers = new Map<string, Chooser>();
  for (const { half, dataset_id, dataset_hash, prior } of design.halves) {
    const pool = datasetValidationPool(engine, { ...config, team_dataset: { path: join(files.datasets_dir, dataset_id), dataset_hash } });
    for (const team of pool.teams) teams.set(team.canonical_team_hash, team.sets);
    choosers.set(half, {
      engine,
      format_id,
      client,
      policy_id,
      features: features.configs,
      max_turns: config.generation.max_turns,
      vocabulary,
      belief: createOpponentTeams({ engine, vocabulary, reader_sha256: readerSha256(), manifest, arm: prior }),
    });
  }
  // A team with an excluded ability (Illusion) is not in the pool, so a matchup that names one stops here.
  if (design.matchups.some((m) => !teams.has(m.own) || !teams.has(m.foe))) throw new PracticeError("a matchup names a team its dataset does not hold");
  return { design, teams, choosers, start: () => client.start(), close: () => client.close() };
}
