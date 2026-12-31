// A run's frozen pair: who it is (read and verified by the Python side) and its policy worker, read only, with the candidate features
// and the opponent sheet source the run config names. Shared by every caller that plays a trained pair outside the training loop.
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import {
  AGENTS_WITH_OWN_TEAMS,
  assertGuardedChild,
  type BeliefFeaturesFactory,
  type Engine,
  engineDataHash,
  engineDataPath,
  type FeatureConfigs,
  frozenPairClient,
  pairFeatureSetup,
  pairSheetSetup,
  type PolicyWorkerClient,
  readEngineDataAny,
  readTrainingRunConfig,
  type SheetSetup,
} from "@areneon/showdown-bridge";
import { createBeliefFeatures } from "./belief-features.ts";

/** Who the pair is: enough to name it again, never a path. */
export interface PairIdentity {
  /** Only a pair that learned on real teams has it: what is made with the pair stays private. */
  data_class?: "private";
  lineage_id: string;
  run_config_hash: string;
  generation: number;
  member: string | null;
  checkpoints: { preview: string; battle: string };
  encoder_version: string;
  /** The run's candidate feature set hash (absent in the policy id when null). */
  features_hash: string | null;
  /** The run's `generation.play` (null: temperature 1). */
  play: { temperature_ppm: number } | null;
  /** The policy id of the pair's sampled play, exactly the loop's (`areneon_ml.loop.records.policy_id`). */
  policy_id: string;
  mode: "sample";
  /** The source hash of the opponent sheet the pair reads. Absent: it reads none, and the identity is today's bytes. */
  sheet_hash?: string;
}

export class PairError extends Error {
  override name = "PairError";
}

const HEX64 = /^[0-9a-f]{64}$/;

/**
 * The pair of a run's committed generation, read by the progress evaluation's own rules in Python (`areneon_ml.loop.pair_identity`):
 * the generation's manifest verified against its files, the run config hash, both checkpoint records synthetic and naming the
 * manifest's checkpoints. Nothing under the run directory is written. `python` is the
 * interpreter of the policy worker (an environment with `areneon_ml`). With `engineData` the identity states the encoder version
 * the worker will state at that table: a checkpoint of the old cut is played at this one through the approved encoder rebind (#1636).
 * `allowPruned` takes a generation whose games, training stream and optimizer state were deleted: a run that goes on deletes them.
 * `allowPrivate` takes a pair that learned on real teams, from a private run directory and in an agent's session only with the owner's permission (asked here: Python gets no
 * environment). The identity then has `data_class: "private"`, and what is made with it stays private.
 */
export function readPairIdentity(runDir: string, generation: number, member: string | null, python: string, engineData?: string, encoderRebindDir?: string, allowPruned = false, allowPrivate = false): PairIdentity {
  if (allowPrivate) assertGuardedChild(undefined, AGENTS_WITH_OWN_TEAMS);
  let out: string;
  try {
    out = execFileSync(python, ["-I", "-m", "areneon_ml.loop.pair_identity", "--run-dir", runDir, "--generation", String(generation), ...(member === null ? [] : ["--member", member]), ...(engineData === undefined ? [] : ["--engine-data", engineData]), ...(encoderRebindDir === undefined ? [] : ["--encoder-rebind-dir", encoderRebindDir]), ...(allowPruned ? ["--allow-pruned"] : []), ...(allowPrivate ? ["--allow-private"] : [])], { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], env: {} });
  } catch (error) {
    const stderr = String((error as { stderr?: unknown }).stderr ?? "").trim();
    throw new PairError(stderr === "" ? "the pair's identity could not be read" : stderr);
  }
  let found: unknown;
  try {
    found = JSON.parse(out);
  } catch {
    throw new PairError("the pair identity the run gave is not JSON");
  }
  if (!wellFormed(found) || found.generation !== generation || (found.member ?? null) !== member) throw new PairError("the pair identity the run gave is not well formed");
  return found;
}

/** The shape of an identity: what a run's `pair_identity` module prints, whoever hands it over. */
function wellFormed(found: unknown): found is PairIdentity {
  const f = found as PairIdentity | null;
  return (
    typeof f === "object" &&
    f !== null &&
    typeof f.generation === "number" &&
    HEX64.test(f.checkpoints?.battle ?? "") &&
    HEX64.test(f.checkpoints?.preview ?? "") &&
    typeof f.encoder_version === "string" &&
    /^policy:[0-9a-f]{64}$/.test(f.policy_id) &&
    f.mode === "sample" &&
    (f.data_class === undefined || f.data_class === "private") &&
    (f.sheet_hash === undefined || HEX64.test(f.sheet_hash)) &&
    (f.member === null || typeof f.member === "string")
  );
}

/**
 * The identity a run's `pair_identity` module printed, kept in a file (hashes only, no weight and no path): a scripted shard records
 * the corpus's `source`, which names the pair, without the run directory or the worker. The ledger holds every line to the identity
 * it is given, so a file that is not the run's makes another corpus and is refused there, never read as the run's.
 */
export function readPairIdentityFile(path: string): PairIdentity {
  let text: string;
  try {
    text = readFileSync(path, "utf8");
  } catch {
    throw new PairError("the pair identity file cannot be read");
  }
  let found: unknown;
  try {
    found = JSON.parse(text);
  } catch {
    throw new PairError("the pair identity file is not JSON");
  }
  if (!wellFormed(found)) throw new PairError("the pair identity file is not well formed");
  return found;
}

export interface FrozenPairOptions {
  engine: Engine;
  runDir: string;
  pair: PairIdentity;
  /** The interpreter of the policy worker (an environment with `areneon_ml`). */
  python: string;
  /** The engine data table the worker reads (default: the committed one of the run's format). */
  engineData?: string;
  rebindDir?: string;
  belief?: BeliefFeaturesFactory;
}

/** A frozen pair behind its started worker. The caller calls `client.beginGame()` before each game and `client.close()` at the end. */
export interface FrozenPair {
  client: PolicyWorkerClient;
  /** The candidate-feature records of the pair's config (absent: the pair reads none). */
  features?: FeatureConfigs;
  /** What builds the opponent sheet blocks of a pair that reads them (absent: it reads none). */
  sheet?: SheetSetup;
}

/** Start the pair's worker, read only from the run's checkpoint store. A setup this checkout does not compute as the run config names it is refused. */
export async function openFrozenPair(options: FrozenPairOptions): Promise<FrozenPair> {
  const { engine, runDir, pair, python, rebindDir, belief = (context) => createBeliefFeatures(context) } = options;
  const config = readTrainingRunConfig(JSON.parse(readFileSync(join(runDir, "run-config.json"), "utf8")));
  const dataFile = options.engineData ?? engineDataPath(config.format_id);
  const setup = pairFeatureSetup(engine, config, undefined, undefined, rebindDir);
  const sheet = pairSheetSetup(engine, config, belief);
  const client = frozenPairClient({
    python,
    runDir,
    pair: pair.checkpoints,
    encoderVersion: pair.encoder_version,
    engineDataFile: dataFile,
    engineDataHash: engineDataHash(readEngineDataAny(JSON.parse(readFileSync(dataFile, "utf8")))),
    max_line_bytes: config.generation.max_line_bytes,
    handshake_timeout_ms: config.generation.handshake_timeout_ms,
    ...(setup === undefined ? {} : { features: setup.statement }),
    ...(sheet === undefined ? {} : { sheet: sheet.statement }),
  });
  try {
    await client.start();
  } catch (error) {
    await client.close();
    throw error;
  }
  return { client, ...(setup === undefined ? {} : { features: setup.configs }), ...(sheet === undefined ? {} : { sheet: sheet.setup }) };
}
