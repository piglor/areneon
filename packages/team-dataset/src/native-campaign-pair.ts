// The campaign's learned-pair mix (#1607, ADR-031 section 2: "a frozen pair's sampled play" among the corpus actors; ADR-031 erratum E31.1
// asks for the main lineage's play in the full-tier corpus). A run's named generation and member are read by the progress evaluation's
// rules (verified, read only), its pair is played in sample mode behind a worker by `policyActor`, and the mix is recorded in the shards' source.
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import {
  assertGuardedChild,
  type Actor,
  type Engine,
  type FeatureConfigs,
  type PolicyClient,
  type PokemonSet,
  type SheetBuilder,
  type SheetSetup,
  type SyntheticTeamHashes,
  ACTIVE_OPEN_FORMAT,
  battleClass,
  createSheetBuilder,
  type PlaySettings,
  policyActor,
  resolveFormat,
  sheetRegimeOf,
  stampTeam,
  teamHash,
} from "@areneon/showdown-bridge";
import type { PrivateTeamSpec } from "@areneon/schema/types/v1/private-team-spec.ts";
import type { FreshMix, PairActors } from "./differential-battle.ts";
import { FRESH_MIXES } from "./differential-battle.ts";

type Seat = "p1" | "p2";

/** The mixes of a corpus with the learned pair: battle `i` takes them in turn (only battles 0 to 2 keep the draws of a three-mix corpus). */
export const PAIR_MIXES: readonly FreshMix[] = [...FRESH_MIXES, "pair"];

/** The open-sheet format half of the pair's battles are played in: a pair that reads the opponent sheet has one, any other plays closed games only. */
export const openFormatOfPair = (pair: Pick<PairIdentity, "sheet_hash">): string | undefined => (pair.sheet_hash === undefined ? undefined : ACTIVE_OPEN_FORMAT);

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
 * `allowPrivate` takes a pair that learned on real teams, from a private run directory and never in an agent's session (asked here: Python gets no
 * environment). The identity then has `data_class: "private"`, and what is made with it stays private.
 */
export function readPairIdentity(runDir: string, generation: number, member: string | null, python: string, engineData?: string, encoderRebindDir?: string, allowPruned = false, allowPrivate = false): PairIdentity {
  if (allowPrivate) assertGuardedChild();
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

export interface PairActorOptions {
  engine: Engine;
  /** A started client (the worker has stated its feature set); the caller calls `beginGame()` before each pair battle. */
  client: PolicyClient;
  policy_id: string;
  /** The candidate-feature records of the pair's config (absent: the pair reads none). */
  features?: FeatureConfigs;
  /** The run's `generation.play` (absent: temperature 1): put in each query, as the loop's seats do. */
  play?: PlaySettings;
  /** What builds the opponent sheet blocks of a pair that reads them (absent: it reads none): a fresh builder for each battle and seat. */
  sheet?: SheetSetup;
  /** Each builder as it is made, so the caller can count the blocks built and refused. */
  on_builder?: (builder: SheetBuilder) => void;
  known_synthetic: SyntheticTeamHashes;
}

/** The two seats of a pair battle: the pair's sampled play, named per game and seat, seeded by the battle's seed and its index. */
export function pairActorFactory(options: PairActorOptions): PairActors {
  const { engine, client, policy_id, features, play, sheet, on_builder, known_synthetic } = options;
  return (index: number, seed: string, teams: Record<Seat, PokemonSet[]>, formatId: string): Record<Seat, Actor> => {
    // The regime of a seat's channel and blocks follows from the battle's own format (its rules record), never from the channel.
    const manifest = resolveFormat(engine, formatId).manifest;
    const channel_class = battleClass({ p1: teamHash(teams.p1), p2: teamHash(teams.p2) }, known_synthetic);
    const sheetSeat = (): { sheet?: { builder: SheetBuilder } } => {
      if (sheet === undefined) return {};
      const builder = createSheetBuilder(sheet, sheetRegimeOf(manifest.showdown_commit, manifest.format_id));
      on_builder?.(builder);
      return { sheet: { builder } };
    };
    const seat = (player: Seat): Actor =>
      policyActor({
        client,
        battle: `campaign-${index}-${player}`,
        player,
        team: stampTeam(teams[player] as unknown as PrivateTeamSpec["team"], known_synthetic),
        manifest,
        channel_class,
        seed,
        game: index,
        policy_id,
        sampling: "sample",
        ...(play === undefined ? {} : { play }),
        ...(features === undefined ? {} : { features: { configs: features } }),
        ...sheetSeat(),
        engine,
      });
    return { p1: seat("p1"), p2: seat("p2") };
  };
}
