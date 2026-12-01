// The campaign's learned-pair mix (#1607, ADR-031 section 2: "a frozen pair's sampled play" among the corpus actors; ADR-031 erratum E31.1
// asks for the main lineage's play in the full-tier corpus). A run's newest committed generation is read (read-only: its manifest and
// records, never a write), its pair is played in sample mode behind a worker by `policyActor`, and the mix is recorded in the shards' source.
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import {
  type Actor,
  type Engine,
  type FeatureConfigs,
  type PolicyClient,
  type PokemonSet,
  type SyntheticTeamHashes,
  battleClass,
  policyActor,
  policyId,
  resolveFormat,
  stampTeam,
  teamHash,
} from "@areneon/showdown-bridge";
import type { PrivateTeamSpec } from "@areneon/schema/types/v1/private-team-spec.ts";
import type { FreshMix, PairActors } from "./differential-battle.ts";
import { FRESH_MIXES } from "./differential-battle.ts";

type Seat = "p1" | "p2";

/** The mixes of a corpus with the learned pair: battle `i` takes them in turn (the first three keep the draws they had). */
export const PAIR_MIXES: readonly FreshMix[] = [...FRESH_MIXES, "pair"];

/** Who the pair is: enough to name it again, never a path. */
export interface PairIdentity {
  lineage_id: string;
  run_config_hash: string;
  generation: number;
  member: string;
  checkpoints: { preview: string; battle: string };
  encoder_version: string;
  /** The policy id of the pair's sampled play (`policyId(pair, "sample", {}, features)`). */
  policy_id: string;
  mode: "sample";
}

export class PairError extends Error {
  override name = "PairError";
}

const json = (path: string): Record<string, unknown> => {
  try {
    return JSON.parse(readFileSync(path, "utf8")) as Record<string, unknown>;
  } catch {
    throw new PairError("a run file of the pair cannot be read");
  }
};

/** The pair of a run's generation (default: the newest committed one), from its manifest and records. Reads only. */
export function readPairIdentity(runDir: string, generation?: number): PairIdentity {
  const gens = existsSync(join(runDir, "generations")) ? readdirSync(join(runDir, "generations")).flatMap((n) => (/^g\d{6}$/.test(n) && existsSync(join(runDir, "generations", n, "manifest.json")) ? [Number(n.slice(1))] : [])) : [];
  const chosen = generation ?? Math.max(-1, ...gens);
  if (!gens.includes(chosen)) throw new PairError(`the run has no committed generation ${generation ?? "(none at all)"}`);
  const gdir = join(runDir, "generations", `g${String(chosen).padStart(6, "0")}`);
  const manifest = json(join(gdir, "manifest.json"));
  const members = manifest.members as Record<string, { checkpoints: { preview: string; battle: string } }> | undefined;
  const member = members === undefined ? undefined : members.m0 !== undefined ? "m0" : Object.keys(members).length === 1 ? Object.keys(members)[0] : undefined;
  const checkpoints = member === undefined ? (manifest.checkpoints as { preview: string; battle: string } | undefined) : members?.[member]?.checkpoints;
  if (checkpoints === undefined) throw new PairError("the generation's manifest names no pair");
  const recordsDir = member === undefined ? join(gdir, "records") : join(gdir, "members", member, "records");
  const battle = json(join(recordsDir, "battle.json"));
  const config = json(join(runDir, "run-config.json"));
  const options = ((config.model as { encoder?: { options?: { candidate_features?: { feature_set_hash?: string } } } } | undefined)?.encoder?.options) ?? {};
  const features = options.candidate_features?.feature_set_hash;
  return {
    lineage_id: String(battle.lineage_id ?? config.lineage_id),
    run_config_hash: String(manifest.run_config_hash ?? battle.run_config_hash),
    generation: chosen,
    member: member ?? "",
    checkpoints: { preview: checkpoints.preview, battle: checkpoints.battle },
    encoder_version: String(battle.encoder_version),
    policy_id: policyId(checkpoints, "sample", {}, features),
    mode: "sample",
  };
}

export interface PairActorOptions {
  engine: Engine;
  formatId: string;
  /** A started client (the worker has stated its feature set); the caller calls `beginGame()` before each pair battle. */
  client: PolicyClient;
  policy_id: string;
  /** The candidate-feature records of the pair's config (absent: the pair reads none). */
  features?: FeatureConfigs;
  known_synthetic: SyntheticTeamHashes;
}

/** The two seats of a pair battle: the pair's sampled play, named per game and seat, seeded by the battle's seed and its index. */
export function pairActorFactory(options: PairActorOptions): PairActors {
  const { engine, formatId, client, policy_id, features, known_synthetic } = options;
  const manifest = resolveFormat(engine, formatId).manifest;
  return (index: number, seed: string, teams: Record<Seat, PokemonSet[]>): Record<Seat, Actor> => {
    const channel_class = battleClass({ p1: teamHash(teams.p1), p2: teamHash(teams.p2) }, known_synthetic);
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
        ...(features === undefined ? {} : { features: { configs: features } }),
        engine,
      });
    return { p1: seat("p1"), p2: seat("p2") };
  };
}
