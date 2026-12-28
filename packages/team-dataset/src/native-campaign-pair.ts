// The campaign's learned-pair mix (#1607, ADR-031 section 2: "a frozen pair's sampled play" among the corpus actors; ADR-031 erratum E31.1
// asks for the main lineage's play in the full-tier corpus). A run's named generation and member are read by the progress evaluation's
// rules (verified, read only), its pair is played in sample mode behind a worker by `policyActor`, and the mix is recorded in the shards' source.
import {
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
import type { PairIdentity } from "./frozen-pair.ts";

export { PairError, type PairIdentity, readPairIdentity, readPairIdentityFile } from "./frozen-pair.ts";

type Seat = "p1" | "p2";

/** The mixes of a corpus with the learned pair: battle `i` takes them in turn (only battles 0 to 2 keep the draws of a three-mix corpus). */
export const PAIR_MIXES: readonly FreshMix[] = [...FRESH_MIXES, "pair"];

/** The open-sheet format half of the pair's battles are played in: a pair that reads the opponent sheet has one, any other plays closed games only. */
export const openFormatOfPair = (pair: Pick<PairIdentity, "sheet_hash">): string | undefined => (pair.sheet_hash === undefined ? undefined : ACTIVE_OPEN_FORMAT);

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
