// Before a run with public or own teams starts on the native engine: how many of its games that engine will really play. The ledger was built
// on generated teams, so a real team can hold a Pokemon, item or move that was never proven equal, and each such game goes to Showdown, which
// is far slower. No game is played for this. The answer holds counts only: which entity or team it is would tell something of the teams.

import { gameEntities, NATIVE_ACTOR_PREFIXES, routeGame, type SheetRouteData, type Standing } from "@areneon/native-engine-bridge";
import type { FormTable } from "@areneon/differential/battle";
import { DAMAGE_AWARE_POLICY_ID, type GenerationTeamPool, planGeneration, type PokemonSet, poolShape, privateCount, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { nativeRouting } from "./native-seam.ts";

export interface MixedPoolCheck {
  games: number;
  native_share_ppm: number;
  /** Games on Showdown by reason. */
  reasons: { reason: string; count: number }[];
  /** Games in which at least one seat plays a team that is not a generated one. */
  games_with_real_teams: { games: number; native_share_ppm: number };
  sources: {
    source: "owner" | "public";
    training_teams: number;
    /** Teams left out because they are nearly a held-out team, or are in the other source. */
    left_out: number;
    /** Teams the native engine cannot play even against themselves. */
    not_admitted: number;
  }[];
}

export interface MixedPoolInput {
  config: TrainingRunConfig;
  pool: GenerationTeamPool;
  standing: Standing;
  forms: FormTable;
  sheet?: SheetRouteData | undefined;
}

const ppm = (part: number, whole: number): number => (whole === 0 ? 1_000_000 : Math.floor((part * 1_000_000) / whole));

/** Whether the native engine plays a team, asked for a game of the team against itself. */
export const isPlayable = (team: readonly PokemonSet[], standing: Standing, forms: FormTable): boolean => routeGame(standing, gameEntities(team, team, forms)).route === "native";

/** The routes of the run's first generation, whose plan the config and the pool fix. */
export function mixedPoolCheck({ config, pool, standing, forms, sheet }: MixedPoolInput): MixedPoolCheck {
  const plan = planGeneration(config, 1, poolShape(pool));
  const routing = nativeRouting({
    options: { config, policy_id: `policy:${"0".repeat(64)}`, pool }, forms, native_actors: [...NATIVE_ACTOR_PREFIXES, DAMAGE_AWARE_POLICY_ID], sheet,
  });
  const native = routing.route(plan, standing);
  let start = pool.teams.length - privateCount(pool);
  const mixed = plan.filter(({ teams }) => Math.max(teams.p1, teams.p2) >= start);
  const sources = (pool.private ?? []).map(({ source, count, left_out = 0 }) => {
    const teams = pool.teams.slice(start, start + count);
    start += count;
    return { source, training_teams: count, left_out, not_admitted: teams.filter((team) => !isPlayable(team, standing, forms)).length };
  });
  return {
    games: plan.length,
    native_share_ppm: ppm(native.size, plan.length),
    reasons: (routing.counts() as NonNullable<ReturnType<typeof routing.counts>>).reasons, // it was just asked
    games_with_real_teams: { games: mixed.length, native_share_ppm: ppm(mixed.filter(({ game }) => native.has(game)).length, mixed.length) },
    sources,
  };
}
