// What the unadmitted pairs left exposed under `routing_format` 2 (ADR-031 erratum E31-1): the per-run report's counts of the native
// games that hold a listed, unadmitted pair, the pairs summed over them, and how many of those games the shadow sampled.
import type { BackendAdmission } from "@areneon/differential";
import { countPairs, type ShadowGame, unadmittedPairs } from "./shadow-sample.ts";

export interface Exposure {
  /** Native games checked. */
  native_games: number;
  /** Native games holding at least one listed, unadmitted pair of their own entities. */
  games_with_pairs: number;
  /** The pairs of those games, summed (`u` of the shadow weight). */
  pairs: number;
  /** Of those games, the ones the shadow sampled. */
  sampled_with_pairs: number;
  /** `sampled_with_pairs / games_with_pairs` in parts per million, floored (0 without such games). */
  sampled_share_ppm: number;
}

const share = (sampled: number, of: number): number => (of === 0 ? 0 : Math.floor((sampled * 1_000_000) / of));

/** The exposure of one attempt's native games and its shadow sample. */
export function exposureOf(ledger: BackendAdmission, games: readonly ShadowGame[], sampled: readonly string[]): Exposure {
  const pairs = unadmittedPairs(ledger);
  const chosen = new Set(sampled);
  let withPairs = 0;
  let sum = 0;
  let sampledWith = 0;
  for (const game of games) {
    const u = countPairs(new Set(game.entities), pairs);
    if (u === 0) continue;
    withPairs += 1;
    sum += u;
    if (chosen.has(game.id)) sampledWith += 1;
  }
  return { native_games: games.length, games_with_pairs: withPairs, pairs: sum, sampled_with_pairs: sampledWith, sampled_share_ppm: share(sampledWith, withPairs) };
}

/** The run's exposure: the attempts' and generations' counts added, the share recomputed from the sums. */
export function sumExposure(parts: readonly Exposure[]): Exposure {
  const total = { native_games: 0, games_with_pairs: 0, pairs: 0, sampled_with_pairs: 0 };
  for (const part of parts) for (const key of Object.keys(total) as (keyof typeof total)[]) total[key] += part[key];
  return { ...total, sampled_share_ppm: share(total.sampled_with_pairs, total.games_with_pairs) };
}
