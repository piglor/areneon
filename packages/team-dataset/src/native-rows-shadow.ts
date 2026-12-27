// The probe-rows shadow of a native generation (M-B item PD, #1539). Native seats write play-time row sidecars (the rows the router's native probe
// answered), which the stream writer reads as precomputed; so the pinned probe never recomputes them after the game. The shadow does, for a
// deterministic sample of the native games: it recomputes the sampled games' rows with the pinned probe only (`episodeFeatureRows`, the post-game
// path) and compares them byte for byte with the sidecar (`compareSidecarRows`). A difference is a canary-class failure of the attempt (the same
// `canary_failure` mode event and stop path as a failed tensor audit): native play halts and the generation is played on Showdown. Every earlier
// generation with native games is tainted too (`haltOnRowsDifference`), so no pair that learned from such rows can be adopted unnoticed.
//
// Sampling. The size rule is the battle shadow's (`LEVEL_2_RULE`, max(5% of the native games, 64)) and so is the key (the first 8 bytes of SHA-256
// over a stable key, `shadowKey`), here over the game id under this shadow's own domain, UNWEIGHTED: the battle shadow weights by the thin evidence of
// the games' entities, which says nothing about where a native probe answer can differ, and sharing its sample would give the two checks one blind
// spot. The recomputation is cheap against a replay, so the independent sample costs little; it runs in the game process and is timed (`ms`).
//
// The probe's own rule (level 1: the larger of 1% of its answers and 256 in a generation) is held too. Every answer of a sampled game is
// recomputed and the key says nothing about a game's content, so 5% of the games hold about 5% of the answers; only a sample of unusually
// short games could hold fewer than 1% or 256. The sample therefore goes on, in the order of its keys, until its games also hold that many
// of the pair's decisions.
import { LEVEL_1_RULE, LEVEL_2_RULE, shadowKey, shadowSize } from "@areneon/differential";

/** The domain of this shadow's sampling key: another from the battle shadow's, so the two samples are independent. */
export const ROWS_SHADOW_PURPOSE = "probe-rows-shadow/1";

/**
 * The ids of the sampled games, in the order given: the `shadowSize` smallest keys of the game ids (ties by position), and the next ones
 * until the games hold the probe's own share of the decisions (`decisions` of a game; absent: the games alone are counted).
 */
export function rowsShadowSample(ids: readonly string[], decisions?: (id: string) => number): string[] {
  const keyed = ids.map((id, position) => ({ id, position, key: shadowKey({ id, domain: ROWS_SHADOW_PURPOSE }) }));
  // 64-bit keys of distinct ids do not tie in practice; the sort is stable, so a tie keeps the order given.
  keyed.sort((a, b) => (a.key < b.key ? -1 : 1));
  let size = shadowSize(ids.length, LEVEL_2_RULE);
  if (decisions !== undefined) {
    const counts = keyed.map((k) => decisions(k.id));
    const sum = (upto: number): number => counts.slice(0, upto).reduce((total, n) => total + n, 0);
    const needed = shadowSize(sum(counts.length), LEVEL_1_RULE);
    let held = sum(size);
    while (held < needed) held += counts[size++] as number;
  }
  const chosen = new Set(keyed.slice(0, size).map((k) => k.id));
  return ids.filter((id) => chosen.has(id));
}

/** What the shadow saw in one attempt (a diagnostic of the generation's summary, outside every hash). */
export interface ProbeRowsSeen {
  attempt: number;
  /** The native games sampled. */
  games: number;
  /** Episodes of those games, and those with a usable sidecar (the others are not compared: the stream recomputed them). */
  episodes: number;
  without_sidecar: number;
  rows: number;
  /** The first differing row of each differing Episode: hash, the request of the seat's channel and the row's place among its decisions. */
  differences: { episode_hash: string; request_seq: number | null; index: number }[];
  ms: number;
}
