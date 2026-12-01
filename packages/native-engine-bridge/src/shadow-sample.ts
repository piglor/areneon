// Which native games the shadow check replays (ADR-031 section 3, Q5a): a WEIGHTED bottom-k that favours games holding entities the
// ledger has thin evidence for, with the floor `max(5% of the native games, 64)` of `LEVEL_2_RULE`. Deterministic and order-free, like
// #1195's bottom-k (`shadowSample`): a game's key is the first 8 bytes of SHA-256 over its stable id (`shadowKey`), here divided by its
// weight, so a game with weight w is w times as likely to have the smaller key. Integers only: keys compare by cross-multiplication.
import { type BackendAdmission, LEVEL_2_RULE, shadowKey, shadowSize, type SizeRule } from "@areneon/differential";

/** An entity with fewer fresh exercising items than this is thin evidence (twice the admission minimum of 20 is still thin). */
export const THIN_EXERCISED = 100;
/** What one listed, unadmitted pair of a game's own entities adds to its weight under `routing_format` 2 (ADR-031 erratum E31-1): ten pairs weigh one unseen entity. */
export const PAIR_WEIGHT = 10;
/** The most a game's weight can be, so one game of very rare entities cannot dominate the integer arithmetic. */
export const MAX_WEIGHT = 1_000_000;

/** A native game of the generation: its stable id (the plan entry's) and the entities of both teams as brought. */
export interface ShadowGame {
  id: string;
  entities: readonly string[];
}

/** Per entity the fresh corpus's exercising items (0 for an entity the ledger has not seen). */
export function freshExercised(ledger: BackendAdmission): ReadonlyMap<string, number> {
  const fresh = ledger.corpora.find((c) => c.kind === "fresh")?.id;
  const out = new Map<string, number>();
  for (const entity of ledger.entities) out.set(entity.id, entity.counts.find((c) => c.corpus === fresh)?.exercised ?? 0);
  return out;
}

const adjacency = new WeakMap<BackendAdmission, ReadonlyMap<string, readonly string[]>>();

/** The ledger's listed pairs that are not admitted, as `a` to the `b`s after it (the reader orders every pair a < b); built once per ledger. */
export function unadmittedPairs(ledger: BackendAdmission): ReadonlyMap<string, readonly string[]> {
  let found = adjacency.get(ledger);
  if (found === undefined) {
    const map = new Map<string, string[]>();
    for (const pair of ledger.pairs) {
      if (pair.admitted) continue;
      const list = map.get(pair.a);
      if (list === undefined) map.set(pair.a, [pair.b]);
      else list.push(pair.b);
    }
    found = map;
    adjacency.set(ledger, found);
  }
  return found;
}

/**
 * A game's weight: 1 plus, for each of its thin entities, how far its evidence falls short of `THIN_EXERCISED`. Pairs: a pair rarer than
 * 1 in 10^4 (unlisted in the ledger) holds at least one entity of thin evidence in practice, so the thin-entity sum covers it. Under
 * `routing_format` 2 (ADR-031 erratum E31-1) the caller also gives the ledger's unadmitted listed pairs and each of them among the game's
 * own entities adds `PAIR_WEIGHT`: the games the pair rule no longer keeps off the native engine are the ones the shadow looks at first.
 */
export function gameWeight(entities: readonly string[], exercised: ReadonlyMap<string, number>, pairs?: ReadonlyMap<string, readonly string[]>): number {
  let weight = 1;
  const present = new Set(entities);
  for (const id of present) {
    const seen = exercised.get(id) ?? 0;
    if (seen < THIN_EXERCISED) weight += THIN_EXERCISED - seen;
  }
  if (pairs !== undefined) weight += PAIR_WEIGHT * countPairs(present, pairs);
  return Math.min(weight, MAX_WEIGHT);
}

/** The listed, unadmitted pairs among the present entities. */
export function countPairs(present: ReadonlySet<string>, pairs: ReadonlyMap<string, readonly string[]>): number {
  let count = 0;
  for (const a of present) for (const b of pairs.get(a) ?? []) if (present.has(b)) count += 1;
  return count;
}

/** The ids of the sampled games, in game order: the `shadowSize` smallest `key / weight` (ties by position). */
export function weightedShadowSample(games: readonly ShadowGame[], ledger: BackendAdmission, rule: SizeRule = LEVEL_2_RULE, routingFormat: 1 | 2 = 1): string[] {
  const exercised = freshExercised(ledger);
  const pairs = routingFormat === 2 ? unadmittedPairs(ledger) : undefined;
  const keyed = games.map((game, position) => ({ id: game.id, position, key: shadowKey(game.id), weight: BigInt(gameWeight(game.entities, exercised, pairs)) }));
  // key_a / weight_a < key_b / weight_b, without division.
  keyed.sort((a, b) => {
    const left = a.key * b.weight;
    const right = b.key * a.weight;
    return left < right ? -1 : left > right ? 1 : a.position - b.position;
  });
  return keyed
    .slice(0, shadowSize(games.length, rule))
    .sort((a, b) => a.position - b.position)
    .map((k) => k.id);
}
