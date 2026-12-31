// The parts of a team pool that are not synthetic: the owner's own teams and the public teams other players published, each drawn for its own
// share of the seats. They are the last entries of the pool, one component after the other.
//
// The private team package joins the owner's teams, `@areneon/team-dataset` the snapshot of public teams. The rules are the same for both,
// so they are here once. Nothing here says which team a refusal is about, only its 1-based position.

import type { PokemonSet } from "./engine.ts";
import { GenerationError, type PrivateComponent, type TrainingPool } from "./league-generation.ts";
import { OWN_TEAMS } from "./agent-permission.ts";
import { assertGuardedChild } from "./owner-session.ts";
import type { TrainingRunConfig } from "./training-run-config.ts";

/** What joins a pool: the teams as played, their hashes, and the rest of the component except its size. */
export interface JoinedTeams extends Omit<PrivateComponent, "count"> {
  teams: readonly PokemonSet[][];
  hashes: readonly string[];
}

export type JoinRefusal = "pool_has_private_component" | "synthetic_overlap" | "private_overlap";

/** How many of the last teams of a pool are not synthetic. */
export const privateCount = (pool: { readonly private?: readonly { readonly count: number }[] }): number => (pool.private ?? []).reduce((sum, component) => sum + component.count, 0);

/**
 * What the Episodes of a run on this pool carry beside their own class. With other people's or the owner's teams in the pool the whole run is
 * private, also a game of two generated teams: its networks learned from the others. The floor is stored, so no public run can train on it.
 */
export const classFloor = (pool: Pick<TrainingPool, "private">): { class_floor?: "private" } => (pool.private === undefined ? {} : { class_floor: "private" });

/** The key of the private run an Episode must belong to, for the training loader; nothing for a run on generated teams alone. */
export const privateRun = (pool: Pick<TrainingPool, "private">, run_key: string): { private_run?: string } => (pool.private === undefined ? {} : { private_run: run_key });

/**
 * `base` with `joined` as its last entries. `known_synthetic` stays the synthetic pool's, so `stampTeam` makes every joined team `private`.
 * Refused: a second component of the same kind, a team that is also in the synthetic set (it would be stamped synthetic) and one that another
 * component already holds (it could be held out there).
 */
export function joinPrivateComponent(base: TrainingPool, joined: JoinedTeams, refuse: (code: JoinRefusal, position?: number) => Error): TrainingPool {
  const { teams, hashes, ...component } = joined;
  if (base.private?.some((held) => held.source === component.source) === true) throw refuse("pool_has_private_component");
  const held = new Set(base.hashes.slice(base.hashes.length - privateCount(base)));
  hashes.forEach((hash, index) => {
    if (base.known_synthetic.has(hash)) throw refuse("synthetic_overlap", index + 1);
    if (held.has(hash)) throw refuse("private_overlap", index + 1);
  });
  return {
    teams: [...base.teams, ...teams],
    hashes: [...base.hashes, ...hashes],
    known_synthetic: base.known_synthetic,
    private: [...(base.private ?? []), { count: teams.length, ...component }],
  };
}

/**
 * `pool` without the teams of its private components that `drop` names (by component and the team's place in the pool). Each component says how
 * many it lost; its share of the seats stays. One that would lose every team is refused.
 */
export function withoutTeams(pool: TrainingPool, drop: (source: PrivateComponent["source"], index: number) => boolean, refuse: () => Error): TrainingPool {
  let start = pool.teams.length - privateCount(pool);
  const teams = pool.teams.slice(0, start);
  const hashes = pool.hashes.slice(0, start);
  const components = (pool.private ?? []).map((component) => {
    const own = Array.from({ length: component.count }, (_, k) => k);
    const kept = own.filter((k) => !drop(component.source, start + k));
    if (kept.length === 0) throw refuse();
    teams.push(...kept.map((k) => pool.teams[start + k] as PokemonSet[]));
    hashes.push(...kept.map((k) => pool.hashes[start + k] as string));
    start += component.count;
    const { weights } = component;
    return {
      ...component,
      count: kept.length,
      holdout: kept.map((k) => component.holdout[k] as boolean),
      ...(weights === undefined ? {} : { weights: kept.map((k) => weights[k] as number) }),
      left_out: (component.left_out ?? 0) + own.length - kept.length,
    };
  });
  return { ...pool, teams, hashes, ...(components.length === 0 ? {} : { private: components }) };
}

/**
 * What may go to the native engine: the generated teams and the components of the pool, which `checkPrivateComponents` has held to the snapshots
 * the run config names. A team that is neither is refused before a game is routed.
 */
export function checkNativeTeams(pool: TrainingPool): void {
  const generated = pool.hashes.slice(0, pool.teams.length - privateCount(pool));
  if (!generated.every((hash) => pool.known_synthetic.has(hash))) throw new GenerationError("the native engine plays generated teams and those of the snapshots the run config names: this pool holds others");
}

/**
 * The guard of a generation: it plays exactly the components its run config names, `private_pool` (the owner's teams) and `public_teams`, each
 * the named snapshot at the stated share and without a held-out team. Another one is refused, because its Episodes would be written into a run
 * directory made for others; and so is a pool that lacks a named one, which would silently train on the generated teams alone.
 * A run on the owner's teams is the owner's to start: in an agent's session without their permission it is refused before anything else (`owner-session.ts`).
 */
export function checkPrivateComponents(pool: TrainingPool, config: Pick<TrainingRunConfig, "private_pool" | "public_teams">, env = process.env): void {
  if (config.private_pool !== undefined) assertGuardedChild(env, OWN_TEAMS);
  const held = pool.private ?? [];
  for (const [source, named] of [["owner", config.private_pool], ["public", config.public_teams]] as const) {
    const found = held.filter((component) => component.source === source);
    if (named === undefined && found.length === 0) continue;
    if (named === undefined) throw new GenerationError(`the team pool holds ${source} teams, but the run config names none`);
    const [component, second] = found;
    if (component === undefined) throw new GenerationError(`the run config names ${source} teams, but the team pool holds none`);
    if (second !== undefined || component.snapshot_hash !== named.snapshot_hash || component.share_permille !== named.share_permille) {
      throw new GenerationError(`the ${source} teams of the pool are not the ones the run config names`);
    }
    if (component.holdout.length !== component.count || component.holdout.includes(true)) throw new GenerationError(`the ${source} teams of the pool hold a held-out team`);
  }
}
