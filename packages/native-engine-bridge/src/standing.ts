// The native backend's standing in a run (ADR-031 sections 3, 4 and 8): the ledger in force, the mode, the taints and the backend
// event log, and what a shadow result does to them. Pure: every function takes a standing and returns the next one with the events it
// wrote (a `BackendEvent` chain, checked by `readBackendEvents` on every change); the one writer that appends them to the run's log
// under its lock, and the staging in a generation's partial directory, are the loop driver's (N7).
//
// The rules (ADR-031 section 3, Q5b):
//  - a generation whose shadow passes commits; its native games' entities are remembered for later taints;
//  - a difference revokes every entity of the differing item (`withCorpus`, a new smaller ledger: a `ledger` event), taints the
//    earlier generations whose native games held a revoked entity (a `taint` event) and re-runs the generation as attempt k+1 under
//    the revised ledger; it commits only after its own shadow passes;
//  - a `reference_limit` does the first and the last only (the TS reference is fixed first; no taint, and it does not count towards
//    the fallback);
//  - differences in two consecutive generations set `backend_mode: showdown` (a `mode` event) and the run continues on Showdown
//    until the owner decides; a shadow count mismatch (the recording is not one answer per step) is a difference like any other;
//  - in an experiment arm at the provisional tier (ADR-031 erratum E31-1) the first difference (not a reference limit) does the
//    above and also sets `backend_mode: showdown` (a `mode` event, cause `arm_single_difference`): the generation re-runs on Showdown.
//
// The run's routing policy (`routing_format`, tier, experiment arm) is part of the standing and is checked against the ledger when
// the standing is made: format 1 keeps a game off the native engine for a listed, unadmitted pair, format 2 routes on entities only.
import { admissionHash, type BackendAdmission, type BackendEvent, BACKEND_EVENT_GENESIS, backendEventHash, checkClearHeads, checkRouting, backendEventHead, type NativeCheckResult, newTally, readBackendEvents, type RoutingPolicy, withCorpus } from "@areneon/differential";
import type { ShadowReport } from "./shadow.ts";
import { consequenceOf, type DifferenceClass } from "./classify.ts";
import { REFERENCE_LIMIT } from "./shadow.ts";

export type Mode = "native" | "showdown";

export class StandingError extends Error {
  override name = "StandingError";
}

export interface Standing {
  readonly mode: Mode;
  /** How the run routes games, and the tier and arm it declared (checked against the ledger by `newStanding`). */
  readonly routing: RoutingPolicy;
  readonly ledger: BackendAdmission;
  /** The events written so far, in order (the run's event log is these lines). */
  readonly events: readonly BackendEvent[];
  /** The committed generations' native entities, ascending by generation: what a later revocation taints. */
  readonly history: readonly { generation: number; entities: readonly string[] }[];
  /** Generations tainted and not cleared, ascending. */
  readonly tainted: readonly number[];
  /** Generations in which a shadow found a difference (not a reference limit), ascending. */
  readonly differing: readonly number[];
}

/**
 * The standing at a run's start: the root ledger, the declared mode and the declared routing policy (default: format 1 at the ledger's
 * own tier, no experiment arm). The policy must fit the ledger (`checkRouting`).
 */
export function newStanding(ledger: BackendAdmission, mode: Mode = "native", routing?: RoutingPolicy): Standing {
  const policy = routing ?? { routing_format: 1, tier: ledger.tier as NonNullable<BackendAdmission["tier"]>, experiment_arm: false };
  checkRouting(ledger, policy);
  return { mode, routing: policy, ledger, events: [], history: [], tainted: [], differing: [] };
}

/** Where in the run an event happens, and when (UTC seconds). */
export interface At {
  generation: number;
  attempt: number;
  at: number;
}

type Body = Omit<BackendEvent, "schema_version" | "seq" | "prev" | "at" | "generation" | "attempt">;

function append(events: readonly BackendEvent[], where: At, body: Body): BackendEvent[] {
  const last = events[events.length - 1];
  const event = { schema_version: 1, seq: events.length, prev: last === undefined ? BACKEND_EVENT_GENESIS : backendEventHash(last), at: where.at, generation: where.generation, attempt: where.attempt, ...body } as BackendEvent;
  const next = [...events, event];
  readBackendEvents(next);
  return next;
}

/** Why a game is not played natively. */
export type Routed = { route: "native" } | { route: "showdown"; reason: "mode" | { entity: string } | { pair: [string, string] } };

/**
 * `entities` must be the game's routing entities, `routingEntities(trace, forms)` of `@areneon/differential/battle` (the starting
 * teams' entities and everything they can turn into or reach in the battle: Mega and other formes, abilities moves set, Struggle),
 * never `teamEntities` alone; the same list is the `ShadowGame.entities` of the shadow sample and its weight.
 *
 * A game is native only if the mode is native and every entity of both teams is admitted; under `routing_format` 1 also only if no
 * listed, unadmitted pair is in it (under 2 such pairs raise the game's shadow weight instead).
 */
export function routeGame(standing: Standing, entities: readonly string[]): Routed {
  if (standing.mode !== "native") return { route: "showdown", reason: "mode" };
  const present = new Set(entities);
  const admitted = new Set(standing.ledger.entities.filter((e) => e.admitted).map((e) => e.id));
  if (standing.routing.routing_format === 2) return routeEntities({ admitted }, standing.mode, entities);
  for (const id of [...present].sort()) if (!admitted.has(id)) return { route: "showdown", reason: { entity: id } };
  for (const pair of standing.ledger.pairs) if (!pair.admitted && present.has(pair.a) && present.has(pair.b)) return { route: "showdown", reason: { pair: [pair.a, pair.b] } };
  return { route: "native" };
}

/** `routing_format` 2 from a routing form's view (what the repository commits, without the full ledger): the same answer as `routeGame` under format 2. */
export function routeEntities(view: { admitted: ReadonlySet<string> }, mode: Mode, entities: readonly string[]): Routed {
  if (mode !== "native") return { route: "showdown", reason: "mode" };
  for (const id of [...new Set(entities)].sort()) if (!view.admitted.has(id)) return { route: "showdown", reason: { entity: id } };
  return { route: "native" };
}

/** What the loop does next. */
export type Decision = { kind: "commit" } | { kind: "rerun"; attempt: number };

export interface Shadowed extends At {
  /** The shadow's report, or null for a generation with no native games. */
  report: ShadowReport | null;
  /** Every entity of every native game of this attempt (not only the sample): what a later revocation taints. */
  entities: readonly string[];
  /**
   * The class of each differing or reference-limit game (`classifyDifferences`): ONE reading of the report decides the fallback count,
   * the taints and which games are natural differences. Absent: every differing game counts as a natural difference (the
   * unclassified reading); a report with reference-limit games needs them (`classes are required ...`).
   */
  classes?: readonly { game: string; class: DifferenceClass }[];
}

const sortedUnique = (values: Iterable<number>): number[] => [...new Set(values)].sort((a, b) => a - b);

/** The attempt a generation's next shadow check is: 1, or one more than the last attempt the log holds an event for. */
export const nextAttempt = (standing: Standing, generation: number): number => standing.events.reduce((last, e) => (e.generation === generation ? Math.max(last, e.attempt) : last), 0) + 1;

/**
 * The entities a natural difference taints: those the differing step of each natural game revoked (the tally's difference item, which
 * `addBattles` revokes by), never the entities the game could reach. A reference-limit game revokes its whole set and taints nothing.
 */
function naturalEntities(report: ShadowReport, classes: readonly { game: string; class: DifferenceClass }[]): Set<string> {
  const taints = new Set(classes.filter((c) => consequenceOf(c.class).taint).map((c) => c.game));
  const hit = new Set<string>();
  // The corpus lists the natural games' differences first, in the report's order, then one item per reference-limit game.
  const items = report.tally.differences;
  const limited = report.reference_limit.length;
  if (items.length !== report.differences.length + limited) throw new StandingError("the tally's differences do not line up with the report's differences and reference-limit games");
  if (items.some((item, index) => (item.field === REFERENCE_LIMIT) !== (index >= report.differences.length))) throw new StandingError("the tally's reference-limit items are not the tail of its differences");
  report.differences.forEach((difference, index) => {
    if (!taints.has(difference.battle_id)) return;
    for (const id of (items[index] as { entities: string[] }).entities) hit.add(id);
  });
  return hit;
}

/** `classes` must cover exactly the report's differing and reference-limit games, each once. A reference-limit game must be class reference_limit; a differing game may be too, when its forced replay hit the limit. */
function checkClasses(report: ShadowReport, classes: readonly { game: string; class: DifferenceClass }[]): void {
  const limited = new Set(report.reference_limit);
  const expected = new Set([...report.differences.map((d) => d.battle_id), ...limited]);
  const seen = new Set<string>();
  for (const { game, class: cls } of classes) {
    if (!expected.has(game) || seen.has(game)) throw new StandingError("classes name exactly the differing and reference-limit games, each once");
    if (limited.has(game) && cls !== "reference_limit") throw new StandingError("a game the shadow could not replay is class reference_limit");
    seen.add(game);
  }
  if (seen.size !== expected.size) throw new StandingError("classes name exactly the differing and reference-limit games, each once");
}

/** The standing and decision after an attempt's shadow check; `shadowed.attempt` must be `nextAttempt` (else a `StandingError`). */
export function afterShadow(standing: Standing, shadowed: Shadowed): { standing: Standing; decision: Decision } {
  const { report } = shadowed;
  const expected = nextAttempt(standing, shadowed.generation);
  if (shadowed.attempt !== expected) throw new StandingError("an attempt follows the generation's last logged one (the caller passes attempt + 1)");
  const differs = report !== null && (report.differences.length > 0 || report.reference_limit.length > 0 || report.tally.count_mismatches > 0);
  if (!differs) {
    const history = shadowed.entities.length === 0 ? standing.history : [...standing.history.filter((h) => h.generation !== shadowed.generation), { generation: shadowed.generation, entities: [...new Set(shadowed.entities)].sort() }].sort((a, b) => a.generation - b.generation);
    return { standing: { ...standing, history }, decision: { kind: "commit" } };
  }
  const found = report as ShadowReport;
  const mismatch = found.tally.count_mismatches > 0;
  if (shadowed.classes === undefined && found.reference_limit.length > 0) throw new StandingError("classes are required when the report holds reference-limit games");
  if (shadowed.classes !== undefined) checkClasses(found, shadowed.classes);
  const classes = shadowed.classes ?? [...new Set(found.differences.map((d) => d.battle_id))].map((game) => ({ game, class: "logic" as DifferenceClass }));
  const natural = mismatch || classes.some((c) => consequenceOf(c.class).counts_for_fallback);
  const ledger = withCorpus(standing.ledger, found.tally);
  let events = append(standing.events, shadowed, { kind: "ledger", cause: natural ? "shadow_difference" : REFERENCE_LIMIT, admission_hash: admissionHash(ledger) });
  let tainted = standing.tainted;
  let differing = standing.differing;
  let mode = standing.mode;
  if (natural) {
    // A recording that is not one answer per step admits nothing any more: every entity admitted until now is lost, not only those of one item.
    // Otherwise only the entities of the games that differed NATURALLY taint; a reference-limit game revokes and never taints.
    const hit = mismatch ? new Set(standing.ledger.entities.filter((e) => e.admitted).map((e) => e.id)) : naturalEntities(found, classes);
    const newly = sortedUnique(standing.history.filter((h) => h.generation < shadowed.generation && h.entities.some((e) => hit.has(e))).map((h) => h.generation)).filter((g) => !tainted.includes(g));
    if (newly.length > 0) {
      events = append(events, shadowed, { kind: "taint", cause: "shadow_difference", generations: newly as [number, ...number[]] });
      tainted = sortedUnique([...tainted, ...newly]);
    }
    differing = sortedUnique([...differing, shadowed.generation]);
    if (standing.routing.experiment_arm && standing.routing.tier === "provisional") {
      if (mode === "native") {
        events = append(events, shadowed, { kind: "mode", cause: "arm_single_difference", backend_mode: "showdown" });
        mode = "showdown";
      }
    } else if (differing.includes(shadowed.generation - 1) && mode === "native") {
      events = append(events, shadowed, { kind: "mode", cause: "consecutive_differences", backend_mode: "showdown" });
      mode = "showdown";
    }
  }
  return { standing: { ...standing, ledger, events, tainted, differing, mode }, decision: { kind: "rerun", attempt: shadowed.attempt + 1 } };
}

/**
 * The standing after the check with the run's own model found a difference (ADR-031 erratum E31.2, Check 2): what was active in the
 * differing steps is revoked and the earlier generations that played it are tainted, as after a shadow difference, and the run is on
 * Showdown for good. The differing steps join the ledger as a corpus of their own: one item per differing battle, in index order; an
 * entity first seen above the listed differences takes the first position the list does not hold.
 */
export function afterOwnModelCheck(standing: Standing, where: At, result: NativeCheckResult, resultHash: string): Standing {
  if (result.differing_battles === 0) throw new StandingError("the check found no difference");
  const tally = newTally({ id: `own-model-check-${resultHash.slice(0, 16)}`, kind: "regression", seed: result.corpus.campaign_seed, pool: result.corpus.pool_hash, battles: result.differing_battles });
  const listed = new Map(result.differences.map((d, position) => [d.index, position]));
  tally.items = result.differing_battles;
  tally.keys.push(resultHash);
  tally.seen.add(resultHash);
  for (const { id, battles, first_index } of result.differing_entities) {
    tally.entities.set(id, { present: battles, exercised: 0, equal: 0, differing: battles, first_difference: listed.get(first_index) ?? result.differences.length });
  }
  const ledger = withCorpus(standing.ledger, tally);
  let events = append(standing.events, where, { kind: "ledger", cause: "check_difference", admission_hash: admissionHash(ledger) });
  const hit = new Set(result.differing_entities.map((e) => e.id));
  const newly = sortedUnique(standing.history.filter((h) => h.entities.some((e) => hit.has(e))).map((h) => h.generation)).filter((g) => g < where.generation && !standing.tainted.includes(g));
  if (newly.length > 0) events = append(events, where, { kind: "taint", cause: "check_difference", generations: newly as [number, ...number[]] });
  if (!events.some((e) => e.kind === "mode" && e.cause === "check_difference")) events = append(events, where, { kind: "mode", cause: "check_difference", backend_mode: "showdown" });
  return { ...standing, ledger, events, mode: "showdown", tainted: sortedUnique([...standing.tainted, ...newly]) };
}

/** The owner or the operator switches the mode (`owner_decision` either way, `operator_off` only to showdown). */
export function setMode(standing: Standing, where: At, mode: Mode, cause: "owner_decision" | "operator_off"): Standing {
  if (cause === "operator_off" && mode !== "showdown") throw new StandingError("operator_off switches to showdown");
  return { ...standing, mode, events: append(standing.events, where, { kind: "mode", cause, backend_mode: mode }) };
}

/**
 * A privacy canary or invariance failure stops native play at once (ADR-031 section 3, trigger T3): a `mode` event to Showdown with its
 * own cause, logged even when the run is already on Showdown (the owner must see it). It lifts only by the owner's `setMode(..., "native",
 * "owner_decision")` once the defect is fixed; no later shadow result brings native play back.
 */
export function haltOnCanary(standing: Standing, where: At): Standing {
  return { ...standing, mode: "showdown", events: append(standing.events, where, { kind: "mode", cause: "canary_failure", backend_mode: "showdown" }) };
}

/**
 * The native host crashed, hung or answered something invalid: native play stops with a `mode` event of its own cause and the generation is played on
 * Showdown. No game of the attempt was kept, so nothing is revoked or tainted. It lifts, as a canary's halt does, only by the owner's `setMode`.
 */
export function haltOnHostFailure(standing: Standing, where: At): Standing {
  return { ...standing, mode: "showdown", events: append(standing.events, where, { kind: "mode", cause: "host_failure", backend_mode: "showdown" }) };
}

/**
 * A feature row the native probe answered differs from the pinned probe's. No row of the run says which other rows the same defect
 * reached, so every earlier generation with native games is tainted (one `taint` event, none when no generation is newly tainted) and
 * native play stops at once, as for a canary. Stricter than a difference of the battle shadow, which revokes entities and plays on.
 */
export function haltOnRowsDifference(standing: Standing, where: At): Standing {
  const played = standing.history.map((h) => h.generation).filter((g) => g < where.generation && !standing.tainted.includes(g));
  const newly = sortedUnique(played);
  if (newly.length === 0) return haltOnCanary(standing, where);
  const events = append(standing.events, where, { kind: "taint", cause: "shadow_difference", generations: newly as [number, ...number[]] });
  return haltOnCanary({ ...standing, events, tainted: sortedUnique([...standing.tainted, ...newly]) }, where);
}

/**
 * The owner clears tainted generations. `journaled` are the chain heads the owner journaled OUTSIDE the run: they must agree with
 * the log (`checkClearHeads`: a rollback or fork is refused) and the standing's current head must be among them, so a clear is
 * appended only to a chain whose head is anchored; the caller journals the new head (the clear's) before the next clear.
 */
export function clearTaint(standing: Standing, where: At, generations: readonly number[], journaled: readonly { seq: number; hash: string }[]): Standing {
  const cleared = sortedUnique(generations);
  if (cleared.length === 0 || !cleared.every((g) => standing.tainted.includes(g))) throw new StandingError("a clear names only tainted generations");
  try {
    checkClearHeads(standing.events, journaled);
  } catch (error) {
    throw new StandingError((error as Error).message);
  }
  const head = backendEventHead(standing.events);
  if (head === null || !journaled.some((h) => h.seq === head.seq && h.hash === head.hash)) throw new StandingError("the current chain head must be journaled before a clear");
  return { ...standing, tainted: standing.tainted.filter((g) => !cleared.includes(g)), events: append(standing.events, where, { kind: "clear", cause: "owner_decision", generations: cleared as [number, ...number[]] }) };
}

/** A lineage with an uncleared taint is no adoption evidence: the generations to refuse. */
export const adoptionBlockers = (standing: Standing): readonly number[] => standing.tainted;

/**
 * A resumed run's history, rebuilt from its COMMITTED generations (the run's own records, e.g. each generation's routed plan):
 * the event log does not say which generation held which native entities, so a standing made fresh at a resume would miss
 * a later revocation's taints silently. `committed` is ascending and unique by generation, each with sorted, unique,
 * non-empty entities (a generation with no native games is left out, as `afterShadow` leaves it). The standing may hold no
 * other history, and every generation its taints name must be in `committed`.
 */
export function restoreHistory(standing: Standing, committed: readonly { generation: number; entities: readonly string[] }[]): Standing {
  let previous = 0;
  for (const { generation, entities } of committed) {
    if (!Number.isSafeInteger(generation) || generation <= previous) throw new StandingError("the committed generations are ascending, unique and at least 1");
    previous = generation;
    if (entities.length === 0 || entities.some((id, i) => i > 0 && (entities[i - 1] as string) >= id)) throw new StandingError("a generation's entities are sorted, unique and not empty");
  }
  const history = committed.map(({ generation, entities }) => ({ generation, entities: [...entities] }));
  if (standing.history.length > 0 && JSON.stringify(standing.history) !== JSON.stringify(history)) throw new StandingError("the standing already holds another history");
  if (!standing.tainted.every((g) => history.some((h) => h.generation === g))) throw new StandingError("a tainted generation is not among the committed ones");
  return { ...standing, history };
}
