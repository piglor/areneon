// Per-game routing of a generation's plan (ADR-031 section 2 with erratum E31.1; ADR-032 section 7).
//
// A game is played natively only if the mode is native, every seat's actor is a native one and every entity the game can reach
// (`routingEntities` of both teams under the forms table) is admitted (`routeGame`, which under `routing_format` 2 reads entities only).
// Everything else is played on Showdown in the same generation. Pure: a game's route is a function of its plan entry alone, the
// ledger in force and the mode, so any split of the plan gives the same routes; the counts are what the run record keeps.
//
// Until the `damage-aware@v3` port is admitted (#1588) its games are routed with reason `scripted_actor`, and counted.
import { type BattleTrace, type FormTable, type PokemonSet as TraceSet, routingEntities } from "@areneon/differential/battle";
import type { PokemonSet } from "@areneon/showdown-bridge";

type TraceTeam = BattleTrace["teams"]["p1"];
import { routeGame, type Standing } from "./standing.ts";
import { SheetRouteError, type SheetRouteData, sheetEntities } from "./sheet-route.ts";

/** The actor ids that have a native implementation, by prefix: the learned pair, `random-legal` and `actor-rule` (ADR-032 section 7). */
export const NATIVE_ACTOR_PREFIXES: readonly string[] = ["actor-rule@", "policy:", "random-legal@"];

export class RoutePlanError extends Error {
  override name = "RoutePlanError";
}

export interface PlanGame {
  game: number;
  /** Indices into the pool. */
  teams: { p1: number; p2: number };
  /** The behaviour policy id of each seat. */
  actors: { p1: string; p2: string };
}

export type GameRoute = { game: number; route: "native" } | { game: number; route: "showdown"; reason: "mode" | "scripted_actor" | "entity" | "pair" | "sheet"; detail?: string };

export interface RouteCounts {
  games: number;
  native: number;
  showdown: number;
  /** Games on Showdown by reason, sorted by reason. */
  reasons: { reason: string; count: number }[];
  /** Games on Showdown by reason and detail (the first unadmitted entity or pair, the foreign actor id; empty for `mode`), sorted by reason then detail. */
  details: { reason: string; detail: string; count: number }[];
}

export interface RoutePlanInput {
  games: readonly PlanGame[];
  standing: Standing;
  /** The pool's teams, indexed as the plan indexes them. */
  teams: readonly (readonly PokemonSet[])[];
  forms: FormTable;
  /**
   * The identity of the pool the plan's teams come from (`poolHash`). Required, so no caller can skip the check: a `routing_format` 1 plan is refused unless it equals the pool
   * hash of the ledger's fresh corpus: format 1 reads listed pairs, whose evidence is only about the corpus's own pool, so another pool's
   * unseen pair of admitted entities would route native with no evidence. Format 2 reads entities only and is allowed on any pool.
   */
  pool_hash: string;
  /** The prefixes of the actors that play natively (default `NATIVE_ACTOR_PREFIXES`). */
  native_actors?: readonly string[];
  /**
   * Set when the encoder builds `opponent_sheet` blocks: the belief's data. A game of a learned seat also needs the engine entities that seat's blocks can ask
   * about admitted (`sheetEntities`, the twin of the native rows' `unadmitted`), else it plays on Showdown in the same run; a species the data does not know
   * routes it with reason `sheet`.
   */
  sheet?: SheetRouteData;
  /**
   * The learned seats' encoder reads `opponent_sheet` (the run's encoder options name it). Then `sheet` is required whenever a seat reads blocks:
   * a plan is never routed unscreened (`RoutePlanError`).
   */
  opponent_sheet?: boolean;
  /** The actor prefix of the seats that read blocks (default `policy:`). */
  sheet_actors?: readonly string[];
}

const GENDERS: readonly string[] = ["", "M", "F", "N"];

/** A pool set as the trace contract holds it: the contract closes `gender` to four values, which the engine's set types as a string. */
function traceSet(set: PokemonSet): TraceSet {
  if (!GENDERS.includes(set.gender)) throw new RoutePlanError("a pool set has a gender the trace contract does not hold");
  return { ...set, gender: set.gender as TraceSet["gender"], moves: [...set.moves] };
}

/** The entities a game of these two teams can reach under the forms table: what the routing reads and the shadow sample and the taints count. */
export function gameEntities(p1: readonly PokemonSet[], p2: readonly PokemonSet[], forms: FormTable): string[] {
  return routingEntities({ teams: { p1: p1.map(traceSet) as TraceTeam, p2: p2.map(traceSet) as TraceTeam } }, forms);
}

const KNOWN_REASONS: readonly string[] = ["mode", "scripted_actor", "entity", "pair", "sheet"];

/** Games on Showdown by reason and detail, sorted by reason then detail. Fails closed on a reason this router does not know (a count under an unnamed reason would hide a route). */
export function detailCounts(routes: readonly GameRoute[]): RouteCounts["details"] {
  const byDetail = new Map<string, { reason: string; detail: string; count: number }>();
  for (const route of routes) {
    if (route.route !== "showdown") continue;
    if (!KNOWN_REASONS.includes(route.reason)) throw new RoutePlanError("a game is routed to Showdown for a reason this router does not know");
    const detail = route.detail ?? "";
    const key = `${route.reason}\u0000${detail}`;
    byDetail.set(key, { reason: route.reason, detail, count: (byDetail.get(key)?.count ?? 0) + 1 });
  }
  return [...byDetail].sort(([a], [b]) => (a < b ? -1 : 1)).map(([, row]) => row);
}

export function routePlan(input: RoutePlanInput): { routes: GameRoute[]; counts: RouteCounts } {
  const prefixes = input.native_actors ?? NATIVE_ACTOR_PREFIXES;
  if (input.standing.routing.routing_format === 1) {
    if (input.standing.ledger.corpora.find((c) => c.kind === "fresh")?.pool_hash !== input.pool_hash) throw new RoutePlanError("routing_format 1 reads listed pairs, whose evidence is about the pool the ledger's fresh corpus was drawn from: this run draws from another pool (use routing_format 2, or a ledger built on this pool)");
  }
  const readers = input.sheet_actors ?? ["policy:"];
  if (input.opponent_sheet === true && input.sheet === undefined && input.games.some((g) => [g.actors.p1, g.actors.p2].some((id) => readers.some((prefix) => id.startsWith(prefix))))) {
    throw new RoutePlanError("the learned seats read opponent_sheet blocks, and the router has no belief data to screen their entities with: a plan is never routed unscreened");
  }
  const seen = new Set<number>();
  const routes: GameRoute[] = [];
  for (const entry of input.games) {
    if (seen.has(entry.game)) throw new RoutePlanError("a game appears twice in the plan");
    seen.add(entry.game);
    const p1 = input.teams[entry.teams.p1];
    const p2 = input.teams[entry.teams.p2];
    if (p1 === undefined || p2 === undefined) throw new RoutePlanError("a team index is not in the pool");
    const foreign = [entry.actors.p1, entry.actors.p2].find((id) => !prefixes.some((prefix) => id.startsWith(prefix)));
    const reading = (id: string): boolean => readers.some((prefix) => id.startsWith(prefix));
    let blocks: string[] = [];
    let unknown = false;
    if (input.sheet !== undefined) {
      try {
        const seats = [entry.actors.p1, entry.actors.p2];
        const own = [reading(seats[0] as string) ? sheetEntities(p1, p2, input.sheet) : [], reading(seats[1] as string) ? sheetEntities(p2, p1, input.sheet) : []];
        blocks = own.flat();
      } catch (error) {
        if (!(error instanceof SheetRouteError)) throw error;
        unknown = true;
      }
    }
    const routed = routeGame(input.standing, [...gameEntities(p1, p2, input.forms), ...blocks]);
    const reason = routed.route === "native" ? null : routed.reason;
    if (reason === "mode") routes.push({ game: entry.game, route: "showdown", reason: "mode" });
    else if (foreign !== undefined) routes.push({ game: entry.game, route: "showdown", reason: "scripted_actor", detail: foreign });
    else if (unknown) routes.push({ game: entry.game, route: "showdown", reason: "sheet", detail: "unknown_species" });
    else if (reason === null) routes.push({ game: entry.game, route: "native" });
    else if ("entity" in reason) routes.push({ game: entry.game, route: "showdown", reason: "entity", detail: reason.entity });
    else routes.push({ game: entry.game, route: "showdown", reason: "pair", detail: reason.pair.join("|") });
  }
  const byReason = new Map<string, number>();
  for (const route of routes) if (route.route === "showdown") byReason.set(route.reason, (byReason.get(route.reason) ?? 0) + 1);
  const native = routes.filter((r) => r.route === "native").length;
  return {
    routes,
    counts: { games: routes.length, native, showdown: routes.length - native, reasons: [...byReason].sort(([a], [b]) => (a < b ? -1 : 1)).map(([reason, count]) => ({ reason, count })), details: detailCounts(routes) },
  };
}
