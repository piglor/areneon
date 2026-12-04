// The MechanicsQuery (ADR-016 section 2) and its privacy boundary (section 5).
// `readMechanicsQuery` is the only constructor of a `ParsedMechanicsQuery`:
// the probe takes nothing else, so a Battle, a BattleRecord, an omniscient log,
// hidden verdicts or a PlayerChannel is a compile error, and at run time the
// closed schema refuses such a value (a type test and a schema test show both).

import { ajvFor } from "@areneon/schema/ajv";
import querySchema from "@areneon/schema/contracts/v1/mechanics-query.schema.json" with { type: "json" };
import type { MechanicsQuery } from "@areneon/schema/types/v1/mechanics-query.ts";
import { type Json, jcs } from "./canonical-json.ts";
import { historyProblems } from "./mechanics-history.ts";
import { sha256Hex } from "./rules.ts";

export type { MechanicsQuery };

/** A query that passed the schema; only `readMechanicsQuery` makes one. */
export type ParsedMechanicsQuery = MechanicsQuery & { readonly __brand: "ParsedMechanicsQuery" };

/** A document that is not a MechanicsQuery: it has no `query_hash`, so it gets no result. */
export class MechanicsQueryError extends Error {
  override name = "MechanicsQueryError";
}

const validQuery = ajvFor("contract").compile(querySchema);

/** Read a query. The schema's own messages name fields, never the values read. */
export function readMechanicsQuery(value: unknown): ParsedMechanicsQuery {
  if (!validQuery(value)) {
    const errors = validQuery.errors as { instancePath: string; message: string }[];
    const where = errors.map((error) => `${error.instancePath || "/"} ${error.message}`);
    throw new MechanicsQueryError(`invalid MechanicsQuery: ${where.join("; ")}`);
  }
  const parsed = structuredClone(value) as unknown as ParsedMechanicsQuery;
  const problems = [
    ...(parsed.query.kind === "speed_order" ? speedOrderProblems(parsed.query) : []),
    ...(parsed.query.kind === "move_outcome" ? moveOutcomeProblems(parsed.query) : []),
    ...historyProblems(parsed.query),
  ];
  if (problems.length > 0) throw new MechanicsQueryError(`invalid MechanicsQuery: ${problems.join("; ")}`);
  return parsed;
}

/** What the profile cannot say of a `speed_order` query: each action names one Pokemon of the declared sides, once, and does not Mega Evolve one that already has. */
export function speedOrderProblems(query: Extract<MechanicsQuery["query"], { kind: "speed_order" }>): string[] {
  const problems: string[] = [];
  const seen = new Set<string>();
  for (const [index, action] of query.actions.entries()) {
    const combatant = query.sides[action.side]?.[action.position];
    if (combatant === undefined) problems.push(`/actions/${index} names a Pokemon the sides do not declare`);
    if (seen.has(`${action.side}/${action.position}`)) problems.push(`/actions/${index} repeats an acting Pokemon`);
    seen.add(`${action.side}/${action.position}`);
    if (action.mega && combatant?.mega) problems.push(`/actions/${index} Mega Evolves a Pokemon that already has`);
  }
  return problems;
}

/** What the profile cannot say of a `move_outcome` query: its actions follow the `speed_order` rules, the asked one is a move, and the target is a declared Pokemon. */
export function moveOutcomeProblems(query: Extract<MechanicsQuery["query"], { kind: "move_outcome" }>): string[] {
  const problems = speedOrderProblems(query as unknown as Extract<MechanicsQuery["query"], { kind: "speed_order" }>);
  const asked = query.actions[query.asked];
  if (asked === undefined) problems.push("/asked names an action the query does not have");
  else if (asked.move === null) problems.push("/asked names a switch, not a move");
  if (query.sides[query.target.side]?.[query.target.position] === undefined) problems.push("/target names a Pokemon the sides do not declare");
  return problems;
}

/** SHA-256 of the query's JCS bytes: its identity in a result. */
export const mechanicsQueryHash = (query: MechanicsQuery): string => sha256Hex(jcs(query as unknown as Json));

/** The sets a query declares, in the order a result's positions count them. */
export function declaredSets(query: MechanicsQuery): string[] {
  const kind = query.query;
  if (kind.kind === "stats") return [kind.set];
  if (kind.kind === "damage") return [kind.attacker.set, kind.defender.set];
  return kind.sides.flatMap((side) => side.map((combatant) => combatant.set));
}

type Kind = MechanicsQuery["query"];

/** Whether a query carries a history block (any fact the declared history declares), which the native layer does not implement. */
export function hasHistory(query: Kind): boolean {
  if (query.kind === "stats") return false;
  if (query.history !== undefined) return true;
  if (query.kind === "damage") return query.attacker.history !== undefined || query.defender.history !== undefined;
  if (query.kind === "speed_order") return query.sides.some((side) => side.some((c) => c.history !== undefined));
  // A kind the layer never answers (`move_outcome`) is no history block: the caller abstains on its kind.
  return false;
}
