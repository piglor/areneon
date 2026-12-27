// The wire form of the native probe (the declared-state layer of the vendored fork's `ninjask::declared`, #1534): the sets
// the pinned validator accepted, the queries with each paste replaced by the index of a registered set, and the answers
// that come back. The native layer holds no table of game content and never judges a paste: this module sends only sets the
// pinned engine has validated (`probeEnvelope` ran), in the engine's own names.
//
// A query that holds something the native layer does not implement (a `history` block on a `damage` or `speed_order` query) is never
// sent: it is an abstention of the backend (`native-probe-backend.ts`), and the pinned probe answers it. A `move_outcome` query's history
// is sent RESOLVED (one end of every unknown fact, `historyVariants`): the backend asks one wire query per variant and combines the
// answers as the pinned probe does; the facts the layer does not declare are its own abstentions.
import type { PokemonSet } from "./engine.ts";
import type { ResolvedHistory } from "./mechanics-history.ts";
import type { MechanicsQuery } from "./mechanics-query.ts";
import { hasHistory } from "./query-history.ts";
import type { Outcome } from "./mechanics-result.ts";

export { hasHistory };

/** A set as the native layer registers it: engine names, Stat Points in the engine's stat order (HP, Atk, Def, SpA, SpD, Spe). */
export interface WireSet {
  species: string;
  item: string;
  ability: string;
  moves: string[];
  nature: string;
  gender: string;
  points: [number, number, number, number, number, number];
  level: number;
}

/** A validated set in the native layer's form. */
export function wireSet(set: PokemonSet): WireSet {
  const { hp, atk, def, spa, spd, spe } = set.evs;
  return { species: set.species, item: set.item, ability: set.ability, moves: [...set.moves], nature: set.nature, gender: set.gender, points: [hp, atk, def, spa, spd, spe], level: set.level };
}

type Kind = MechanicsQuery["query"];
type WithSet<T> = Omit<T, "set"> & { set: number };

/** A query as the native layer reads it: the contract's own shape with each `set` an index. */
export type WireQuery =
  | { kind: "stats"; set: number }
  | { kind: "damage"; attacker: WithSet<Extract<Kind, { kind: "damage" }>["attacker"]>; defender: WithSet<Extract<Kind, { kind: "damage" }>["defender"]>; move: string; state: Extract<Kind, { kind: "damage" }>["state"]; hit_steps?: true }
  | { kind: "speed_order"; sides: WithSet<Extract<Kind, { kind: "speed_order" }>["sides"][number][number]>[][]; actions: Extract<Kind, { kind: "speed_order" }>["actions"]; state: Extract<Kind, { kind: "speed_order" }>["state"] }
  | {
      kind: "move_outcome";
      sides: WithOutcomeSet[][];
      actions: Extract<Kind, { kind: "move_outcome" }>["actions"];
      asked: number;
      target: Extract<Kind, { kind: "move_outcome" }>["target"];
      state: Extract<Kind, { kind: "move_outcome" }>["state"];
      /** The query's history with every unknown fact at one end; absent when the query declares none. */
      history?: ResolvedHistory;
    };
type WithOutcomeSet = WithSet<Extract<Kind, { kind: "move_outcome" }>["sides"][number][number]>;

/** The query in wire form. `ids` are the registered ids of the declared sets in the contract's position order; `history` is the resolved history of a `move_outcome` query (null for none). */
export function wireQuery(query: Kind, ids: readonly number[], history: ResolvedHistory | null = null): WireQuery {
  if (query.kind === "stats") return { kind: "stats", set: ids[0] as number };
  if (query.kind === "damage") {
    const { set: _a, history: _ah, ...attacker } = query.attacker;
    const { set: _d, history: _dh, ...defender } = query.defender;
    return { kind: "damage", attacker: { ...attacker, set: ids[0] as number }, defender: { ...defender, set: ids[1] as number }, move: query.move, state: query.state, ...(query.hit_steps === undefined ? {} : { hit_steps: query.hit_steps }) };
  }
  if (query.kind === "speed_order") {
    let next = 0;
    const sides = query.sides.map((side) =>
      side.map((combatant) => {
        const { set: _s, history: _h, ...rest } = combatant;
        return { ...rest, set: ids[next++] as number };
      }),
    );
    return { kind: "speed_order", sides, actions: query.actions, state: query.state };
  }
  if (query.kind === "move_outcome") {
    let next = 0;
    const sides = query.sides.map((side) =>
      side.map((combatant) => {
        const { set: _s, history: _h, ...rest } = combatant;
        return { ...rest, set: ids[next++] as number };
      }),
    );
    return { kind: "move_outcome", sides, actions: query.actions, asked: query.asked, target: query.target, state: query.state, ...(history === null ? {} : { history }) };
  }
  const unknown: never = query;
  void unknown;
  throw new NativeProtocolError(`a query kind has no wire form: every query kind of the contract must be wired`);
}

/**
 * One native outcome: the answer part of a result, an `unsupported` the layer decided, or an abstention. A `move_outcome` answer may
 * carry `queue_read`, the layer's own note of whether its run touched the action queue (the pinned probe's `observationOf`, #1612);
 * absent is no note. The note is never part of the result.
 */
export type NativeOutcome =
  | { kind: "computed"; answer: Extract<Outcome, { kind: "computed" }>["answer"]; queue_read?: boolean }
  | { kind: "unsupported"; reason: "query_kind" | "random_effect" | "history_unknown"; position: number | null; queue_read?: boolean }
  | { kind: "abstain"; entity: string; why: string };

/** Fail closed on a `queue_read` that is not a boolean: a malformed note must not read as "the queue was never read". */
export function readQueueNotes(results: readonly NativeOutcome[]): void {
  for (const outcome of results) {
    if (outcome.kind === "abstain" || !("queue_read" in outcome)) continue;
    if (typeof outcome.queue_read !== "boolean") throw new NativeProtocolError("the native probe sent a queue_read that is not a boolean");
  }
}

export interface SetsResponse {
  failed: [number, string][];
}
export interface BatchResponse {
  results: NativeOutcome[];
}

/** A frame the native process answered with an error (or that is not a response at all): a defect of the transport, never an answer. */
export class NativeProtocolError extends Error {
  override name = "NativeProtocolError";
}

/** Parse a response frame; an `error` member or a missing member is a protocol error. */
export function readResponse<T extends object>(frame: Buffer, member: keyof T & string): T {
  let value: unknown;
  try {
    value = JSON.parse(frame.toString("utf8"));
  } catch {
    throw new NativeProtocolError("the native probe sent a frame that is not JSON");
  }
  if (typeof value !== "object" || value === null) throw new NativeProtocolError("the native probe sent a frame that is not an object");
  if ("error" in value) throw new NativeProtocolError(`the native probe refused the frame: ${String((value as { error: unknown }).error)}`);
  if (!(member in value)) throw new NativeProtocolError(`the native probe's response has no ${member}`);
  return value as T;
}
