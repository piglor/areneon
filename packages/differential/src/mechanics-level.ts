// Level 1, the mechanics-query level (ADR-030 step 3's fidelity gate): `In` is a mechanics query, `Out` its MechanicsResult.
// The entity rule and the exercising rule are reviewed rules held here; the facts they read come from the bridge, which parses
// each query's own sets with the pinned engine (`importPaste`) and hands over a `MechanicsDescriptor` of engine ids, so no list
// of game content is written in this package.
//
// Entities of a query (ADR-028 section 5, ADR-030 rule 2; narrowed by #1614): exactly the entities its answer can depend on.
// - `stats`: the query kind and the set's species forme. The six stats are the engine's `storedStats` of that forme with the set's
//   nature and Stat Points (numeric inputs, not entities); no ability, item or move enters them.
// - `damage` and `speed_order`: the query kind; for every Pokemon its species forme, ability, item, declared status and the
//   volatiles its history declares; the moves the actions use; the declared weather, terrain, Trick Room, side conditions and
//   pending slot conditions. The OTHER moves of a set are not entities. The probe starts the scenario from the set but runs only
//   the declared move through the engine's own move step (damage) or reads action speed and priority (speed_order), so no
//   unused move is read (in a history-free query). The engine effects that read a user's other moves are all moves themselves, and a move is an entity
//   only when it is used: Last Resort (its `onTry` needs every other move to have been used; in a HISTORY-FREE scenario none has, so
//   it fails whatever the other moves are; declared history changes that, see below), and the call moves Sleep Talk, Assist, Copycat and the like (a status move, never a
//   computed damage answer; the ledger admits a call move with the kind only on its own evidence, which it lacks for damage).
//   Abilities that look at moves at switch-in (Anticipation, Forewarn) only print a message. The scenario start validates the
//   whole set (every move) before anything runs: that is the shared envelope (set check), identical in both backends, never an
//   engine answer. A `damage` query that asks for the damage after the steps the hit loop runs before it (`hit_steps`) is a kind of its
//   own, `kind:damage_hit_steps`: every entity then needs its own evidence with those steps, and a ledger without the kind admits none
//   of these queries. A `move_outcome` keeps every set move as an entity (the engine's move step may call them).
// - HISTORY (review of #562): a query that declares any history (on either side or on any combatant: `moves_used`, `last_move`, a
//   volatile, a transform, ...) keeps EVERY set move of every combatant as an entity, because declared history is applied to the
//   set's move slots. `moves_used` marks slots used and requires each used move to be in the set, which Last Resort's `onTry` reads
//   (it fails unless every OTHER slot is used, so [lastresort, tackle, protect] and the same set plus surf give different answers
//   with `moves_used` declared). `last_move` with an Encore or Disable volatile reads the last move's slot and its PP; Transform
//   and Imposter copy the foe's slots. So the earlier claim that no scenario marks moves used holds only for a history-free
//   query, which is the only kind this narrowing applies to.
//
// Exercising (ADR-026 slice F's rule: present AND read by the answer), from the ORACLE's outcome:
// - always the query kind;
// - a refusal (the probe threw) or a `refused` result exercises nothing else;
// - an `unsupported` result whose reason the move itself decides (`query_kind`: a status, fixed-damage or multi-hit move) also
//   exercises the moves the actions use; any other reason (a random effect an item or ability may cause, an unknown history fact,
//   the scenario's rule table) exercises the query kind alone;
// - a computed `stats` answer: the set's species forme;
// - a computed `damage` answer: the used move, both Pokemon's species forme, ability, item and status, the declared field and
//   side conditions;
// - a computed `speed_order` answer: the used moves, every combatant's species forme, ability, item and status, the field and
//   side conditions;
// - a computed `move_outcome` answer: as speed_order, plus every declared volatile and slot condition (the engine's move step
//   reads them).
// A set's moves that no action uses, and volatiles outside a move outcome, are present but not exercised (conservative: no
// evidence is claimed for what the answer may not have read).
import type { MechanicsQuery } from "@areneon/schema/types/v1/mechanics-query.ts";
import type { MechanicsResult } from "@areneon/schema/types/v1/mechanics-result.ts";
import type { Json } from "./canonical.ts";
import type { Level, Settled } from "./backend.ts";

/** One Pokemon of a query, in engine ids (the bridge reads them from the query's paste with the pinned engine). */
export interface MonFacts {
  species: string;
  ability: string;
  item: string | null;
  moves: string[];
  status: string | null;
  volatiles: string[];
}

/** What a mechanics query holds, in engine ids. */
export interface MechanicsDescriptor {
  kind: MechanicsQuery["query"]["kind"];
  mons: MonFacts[];
  /** The moves the query's actions use (a damage query's move; every action's move; the asked action's move). */
  used_moves: string[];
  weather: string | null;
  terrain: string | null;
  trick_room: boolean;
  /** Declared side conditions, by the query schema's names (`reflect`, `tailwind`, ...). */
  side_conditions: string[];
  /** Pending slot conditions the history declares. */
  slot_conditions: string[];
  /** Set for a damage query that asks for the steps the hit loop runs before the damage. */
  hit_steps?: true;
  /** Whether the query declares any history, on either side, on any combatant or at the query level (the bridge reads it from the query). */
  history: boolean;
}

const ID = /^[a-z0-9_]+$/;

export class EntityError extends Error {
  override name = "EntityError";
}

const id = (kind: string, value: string): string => {
  if (!ID.test(value)) throw new EntityError(`an entity id is an engine id: ${kind}`);
  return `${kind}:${value}`;
};

const sorted = (values: Iterable<string>): string[] => [...new Set(values)].sort();

const monCore = (mon: MonFacts): string[] => [id("species", mon.species), id("ability", mon.ability), ...(mon.item === null ? [] : [id("item", mon.item)]), ...(mon.status === null ? [] : [id("status", mon.status)])];

const fieldOf = (d: MechanicsDescriptor): string[] => [
  ...(d.weather === null ? [] : [id("weather", d.weather)]),
  ...(d.terrain === null ? [] : [id("terrain", d.terrain)]),
  ...(d.trick_room ? ["field:trickroom"] : []),
  ...d.side_conditions.map((s) => id("side", s)),
];

/** The query kind as a ledger counts it. */
const kindOf = (d: MechanicsDescriptor): string => id("kind", d.hit_steps === true ? `${d.kind}_hit_steps` : d.kind);

/** Every entity of a query: what its answer can depend on (the rule above). */
export function mechanicsEntities(d: MechanicsDescriptor): string[] {
  if (d.kind === "stats") return sorted([kindOf(d), ...d.mons.map((mon) => id("species", mon.species))]);
  // A move outcome may call the set's other moves, and declared history is applied to the set's move slots; a history-free damage or
  // speed order query never reads an unused move.
  const setMoves = (mon: MonFacts): string[] => (d.kind === "move_outcome" || d.history ? mon.moves.map((m) => id("move", m)) : []);
  return sorted([
    kindOf(d),
    ...d.mons.flatMap((mon) => [...monCore(mon), ...setMoves(mon), ...mon.volatiles.map((v) => id("volatile", v))]),
    ...d.used_moves.map((m) => id("move", m)),
    ...fieldOf(d),
    ...d.slot_conditions.map((s) => id("slot", s)),
  ]);
}

/** The entities the oracle's outcome read (the rule above). */
export function mechanicsExercised(d: MechanicsDescriptor, oracle: Settled<MechanicsResult>): string[] {
  const kind = kindOf(d);
  if (!oracle.ok || oracle.result.kind === "refused") return [kind];
  const moves = d.used_moves.map((m) => id("move", m));
  if (oracle.result.kind === "unsupported") return oracle.result.reason === "query_kind" ? sorted([kind, ...moves]) : [kind];
  if (d.kind === "stats") return sorted([kind, ...d.mons.map((mon) => id("species", mon.species))]);
  const read = [kind, ...moves, ...d.mons.flatMap(monCore), ...fieldOf(d)];
  if (d.kind === "move_outcome") read.push(...d.mons.flatMap((mon) => mon.volatiles.map((v) => id("volatile", v))), ...d.slot_conditions.map((s) => id("slot", s)));
  return sorted(read);
}

/** What the bridge supplies for level 1: the descriptor of a query, whether a result answers a query, and a refusal's fixed form. */
export interface MechanicsFacts<In> {
  describe(input: In): MechanicsDescriptor;
  /** The query's hash, which every MechanicsResult names (`query_hash`). */
  queryHash(input: In): string;
  errorKey(error: unknown): string;
}

/** The level-1 adapter over the bridge's facts. A descriptor is computed once per input object. */
export function mechanicsLevel<In extends object>(facts: MechanicsFacts<In>): Level<In, MechanicsResult> {
  const seen = new WeakMap<In, MechanicsDescriptor>();
  const describe = (input: In): MechanicsDescriptor => {
    let d = seen.get(input);
    if (d === undefined) {
      d = facts.describe(input);
      seen.set(input, d);
    }
    return d;
  };
  return {
    name: "mechanics-query",
    entities: (input) => mechanicsEntities(describe(input)),
    exercised: (input, oracle) => mechanicsExercised(describe(input), oracle),
    key: (input) => facts.queryHash(input),
    answers: (input, output) => output.query_hash === facts.queryHash(input),
    bytes: (output) => output as unknown as Json,
    errorKey: (error) => facts.errorKey(error),
  };
}
