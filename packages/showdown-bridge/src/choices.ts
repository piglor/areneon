import engineRequestSchema from "@areneon/schema/contracts/v1/engine-request.schema.json" with { type: "json" };
import type { DecodedRequest, JsonObject, RequestPhase } from "./request.ts";
import type { Json } from "./request-identity.ts";

/**
 * One candidate joint choice (ADR-006). The enumerator proposes it; only the
 * pinned engine decides whether it is legal.
 */
export interface Candidate {
  /** Canonical engine syntax, e.g. `move 1 2 mega, switch 3`. */
  choice: string;
  /**
   * Its legality can depend on information the engine hides from the player
   * (`maybeTrapped`, `maybeDisabled`, `maybeLocked`). A pre-submission
   * verdict on it would leak that information, so none is given.
   */
  pending: boolean;
}

export interface CandidateSet {
  phase: RequestPhase;
  /** Deterministic ADR-006 order; empty for `wait`. */
  candidates: Candidate[];
}

/** The request holds something the enumerator does not understand. */
export class EnumerationError extends Error {
  override name = "EnumerationError";
}

/** Doubles: request slots 1 and 2 are the active Pokémon, the rest the bench. */
export const ACTIVE_SLOTS = 2;

// Request fields the enumerator understands: exactly the closed engine-mirror
// EngineRequest schema's properties (ADR-008 §1b), which follow the pinned
// `sim/side.ts` request types. Anything else could change legality, so it
// fails closed (ADR-006 rule 3). Z-Moves, Dynamax, Ultra Burst and multi
// battles (`ally`) are left out of that schema: no supported format has them.
const keysOf = (schema: { properties: object }): Set<string> => new Set(Object.keys(schema.properties));
const REQUEST_KEYS = keysOf(engineRequestSchema);
const SIDE_KEYS = keysOf(engineRequestSchema.$defs.SideRequestData);
const POKEMON_KEYS = keysOf(engineRequestSchema.$defs.PokemonSwitchRequestData);
const ACTIVE_KEYS = keysOf(engineRequestSchema.$defs.PokemonMoveRequestData);
const MOVE_KEYS = keysOf(engineRequestSchema.$defs.MoveRequestData);

/** Move targets that take no target location in the choice string. */
const UNTARGETED = new Set([
  "all",
  "allAdjacent",
  "allAdjacentFoes",
  "allies",
  "allySide",
  "allyTeam",
  "foeSide",
  "randomNormal",
  "scripted",
  "self",
]);

/** Mega Evolution and Terastallization, in ADR-006 event order. */
const EVENTS = [
  ["canMegaEvo", "mega"],
  ["canMegaEvoX", "megax"],
  ["canMegaEvoY", "megay"],
  ["canTerastallize", "terastallize"],
] as const;

function object(value: Json | undefined, what: string, keys: Set<string>): JsonObject {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new EnumerationError(`${what} is not an object`);
  }
  const unknown = Object.keys(value).filter((key) => !keys.has(key));
  if (unknown.length > 0) {
    throw new EnumerationError(`${what} has unsupported field(s): ${unknown.join(", ")}`);
  }
  return value;
}

function array(value: Json | undefined, what: string): Json[] {
  if (!Array.isArray(value)) throw new EnumerationError(`${what} is not an array`);
  return value;
}

/** Target locations a move may name from active slot `slot` (0 or 1). */
function targetsFor(target: Json | undefined, slot: number): number[] {
  const ally = -(ACTIVE_SLOTS - slot);
  const self = -(slot + 1);
  switch (target) {
    case "normal":
    case "any":
      return [1, 2, ally];
    case "adjacentFoe":
      return [1, 2];
    case "adjacentAlly":
      return [ally];
    case "adjacentAllyOrSelf":
      return [ally, self];
  }
  // A locked move (e.g. Outrage, Recharge) is sent without a target type.
  if (target === undefined || (typeof target === "string" && UNTARGETED.has(target))) return [];
  throw new EnumerationError(`unsupported move target ${JSON.stringify(target)}`);
}

/** One slot's part of a joint choice. */
interface SlotOption {
  text: string;
  pending: boolean;
  switchTo?: number;
  /** Mega Evolution or Terastallization: at most one per side per choice. */
  event?: "mega" | "tera";
}

const PASS: SlotOption = { text: "pass", pending: false };

/**
 * Pair the two slots' options. Pairs the pinned engine always refuses are
 * left out: one bench Pokémon switched in twice (`switchIns`, sim/side.ts
 * `chooseSwitch`), and Mega Evolution or Terastallization on both slots in
 * one choice (`chooseMove`: one Mega unless the format has `mixandmega`, one
 * Tera). A test judges every pair left out and expects a refusal, so a
 * format or pin where the engine allows one would fail instead of losing
 * legal choices silently.
 */
function joint(
  first: SlotOption[],
  second: SlotOption[],
  keep: (a: SlotOption, b: SlotOption) => boolean = () => true,
): Candidate[] {
  const out: Candidate[] = [];
  for (const a of first) {
    for (const b of second) {
      if (a.switchTo !== undefined && a.switchTo === b.switchTo) continue;
      if (a.event !== undefined && a.event === b.event) continue;
      if (!keep(a, b)) continue;
      out.push({ choice: `${a.text}, ${b.text}`, pending: a.pending || b.pending });
    }
  }
  return out;
}

interface Mon {
  fainted: boolean;
  commanding: boolean;
  /** The engine asks this Pokémon (Revival Blessing) to pick a fainted ally. */
  reviving: boolean;
}

function readSide(request: JsonObject): Mon[] {
  const side = object(request.side, "request.side", SIDE_KEYS);
  const team = array(side.pokemon, "side.pokemon").map((raw, i) => {
    const mon = object(raw, `side.pokemon[${i}]`, POKEMON_KEYS);
    if (mon.commanding !== undefined && typeof mon.commanding !== "boolean") {
      throw new EnumerationError(`side.pokemon[${i}].commanding must be a boolean`);
    }
    return {
      reviving: mon.reviving === true,
      fainted: typeof mon.condition === "string" && mon.condition.endsWith(" fnt"),
      commanding: mon.commanding === true,
    };
  });
  // Commander (sim/abilities: a Pokémon commands its active ally): only an active Pokémon commands,
  // and an ally that is commanded cannot itself command. Anything else is not a request this
  // enumerator understands.
  if (team.some((m, i) => m.commanding && i >= ACTIVE_SLOTS)) {
    throw new EnumerationError("a commanding Pokémon outside the active slots");
  }
  if (team.slice(0, ACTIVE_SLOTS).filter((m) => m.commanding).length > 1) {
    throw new EnumerationError("more than one commanding Pokémon on the same side");
  }
  return team;
}

/** Bench slots (1-based, ascending) that can be switched in. */
function benchSlots(team: Mon[]): number[] {
  const out: number[] = [];
  team.forEach((mon, i) => {
    if (i >= ACTIVE_SLOTS && !mon.fainted) out.push(i + 1);
  });
  return out;
}

/** Ordered k-permutations of 1..n as digit strings, lexicographic. */
function permutations(n: number, k: number): string[] {
  const out: string[] = [];
  const walk = (prefix: number[]): void => {
    if (prefix.length === k) {
      out.push(prefix.join(""));
      return;
    }
    for (let i = 1; i <= n; i++) if (!prefix.includes(i)) walk([...prefix, i]);
  };
  walk([]);
  return out;
}

function moveSlot(raw: Json, mon: Mon | undefined, slot: number, bench: number[]): SlotOption[] {
  const active = object(raw, `active[${slot}]`, ACTIVE_KEYS);
  if (mon === undefined) throw new EnumerationError(`no side.pokemon for active slot ${slot + 1}`);
  if (mon.fainted || mon.commanding) return [PASS];

  // Where the engine hides the truth, legality is pending (ADR-006 rule 5).
  const movesPending = active.maybeDisabled === true || active.maybeLocked === true;
  const events = EVENTS.filter(([flag]) => {
    const value = active[flag];
    return value !== undefined && value !== false && value !== null;
  });
  const options: SlotOption[] = [];
  array(active.moves, `active[${slot}].moves`).forEach((rawMove, j) => {
    const move = object(rawMove, `active[${slot}].moves[${j}]`, MOVE_KEYS);
    if (move.disabled !== undefined && move.disabled !== false) return;
    const targets = targetsFor(move.target, slot);
    for (const target of targets.length === 0 ? [undefined] : targets) {
      const base = target === undefined ? `move ${j + 1}` : `move ${j + 1} ${target}`;
      options.push({ text: base, pending: movesPending });
      for (const [, event] of events) {
        options.push({
          text: `${base} ${event}`,
          pending: movesPending,
          event: event === "terastallize" ? "tera" : "mega",
        });
      }
    }
  });
  if (active.trapped !== true) {
    const switchPending = active.maybeTrapped === true;
    for (const b of bench)
      options.push({ text: `switch ${b}`, pending: switchPending, switchTo: b });
  }
  return options;
}

function previewCandidates(request: JsonObject, team: Mon[]): Candidate[] {
  const k = request.maxChosenTeamSize;
  if (typeof k !== "number" || !Number.isInteger(k) || k < 1 || k > team.length) {
    throw new EnumerationError(`unsupported maxChosenTeamSize ${JSON.stringify(k)}`);
  }
  // From 10 Pokémon the engine reads `team` input as comma-separated.
  if (team.length > 9) throw new EnumerationError(`unsupported team size ${team.length}`);
  return permutations(team.length, k).map((p) => ({ choice: `team ${p}`, pending: false }));
}

/**
 * A Revival Blessing request (`side.pokemon[i].reviving`, pinned
 * sim/side.ts `chooseSwitch`): the one flagged slot names a fainted Pokémon
 * of the side by position, active slots included. The reviving slot never
 * passes, whatever the bench: the engine refuses `pass` there (fork commit
 * 27c735b6, sim/side.ts `chooseSwitch`: Revival Blessing fails without a
 * fainted party member, so there is always one to choose); the pin before it
 * accepted a pass on a fully fainted bench, which later crashed `makeRequest`
 * (`Choices are done immediately after a request`). The other slot is not
 * flagged and passes. Each
 * switch request is made right after the action that flagged it, so exactly
 * one flagged slot, the reviving one, is expected: anything else fails
 * closed. The engine judges every candidate (a test and the corpus).
 */
function revivalCandidates(flags: boolean[], team: Mon[]): Candidate[] {
  const slot = flags.indexOf(true);
  if (
    flags.filter(Boolean).length !== 1 ||
    team.filter((m) => m.reviving).length !== 1 ||
    team[slot]?.reviving !== true
  ) {
    throw new EnumerationError("Revival Blessing outside one flagged reviving slot is not supported");
  }
  const options: SlotOption[] = [];
  team.forEach((m, i) => {
    if (m.fainted) options.push({ text: `switch ${i + 1}`, pending: false });
  });
  if (options.length === 0) {
    throw new EnumerationError("Revival Blessing request with no fainted Pokémon to revive");
  }
  const perSlot = flags.map((flag): SlotOption[] => (flag ? options : [PASS]));
  return joint(perSlot[0] as SlotOption[], perSlot[1] as SlotOption[]);
}

function forceSwitchCandidates(request: JsonObject, team: Mon[], waiting: readonly number[]): Candidate[] {
  const flags = array(request.forceSwitch, "forceSwitch");
  if (flags.length !== ACTIVE_SLOTS || flags.some((f) => typeof f !== "boolean")) {
    throw new EnumerationError("forceSwitch must hold one boolean per doubles slot");
  }
  if (team.some((m) => m.reviving)) return revivalCandidates(flags as boolean[], team);
  // The engine counts the player's own waiting switches as chosen (`clearChoice`), and as no free Pokémon (`canSwitch`).
  const bench = benchSlots(team).filter((slot) => !waiting.includes(slot));
  const forced = Math.min(flags.filter(Boolean).length, bench.length);
  const perSlot = flags.map((flag): SlotOption[] =>
    flag
      ? [...bench.map((b) => ({ text: `switch ${b}`, pending: false, switchTo: b })), PASS]
      : [PASS],
  );
  const switches = (o: SlotOption): number => (o.switchTo === undefined ? 0 : 1);
  return joint(
    perSlot[0] as SlotOption[],
    perSlot[1] as SlotOption[],
    (a, b) => switches(a) + switches(b) === forced,
  );
}

/**
 * Every engine-distinct joint choice for the player's own request, in
 * ADR-006 order. A pure function of the request and, at a forced switch, of
 * the player's own waiting switches (`waiting_switches`): it proposes, the
 * engine judges (`legalChoiceSet`). Throws `EnumerationError` on any request
 * field it does not understand rather than guessing. Doubles only.
 */
export function enumerateCandidates(decoded: DecodedRequest): CandidateSet {
  const request = object(decoded.request, "request", REQUEST_KEYS);
  const team = readSide(request);
  const { phase } = decoded;
  if (phase === "wait") return { phase, candidates: [] };
  if (phase === "preview") return { phase, candidates: previewCandidates(request, team) };
  if (team.some((m) => m.reviving) && phase !== "forceSwitch") {
    throw new EnumerationError("a reviving Pokémon outside a forced switch request");
  }
  if (phase === "forceSwitch") return { phase, candidates: forceSwitchCandidates(request, team, decoded.waiting_switches ?? []) };

  const active = array(request.active, "active");
  if (active.length !== ACTIVE_SLOTS) {
    throw new EnumerationError(`expected ${ACTIVE_SLOTS} active slots, got ${active.length}`);
  }
  const bench = benchSlots(team);
  const [first, second] = active.map((raw, slot) => moveSlot(raw, team[slot], slot, bench));
  return { phase, candidates: joint(first as SlotOption[], second as SlotOption[]) };
}
