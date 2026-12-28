// Which effects of the pinned engine matter to a trapping scenario (`trapping-check.ts`), read from the engine's own data, and the rule
// that lets a rebuild of opponent sheet blocks leave out the scenarios that can only say "nothing".
//
// The engine raises its trapping flags in events, and an effect takes part in an event by having a handler with the event's name. So a
// scenario can show a flag only when an effect with a trap handler is in play. What is in play at its start is known (the abilities, items
// and species' abilities of both sides, the format's rules); more comes only from an effect whose code starts something or exchanges an
// ability, an item or a forme. An effect is LISTED when it has a trap handler or sets a flag itself, when it starts a condition that is so,
// or one its code does not name literally, and when its code exchanges an ability or an item, changes a forme or transforms. The reading
// looks at every function of an effect, whether a scenario could reach it or not. Removing a condition or changing a type is no reason: neither
// can raise a flag. The table is written to `fixtures/showdown/<format>/trap-effects.json` by `scripts/export-trap-effects.ts`, names the
// engine's commit, and a test holds it equal to a fresh reading. A process uses it only when its own engine reads the same; otherwise every
// scenario is played.
//
// The rule is off unless a caller asks for it (`SheetSetup.leave_out`), and it never decides alone: the first scenario of each candidate
// on an engine is played, and so are the ones of a share of the blocks, picked by the block's own hash. One that shows a flag throws.
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { type Engine, EngineError } from "./engine.ts";
import { jcs, type Json } from "./canonical-json.ts";
import { sha256Hex } from "./rules.ts";

export interface TrapEffects {
  schema_version: 1;
  showdown_commit: string;
  format_id: string;
  /** How many effects of each kind the engine's mod has: all of them were read. */
  read: { abilities: number; items: number; moves: number; conditions: number };
  /** The listed effects by id, sorted. */
  abilities: string[];
  items: string[];
  moves: string[];
  /** Weathers and terrains with a trap handler, and rules of the format with one. With any of them in a table nothing is left out. */
  fields: string[];
  rules: string[];
}

/** A scenario that was to be left out showed a trapping flag: the reading of the engine's data is wrong. No value is quoted. */
export class TrapEffectsError extends Error {
  override name = "TrapEffectsError";
}

type Effect = Record<string, unknown> & { id: string };
interface Table {
  all(): Effect[];
}
interface RawDex {
  abilities: Table;
  items: Table;
  moves: Table;
  conditions: { get(id: string): Effect };
  data: { Conditions: Record<string, unknown> };
}

const HANDLER = /^on.*trap/i;
/** Code that sets a flag itself. */
const SETS_FLAG = /\btryTrap\b|\b(?:maybeTrapped|trapped)\s*=(?!=)/;
/** Code that exchanges an ability or an item, changes a forme or copies a Pokemon. */
const EXCHANGES = /\b(?:setAbility|clearAbility|setItem|takeItem|skillSwap|transformInto|formeChange|setSpecies|copyVolatileFrom)\b/;
/** Code that starts a condition, with its arguments; `addSlotCondition` names the condition second. */
const STARTS = /\b(addVolatile|addSideCondition|addSlotCondition|addPseudoWeather|setWeather|setTerrain)\s*\(([^)]*)/g;
const LITERAL = /^\s*(["'`])([a-z0-9 ]+)\1\s*$/i;

/** Every function and every text in an effect, the ones of its nested objects included. */
function contents(value: unknown): { code: string[]; texts: string[]; handler: boolean } {
  const found = { code: [] as string[], texts: [] as string[], handler: false };
  const visit = (at: unknown): void => {
    if (typeof at === "function") found.code.push(String(at));
    else if (typeof at === "string") found.texts.push(at);
    else if (typeof at === "object" && at !== null) {
      for (const [key, inner] of Object.entries(at)) {
        if (HANDLER.test(key)) found.handler = true;
        visit(inner);
      }
    }
  };
  visit(value);
  return found;
}

/** Whether an effect has a trap handler or sets a flag itself. */
function traps(effect: object): boolean {
  const { code, handler } = contents(effect);
  return handler || code.some((text) => SETS_FLAG.test(text));
}

/** What an effect's code can start: whether a condition that traps is among it, or one that is not named literally. */
function startsTrap(effect: object, condition: (id: string) => object): boolean {
  const { code, texts } = contents(effect);
  const named = (id: string): boolean => traps(condition(id));
  return (
    code.some((text) =>
      [...text.matchAll(STARTS)].some(([, call, args]) => {
        const id = LITERAL.exec((args as string).split(",")[call === "addSlotCondition" ? 1 : 0] ?? "")?.[2];
        return id === undefined || named(id);
      }),
    ) || texts.some((text) => /^[a-z0-9]+$/.test(text) && named(text))
  );
}

/** The table of `formatId`'s mod and rules in this engine. */
export function readTrapEffects(engine: Engine, formatId: string): TrapEffects {
  const { formats } = engine.sim.Dex;
  const format = formats.get(formatId);
  if (!format.exists) throw new EngineError(`unknown format ${formatId}`);
  const dex = engine.sim.Dex.mod(format.mod) as unknown as RawDex;
  const [abilities, items, moves] = [dex.abilities.all(), dex.items.all(), dex.moves.all()];
  const conditions = Object.keys(dex.data.Conditions).map((id) => dex.conditions.get(id));
  const listed = (effect: Effect): boolean => traps(effect) || contents(effect).code.some((text) => EXCHANGES.test(text)) || startsTrap(effect, (id) => dex.conditions.get(id));
  const ids = (effects: readonly Effect[], keep: (effect: Effect) => boolean): string[] => effects.filter(keep).map(({ id }) => id).sort();
  return {
    schema_version: 1,
    showdown_commit: engine.commit,
    format_id: formatId,
    read: { abilities: abilities.length, items: items.length, moves: moves.length, conditions: conditions.length },
    abilities: ids(abilities, listed),
    items: ids(items, listed),
    // A scenario uses no move, so what a move exchanges is no matter; a condition of its own that traps is kept out all the same.
    moves: ids(moves, (move) => traps(move) || startsTrap(move, (id) => dex.conditions.get(id))),
    fields: [...ids(conditions, (c) => (c.effectType === "Weather" || c.effectType === "Terrain") && traps(c)), ...ids(moves, (m) => (m.weather !== undefined || m.terrain !== undefined) && traps(m))],
    rules: [...formats.getRuleTable(format).keys()].filter((rule) => !"+*-!".includes(rule.charAt(0)) && traps(formats.get(rule))).sort(),
  };
}

const SHOWDOWN_FIXTURES = fileURLToPath(new URL("../../../fixtures/showdown", import.meta.url));
export const trapEffectsPath = (formatId: string, root: string = SHOWDOWN_FIXTURES): string => join(root, formatId, "trap-effects.json");

/** What a process's sheet blocks left out so far: scenarios not played, and those the rule named that were played all the same. */
export interface ScenarioCounts {
  skipped: number;
  replayed: number;
}

/** The share of the blocks whose left-out scenarios are played after all. */
export const REPLAYED_PPM = 20_000;
/** The seed of that choice. */
const REPLAY_SEED = "trap-scenario-replay/1";
/** Whether a block with this hash is one of them: a pure function of the hash, so of what was played. */
export const replayedBlock = (blockHash: string, ppm: number = REPLAYED_PPM): boolean => Number.parseInt(sha256Hex(`${REPLAY_SEED}|${blockHash}`).slice(0, 12), 16) % 1_000_000 < ppm;
export const blockHash = (block: object): string => sha256Hex(jcs(block as Json));

/** The rule for one process and format: which candidates' scenarios may be left out, what was confirmed and what was counted. */
export interface LeaveOut {
  /** Whether nothing named takes part in trapping or can change what does; an effect the table does not know does. */
  readonly clear: (kind: "abilities" | "items" | "moves", id: string) => boolean;
  /** The candidates whose scenario has been played on this engine. */
  readonly confirmed: Set<string>;
  readonly counts: ScenarioCounts;
  readonly ppm: number;
}

/**
 * The rule for `formatId` on this engine, or undefined (every scenario is played) when there is no committed table, the engine reads
 * another one than the committed, or a weather, terrain or rule of the format takes part.
 */
export function leaveOutOf(engine: Engine, formatId: string, options: { root?: string; ppm?: number } = {}): LeaveOut | undefined {
  const path = trapEffectsPath(formatId, options.root);
  if (!existsSync(path)) return undefined;
  const table = readTrapEffects(engine, formatId);
  if (jcs(JSON.parse(readFileSync(path, "utf8")) as Json) !== jcs(table as unknown as Json) || table.fields.length + table.rules.length > 0) return undefined;
  const dex = engine.sim.Dex.mod(engine.sim.Dex.formats.get(formatId).mod);
  const known = { abilities: new Set(table.abilities), items: new Set(table.items), moves: new Set(table.moves) };
  return {
    clear: (kind, id) => !known[kind].has(id) && dex[kind].get(id).exists,
    confirmed: new Set(),
    counts: { skipped: 0, replayed: 0 },
    ppm: options.ppm ?? REPLAYED_PPM,
  };
}
