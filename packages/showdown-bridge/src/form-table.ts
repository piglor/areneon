// What a Pokemon can turn into during a battle, read from the pinned engine's own data (ADR-031 erratum E31-1): the Mega forme a
// held stone makes (the item's `megaStone` map), the abilities whose handlers change the holder's forme in battle (an ability whose
// handler source calls the engine's forme-change method, and the moves that do the same), each species's battle-only formes (`battleOnly`, those whose required ability or move changes formes) and the abilities of
// every forme named. No item, ability or species name is written here. An item (that is no Mega stone) whose handlers change the
// forme would need its own rule, so the export refuses such an engine instead of leaving the entity out. The structure is the
// differential core's `FormTable`; the composition root joins the two (the bridge does not import the core).
import { type Engine, EngineError } from "./engine.ts";

export class FormTableError extends Error {
  override name = "FormTableError";
}

export const FORM_TABLE_FILE = "form-table.json";

export interface FormTable {
  schema_version: 1;
  showdown_commit: string;
  format_id: string;
  item_formes: Record<string, Record<string, string>>;
  changers: string[];
  move_changers: string[];
  battle_formes: Record<string, string[]>;
  abilities: Record<string, string[]>;
  reached: Record<string, string[]>;
  unbounded: string[];
}

interface RawSpecies {
  id: string;
  name: string;
  requiredItems?: string[];
  isMega?: boolean;
  battleOnly?: string | string[];
  requiredAbility?: string;
  requiredMove?: string;
  abilities: Record<string, string>;
}
type RawEntry = { id: string; megaStone?: Record<string, string> } & Record<string, unknown>;
interface RawDex {
  items: { all(): RawEntry[]; get(name: string): unknown };
  abilities: { all(): RawEntry[]; get(name: string): unknown };
  moves: { all(): RawEntry[] };
  species: { all(): RawSpecies[]; get(name: string): RawSpecies };
}
interface RawSim {
  Dex: { formats: { get(id: string): { exists: boolean; mod: string } }; mod(name: string): RawDex };
}

const toId = (name: string): string => name.toLowerCase().replace(/[^a-z0-9]/g, "");
const cmp = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0);
const PATTERN_ID = /^[a-z0-9]+$/;
const sortedUnique = (ids: Iterable<string>): string[] => [...new Set(ids)].sort(cmp);

/** Every handler of an effect, those of its nested objects included (a `condition`, `self`, `secondary`, `secondaries[]`, `fling`: Zen Mode's change is in a condition's `onStart`). */
function handlers(entry: Record<string, unknown>, depth = 0): string[] {
  const out: string[] = [];
  if (depth > 6) return out;
  for (const value of Object.values(entry)) {
    if (typeof value === "function") {
      out.push(value.toString());
    } else if (Array.isArray(value)) {
      for (const inner of value) if (typeof inner === "object" && inner !== null) out.push(...handlers(inner as Record<string, unknown>, depth + 1));
    } else if (typeof value === "object" && value !== null) {
      out.push(...handlers(value as Record<string, unknown>, depth + 1));
    }
  }
  return out;
}

/** The engine calls that set an ability, an item, a forme or a move: the first argument says what (a literal, or an expression). */
const CALL = /\b(setAbility|setItem|formeChange|setSpecies|transformInto|useMove|useMoveInner|runMove)\s*\(\s*([^,()]*)/g;
const LITERAL = /^(['"`])([^'"`]*)\1$/;

/**
 * Effects whose handlers call one of the engine's set-or-use methods with a value that is no literal, and what bounds what they
 * reach (a documented classification: the export throws on any such effect not listed, and on a listed one that no longer is, so a
 * new pin cannot leave one out). `team`: the value comes from a Pokemon already in the battle (an ability or item it holds, a move it
 * has or used), so every entity reached is one of the two starting teams' own. `unbounded`: it can reach an entity no team names
 * (Metronome's random move of the whole move list), so a game that holds it always routes to Showdown (a routing entity no ledger
 * admits).
 */
const COPIES = "copies or swaps an ability or item between Pokemon in the battle: a starting team's own entity";
const MOVES = "uses a move a Pokemon in the battle has or used: a starting team's own entity";
const CLASSIFIED: Record<string, { reach: "team" | "unbounded"; why: string }> = Object.fromEntries([
  ...["move:doodle", "move:bestow", "move:covet", "move:entrainment", "move:gmaxreplenish", "move:recycle", "move:roleplay", "move:switcheroo", "move:thief", "move:trick", "ability:harvest", "ability:magician", "ability:pickpocket", "ability:pickup", "ability:powerofalchemy", "ability:receiver", "ability:symbiosis", "ability:trace", "item:stickybarb"].map((id) => [id, { reach: "team", why: COPIES }]),
  ...["move:copycat", "move:magiccoat", "move:mefirst", "move:mirrormove", "move:snatch", "move:sleeptalk", "move:assist", "ability:magicbounce", "ability:rebound"].map((id) => [id, { reach: "team", why: MOVES }]),
  ...["move:transform", "ability:imposter"].map((id) => [id, { reach: "team", why: "copies another Pokemon's forme and moves: the entities of a Pokemon in the battle" }]),
  ["move:metronome", { reach: "unbounded", why: "uses a random move of the whole move list" }],
  ["move:naturepower", { reach: "unbounded", why: "uses a move chosen from the terrain by a table in its handler, not a bounded literal" }],
]);

/** The form table of `formatId`'s mod. */
export function exportFormTable(engine: Engine, formatId: string): FormTable {
  const sim = engine.sim as unknown as RawSim;
  const format = sim.Dex.formats.get(formatId);
  if (!format.exists) throw new EngineError(`unknown format ${formatId}`);
  const dex = sim.Dex.mod(format.mod);
  const itemFormes: Record<string, Record<string, string>> = {};
  const give = (item: string, base: string, forme: string): void => {
    (itemFormes[item] ??= {})[base] = forme;
  };
  for (const item of dex.items.all()) for (const [from, to] of Object.entries(item.megaStone ?? {})) give(item.id, toId(from), toId(to));
  // A battle-only forme that requires an item is what the item makes of the species it is the forme of (Primal orbs, masks, crowns).
  const species = dex.species.all();
  for (const forme of species) {
    if (forme.battleOnly === undefined || forme.isMega === true) continue;
    for (const required of forme.requiredItems ?? []) for (const base of Array.isArray(forme.battleOnly) ? forme.battleOnly : [forme.battleOnly]) give(toId(required), toId(base), forme.id);
  }
  const exists = (kind: "abilities" | "items" | "species", name: string): boolean => (dex[kind].get(name) as { exists?: boolean }).exists === true;
  const reached: Record<string, string[]> = {};
  const changers: string[] = [];
  const moveChangers: string[] = [];
  const seenClassified = new Set<string>();
  for (const [prefix, entries] of [["move", dex.moves.all()], ["ability", dex.abilities.all()], ["item", dex.items.all()]] as const) {
    for (const entry of entries) {
      const key = `${prefix}:${entry.id}`;
      const targets = new Set<string>();
      let changesForme = false;
      let unresolved = false;
      for (const source of handlers(entry)) {
        for (const [, call, raw] of source.matchAll(CALL)) {
          const arg = (raw as string).trim();
          const literal = LITERAL.exec(arg);
          if (call === "formeChange" || call === "setSpecies") {
            changesForme = true;
            if (literal?.[2]) {
              if (!exists("species", literal[2])) throw new FormTableError(`${key} changes forme to ${literal[2]}, which is no species`);
              targets.add(`species:${toId(literal[2])}`);
            }
          } else if (literal !== null) {
            if (literal[2] === "") continue;
            const kind = call === "setAbility" ? "abilities" : call === "setItem" ? "items" : null;
            if (kind === null) targets.add(`move:${toId(literal[2] as string)}`);
            else if (!exists(kind, literal[2] as string)) throw new FormTableError(`${key} sets ${literal[2]}, which is no ${kind === "abilities" ? "ability" : "item"}`);
            else targets.add(`${kind === "abilities" ? "ability" : "item"}:${toId(literal[2] as string)}`);
          } else unresolved = true;
        }
      }
      if (changesForme) {
        if (prefix === "ability") changers.push(entry.id);
        else if (prefix === "move") moveChangers.push(entry.id);
        else if (itemFormes[entry.id] === undefined) throw new FormTableError(`item ${entry.id} changes a forme and no forme requires it: it needs a rule of its own`);
      }
      if (unresolved) {
        if (CLASSIFIED[key] === undefined) throw new FormTableError(`${key} sets or uses something by a value that is no literal and is not classified: it needs a rule of its own`);
        seenClassified.add(key);
      }
      targets.delete(key);
      if (targets.size > 0) reached[key] = [...targets].sort(cmp);
    }
  }
  for (const key of Object.keys(CLASSIFIED)) if (!seenClassified.has(key)) throw new FormTableError(`${key} is classified but no longer sets or uses anything by a non-literal value: drop it`);
  const battleFormes = new Map<string, string[]>();
  for (const forme of species) {
    if (forme.battleOnly === undefined || forme.isMega === true) continue;
    // A battle forme the engine ties to an ability or a move is reached only if that ability's or move's handlers change formes in this
    // engine (gen 9's Battle Bond boosts and never makes Greninja-Ash): a forme nothing can enter is no reach.
    if (forme.requiredAbility !== undefined && !changers.includes(toId(forme.requiredAbility))) continue;
    if (forme.requiredMove !== undefined && !moveChangers.includes(toId(forme.requiredMove))) continue;
    for (const base of Array.isArray(forme.battleOnly) ? forme.battleOnly : [forme.battleOnly]) battleFormes.set(toId(base), [...(battleFormes.get(toId(base)) ?? []), forme.id]);
  }
  const named = new Set<string>([...Object.values(reached).flat().filter((t) => t.startsWith("species:")).map((t) => t.slice("species:".length)), ...Object.values(itemFormes).flatMap((m) => Object.values(m)), ...[...battleFormes.values()].flat()]);
  const abilities: Record<string, string[]> = {};
  for (const id of [...named].sort(cmp)) abilities[id] = sortedUnique(Object.values(dex.species.get(id).abilities).map(toId));
  return {
    schema_version: 1,
    showdown_commit: engine.commit,
    format_id: formatId,
    item_formes: Object.fromEntries(Object.entries(itemFormes).sort(([a], [b]) => cmp(a, b)).map(([item, formes]) => [item, Object.fromEntries(Object.entries(formes).sort(([a], [b]) => cmp(a, b)))])),
    changers: sortedUnique(changers),
    move_changers: sortedUnique(moveChangers),
    battle_formes: Object.fromEntries([...battleFormes].sort(([a], [b]) => cmp(a, b)).map(([base, formes]) => [base, sortedUnique(formes)])),
    abilities,
    reached: Object.fromEntries(Object.entries(reached).sort(([a], [b]) => cmp(a, b))),
    unbounded: Object.entries(CLASSIFIED).filter(([, c]) => c.reach === "unbounded").map(([id]) => id).sort(cmp),
  };
}

const KEYS = ["abilities", "battle_formes", "changers", "format_id", "item_formes", "move_changers", "reached", "schema_version", "showdown_commit", "unbounded"];
const SOURCE_ENTITY = /^(move|ability|item):[a-z0-9]+$/;
const TARGET_ENTITY = /^(species|ability|item|move):[a-z0-9]+$/;
const bad = (message: string): never => {
  throw new FormTableError(message);
};
const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
function idList(value: unknown, what: string, pattern: RegExp, wording: string): string[] {
  if (!Array.isArray(value) || value.some((v) => typeof v !== "string" || !pattern.test(v))) bad(`${what}: not ${wording}`);
  const list = value as string[];
  if (list.some((v, i) => i > 0 && cmp(list[i - 1] as string, v) >= 0)) bad(`${what}: not sorted and unique`);
  return list;
}
function deepFreeze<T>(value: T): T {
  if (typeof value === "object" && value !== null) for (const inner of Object.values(value)) deepFreeze(inner);
  return Object.freeze(value);
}

/** Read the golden file for a pin and a format: the exact key set, every key and value of its pattern, keys and lists sorted, every species it names with abilities; a frozen copy. */
export function readFormTable(value: unknown, expected: { showdown_commit: string; format_id: string }): FormTable {
  if (!isObject(value)) return bad("not an object");
  if (Object.keys(value).sort(cmp).join() !== KEYS.join()) bad("unexpected key set");
  if (value.schema_version !== 1) bad("unsupported schema_version");
  if (value.showdown_commit !== expected.showdown_commit) bad("the table is for another pinned engine");
  if (value.format_id !== expected.format_id) bad("the table is for another format");
  const mapOf = (field: string, make: (entry: unknown, key: string) => void): Record<string, unknown> => {
    const map = value[field];
    if (!isObject(map)) return bad(`${field}: not an object`);
    const keys = Object.keys(map);
    if (keys.some((k, i) => i > 0 && cmp(keys[i - 1] as string, k) >= 0)) bad(`${field}: keys not sorted and unique`);
    for (const key of keys) make(map[key], key);
    return map;
  };
  const id = (v: unknown, what: string): void => {
    if (typeof v !== "string" || !PATTERN_ID.test(v)) bad(`${what}: not an id`);
  };
  const named = new Set<string>();
  mapOf("item_formes", (entry, item) => {
    id(item, "item_formes");
    if (!isObject(entry)) bad("item_formes: not an object");
    const formes = entry as Record<string, unknown>;
    const bases = Object.keys(formes);
    if (bases.some((k, i) => i > 0 && cmp(bases[i - 1] as string, k) >= 0)) bad("item_formes: keys not sorted and unique");
    for (const base of bases) {
      id(base, "item_formes");
      id(formes[base], "item_formes");
      named.add(formes[base] as string);
    }
  });
  idList(value.changers, "changers", PATTERN_ID, "a list of ids");
  idList(value.move_changers, "move_changers", PATTERN_ID, "a list of ids");
  idList(value.unbounded, "unbounded", SOURCE_ENTITY, "a list of entity ids");
  mapOf("battle_formes", (entry, base) => {
    id(base, "battle_formes");
    for (const forme of idList(entry, "battle_formes", PATTERN_ID, "a list of ids")) named.add(forme);
  });
  const abilities = mapOf("abilities", (entry, species) => {
    id(species, "abilities");
    idList(entry, "abilities", PATTERN_ID, "a list of ids");
  });
  mapOf("reached", (entry, key) => {
    if (!SOURCE_ENTITY.test(key)) bad("reached: not an entity id of a move, ability or item");
    for (const target of idList(entry, "reached", TARGET_ENTITY, "a list of entity ids")) if (target.startsWith("species:")) named.add(target.slice("species:".length));
  });
  for (const species of named) if (!Object.hasOwn(abilities, species) || (abilities[species] as string[]).length === 0) bad(`abilities: ${species} is named by the table and has no abilities`);
  return deepFreeze(structuredClone(value)) as unknown as FormTable;
}
