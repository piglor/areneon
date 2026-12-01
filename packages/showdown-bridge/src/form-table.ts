// What a Pokemon can turn into during a battle, read from the pinned engine's own data (ADR-031 erratum E31-1): the Mega forme a
// held stone makes (the item's `megaStone` map), the abilities whose handlers change the holder's forme in battle (an ability whose
// handler source calls the engine's forme-change method), each species's battle-only formes (`battleOnly`) and the abilities of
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
  battle_formes: Record<string, string[]>;
  abilities: Record<string, string[]>;
  reached: Record<string, string[]>;
}

interface RawSpecies {
  id: string;
  name: string;
  requiredItems?: string[];
  isMega?: boolean;
  battleOnly?: string | string[];
  abilities: Record<string, string>;
}
interface RawDex {
  items: { all(): ({ id: string; megaStone?: Record<string, string> } & Record<string, unknown>)[]; get(name: string): unknown };
  abilities: { all(): ({ id: string } & Record<string, unknown>)[]; get(name: string): unknown };
  moves: { all(): ({ id: string } & Record<string, unknown>)[] };
  species: { all(): RawSpecies[]; get(name: string): RawSpecies };
}
interface RawSim {
  Dex: { formats: { get(id: string): { exists: boolean; mod: string } }; mod(name: string): RawDex };
}

const toId = (name: string): string => name.toLowerCase().replace(/[^a-z0-9]/g, "");
const cmp = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0);
/** The engine's forme-change methods: a handler whose source calls one changes the forme. */
const CHANGES_FORME = /\b(?:formeChange|setSpecies)\s*\(/;
/** The calls whose first argument is a literal that names what the handler sets: an ability, an item or a species. */
const LITERAL_CALL = /\b(setAbility|setItem|formeChange|setSpecies)\s*\(\s*(['"`])([^'"`]+)\2/g;
const PATTERN_ID = /^[a-z0-9]+$/;
/** Every handler of an effect, those of its `condition` included (Zen Mode's change is in a condition's `onStart`). */
function handlers(entry: Record<string, unknown>): string[] {
  const out: string[] = [];
  for (const [key, value] of Object.entries(entry)) {
    if (typeof value === "function") out.push(value.toString());
    else if (key === "condition" && typeof value === "object" && value !== null) out.push(...handlers(value as Record<string, unknown>));
  }
  return out;
}
const changesForme = (entry: Record<string, unknown>): boolean => handlers(entry).some((source) => CHANGES_FORME.test(source));
const sortedUnique = (ids: Iterable<string>): string[] => [...new Set(ids)].sort(cmp);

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
  for (const item of dex.items.all()) {
    if (item.megaStone === undefined && itemFormes[item.id] === undefined && changesForme(item)) throw new FormTableError(`item ${item.id} changes a forme and no forme requires it: it needs a rule of its own`);
  }
  const changers = sortedUnique(dex.abilities.all().filter(changesForme).map((a) => a.id));
  const battleFormes = new Map<string, string[]>();
  for (const forme of species) {
    if (forme.battleOnly === undefined || forme.isMega === true) continue;
    for (const base of Array.isArray(forme.battleOnly) ? forme.battleOnly : [forme.battleOnly]) battleFormes.set(toId(base), [...(battleFormes.get(toId(base)) ?? []), forme.id]);
  }
  // What a move, an ability or an item sets by a literal: its target entity (an ability, an item, a species; Simple Beam, Relic Song).
  const reached: Record<string, string[]> = {};
  const exists = (kind: "abilities" | "items" | "species", name: string): boolean => (dex[kind].get(name) as { exists?: boolean }).exists === true;
  for (const [prefix, entries] of [["move", dex.moves.all()], ["ability", dex.abilities.all()], ["item", dex.items.all()]] as const) {
    for (const entry of entries) {
      const targets = new Set<string>();
      for (const source of handlers(entry)) {
        for (const [, call, , literal] of source.matchAll(LITERAL_CALL)) {
          const id = toId(literal as string);
          const kind = call === "setAbility" ? "abilities" : call === "setItem" ? "items" : "species";
          if (!exists(kind, literal as string)) throw new FormTableError(`${prefix} ${entry.id} sets ${literal} by a literal that is no ${kind === "abilities" ? "ability" : kind === "items" ? "item" : "species"}`);
          targets.add(`${kind === "abilities" ? "ability" : kind === "items" ? "item" : "species"}:${id}`);
        }
      }
      targets.delete(`${prefix}:${entry.id}`);
      if (targets.size > 0) reached[`${prefix}:${entry.id}`] = [...targets].sort(cmp);
    }
  }
  const named = new Set<string>([...Object.values(reached).flat().filter((t) => t.startsWith("species:")).map((t) => t.slice("species:".length)),...Object.values(itemFormes).flatMap((m) => Object.values(m)), ...[...battleFormes.values()].flat()]);
  const abilities: Record<string, string[]> = {};
  for (const id of [...named].sort(cmp)) abilities[id] = sortedUnique(Object.values(dex.species.get(id).abilities).map(toId));
  return {
    schema_version: 1,
    showdown_commit: engine.commit,
    format_id: formatId,
    item_formes: Object.fromEntries(Object.entries(itemFormes).sort(([a], [b]) => cmp(a, b)).map(([item, formes]) => [item, Object.fromEntries(Object.entries(formes).sort(([a], [b]) => cmp(a, b)))])),
    changers,
    battle_formes: Object.fromEntries([...battleFormes].sort(([a], [b]) => cmp(a, b)).map(([base, formes]) => [base, sortedUnique(formes)])),
    abilities,
    reached: Object.fromEntries(Object.entries(reached).sort(([a], [b]) => cmp(a, b))),
  };
}

const KEYS = ["abilities", "battle_formes", "changers", "format_id", "item_formes", "reached", "schema_version", "showdown_commit"];
const ENTITY = /^(species|ability|item|move):[a-z0-9]+$/;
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

/** Read the golden file for a pin and a format: the exact key set, every key and value of its pattern, lists sorted and unique. */
export function readFormTable(value: unknown, expected: { showdown_commit: string; format_id: string }): FormTable {
  if (!isObject(value)) return bad("not an object");
  if (Object.keys(value).sort(cmp).join() !== KEYS.join()) bad("unexpected key set");
  if (value.schema_version !== 1) bad("unsupported schema_version");
  if (value.showdown_commit !== expected.showdown_commit) bad("the table is for another pinned engine");
  if (value.format_id !== expected.format_id) bad("the table is for another format");
  const mapOf = (field: string, make: (entry: unknown, key: string) => unknown): Record<string, never> => {
    const map = value[field];
    if (!isObject(map)) return bad(`${field}: not an object`);
    for (const [key, entry] of Object.entries(map)) make(entry, key);
    return map as Record<string, never>;
  };
  const id = (v: unknown, what: string): void => {
    if (typeof v !== "string" || !PATTERN_ID.test(v)) bad(`${what}: not an id`);
  };
  mapOf("item_formes", (entry, item) => {
    id(item, "item_formes");
    if (!isObject(entry)) bad("item_formes: not an object");
    for (const [base, forme] of Object.entries(entry as Record<string, unknown>)) {
      id(base, "item_formes");
      id(forme, "item_formes");
    }
  });
  idList(value.changers, "changers", PATTERN_ID, "a list of ids");
  mapOf("battle_formes", (entry, base) => {
    id(base, "battle_formes");
    idList(entry, "battle_formes", PATTERN_ID, "a list of ids");
  });
  mapOf("abilities", (entry, species) => {
    id(species, "abilities");
    idList(entry, "abilities", PATTERN_ID, "a list of ids");
  });
  mapOf("reached", (entry, key) => {
    if (!ENTITY.test(key)) bad("reached: not an entity id");
    idList(entry, "reached", ENTITY, "a list of entity ids");
  });
  return value as unknown as FormTable;
}
