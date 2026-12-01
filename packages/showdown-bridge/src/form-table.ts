// What a Pokemon can turn into during a battle, read from the pinned engine's own data (ADR-031 erratum E31-1): the Mega forme a
// held stone makes (the item's `megaStone` map), the abilities whose handlers change the holder's forme in battle (an ability whose
// handler source calls the engine's forme-change method), each species's battle-only formes (`battleOnly`) and the abilities of
// every forme named. No item, ability or species name is written here. An item (that is no Mega stone) whose handlers change the
// forme would need its own rule, so the export refuses such an engine instead of leaving the entity out. The structure is the
// differential core's `FormTable`; the composition root joins the two (the bridge does not import the core).
import { jcs, type Json } from "./canonical-json.ts";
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
  items: { all(): ({ id: string; megaStone?: Record<string, string> } & Record<string, unknown>)[] };
  abilities: { all(): ({ id: string } & Record<string, unknown>)[] };
  species: { all(): RawSpecies[]; get(name: string): RawSpecies };
}
interface RawSim {
  Dex: { formats: { get(id: string): { exists: boolean; mod: string } }; mod(name: string): RawDex };
}

const toId = (name: string): string => name.toLowerCase().replace(/[^a-z0-9]/g, "");
const cmp = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0);
/** The engine's forme-change methods: a handler whose source calls one changes the forme. */
const CHANGES_FORME = /\b(?:formeChange|setSpecies)\(/;
const changesForme = (entry: Record<string, unknown>): boolean => Object.values(entry).some((v) => typeof v === "function" && CHANGES_FORME.test(v.toString()));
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
  const named = new Set<string>([...Object.values(itemFormes).flatMap((m) => Object.values(m)), ...[...battleFormes.values()].flat()]);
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
  };
}

/** SHA-256 of the table's JCS bytes is the caller's to take: this is its canonical text. */
export const formTableText = (table: FormTable): string => jcs(table as unknown as Json);
