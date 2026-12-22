// The cosmetic formes of the format's species that the engine-data table has no row for, read from the pinned engine: for every
// species of the table, the formes its `cosmeticFormes` list names (Florges-Blue, Furfrou-Dandy, Alcremie-Salted-Cream). The engine
// lists them apart from `dex.species.all()`, prints them under their own name, and gives them the base species' stats, types and
// abilities (only the formes the engine does not mark nonstandard, as the engine-data table keeps them); a forme that differs in any of those is no cosmetic forme and the export refuses the engine. No species name is written
// here. The table is written to `fixtures/showdown/<format>/cosmetic-forms.json` by `scripts/export-cosmetic-forms.ts`; the readers
// load it through `@areneon/public-state`, and a test holds the committed file equal to a fresh export.
import { createHash } from "node:crypto";
import { type CosmeticForms, CosmeticFormsError, readCosmeticForms } from "@areneon/public-state";
import { jcs, type Json } from "./canonical-json.ts";
import { type Engine, EngineError } from "./engine.ts";
import { type EngineData, engineDataHash } from "./engine-data.ts";

interface RawSpecies {
  id: string;
  name: string;
  exists: boolean;
  isNonstandard: string | null;
  baseSpecies: string;
  cosmeticFormes?: string[];
  baseStats: Record<string, number>;
  types: string[];
  abilities: Record<string, string>;
}
interface RawSim {
  Dex: { formats: { get(id: string): { exists: boolean; mod: string } }; mod(name: string): { species: { get(name: string): RawSpecies } } };
}

const same = (a: unknown, b: unknown): boolean => JSON.stringify(a) === JSON.stringify(b);

/** The cosmetic-forms table of `formatId`'s mod in the pinned engine, for the species of `table` (the format's engine-data table). */
export function exportCosmeticForms(engine: Engine, formatId: string, table: EngineData): CosmeticForms {
  const sim = engine.sim as unknown as RawSim;
  const format = sim.Dex.formats.get(formatId);
  if (!format.exists) throw new EngineError(`unknown format ${formatId}`);
  const dex = sim.Dex.mod(format.mod);
  const known = new Set(table.species.map((s) => s.id));
  const forms: Record<string, string> = {};
  for (const row of [...table.species].sort((a, b) => (a.id < b.id ? -1 : 1))) {
    const parent = dex.species.get(row.id);
    for (const name of parent.cosmeticFormes ?? []) {
      const forme = dex.species.get(name);
      if (!forme.exists || forme.name !== name) throw new CosmeticFormsError("the engine lists a cosmetic forme that does not exist");
      if (known.has(forme.id) || forme.isNonstandard !== null) continue; // a row of the table already, or a forme the format does not allow (the table's own test)
      if (forme.baseSpecies !== parent.baseSpecies || !same(forme.baseStats, parent.baseStats) || !same(forme.types, parent.types) || !same(forme.abilities, parent.abilities)) {
        throw new CosmeticFormsError("a cosmetic forme differs from its species in base species, base stats, types or abilities");
      }
      forms[forme.id] = row.id;
    }
  }
  const sorted = Object.fromEntries(Object.entries(forms).sort(([a], [b]) => (a < b ? -1 : 1)));
  return readCosmeticForms({ schema_version: 1, showdown_commit: engine.commit, format_id: formatId, engine_data_hash: engineDataHash(table), forms: sorted });
}

/** SHA-256 of the table's JCS bytes. */
export function cosmeticFormsHash(table: CosmeticForms): string {
  return createHash("sha256").update(jcs(table as unknown as Json), "utf8").digest("hex");
}
