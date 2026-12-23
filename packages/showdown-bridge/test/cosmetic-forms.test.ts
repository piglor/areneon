// The cosmetic formes of the pinned engine: the committed tables equal a fresh export byte for byte, every cosmetic forme the engine
// lists for a species of the engine-data table is either a row of that table or in the cosmetic-forms table, the two never overlap,
// and the export refuses an engine whose cosmetic forme is not the base species' in everything but its name.
import { readFileSync } from "node:fs";
import { cosmeticFormsPath, CosmeticFormsError, cosmeticForms, readCosmeticForms } from "@areneon/public-state";
import { describe, expect, it } from "vitest";
import { cosmeticFormsHash, exportCosmeticForms } from "../src/cosmetic-forms.ts";
import { engineDataHash, exportEngineData } from "../src/engine-data.ts";
import { type Engine, EngineError, loadEngine } from "../src/engine.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";

const engine = loadEngine();
const FORMATS = [GOLDEN_FORMAT, "gen9championsvgc2026regmc"];
// Pinned hashes, in the order of FORMATS: the active regulation first, the previous one second.
const HASHES: Record<string, string> = {
  [FORMATS[0] as string]: "896461fd3c6c444cb705c61ab4aa3a0f96ce361b16950ca670461ed1259682ca",
  [FORMATS[1] as string]: "e8f95fefa74f8177f32b4ebf27f542bf819b5f86d797273d0cbb012909675183",
};
const dexOf = (format: string) => engine.sim.Dex.mod(engine.sim.Dex.formats.get(format).mod) as unknown as { species: { get(name: string): { id: string; exists: boolean; isNonstandard: string | null; cosmeticFormes?: string[] } } };

describe("the cosmetic-forms tables of the pinned engine", () => {
  it.each(FORMATS)("%s: the committed table equals a fresh export byte for byte, and its hash is the pinned one", (format) => {
    const data = exportEngineData(engine, format);
    const fresh = exportCosmeticForms(engine, format, data);
    expect(`${JSON.stringify(fresh, null, 2)}\n`).toBe(readFileSync(cosmeticFormsPath(format), "utf8"));
    expect(readCosmeticForms(JSON.parse(readFileSync(cosmeticFormsPath(format), "utf8")))).toEqual(fresh);
    expect(cosmeticForms(format)).toEqual(fresh.forms);
    expect(fresh.engine_data_hash).toBe(engineDataHash(data));
    expect(cosmeticFormsHash(fresh)).toBe(HASHES[format]);
  });

  it.each(FORMATS)("%s: names the 14 formes the engine-data table has no row for, by the engine's own ids", (format) => {
    const forms = cosmeticForms(format);
    expect(Object.keys(forms)).toHaveLength(14);
    expect(forms.furfroulareine).toBe("furfrou");
    expect(forms.alcremiesaltedcream).toBe("alcremie");
    expect(Object.values(forms).every((base) => ["florges", "furfrou", "alcremie"].includes(base))).toBe(true);
  });

  it.each(FORMATS)("%s: every standard cosmetic forme of a table species is a row or in the table, never both, and every base is a row", (format) => {
    const data = exportEngineData(engine, format);
    const rows = new Set(data.species.map((s) => s.id));
    const forms = cosmeticForms(format);
    const dex = dexOf(format);
    for (const row of data.species) {
      for (const name of dex.species.get(row.id).cosmeticFormes ?? []) {
        const forme = dex.species.get(name);
        if (forme.isNonstandard !== null) continue;
        expect(rows.has(forme.id) !== Object.hasOwn(forms, forme.id), forme.id).toBe(true);
      }
    }
    for (const [form, base] of Object.entries(forms)) {
      expect(rows.has(form), form).toBe(false);
      expect(rows.has(base), base).toBe(true);
    }
  });

  it("refuses an unknown format", () => {
    expect(() => exportCosmeticForms(engine, "gen9nothing", exportEngineData(engine, GOLDEN_FORMAT))).toThrow(EngineError);
  });

  it("refuses an engine whose cosmetic forme differs from its species", () => {
    const real = engine.sim.Dex.mod;
    const doctored = {
      ...engine,
      sim: {
        ...engine.sim,
        Dex: {
          ...engine.sim.Dex,
          formats: engine.sim.Dex.formats,
          mod: (name: string) => {
            const dex = real.call(engine.sim.Dex, name) as unknown as { species: { get(n: string): Record<string, unknown> } };
            return { species: { get: (n: string) => (n === "Florges-Blue" ? { ...dex.species.get(n), baseStats: { hp: 1 } } : dex.species.get(n)) } };
          },
        },
      },
    } as unknown as Engine;
    expect(() => exportCosmeticForms(doctored, GOLDEN_FORMAT, exportEngineData(engine, GOLDEN_FORMAT))).toThrow(CosmeticFormsError);
  });

  it("refuses an engine that lists a cosmetic forme that does not exist", () => {
    const real = engine.sim.Dex.mod;
    const doctored = {
      ...engine,
      sim: { ...engine.sim, Dex: { ...engine.sim.Dex, formats: engine.sim.Dex.formats, mod: (name: string) => {
        const dex = real.call(engine.sim.Dex, name) as unknown as { species: { get(n: string): Record<string, unknown> } };
        return { species: { get: (n: string) => (n === "Florges-Blue" ? { ...dex.species.get(n), exists: false } : dex.species.get(n)) } };
      } } },
    } as unknown as Engine;
    expect(() => exportCosmeticForms(doctored, GOLDEN_FORMAT, exportEngineData(engine, GOLDEN_FORMAT))).toThrow("does not exist");
  });
});
