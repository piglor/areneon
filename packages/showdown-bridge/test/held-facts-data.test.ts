// The Mega form abilities of the held facts from the two sources their readers have: the pinned engine (TypeScript) and the exported engine
// data (the Python reducer, which takes every form with exactly one ability; only a Mega Evolution reads the table).
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { heldFactsData } from "../src/held-facts-data.ts";
import { loadEngine } from "../src/index.ts";

interface Row {
  id: string;
  name: string;
  base_species: string;
  abilities: string[];
}
const DIR = join(import.meta.dirname, "..", "..", "..", "fixtures", "showdown", GOLDEN_FORMAT);

describe("held facts: the abilities of the Mega forms", () => {
  const engine = heldFactsData(loadEngine(process.env.SHOWDOWN_DIR || undefined), GOLDEN_FORMAT).mega_abilities;

  it.each(readdirSync(DIR).filter((name) => /^engine-data(-2)?\.json$/.test(name)))("%s says what the engine says", (name) => {
    const rows = (JSON.parse(readFileSync(join(DIR, name), "utf8")) as { species: Row[] }).species;
    const single = new Map(rows.filter((row) => row.id !== row.base_species && row.abilities.length === 1).map((row) => [row.id, row.abilities[0]]));
    const megas = rows.filter((row) => /-Mega(-|$)/.test(row.name));
    expect(megas.length).toBeGreaterThan(50);
    for (const row of megas) expect(single.get(row.id), row.id).toBe(engine[row.id]);
  });
});
