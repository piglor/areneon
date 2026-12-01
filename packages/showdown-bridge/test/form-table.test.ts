// The table of what a Pokemon can turn into in battle (ADR-031 erratum E31-1, owner request), exported from the pinned engine's
// own item, ability and species data: the committed golden file is a fresh export, and the entries the routing needs are in it.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { EngineError, loadEngine } from "../src/engine.ts";
import { exportFormTable, FORM_TABLE_FILE, FormTableError } from "../src/form-table.ts";
import { GOLDEN_DIR, GOLDEN_FORMAT } from "../src/golden.ts";

const engine = loadEngine();

describe("the form table of the pinned engine", () => {
  const table = exportFormTable(engine, GOLDEN_FORMAT);
  it("equals the committed golden file byte for byte", () => {
    expect(`${JSON.stringify(table, null, 2)}\n`).toBe(readFileSync(join(GOLDEN_DIR, FORM_TABLE_FILE), "utf8"));
  });
  it("lists the Mega formes of every stone with the abilities they bring (Shadow Tag is Mega Gengar's)", () => {
    expect(table.item_formes.gengarite).toEqual({ gengar: "gengarmega" });
    expect(table.abilities.gengarmega).toEqual(["shadowtag"]);
    expect(table.abilities.kangaskhanmega).toEqual(["parentalbond"]);
    expect(Object.keys(table.item_formes).length).toBeGreaterThan(100);
    // other items that make a forme: Primal orbs, masks, crowns
    expect(table.item_formes.blueorb).toEqual({ kyogre: "kyogreprimal" });
    expect(table.item_formes.wellspringmask).toEqual({ ogerponwellspring: "ogerponwellspringtera" });
  });
  it("lists the abilities that change the forme in battle and the battle formes of their species", () => {
    expect(table.changers).toEqual(expect.arrayContaining(["stancechange", "disguise", "forecast", "shieldsdown", "schooling"]));
    expect(table.changers).not.toContain("intimidate");
    expect(table.battle_formes.aegislash).toContain("aegislashblade");
    expect(table.battle_formes.mimikyu).toContain("mimikyubusted");
    expect(table.abilities.aegislashblade).toContain("stancechange");
  });
  it("keeps every list sorted and unique, and every name an id", () => {
    const sorted = (list: string[]) => expect(list).toEqual([...new Set(list)].sort());
    sorted(table.changers);
    for (const list of [...Object.values(table.battle_formes), ...Object.values(table.abilities)]) sorted(list);
    for (const id of [...Object.keys(table.item_formes), ...Object.values(table.item_formes).flatMap((m) => Object.values(m))]) expect(id).toMatch(/^[a-z0-9]+$/);
  });
  it("refuses an unknown format and an engine with an item that changes formes and that no forme requires", () => {
    expect(() => exportFormTable(engine, "gen9nothing")).toThrow(EngineError);
    const sim = engine.sim as unknown as { Dex: { mod(name: string): { items: { all(): unknown[] } } } };
    const items = sim.Dex.mod("champions").items;
    const real = items.all.bind(items);
    items.all = () => [...real(), { id: "fakeorb", formeChange: () => 1, onSwitchIn() { (this as { formeChange(): void }).formeChange(); } }];
    try {
      expect(() => exportFormTable(engine, GOLDEN_FORMAT)).toThrow(FormTableError);
    } finally {
      items.all = real;
    }
  });
});
