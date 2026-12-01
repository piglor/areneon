// The table of what a Pokemon can turn into in battle (ADR-031 erratum E31-1, owner request), exported from the pinned engine's
// own item, ability and species data: the committed golden file is a fresh export, and the entries the routing needs are in it.
import { readFileSync } from "node:fs";
import { join } from "node:path";
/* eslint-disable @typescript-eslint/no-explicit-any */
import { describe, expect, it } from "vitest";
import { EngineError, loadEngine } from "../src/engine.ts";
import { exportFormTable, FORM_TABLE_FILE, FormTableError, readFormTable } from "../src/form-table.ts";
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
    const sim = engine.sim as unknown as { Dex: { formats: { get(id: string): { mod: string } }; mod(name: string): { items: { all(): unknown[] } } } };
    const items = sim.Dex.mod(sim.Dex.formats.get(GOLDEN_FORMAT).mod).items;
    const real = items.all.bind(items);
    items.all = () => [...real(), { id: "fakeorb", formeChange: () => 1, onSwitchIn() { (this as { formeChange(): void }).formeChange(); } }];
    try {
      expect(() => exportFormTable(engine, GOLDEN_FORMAT)).toThrow(FormTableError);
    } finally {
      items.all = real;
    }
  });
  it("finds a forme change in a handler of an effect's condition, with space before the paren (Zen Mode's shape)", () => {
    const sim = engine.sim as unknown as { Dex: { formats: { get(id: string): { mod: string } }; mod(name: string): { abilities: { all(): unknown[] } } } };
    const abilities = sim.Dex.mod(sim.Dex.formats.get(GOLDEN_FORMAT).mod).abilities;
    const real = abilities.all.bind(abilities);
    abilities.all = () => [...real(), { id: "fakezen", condition: { onStart() { (this as unknown as { formeChange(x: unknown): void }).formeChange (this); } } }];
    try {
      expect(exportFormTable(engine, GOLDEN_FORMAT).changers).toContain("fakezen");
    } finally {
      abilities.all = real;
    }
  });
  it("refuses a literal that names no ability, item or species", () => {
    const sim = engine.sim as unknown as { Dex: { formats: { get(id: string): { mod: string } }; mod(name: string): { moves: { all(): unknown[] } } } };
    const moves = sim.Dex.mod(sim.Dex.formats.get(GOLDEN_FORMAT).mod).moves;
    const real = moves.all.bind(moves);
    moves.all = () => [...real(), { id: "fakemove", onHit() { (this as { setAbility(x: string): void }).setAbility("nosuchability"); } }];
    try {
      expect(() => exportFormTable(engine, GOLDEN_FORMAT)).toThrow("no ability");
    } finally {
      moves.all = real;
    }
  });
  it("lists what a move sets by a literal and what it turns the user into", () => {
    expect(table.reached["move:simplebeam"]).toEqual(["ability:simple"]);
    expect(table.reached["move:worryseed"]).toEqual(["ability:insomnia"]);
    expect(table.reached["move:relicsong"]).toEqual(["species:meloetta"]);
    expect(table.abilities.meloetta).toBeDefined();
    expect(table.reached["move:trick"]).toBeUndefined();
  });
  it("chains Zygarde's formes: Power Construct changes it to Complete and Zygardite makes Complete a Mega", () => {
    expect(table.changers).toContain("powerconstruct");
    expect(table.battle_formes.zygarde).toContain("zygardecomplete");
    expect(table.battle_formes.zygarde10).toContain("zygardecomplete");
    expect(table.item_formes.zygardite).toEqual({ zygardecomplete: "zygardemega" });
    expect(table.abilities.zygardemega).toEqual(["aurabreak"]);
  });
});

describe("reading the table", () => {
  const text = readFileSync(join(GOLDEN_DIR, FORM_TABLE_FILE), "utf8");
  const expected = { showdown_commit: engine.commit, format_id: GOLDEN_FORMAT };
  const edit = (change: (t: Record<string, any>) => void) => {
    const t = JSON.parse(text) as Record<string, any>;
    change(t);
    return t;
  };
  it("reads the committed file for its pin and format", () => {
    expect(readFormTable(JSON.parse(text), expected)).toEqual(exportFormTable(engine, GOLDEN_FORMAT));
  });
  it.each([
    ["another pin", (t: Record<string, any>) => (t.showdown_commit = "0".repeat(40)), "another pinned engine"],
    ["another format", (t: Record<string, any>) => (t.format_id = "gen9other"), "another format"],
    ["an unknown key", (t: Record<string, any>) => (t.note = "x"), "key set"],
    ["a bad item id", (t: Record<string, any>) => (t.item_formes["Bad Id"] = {}), "not an id"],
    ["a bad species id", (t: Record<string, any>) => (t.item_formes.gengarite["Gengar!"] = "x"), "not an id"],
    ["a bad forme id", (t: Record<string, any>) => (t.item_formes.gengarite.gengar = "Gengar-Mega"), "not an id"],
    ["a bad changer", (t: Record<string, any>) => (t.changers = ["Zen Mode"]), "not a list of ids"],
    ["unsorted changers", (t: Record<string, any>) => (t.changers = ["b", "a"]), "sorted"],
    ["a bad battle forme", (t: Record<string, any>) => (t.battle_formes.aegislash = ["Blade"]), "not a list of ids"],
    ["a bad ability id", (t: Record<string, any>) => (t.abilities.gengarmega = ["Shadow Tag"]), "not a list of ids"],
    ["a bad reached key", (t: Record<string, any>) => (t.reached.simplebeam = ["ability:simple"]), "not an entity id"],
    ["another schema version", (t: Record<string, any>) => (t.schema_version = 2), "schema_version"],
    ["an item that maps to a string", (t: Record<string, any>) => (t.item_formes.gengarite = "gengarmega"), "item_formes: not an object"],
    ["a field that is not an object", (t: Record<string, any>) => (t.reached = []), "reached: not an object"],
    ["a bad reached target", (t: Record<string, any>) => (t.reached["move:simplebeam"] = ["simple"]), "not a list of entity ids"],
  ])("refuses %s", (_name, change, message) => {
    expect(() => readFormTable(edit(change), expected)).toThrow(message);
  });
  it("refuses what is not an object", () => {
    expect(() => readFormTable(null, expected)).toThrow("not an object");
    expect(() => readFormTable([], expected)).toThrow("not an object");
  });
});
