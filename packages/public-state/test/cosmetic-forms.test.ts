// The engine's cosmetic formes in the readers: the committed table of the active format reads, a record the reader cannot trust is
// refused, and adding the formes to a dex's species table changes the answer for the formes only (never for another id, a Mega forme
// or a battle-only forme included), so no state, hash or frame of a team without such a forme moves.
import { describe, expect, it } from "vitest";
import { activeCosmeticForms, applyCosmeticForms, COSMETIC_FORMS_FILE, CosmeticFormsError, cosmeticForms, cosmeticFormsPath, cosmeticFormsRecord, interpretChannel, readCosmeticForms } from "../src/index.ts";
import { FORMAT, fixtures, fullDex, loadInterpreter, openFixtures } from "./support.ts";

const COMMIT = "a".repeat(40);
const HASH = "b".repeat(64);
const record = (forms: Record<string, string>, extra: Record<string, unknown> = {}) => ({ schema_version: 1, showdown_commit: COMMIT, format_id: "fmt", engine_data_hash: HASH, forms, ...extra });
const api = loadInterpreter();

describe("the committed cosmetic-forms table", () => {
  it("is the active format's, read through the default of the readers", () => {
    const table = cosmeticForms(FORMAT);
    expect(table.florgesblue).toBe("florges");
    expect(table.furfroulareine).toBe("furfrou");
    expect(table.alcremiesaltedcream).toBe("alcremie");
    expect(activeCosmeticForms()).toEqual(table);
    expect(cosmeticFormsRecord(FORMAT).format_id).toBe(FORMAT);
    expect(cosmeticFormsPath("x")).toMatch(new RegExp(`x/${COSMETIC_FORMS_FILE}$`));
  });

  it("gives no formes for the engine data of another pin, as the Python reader does, and the table's own pin gives them", () => {
    const pin = cosmeticFormsRecord(FORMAT).showdown_commit;
    expect(cosmeticForms(FORMAT, undefined, pin)).toEqual(cosmeticForms(FORMAT));
    expect(cosmeticForms(FORMAT, undefined, "0".repeat(40))).toEqual({});
    expect(activeCosmeticForms(undefined, FORMAT, "0".repeat(40))).toEqual({});
    expect(activeCosmeticForms(undefined, FORMAT, pin)).toEqual(cosmeticForms(FORMAT));
  });

  it("refuses a missing table, another format's table, and a null active format has none", () => {
    expect(() => cosmeticForms("gen9nothing")).toThrow(CosmeticFormsError);
    expect(() => cosmeticForms(FORMAT, "/nonexistent-root")).toThrow("no committed cosmetic-forms table");
    expect(activeCosmeticForms(undefined, null)).toBeNull();
    expect(activeCosmeticForms(undefined, "gen9nothing")).toBeNull();
    expect(() => activeCosmeticForms("/dev/null/x", FORMAT)).not.toThrow();
  });
});

describe("the reader", () => {
  it("reads a well-formed record and copies its forms", () => {
    expect(readCosmeticForms(record({ aform: "abase" })).forms).toEqual({ aform: "abase" });
  });
  it.each([
    ["a non-object", null, "is an object"],
    ["an unknown key", record({}, { extra: 1 }), "has the keys"],
    ["another schema version", record({}, { schema_version: 2 }), "schema_version 1"],
    ["a format id that is not an id", record({}, { format_id: "A b" }), "format_id"],
    ["a commit that is not a hash", record({}, { showdown_commit: "abc" }), "showdown_commit"],
    ["an engine-data hash that is not a SHA-256", record({}, { engine_data_hash: "abc" }), "engine_data_hash"],
    ["forms that are not an object", record({}, { forms: [] }), "forms is an object"],
    ["unsorted forms", record({ b: "x", a: "x" }), "sorted and unique"],
    ["a form that is its own base", record({ a: "a" }), "another species"],
    ["a base that is itself a form", record({ a: "b", b: "c" }), "not itself a form"],
    ["a name that is not an id", record({ "A-b": "x" }), "maps an id to an id"],
    ["a base that is not an id", record({ a: 3 as unknown as string }), "maps an id to an id"],
  ])("refuses %s", (_what, value, message) => {
    expect(() => readCosmeticForms(value)).toThrow(message);
  });
});

describe("a dex with the formes added", () => {
  const table = { florgesblue: "florges", furfroudandy: "furfrou" };

  it("gets the formes as rows of their bases, without a table of its own too", () => {
    expect(applyCosmeticForms(undefined, table)?.species).toEqual({ florgesblue: { base: "florges", types: [] }, furfroudandy: { base: "furfrou", types: [] } });
    const full = fullDex();
    const merged = applyCosmeticForms(full, table)!;
    expect(merged.species!.florgesblue).toEqual({ base: "florges", types: [] });
    expect(merged.species!.rotomfan).toBe(full.species.rotomfan);
    expect(Object.keys(merged.species!)).toHaveLength(Object.keys(full.species).length + 2);
    expect(merged.terrains).toBe(full.terrains);
  });

  it("keeps a row the dex already holds, and is the dex itself without a table or with an empty one", () => {
    const own = { florgesblue: { base: "mine", types: ["x"] } };
    expect(applyCosmeticForms({ species: own }, table)!.species!.florgesblue).toBe(own.florgesblue);
    const dex = { terrains: [] };
    expect(applyCosmeticForms(dex, null)).toBe(dex);
    expect(applyCosmeticForms(dex, {})).toBe(dex);
  });

  it("gives the interpreter a forme's base, and leaves the answer for every other id as it was", () => {
    const lines = ["|player|p1|a||", "|player|p2|b||", "|clearpoke", "|poke|p2|Florges-Blue, L50, F|", "|poke|p2|Rotom-Fan, L50|", "|teampreview|2"];
    const without = api.interpretChannel("p1", lines, {}).frames.at(-1)!.state.opponent.roster as { species: string; base_species: string }[];
    expect(without.map((m) => [m.species, m.base_species])).toEqual([["florgesblue", "florgesblue"], ["rotomfan", "rotomfan"]]);
    const withForms = api.interpretChannel("p1", lines, applyCosmeticForms({}, cosmeticForms(FORMAT))!).frames.at(-1)!.state.opponent.roster as { species: string; base_species: string }[];
    expect(withForms.map((m) => [m.species, m.base_species])).toEqual([["florgesblue", "florges"], ["rotomfan", "rotomfan"]]);
    // the wrapper applies the committed table by default
    expect((interpretChannel("p1", lines).frames.at(-1)!.state.opponent.roster as { base_species: string }[])[0]!.base_species).toBe("florges");
  });

  it("changes no frame of any committed channel (Megas, battle-only formes, Illusion, Transform included): same dex with and without the formes", () => {
    const forms = cosmeticForms(FORMAT);
    const channels = [...fixtures(), ...openFixtures()];
    expect(channels.length).toBeGreaterThan(20);
    for (const c of channels) {
      const dex = fullDex();
      const plain = api.interpretChannel(c.player, c.lines, dex);
      const extended = api.interpretChannel(c.player, c.lines, applyCosmeticForms(dex, forms));
      expect(JSON.stringify(extended), c.id).toBe(JSON.stringify(plain));
      // and with no species table at all (what most callers pass)
      const bare = api.interpretChannel(c.player, c.lines, {});
      expect(JSON.stringify(api.interpretChannel(c.player, c.lines, applyCosmeticForms({}, forms))), c.id).toBe(JSON.stringify(bare));
    }
  }, 120_000); // every committed channel, four interpretations each
});

describe("what the formes do not read", () => {
  it("is the shown name only: a revealed-only sheet's forme is public, and nothing hidden is in the table", () => {
    // The table holds ids and bases only: no set, item, ability or move. A sheet of the opponent's shown forme reads through it as
    // the base the preview shows.
    const lines = ["|gametype|doubles", "|player|p1|a||", "|player|p2|b||", "|clearpoke", "|poke|p2|Florges-Blue, L50, F|", "|poke|p2|Garchomp, L50, M|", "|teampreview|2", "|showteam|p2|Florges-Blue||Leftovers|FlowerVeil|Moonblast,Protect|Modest||F|||50|]Garchomp||CobaBerry|RoughSkin|Protect|Rash||M|||50|"];
    const run = interpretChannel("p1", lines);
    expect(run.flags).toEqual([]);
    expect(Object.values(cosmeticForms(FORMAT)).every((base) => /^[a-z0-9]+$/.test(base))).toBe(true);
    expect(JSON.stringify(cosmeticFormsRecord(FORMAT))).not.toMatch(/item|ability|moves|evs|nature/);
  });
});
