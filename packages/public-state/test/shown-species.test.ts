// The engine's shown-species table in the readers (#1757): a hidden forme (a Greninja-Bond, announced as Greninja) on an
// engine-sent sheet is the preview's Pokemon, through the committed table of the active format; without the table it is flagged.
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";
import { activeShownSpecies, applyShownSpecies, interpretChannel, readShownSpecies, SHOWN_SPECIES_FILE, ShownSpeciesError, shownSpecies, shownSpeciesPath } from "../src/index.ts";

const scratch = mkdtempSync(join(tmpdir(), "shown-species-"));
afterAll(() => rmSync(scratch, { recursive: true, force: true }));

const COMMIT = "a".repeat(40);
const record = (shown_as: Record<string, string>, format_id = "fmt") => ({ schema_version: 1, showdown_commit: COMMIT, format_id, shown_as });

const SHEET = "|showteam|p2|Greninja-Bond||WeaknessPolicy|BattleBond|Endure,BrutalSwing,Snowscape,ChillingWater|Adamant||M|||50|]Garchomp||CobaBerry|RoughSkin|Fling,EarthPower,IronTail,Protect|Rash||M|||50|";
const LINES = ["|gametype|doubles", "|player|p1|p1||", "|player|p2|p2||", "|clearpoke", "|poke|p2|Greninja, L50, M|", "|poke|p2|Garchomp, L50, M|", "|teampreview|2", SHEET];

describe("a hidden forme on an engine-sent sheet", () => {
  it("is the preview's Pokemon through the active format's committed table (the default of the readers)", () => {
    const run = interpretChannel("p1", LINES);
    expect(run.flags).toEqual([]);
    expect(run.frames[run.frames.length - 1]!.state.opponent.sheet!.map((m) => m.species)).toEqual(["greninjabond", "garchomp"]);
  });

  it("is flagged without the table (negative control): the sheet then names another species than the preview", () => {
    expect(interpretChannel("p1", LINES, { shown_species: {} }).flags.map((f) => f.reason)).toEqual(["a team sheet that is not the team preview's"]);
  });

  it("maps only the species the table names", () => {
    expect(interpretChannel("p1", LINES, { shown_species: { garchomp: "greninja" } }).flags).toHaveLength(1);
  });
});

describe("the committed table", () => {
  it("is read for a format, fails closed for a format without one or a table of another format", () => {
    const dir = join(scratch, "root");
    mkdirSync(join(dir, "fmt"), { recursive: true });
    writeFileSync(join(dir, "fmt", SHOWN_SPECIES_FILE), JSON.stringify(record({ bbond: "bb" })));
    expect(shownSpeciesPath("fmt", dir)).toBe(join(dir, "fmt", SHOWN_SPECIES_FILE));
    expect(shownSpecies("fmt", dir)).toEqual({ bbond: "bb" });
    expect(() => shownSpecies("other", dir)).toThrow(ShownSpeciesError);
    mkdirSync(join(dir, "moved"), { recursive: true });
    writeFileSync(join(dir, "moved", SHOWN_SPECIES_FILE), JSON.stringify(record({})));
    expect(() => shownSpecies("moved", dir)).toThrow("another format's");
  });

  it("the readers' default is the active table, or none when it is missing", () => {
    expect(activeShownSpecies()).not.toBeNull();
    expect(activeShownSpecies(join(scratch, "nowhere"))).toBeNull();
    expect(activeShownSpecies(undefined, null)).toBeNull();
    const dir = join(scratch, "broken");
    mkdirSync(join(dir, "fmt"), { recursive: true });
    writeFileSync(join(dir, "fmt", SHOWN_SPECIES_FILE), "not json");
    expect(() => activeShownSpecies(dir, "fmt")).toThrow(SyntaxError);
  });

  it("a dex that carries a table keeps it; none is added when there is no table", () => {
    const own = { shown_species: { x: "y" } };
    expect(applyShownSpecies(own, { a: "b" })).toBe(own);
    expect(applyShownSpecies(undefined, null)).toBeUndefined();
    expect(applyShownSpecies({ terrains: [] }, { a: "b" })).toEqual({ terrains: [], shown_species: { a: "b" } });
  });

  it.each([
    ["not an object", [], "is an object"],
    ["another key set", { ...record({}), extra: 1 }, "has the keys"],
    ["another version", { ...record({}), schema_version: 2 }, "schema_version 1"],
    ["a format that is no id", record({}, "Fmt"), "format_id is an id"],
    ["a commit that is no hash", { ...record({}), showdown_commit: "abc" }, "commit hash"],
    ["a map that is no object", { ...record({}), shown_as: [] }, "shown_as is an object"],
    ["unsorted keys", record({ b: "x", a: "x" }), "sorted and unique"],
    ["a value that is no id", record({ a: "X" }), "maps an id to an id"],
    ["a key that is no id", record({ "A-b": "x" }), "maps an id to an id"],
    ["a species shown as itself", record({ a: "a" }), "only species shown as another"],
  ])("refuses %s", (_, value, message) => {
    expect(() => readShownSpecies(value)).toThrow(message);
  });
});
