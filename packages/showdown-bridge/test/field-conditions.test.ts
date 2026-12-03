import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { describe, expect, it } from "vitest";
import { DEFAULT_SHOWDOWN_DIR, loadEngine } from "../src/engine.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import {
  exportFieldConditions,
  FIELD_CONDITIONS_DIR,
  FieldConditionsError,
  fieldConditionsFile,
  fieldConditionsHash,
  readFieldConditions,
} from "../src/field-conditions.ts";
import { conditionIds } from "../src/volatile-copy.ts";

const engine = loadEngine();
const path = join(FIELD_CONDITIONS_DIR, fieldConditionsFile(GOLDEN_FORMAT));
const committed = JSON.parse(readFileSync(path, "utf8"));
const { field_conditions_hash: _hash, ...body } = committed;
const seal = (b: Record<string, unknown>) => ({ ...b, field_conditions_hash: fieldConditionsHash(b as never) });
interface Sim {
  Dex: { formats: { get(id: string): { mod: string } }; mod(name: string): { conditions: { get(id: string): { effectType: string } & Record<string, unknown> } } & Parameters<typeof conditionIds>[0] };
}
const dex = () => (engine.sim as unknown as Sim).Dex.mod((engine.sim as unknown as Sim).Dex.formats.get(GOLDEN_FORMAT).mod);

describe("the side-condition and pseudo-weather export of the pinned engine", () => {
  it("equals a fresh export byte for byte", () => {
    const fresh = exportFieldConditions(engine, GOLDEN_FORMAT);
    expect(`${JSON.stringify(fresh, null, 2)}\n`).toBe(readFileSync(path, "utf8"));
    expect(readFieldConditions(committed)).toEqual(fresh);
  });

  it("pins the counts at this pin: the capacities the core reads", () => {
    expect(committed.side_conditions).toHaveLength(23);
    expect(committed.pseudo_weathers).toHaveLength(9);
  });

  it("holds the ids the engine's code starts, which no data field names (pledges, Echoed Voice, G-Max)", () => {
    expect(committed.side_conditions).toEqual(expect.arrayContaining(["firepledge", "grasspledge", "waterpledge", "gmaxsteelsurge", "stealthrock"]));
    expect(committed.pseudo_weathers).toEqual(expect.arrayContaining(["echoedvoice", "trickroom", "gravity"]));
  });

  it("matches the engine's condition table: a handler is the start of a side condition or a field condition, both ways", () => {
    const d = dex();
    const has = (id: string, prefix: string) => Object.keys(d.conditions.get(id)).some((k) => k.startsWith(prefix));
    const ids = conditionIds(d);
    expect(ids.filter((id) => has(id, "onSide"))).toEqual(committed.side_conditions);
    expect(ids.filter((id) => d.conditions.get(id).effectType === "Condition" && has(id, "onField"))).toEqual(committed.pseudo_weathers);
  });

  it("refuses an engine checkout whose start functions are not the ones the export reads", () => {
    const dir = mkdtempSync(join(tmpdir(), "field-conditions-"));
    try {
      const copy = (path: string, edit: (text: string) => string = (t) => t): void => {
        mkdirSync(dirname(join(dir, path)), { recursive: true });
        writeFileSync(join(dir, path), edit(readFileSync(join(DEFAULT_SHOWDOWN_DIR, path), "utf8")));
      };
      const sources = ["sim/side.ts", "sim/field.ts", "sim/battle.ts", "sim/battle-actions.ts"];
      for (const name of ["moves", "abilities", "items", "conditions"]) sources.push(`data/${name}.ts`, `data/mods/champions/${name}.ts`);
      for (const path of sources) copy(path);
      expect(exportFieldConditions(engine, GOLDEN_FORMAT, dir).side_conditions).toEqual(committed.side_conditions);
      copy("sim/side.ts", (t) => t.replace("addSideCondition(", "addSideCond("));
      expect(() => exportFieldConditions(engine, GOLDEN_FORMAT, dir)).toThrow(/no longer reads as the start rule/);
      rmSync(join(dir, "sim/side.ts"));
      expect(() => exportFieldConditions(engine, GOLDEN_FORMAT, dir)).toThrow(/no longer reads as the start rule/);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  describe("the cross-checks of the condition table", () => {
    const withCopy = (doctor: (copy: (path: string, edit?: (text: string) => string) => void) => void): (() => unknown) => {
      return () => {
        const dir = mkdtempSync(join(tmpdir(), "field-conditions-"));
        try {
          const copy = (path: string, edit: (text: string) => string = (t) => t): void => {
            mkdirSync(dirname(join(dir, path)), { recursive: true });
            writeFileSync(join(dir, path), edit(readFileSync(join(DEFAULT_SHOWDOWN_DIR, path), "utf8")));
          };
          const sources = ["sim/side.ts", "sim/field.ts", "sim/battle.ts", "sim/battle-actions.ts"];
          for (const name of ["moves", "abilities", "items", "conditions"]) sources.push(`data/${name}.ts`, `data/mods/champions/${name}.ts`);
          for (const path of sources) copy(path);
          doctor(copy);
          return exportFieldConditions(engine, GOLDEN_FORMAT, dir);
        } finally {
          rmSync(dir, { recursive: true, force: true });
        }
      };
    };

    it("is clean on an undoctored copy (the control of the two refusals below)", () => {
      expect((withCopy(() => undefined)() as { side_conditions: string[] }).side_conditions).toEqual(committed.side_conditions);
    });

    it("refuses a started id that no condition of the format's mod defines", () => {
      const run = withCopy((copy) => copy("data/moves.ts", (t) => `${t}\nconst planted = () => side.addSideCondition('nosuchsidecondition');\n`));
      expect(run).toThrow(/started ids with no condition in the format's mod: nosuchsidecondition/);
      const pseudo = withCopy((copy) => copy("data/moves.ts", (t) => `${t}\nconst planted = () => this.field.addPseudoWeather('nosuchfieldcondition');\n`));
      expect(pseudo).toThrow(/nosuchfieldcondition/);
    });

    it("refuses a condition with a start handler that no start was found for", () => {
      // The only start of G-Max Cannonade is a literal in the move's own code: take it out and the condition is unmatched.
      const run = withCopy((copy) => copy("data/moves.ts", (t) => t.replace("side.addSideCondition('gmaxcannonade');", "")));
      expect(run).toThrow(/no start was found for: gmaxcannonade/);
      const field = withCopy((copy) => copy("data/moves.ts", (t) => t.replace("this.field.addPseudoWeather('echoedvoice');", "")));
      expect(field).toThrow(/no start was found for: echoedvoice/);
    });
  });

  it("refuses a format the engine does not have", () => {
    expect(() => exportFieldConditions(engine, "gen9nosuchformat")).toThrow(/unknown format/);
  });
});

describe("readFieldConditions", () => {
  it("refuses what is not a sealed table", () => {
    expect(() => readFieldConditions(null)).toThrow(FieldConditionsError);
    expect(() => readFieldConditions({ ...committed, extra: 1 })).toThrow(/key set/);
    expect(() => readFieldConditions(seal({ ...body, schema_version: 2 }))).toThrow(/schema_version/);
    expect(() => readFieldConditions({ ...committed, format_id: "" })).toThrow(/format_id/);
    expect(() => readFieldConditions({ ...committed, side_conditions: "x" })).toThrow(/ids/);
    expect(() => readFieldConditions({ ...committed, pseudo_weathers: ["b", "a"] })).toThrow(/sorted/);
    expect(() => readFieldConditions({ ...committed, side_conditions: ["spikes", "Bad Id"] })).toThrow(/ids/);
    expect(() => readFieldConditions(seal({ ...body, side_conditions: [] }))).toThrow(/empty/);
    expect(() => readFieldConditions({ ...committed, side_conditions: ["spikes"] })).toThrow(/hash/);
    expect(() => readFieldConditions({ ...committed, sources: [{ path: "b", sha256: "x" }, { path: "a", sha256: "y" }] })).toThrow(/sources/);
  });
});
