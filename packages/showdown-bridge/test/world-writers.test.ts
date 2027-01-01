/* eslint-disable @typescript-eslint/no-explicit-any */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { beforeAll, describe, expect, it } from "vitest";
import worldWritersSchema from "@areneon/schema/contracts/v1/world-writers.schema.json" with { type: "json" };
import { ADMITTED_KINDS, STATE_CLASSES, STATE_ITEM_IDS, STATE_ITEMS, WorldWritersError, loadWorldWriters, readWorldWriters, worldWritersHash } from "../src/index.ts";
import { loadEngine, type Engine } from "../src/engine.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { SAMPLES_DIR } from "../src/samples.ts";

const committed = (file: string): any => JSON.parse(readFileSync(join(SAMPLES_DIR, file), "utf8"));
let engine: Engine;
beforeAll(() => {
  engine = loadEngine();
});

describe("the closed lists", () => {
  it("are the schema's enums", () => {
    const defs = (worldWritersSchema as any).$defs;
    expect([...defs.Item.properties.id.enum]).toEqual([...STATE_ITEM_IDS]);
    expect(defs.StateClass.enum).toEqual([...STATE_CLASSES]);
    expect(defs.Admitted.properties.kind.enum).toEqual([...ADMITTED_KINDS]);
    // every item can be refused (R) or has the class its row is for; the generic id row cannot be anything else
    for (const id of STATE_ITEM_IDS) expect(STATE_ITEMS[id].classes.length).toBeGreaterThan(0);
  });
});

describe("the committed record (config/search/world-writers.v2.a2eddd7d.json)", () => {
  it("reads against the pinned engine, with every item classified once and the ids the fidelity oracle admits (slice F)", () => {
    const record = loadWorldWriters(engine, GOLDEN_FORMAT);
    expect(record.items.map((item) => item.id)).toEqual([...STATE_ITEM_IDS]);
    // Every generic id the oracle report does not support is R: only these have N_ex exercising turns, all equal
    // (fidelity.test.ts holds the list equal to the committed report).
    expect(record.admitted).toEqual([
      { kind: "start_trigger", id: "adrenalineorb", class: "W" },
      { kind: "start_trigger", id: "electricseed", class: "W" },
      { kind: "start_trigger", id: "grassyseed", class: "W" },
      { kind: "start_trigger", id: "metronome", class: "W" },
      { kind: "start_trigger", id: "psychicseed", class: "W" },
      { kind: "start_trigger", id: "trace", class: "W" },
      { kind: "start_trigger", id: "whiteherb", class: "W" },
      { kind: "volatile", id: "charge", class: "E" },
      { kind: "volatile", id: "disable", class: "W" },
      { kind: "volatile", id: "dragoncheer", class: "E" },
      { kind: "volatile", id: "encore", class: "W" },
      { kind: "volatile", id: "flashfire", class: "E" },
      { kind: "volatile", id: "focusenergy", class: "E" },
      { kind: "volatile", id: "leechseed", class: "W" },
      { kind: "volatile", id: "mustrecharge", class: "W" },
      { kind: "volatile", id: "taunt", class: "W" },
      { kind: "volatile", id: "throatchop", class: "W" },
      { kind: "volatile", id: "torment", class: "E" },
      { kind: "volatile", id: "typechange", class: "W" },
      { kind: "volatile", id: "yawn", class: "W" },
    ]);
    // toxic_stage is W: with the extended corpus the oracle found at least 24 equal exercising turns in F1 and in F2 (fidelity-report.md).
    const classes = Object.fromEntries(record.items.map((item) => [item.id, item.class]));
    expect(classes).toMatchObject({ toxic_stage: "W", bench_status: "W", sleep_counter: "X", confusion_duration: "X", per_turn_fields: "T", substitute: "W", ability_changed: "W", item_replaced: "W", unadmitted_id: "R" });
  });

  it("has a hash pinned from outside the code (Python's hashlib over the sorted-key bytes)", () => {
    expect(worldWritersHash(loadWorldWriters(engine, GOLDEN_FORMAT))).toBe("38247a355961bd68d5a39780177cdeb41ef13d34d0c29194a4f30791acbb2a6e");
  });

  it("is refused for another format", () => {
    expect(() => loadWorldWriters(engine, "gen9ou")).toThrow("not gen9ou");
  });
});

describe("readWorldWriters", () => {
  it("reads the admitted sample", () => {
    expect(readWorldWriters(committed("v1/world-writers/valid/admitted.json"), engine).admitted).toHaveLength(3);
  });

  it.each([
    ["missing-item", "every state item is classified exactly once"],
    ["unsorted-items", "out of order"],
    ["class-not-offered", "cannot have class X"],
    ["condition-on-wrong-item", "cannot have a condition"],
    ["unknown-condition", "notacondition is not an engine condition"],
    ["unknown-engine-id", "notanid is not an engine condition, move, ability or item"],
    ["unsorted-ids", "repeated or out of order"],
    ["id-under-two-rows", "is listed under"],
    ["bad-line-kind", "not a protocol line kind"],
    ["duplicate-admitted", "repeated or out of order"],
    ["unsorted-admitted", "repeated or out of order"],
    ["admitted-class", "cannot have class E"],
    ["admitted-unknown-id", "not in the engine's data"],
    ["admitted-refusal-id", "also a refusal row of slot_conditions"],
    ["admitted-confusion", "the confusion condition is the item confusion_duration's"],
  ])("refuses %s", (name, message) => {
    const value = committed(`v1/world-writers/reader-invalid/${name}.json`);
    expect(() => readWorldWriters(value, engine)).toThrow(WorldWritersError);
    expect(() => readWorldWriters(value, engine)).toThrow(message);
  });

  it("refuses a format the engine does not have", () => {
    const value = committed("v1/world-writers/valid/v1.json");
    value.format_id = "gen9notaformat";
    expect(() => readWorldWriters(value, engine)).toThrow("not an engine format");
  });

  it("refuses an item that needs ids without them, and a missing condition", () => {
    const noIds = committed("v1/world-writers/valid/v1.json");
    delete noIds.items.find((item: any) => item.id === "substitute").ids;
    expect(() => readWorldWriters(noIds, engine)).toThrow("substitute needs ids");
    const noCondition = committed("v1/world-writers/valid/v1.json");
    delete noCondition.items.find((item: any) => item.id === "choice_lock").condition;
    expect(() => readWorldWriters(noCondition, engine)).toThrow("choice_lock needs a condition");
  });

  it.each(["extra-field", "unknown-item", "unknown-class", "fractional-version", "missing-admitted", "unknown-admitted-kind", "next-version"])("the schema refuses %s", (name) => {
    expect(() => readWorldWriters(committed(`v1/world-writers/invalid/${name}.json`), engine)).toThrow("invalid WorldWriters");
  });
});
