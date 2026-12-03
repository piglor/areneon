import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { buildWorldGate, GATE_DIR } from "../scripts/native-world-gate.ts";

describe("the world-facts gate fixtures (ADR-033 step A2c, the TS side)", () => {
  it("are what a fresh reference run gives", () => {
    const { data, expected } = buildWorldGate();
    expect(JSON.parse(readFileSync(join(GATE_DIR, "data.json"), "utf8"))).toEqual(data);
    const committed = JSON.parse(readFileSync(join(GATE_DIR, "expected.json"), "utf8")) as { data_class: string; records: unknown };
    expect(committed.data_class).toBe("synthetic");
    expect(committed.records).toEqual(expected);
    // Every channel of every channel corpus and both seats, with records at the request points: not an empty gate.
    expect(Object.keys(expected).length).toBeGreaterThan(400);
    expect(Object.values(expected).every((records) => records.length > 0)).toBe(true);
  }, 120_000);
});
