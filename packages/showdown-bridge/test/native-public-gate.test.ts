import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { buildPublicGate, GATE_DIR } from "../scripts/native-public-gate.ts";

describe("the public-view gate fixtures (ADR-033 step A2d, the TS side)", () => {
  it("are what a fresh reference run gives", () => {
    const { data, expected } = buildPublicGate();
    expect(JSON.parse(readFileSync(join(GATE_DIR, "data.json"), "utf8"))).toEqual(data);
    const committed = JSON.parse(readFileSync(join(GATE_DIR, "expected.json"), "utf8")) as { data_class: string; records: unknown };
    expect(committed.data_class).toBe("synthetic");
    expect(committed.records).toEqual(expected);
    // Every channel of every channel corpus and both seats, with a record at each request point and at the end: not an empty gate.
    expect(Object.keys(expected).length).toBeGreaterThan(400);
    expect(Object.values(expected).every((records) => records.length > 0)).toBe(true);
  }, 120_000);
});
