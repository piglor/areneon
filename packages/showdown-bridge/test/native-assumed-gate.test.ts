import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { buildAssumedGate, gateContext, GATE_DIR } from "../scripts/native-assumed-gate.ts";

describe("the assumed-set gate fixtures (ADR-033 step A4, the TS side)", () => {
  it("are what a fresh reference run gives", () => {
    const { expected, answers } = buildAssumedGate(gateContext());
    const committed = JSON.parse(readFileSync(join(GATE_DIR, "expected.json"), "utf8")) as { data_class: string; records: unknown };
    expect(committed.data_class).toBe("synthetic");
    expect(committed.records).toEqual(expected);
    expect(JSON.parse(readFileSync(join(GATE_DIR, "answers.json"), "utf8"))).toEqual(answers);
    // Every channel of every channel corpus and both seats, with records at the request points: not an empty gate.
    expect(Object.keys(expected).length).toBeGreaterThan(400);
    expect(Object.values(expected).every((records) => records.length > 0)).toBe(true);
    // The hand-written cases reach a blocked declared round (the corpora reach none).
    expect(Object.values(answers.declared).some((blocked) => blocked)).toBe(true);
  }, 600_000);
});
