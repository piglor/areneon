import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { buildLegalityGate, GATE_FILE, handSets } from "../scripts/native-legality-gate.ts";
import { toolContext } from "../scripts/legality-tool.ts";

describe("the legality gate fixtures (ADR-033 step A4, the TS side)", () => {
  it("are what a fresh reference run gives", () => {
    const gate = buildLegalityGate(toolContext());
    const committed = JSON.parse(readFileSync(GATE_FILE, "utf8")) as { data_class: string };
    expect(committed).toEqual({ data_class: "synthetic", ...gate });
    // Both verdicts, a multi-problem refusal and every hand-written set are present: not an empty gate.
    const verdicts = new Set(gate.entries.map((e) => e.outcome.verdict));
    expect(verdicts).toEqual(new Set(["legal", "refused"]));
    expect(gate.entries.some((e) => e.outcome.problems.length > 1)).toBe(true);
    expect(gate.entries.filter((e) => e.name !== "corpus").length).toBe(handSets().length + 1);
    // The one outcome no real set gives: legal, and the round trip fails.
    expect(gate.entries.filter((e) => e.outcome.verdict === "legal" && !e.outcome.round_trip_ok).map((e) => e.name)).toEqual(["stand-in-legal-round-trip-fails"]);
    expect(new Set(gate.entries.map((e) => e.id)).size).toBe(gate.entries.length);
  }, 120_000);
});
