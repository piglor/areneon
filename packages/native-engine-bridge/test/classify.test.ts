// A difference found in natural-seed play is classified by a forced-draw native replay from the plan entry (ADR-031 section 3).
import { describe, expect, it } from "vitest";
import { classifyDifferences, consequenceOf, type ForcedOutcome, REFERENCE_LIMIT, type ShadowReport } from "../src/index.ts";

const report = (differing: string[], limited: string[] = []): ShadowReport =>
  ({
    generation: 3,
    attempt: 1,
    sample: ["g1", "g2", "g3", "g4"],
    tally: {} as ShadowReport["tally"],
    differences: differing.map((battle_id) => ({ battle_id })) as unknown as ShadowReport["differences"],
    reference_limit: limited,
    battles: 4,
    steps: 40,
  }) as ShadowReport;

describe("classifyDifferences", () => {
  it("calls a difference that goes away under forced draws a draw-stream one and one that stays a logic one", async () => {
    const answers: Record<string, ForcedOutcome> = { g1: "equal", g3: "differs" };
    const asked: string[] = [];
    const out = await classifyDifferences(report(["g1", "g3"]), async (id) => {
      asked.push(id);
      return answers[id] as ForcedOutcome;
    });
    expect(out).toEqual([
      { game: "g1", class: "draw_stream" },
      { game: "g3", class: "logic" },
    ]);
    expect(asked).toEqual(["g1", "g3"]);
  });

  it("classes a game the reference cannot replay as a reference limit, asking nothing, and a forced replay it cannot take likewise", async () => {
    const asked: string[] = [];
    const out = await classifyDifferences(report(["g2"], ["g4"]), async (id) => {
      asked.push(id);
      return REFERENCE_LIMIT;
    });
    expect(out).toEqual([
      { game: "g2", class: "reference_limit" },
      { game: "g4", class: "reference_limit" },
    ]);
    expect(asked).toEqual(["g2"]);
  });

  it("asks once per game and returns the classes in plan (sample) order", async () => {
    let calls = 0;
    const out = await classifyDifferences(report(["g3", "g3", "g1"]), async () => {
      calls += 1;
      return "differs";
    });
    expect(calls).toBe(2);
    expect(out.map((c) => c.game)).toEqual(["g1", "g3"]);
  });

  it("refuses a difference in a game outside the sample", async () => {
    await expect(classifyDifferences(report(["zz"]), async () => "equal")).rejects.toThrow("sample");
  });

  it("has nothing to classify for a clean report", async () => {
    expect(await classifyDifferences(report([]), async () => "differs")).toEqual([]);
  });
});

describe("consequenceOf", () => {
  it("revokes and taints for a draw-stream difference exactly as for a logic one (the draw requests differ: a failed comparison)", () => {
    expect(consequenceOf("draw_stream")).toEqual(consequenceOf("logic"));
    expect(consequenceOf("logic")).toEqual({ revoke: true, taint: true, counts_for_fallback: true });
  });
  it("only a reference limit is milder: it revokes, never taints and does not count towards the fallback", () => {
    expect(consequenceOf("reference_limit")).toEqual({ revoke: true, taint: false, counts_for_fallback: false });
  });
});
