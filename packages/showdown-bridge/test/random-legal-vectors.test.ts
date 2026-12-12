import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { buildVectors, VECTORS_FILE } from "../scripts/random-legal-vectors.ts";

describe("the random-legal vectors the native loop is tested against (ADR-032, MC-3)", () => {
  it("are what the TS reference regenerates in memory", () => {
    const committed = JSON.parse(readFileSync(VECTORS_FILE, "utf8")) as unknown;
    expect(committed).toEqual(buildVectors());
  });

  it("cover a rejected draw, a pending-only list and a mixed list", () => {
    const v = buildVectors();
    // A bound whose first draw is rejected leaves the state two steps on, not one: next differs from a single step.
    const single = (s: number) => (s + 0x6d2b79f5) >>> 0;
    expect(v.below.some((c) => c.next !== single(c.state))).toBe(true);
    expect(v.pick.some((c) => c.candidates.every((x) => x.pending))).toBe(true);
    expect(v.pick.some((c) => c.candidates.some((x) => x.pending) && c.candidates.some((x) => !x.pending))).toBe(true);
  });
});
