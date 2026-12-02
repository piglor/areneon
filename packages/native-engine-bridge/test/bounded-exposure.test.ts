// The bounded-exposure report (ADR-031 section 3): for a defect class rarer than the shadow can monitor, the expected number of
// contaminated native games is at most p_bound times the native games, reported per run; p_bound comes from the admission corpus.
import { describe, expect, it } from "vitest";
import { boundedExposure, corpusBoundPpb, StandingError, sumBounded } from "../src/index.ts";

describe("corpusBoundPpb", () => {
  it("is the rule of three: zero differences in n battles bound the per-battle rate by 3/n at 95%", () => {
    expect(corpusBoundPpb(20_000, 0)).toBe(150_000); // 1.5e-4, ADR-031 erratum E31.1
    expect(corpusBoundPpb(200_000, 0)).toBe(15_000); // 1.5e-5 at the full tier
    expect(corpusBoundPpb(7, 0)).toBe(428_571_429); // rounded up
  });
  it("refuses a corpus with a difference or no battle: the bound does not apply", () => {
    expect(() => corpusBoundPpb(20_000, 1)).toThrow(StandingError);
    expect(() => corpusBoundPpb(0, 0)).toThrow(StandingError);
    expect(() => corpusBoundPpb(1.5, 0)).toThrow(StandingError);
  });
});

describe("boundedExposure", () => {
  it("is p_bound times the native games, rounded up (the expected contaminated games cannot exceed it)", () => {
    expect(boundedExposure(10_000, 150_000)).toEqual({ native_games: 10_000, p_bound_ppb: 150_000, max_expected_contaminated: 2 });
    expect(boundedExposure(0, 150_000)).toEqual({ native_games: 0, p_bound_ppb: 150_000, max_expected_contaminated: 0 });
    expect(boundedExposure(1, 150_000).max_expected_contaminated).toBe(1);
  });
  it("refuses a negative or fractional count and a bound outside 0..10^9", () => {
    for (const [games, p] of [[-1, 1], [1.5, 1], [1, -1], [1, 1_000_000_001], [1, 0.5]] as const) expect(() => boundedExposure(games, p)).toThrow(StandingError);
  });
});

describe("sumBounded", () => {
  it("adds the native games of the run's generations under one bound and recomputes the maximum from the sum", () => {
    const parts = [boundedExposure(3_000, 150_000), boundedExposure(3_000, 150_000)];
    expect(sumBounded(parts)).toEqual({ native_games: 6_000, p_bound_ppb: 150_000, max_expected_contaminated: 1 });
    // Rounding the parts up and adding (1 + 1) would overstate the run: the sum is what is reported.
    expect(parts.reduce((n, p) => n + p.max_expected_contaminated, 0)).toBe(2);
  });
  it("uses the loosest bound when generations carry different ones (the corpus a ledger rests on can change within a run)", () => {
    const out = sumBounded([boundedExposure(1_000, 15_000), boundedExposure(1_000, 150_000)]);
    expect(out).toEqual({ native_games: 2_000, p_bound_ppb: 150_000, max_expected_contaminated: 1 });
  });
  it("is empty for no generation", () => {
    expect(sumBounded([])).toEqual({ native_games: 0, p_bound_ppb: 0, max_expected_contaminated: 0 });
  });
});
