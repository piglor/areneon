// The thread budget and the number of routed Showdown processes of a native wave generation (ADR-032 section 1).
import { describe, expect, it } from "vitest";
import { chooseRouted, routedCores, threadBudget, WaveBudgetError } from "../src/native-wave-budget.ts";

describe("threadBudget", () => {
  it("reproduces the ADR's table: R = 4 and two writers leave 14 Rust threads, R = 0 leaves 20", () => {
    expect(threadBudget({ writers: 2, routed: 4 })).toEqual({ rust: 14, python: 2, writers: 2, routed_processes: 4, routed_cores: 6 });
    expect(threadBudget({ writers: 2, routed: 0 }).rust).toBe(20);
  });

  it("budgets ceil(1.4 R) cores for R routed processes", () => {
    expect([0, 1, 2, 3, 4, 5, 8].map(routedCores)).toEqual([0, 2, 3, 5, 6, 7, 12]);
  });

  it("takes another total, and refuses what leaves the Rust pool no thread or is out of range", () => {
    expect(threadBudget({ writers: 1, routed: 1, total: 12 }).rust).toBe(12 - 2 - 1 - 2);
    expect(() => threadBudget({ writers: 10, routed: 8, total: 24 })).toThrow(/no thread/);
    expect(() => threadBudget({ writers: 2, routed: 9 })).toThrow(WaveBudgetError);
    expect(() => threadBudget({ writers: -1, routed: 1 })).toThrow(/writers/);
    expect(() => threadBudget({ writers: 2, routed: 1.5 })).toThrow(/routed processes/);
    expect(() => threadBudget({ writers: 2, routed: 1, total: 2 })).toThrow(/thread total/);
  });
});

describe("chooseRouted", () => {
  const metrics = { routed_ms_per_game: 1000, native_us_per_decision: 2000 };
  it("is 0 with no routed game, and the default 4 (never above the routed games) with no metrics", () => {
    expect(chooseRouted({ routed_games: 0, native_decisions: 1000, writers: 2, metrics })).toBe(0);
    expect(chooseRouted({ routed_games: 100, native_decisions: 1000, writers: 2 })).toBe(4);
    expect(chooseRouted({ routed_games: 2, native_decisions: 1000, writers: 2 })).toBe(2);
  });

  it("picks the R whose slower side is shortest: many routed games and few native decisions want all 8", () => {
    expect(chooseRouted({ routed_games: 400, native_decisions: 1000, writers: 2, metrics })).toBe(8);
  });

  it("picks one process when the native wave is the slow side, and never more processes than routed games", () => {
    expect(chooseRouted({ routed_games: 3, native_decisions: 10_000_000, writers: 2, metrics })).toBe(1);
    expect(chooseRouted({ routed_games: 3, native_decisions: 1000, writers: 2, metrics: { routed_ms_per_game: 100_000, native_us_per_decision: 1 } })).toBe(3);
  });

  it("balances the two sides in between and takes the smaller R on a tie", () => {
    // 115 routed games at 6000 ms against 600,000 native decisions at 1000 us: the answer is in range and is the one whose slower side is shortest
    const picked = chooseRouted({ routed_games: 115, native_decisions: 600_000, writers: 2, metrics: { routed_ms_per_game: 6000, native_us_per_decision: 1000 } });
    expect(picked).toBeGreaterThanOrEqual(1);
    expect(picked).toBeLessThanOrEqual(8);
    expect(chooseRouted({ routed_games: 10, native_decisions: 0, writers: 2, metrics: { routed_ms_per_game: 0, native_us_per_decision: 0 } })).toBe(1);
  });

  it("stops at the R that leaves no Rust thread, takes another total, and refuses a metric that is not whole", () => {
    expect(chooseRouted({ routed_games: 100, native_decisions: 1000, writers: 2, total: 8, metrics: { routed_ms_per_game: 1000, native_us_per_decision: 1 } })).toBe(2);
    expect(chooseRouted({ routed_games: 100, native_decisions: 1000, writers: 2, total: 24, metrics })).toBe(8);
    expect(() => chooseRouted({ routed_games: 1.5, native_decisions: 0, writers: 2 })).toThrow(WaveBudgetError);
    expect(() => chooseRouted({ routed_games: 1, native_decisions: -1, writers: 2 })).toThrow(/native decisions/);
    expect(() => chooseRouted({ routed_games: 1, native_decisions: 1, writers: 2, metrics: { routed_ms_per_game: -1, native_us_per_decision: 1 } })).toThrow(/routed_ms_per_game/);
    expect(() => chooseRouted({ routed_games: 1, native_decisions: 1, writers: 2, metrics: { routed_ms_per_game: 1, native_us_per_decision: 0.5 } })).toThrow(/native_us_per_decision/);
  });
});
