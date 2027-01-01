// The thread budget and the number of routed Showdown processes of a native wave generation (ADR-032 section 1).
import { readdirSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { machineDifferences, type NativeProfile, parseNativeProfile } from "../src/native-profile.ts";
import { chooseRouted, DEFAULT_ROUTED, routedCores, threadBudget, WaveBudgetError } from "../src/native-wave-budget.ts";

const PROFILES = new URL("../../../config/native-play/", import.meta.url);
const profile = (file: string): NativeProfile => parseNativeProfile(JSON.parse(readFileSync(new URL(file, PROFILES), "utf8")));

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

describe("the settings files", () => {
  // As the play does it: a file names no thread total, so its writers have to fit the default one, whatever the machine has.
  it.each(readdirSync(PROFILES))("%s leaves the Rust pool a thread", (file) => {
    const { writers = 2 } = profile(file);
    // `auto` is never more than 12 (`RULES` of the training loop's `machine_sizes.py`).
    expect(threadBudget({ writers: writers === "auto" ? 12 : writers, routed: DEFAULT_ROUTED }).rust).toBeGreaterThanOrEqual(1);
  });

  it("has room for 15 writers and not for 16, also on a machine with 48 processors", () => {
    expect(threadBudget({ writers: 15, routed: DEFAULT_ROUTED }).rust).toBe(1);
    expect(() => threadBudget({ writers: 16, routed: DEFAULT_ROUTED })).toThrow("the writers and the routed processes leave the Rust pool no thread");
  });

  it("has a file for an L4 with 12 processors, with two engine threads for each worker", () => {
    const l4 = profile("colab-l4-6-writers-6-threads-v3.json");
    expect(machineDifferences(l4, { logical_cpus: 12, gpu_name: "NVIDIA L4", gpu_memory_mib: 23034 })).toEqual([]);
    expect(Number(l4.native_threads) / Number(l4.native_workers)).toBe(2);
    expect(threadBudget({ writers: l4.writers as number, routed: DEFAULT_ROUTED }).rust).toBe(10);
  });

  it("has a file for a G4 with 48 processors, with two engine threads for each worker", () => {
    const g4 = profile("g4-12-writers-v1.json");
    expect(machineDifferences(g4, { logical_cpus: 48, gpu_name: "NVIDIA RTX PRO 6000 Blackwell Server Edition", gpu_memory_mib: 97887 })).toEqual([]);
    expect(Number(g4.native_threads) / Number(g4.native_workers)).toBe(2);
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
