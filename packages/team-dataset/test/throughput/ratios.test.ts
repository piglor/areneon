// The M-A ratios: exact on hand-made runs (the effective ratio from the two measured rates, the same-pool ratio from the attribution
// the module states), and the refusals to give a figure.
import { readFileSync } from "node:fs";
import type { ThroughputRecord } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import type { LoopPlay } from "../../src/throughput/loop-play.ts";
import { computeRatios, renderRatios, type Run } from "../../src/throughput/ratios.ts";

const SAMPLE = JSON.parse(readFileSync(new URL("../../../../fixtures/contracts/v1/throughput-record/valid/showdown-idle-4-processes.json", import.meta.url), "utf8")) as ThroughputRecord;

/** A valid record of the sample with the numbers the ratios read; the arm id is the one the ratios key on. */
const run = (arm: string, id: string, cpuMs: number, decisions: number, play: LoopPlay | null = null, extra: { valid?: boolean; commit?: string; workerMs?: number; params?: number } = {}): Run => ({
  record: {
    ...SAMPLE,
    run_id: id,
    valid: extra.valid ?? true,
    code: { ...SAMPLE.code, commit: extra.commit ?? SAMPLE.code.commit },
    report: { ...SAMPLE.report, arm: { ...SAMPLE.report.arm, id: arm, parameters: [{ name: "policy_workers", value: extra.params ?? 1 }, { name: "game_processes", value: 1 }] }, counts: { ...SAMPLE.report.counts, decisions } },
    cpu: { ...SAMPLE.cpu, total_ms: cpuMs, by_role: [{ role: "game_process", processes: 1, cpu_ms: cpuMs - (extra.workerMs ?? 0), peak_rss_bytes: 1 }, ...(extra.workerMs === undefined ? [] : [{ role: "policy_worker", processes: 1, cpu_ms: extra.workerMs, peak_rss_bytes: 1 }])] },
    rates: { ...SAMPLE.rates, decisions_per_core_hour: Math.floor((decisions * 3_600_000) / cpuMs) },
  },
  play,
});

/** 8 native games of 100 decisions, 2 routed ones of 100, a shadow sample of 1 game. */
const play = (over: Partial<LoopPlay["native"] & object> = {}, engines: LoopPlay["per_game"] = [...Array.from({ length: 8 }, (_, game) => ({ game, engine: "native" as const, decisions: 100 })), ...[8, 9].map((game) => ({ game, engine: "showdown" as const, decisions: 100 }))]): LoopPlay => ({
  format: "loop-play/1", arm: "native-loop", games: 10, decisions: 1000, committed_attempt: 1, attempts: 1,
  native: { native_games: 8, routed_games: 2, shadow_games: 1, divergences: 0, ...over }, per_game: engines,
});

describe("computeRatios", () => {
  it("takes the M-B arm as the native arm, and does not mix it with the M-A one", () => {
    const only = computeRatios([run("showdown", "sd1", 100_000, 1000), run("native-loop-probe", "mb1", 40_000, 1000, play())]);
    expect(only).toMatchObject({ runs_native: 1, effective_permille: 2500 });
    expect(only.notes).toEqual([]);
    const mixed = computeRatios([run("showdown", "sd1", 100_000, 1000), run("native-loop-probe", "mb1", 40_000, 1000, play()), run("native-loop", "nat1", 40_000, 1000, play())]);
    expect(mixed.notes).toContain("NOT COMPARABLE: the native runs are of both the M-A and the M-B arm");
  });

  it("gives the effective ratio from the two medians and the same-pool ratio from the attribution, exactly", () => {
    const report = computeRatios([
      run("showdown", "sd1", 100_000, 1000),
      run("native-loop", "nat1", 40_000, 1000, play()),
    ]);
    expect(report).toMatchObject({ runs_showdown: 1, runs_native: 1, showdown_rate_median: 36_000, native_rate_median: 90_000, effective_permille: 2500, showdown_cpu_ms_per_decision_milli: 100_000 });
    // Showdown's CPU for the 200 routed and 100 estimated shadow decisions is 30,000 ms: 10,000 ms are left for the 800 native decisions, which Showdown prices at 80,000 ms.
    expect(report.same_pool).toEqual([{ native_games: 8, native_decisions: 800, routed_decisions: 200, shadow_decisions_estimate: 100, attributed_native_cpu_ms: 10_000, ratio_permille: 8000, reason: null }]);
    expect(report.same_pool_median_permille).toBe(8000);
    expect(report.routed_share_ppm).toEqual([200_000]);
    expect(report.shadow).toEqual([{ games: 1, divergences: 0 }]);
    expect(report.notes).toEqual([]);
  });

  it("takes medians over the valid runs and leaves void runs out, with a note", () => {
    const report = computeRatios([
      run("showdown", "sd1", 100_000, 1000), run("showdown", "sd2", 200_000, 1000), run("showdown", "sd3", 50_000, 1000, null, { valid: false }),
      run("native-loop", "nat1", 40_000, 1000, play()),
    ]);
    expect(report.runs_showdown).toBe(2);
    expect(report.showdown_rate_median).toBe(27_000); // the mean of the two middle values, truncated: (36,000 + 18,000) / 2
    expect(report.notes).toContain("1 void run left out");
  });

  it("gives no same-pool figure when the attribution leaves no CPU, no valid Showdown run or no native decision, and says why", () => {
    const eaten = computeRatios([run("showdown", "sd1", 100_000, 1000), run("native-loop", "nat1", 30_000, 1000, play())]);
    expect(eaten.same_pool[0]).toMatchObject({ ratio_permille: null, reason: "the CPU attributed to the routed games and shadow replays exceeds the arm's", attributed_native_cpu_ms: 0 });
    expect(eaten.same_pool_median_permille).toBeNull();
    const alone = computeRatios([run("native-loop", "nat1", 40_000, 1000, play())]);
    expect(alone.same_pool[0]?.reason).toBe("no valid Showdown run");
    expect(alone.effective_permille).toBeNull();
    const none = computeRatios([run("showdown", "sd1", 100_000, 1000), run("native-loop", "nat1", 40_000, 1000, play({ native_games: 0, routed_games: 10, shadow_games: 0 }, [{ game: 0, engine: "showdown", decisions: 100 }]))]);
    expect(none.same_pool[0]?.reason).toBe("the arm played no decision natively");
  });

  it("says when a native run has no sidecar and when the runs are not comparable", () => {
    const report = computeRatios([run("showdown", "sd1", 100_000, 1000, null, { commit: "e".repeat(40) }), run("native-loop", "nat1", 40_000, 1000, null)]);
    expect(report.same_pool).toEqual([]);
    expect(report.notes.join("\n")).toContain("nat1: no loop-play.json");
    expect(report.notes).toContain("NOT COMPARABLE: the runs differ in commit");
  });
});

describe("renderRatios", () => {
  it("states both ratios, the routed share, the shadow result and the attribution's one assumption", () => {
    const text = renderRatios(computeRatios([run("showdown", "sd1", 100_000, 1000), run("native-loop", "nat1", 40_000, 1000, play())]));
    expect(text).toContain("2.50x (90,000 against 36,000)");
    expect(text).toContain("| same admitted pool, ATTRIBUTED upward-biased estimate (see below), median over native runs | 8.00x |");
    expect(text).toContain("Routed to Showdown, share of the plan's games (ppm): 200,000.");
    expect(text).toContain("Shadow replays (games, divergences) per native run: 1/0.");
    expect(text).toContain("same CPU per decision wherever it runs");
    expect(text).toContain("ONLY measured number");
    expect(renderRatios(computeRatios([]))).toContain("n/a");
  });
});

describe("the attribution's prices and the refusals", () => {
  it("prices shadow-replay decisions at Showdown's CPU per decision without the policy worker, routed ones at the full price", () => {
    // Showdown: 100,000 ms for 1000 decisions, 40,000 of it the policy worker: 100 ms per decision, 60 ms without the worker.
    const report = computeRatios([run("showdown", "sd1", 100_000, 1000, null, { workerMs: 40_000 }), run("native-loop", "nat1", 40_000, 1000, play())]);
    // 200 routed x 100 ms + 100 shadow x 60 ms = 26,000 ms; 14,000 ms are left for the 800 native decisions, which Showdown prices at 80,000 ms.
    expect(report.same_pool[0]).toMatchObject({ attributed_native_cpu_ms: 14_000, ratio_permille: 5714 });
  });

  it("refuses a native run whose sidecar disagrees with its record on the decisions", () => {
    const wrong = { ...play(), decisions: 999 };
    const report = computeRatios([run("showdown", "sd1", 100_000, 1000), run("native-loop", "nat1", 40_000, 1000, wrong)]);
    expect(report.same_pool).toEqual([]);
    expect(report.notes.join("\n")).toContain("nat1: REFUSED");
  });

  it("says when the arms differ in policy workers", () => {
    const report = computeRatios([run("showdown", "sd1", 100_000, 1000), run("native-loop", "nat1", 40_000, 1000, play(), { params: 2 })]);
    expect(report.notes).toContain("NOT COMPARABLE: the arms differ in policy_workers");
  });
});
