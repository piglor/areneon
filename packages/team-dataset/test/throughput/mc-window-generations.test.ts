// The mc-window/4 plan and its verdict over the generations of every run: the plan's fields, each void rule, the four ratios, the cold breakdown and the K1 reading.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { evaluateGenerationWindow, evaluateWindow, type GenerationReport, type GenerationRun, planHashOf, readGenerationRuns, readWindowPlan, renderGenerationVerdict, type WindowPlanV4, WindowPlanError, WindowReportError } from "../../src/throughput/mc-window.ts";

const root = new URL("../../../../", import.meta.url);
const TEXT = readFileSync(new URL("config/throughput/mc-window-generations.json", root), "utf8");
const V3_TEXT = readFileSync(new URL("config/throughput/mc-window.json", root), "utf8");
const PLAN = readWindowPlan(TEXT) as WindowPlanV4;
const edit = (change: (plan: Record<string, unknown>) => void): string => {
  const plan = JSON.parse(TEXT) as Record<string, unknown>;
  change(plan);
  return JSON.stringify(plan);
};

describe("the committed mc-window/4 plan", () => {
  it("is one cold and six warm generations of at least 1,280 native games, three workers, two thread points, an explicit seat shadow, the cold ceilings and a 24 hour restart", () => {
    expect(PLAN).toMatchObject({
      format: "mc-window/4", generations: { cold: 1, warm: 6 }, min_native_games_per_generation: 1280, min_games: 2000, min_decisions: 28_000, native_workers: 3, repeats: 3, game_processes: [4, 6],
      seat_shadow: { rate_ppm: 100_000, seed: expect.any(Number) }, cold_fixed_cpu_ms_max: 60_000, cold_wall_ms_max: 180_000, restart_hours: 24, floor_permille: 10_000, amortised_floor_permille: 9500, audit_mode: "sampled:13",
    });
    expect(PLAN.native_threads).toHaveLength(2);
    expect(PLAN.planned_run_generations).toBe(200);
    expect(PLAN.shared_improvements.length).toBeGreaterThan(0);
  });
  it("has a stable plan hash that any field of the generations changes", () => {
    const hash = planHashOf(PLAN);
    expect(planHashOf(readWindowPlan(TEXT))).toBe(hash);
    expect(planHashOf({ ...PLAN, restart_hours: 12 })).not.toBe(hash);
    expect(planHashOf({ ...PLAN, seat_shadow: { rate_ppm: 100_000, seed: PLAN.seat_shadow.seed + 1 } })).not.toBe(hash);
    expect(planHashOf({ ...PLAN, shared_improvements: [] })).not.toBe(hash);
  });
  it("is closed: a missing or extra field, a wrong shape or a non-integer is refused", () => {
    expect(() => readWindowPlan(edit((p) => { delete p.restart_hours; }))).toThrow(/exactly its fields/);
    expect(() => readWindowPlan(edit((p) => { p.extra = 1; }))).toThrow(/exactly its fields/);
    for (const [key, bad] of [["generations", { cold: 2, warm: 6 }], ["generations", { cold: 1 }], ["generations", { cold: 1, warm: 0 }], ["generations", 7], ["seat_shadow", { rate_ppm: 1_000_001, seed: 1 }], ["seat_shadow", { rate_ppm: 1 }], ["seat_shadow", { rate_ppm: 5, seed: -1 }], ["cold_wall_ms_max", 1.5], ["cold_fixed_cpu_ms_max", 0], ["restart_hours", "24"], ["amortised_floor_permille", null]] as const) {
      expect(() => readWindowPlan(edit((p) => { p[key] = bad; })), `${key} ${JSON.stringify(bad)}`).toThrow(/generations are one cold/);
    }
    expect(() => readWindowPlan(edit((p) => { p.native_threads = [1, 2, 4]; }))).toThrow(/two points/);
    expect(() => readWindowPlan(edit((p) => { p.planned_run_generations = 6; }))).toThrow(/planned run is shorter/);
    expect(() => readWindowPlan(edit((p) => { p.shared_improvements = [""]; }))).toThrow(/list of names/);
    expect(() => readWindowPlan(edit((p) => { p.shared_improvements = "none"; }))).toThrow(/list of names/);
    expect(readWindowPlan(edit((p) => { p.shared_improvements = []; })).format).toBe("mc-window/4");
  });
});

describe("mc-window/3 plans", () => {
  it("still parse, keep their hash and are judged by the record verdict only", () => {
    const v3 = readWindowPlan(V3_TEXT);
    expect(v3.format).toBe("mc-window/3");
    expect(planHashOf(readWindowPlan(V3_TEXT))).toBe(planHashOf(v3));
    expect(planHashOf(v3)).not.toBe(planHashOf(PLAN));
    expect(() => evaluateWindow(PLAN, [])).toThrow(WindowPlanError);
    expect(evaluateWindow(v3, []).status).toBe("incomplete");
  });
  it("refuse the generation fields of the newer format", () => {
    const withExtra = JSON.stringify({ ...(JSON.parse(V3_TEXT) as object), generations: { cold: 1, warm: 6 } });
    expect(() => readWindowPlan(withExtra)).toThrow(/exactly its fields/);
  });
});

// Showdown generations cost 1,000,000 ms of CPU for 30,000 decisions (108,000 per host-core-hour); a native warm generation costs 100,000 (1,080,000: 10x).
const gen = (over: Partial<GenerationReport> = {}): GenerationReport => ({ games: 2000, native_games: 1280, decisions: 30_000, cpu_ms: 100_000, wall_ms: 50_000, shadow_games: 100, shadow_diffs: 0, audit_stride: 13, audit_checked: 2000, audit_eligible: 20_000, ...over });
const sdGen = (over: Partial<GenerationReport> = {}): GenerationReport => ({ games: 2000, native_games: 0, decisions: 30_000, cpu_ms: 1_000_000, wall_ms: 50_000, shadow_games: 0, shadow_diffs: 0, audit_stride: 0, audit_checked: 0, audit_eligible: 0, ...over });
interface Over { cold?: Partial<GenerationReport>; warm?: Partial<GenerationReport>; sdCold?: Partial<GenerationReport>; sdWarm?: Partial<GenerationReport> }
const runs = (over: Over = {}, plan: WindowPlanV4 = PLAN): GenerationRun[] => [
  ...plan.game_processes.flatMap((setting) => [1, 2, 3].map((n): GenerationRun => ({ run_id: `sd-${setting}-${n}`, arm: "showdown", setting, generations: [sdGen(over.sdCold), ...Array.from({ length: 6 }, () => sdGen(over.sdWarm))] }))),
  ...plan.native_threads.flatMap((setting) => [1, 2, 3].map((n): GenerationRun => ({ run_id: `nat-${setting}-${n}`, arm: "native-wave", setting, generations: [gen({ cpu_ms: 130_000, wall_ms: 150_000, ...over.cold }), ...Array.from({ length: 6 }, () => gen(over.warm))] }))),
];
const only = (verdict: ReturnType<typeof evaluateGenerationWindow>): string => verdict.reasons.join("\n");

describe("the verdict over generations", () => {
  it("gives the four ratios, the cold breakdown and a K1 pass at the floor", () => {
    const verdict = evaluateGenerationWindow(PLAN, runs());
    expect(verdict.status).toBe("go");
    expect(verdict.reasons).toEqual([]);
    expect(verdict.warm).toMatchObject({ permille: 10_000, native_rate: 1_080_000, showdown_rate: 108_000, native_setting: PLAN.native_threads[0], showdown_setting: PLAN.game_processes[0] });
    expect(verdict.all?.permille).toBe(9589);
    expect(verdict.cold).toMatchObject({ permille: 7692, native_rate: 830_769, showdown_rate: 108_000 });
    expect(verdict.amortised.map((a) => [a.generations, a.permille])).toEqual([[7, 9589], [100, 9970], [200, 9985]]);
    expect(verdict.k1).toEqual({ warm_ok: true, amortised_ok: true, ceilings_ok: true, pass: true });
    // fixed CPU: 130,000 less 50 ms per game over the cold generation's 2,000 games; fixed wall: 150,000 less 25 ms per game
    expect(verdict.cold_runs[0]).toEqual({ run_id: "nat-2-1", arm: "native-wave", setting: 2, cold_cpu_ms: 130_000, cold_wall_ms: 150_000, fixed_cpu_ms: 30_000, fixed_wall_ms: 100_000 });
    expect(verdict.cold_runs.find((c) => c.run_id === "sd-4-1")).toMatchObject({ fixed_cpu_ms: 0, fixed_wall_ms: 0 });
    expect([verdict.native_cold_fixed_cpu_ms_max, verdict.native_cold_fixed_wall_ms_max]).toEqual([30_000, 100_000]);
  });
  it("adds the plan's own run length to the amortised ratios, and charges a restart each restart_hours of generation wall time", () => {
    const plan = { ...PLAN, planned_run_generations: 50, restart_hours: 1 };
    expect(evaluateGenerationWindow(plan, runs({}, plan)).amortised.map((a) => a.generations)).toEqual([7, 50, 100]);
    // 100 generations of 64,286 ms mean wall are one restart in an hour: 30,000 ms of fixed CPU more than without it
    expect(evaluateGenerationWindow(plan, runs({}, plan)).amortised.find((a) => a.generations === 100)?.permille).toBe(9940);
    expect(evaluateGenerationWindow(PLAN, runs()).amortised.find((a) => a.generations === 100)?.permille).toBe(9970);
    expect(evaluateGenerationWindow({ ...PLAN, planned_run_generations: 7 }, runs()).amortised.map((a) => a.generations)).toEqual([7, 100]);
  });
  it("pairs each arm's best setting under the same measure", () => {
    const all = runs();
    const faster = all.map((r) => (r.arm === "native-wave" && r.setting === PLAN.native_threads[1] ? { ...r, generations: r.generations.map((g) => ({ ...g, cpu_ms: Math.floor(g.cpu_ms / 2) })) } : r));
    expect(evaluateGenerationWindow(PLAN, faster).warm).toMatchObject({ native_setting: PLAN.native_threads[1], permille: 20_000 });
    const quickerBaseline = all.map((r) => (r.arm === "showdown" && r.setting === PLAN.game_processes[1] ? { ...r, generations: r.generations.map((g) => ({ ...g, cpu_ms: Math.floor(g.cpu_ms / 2) })) } : r));
    expect(evaluateGenerationWindow(PLAN, quickerBaseline).warm).toMatchObject({ showdown_setting: PLAN.game_processes[1], permille: 5000 });
  });
  it("takes the median over the repeats of a setting", () => {
    const all = runs();
    const outlier = all.map((r) => (r.run_id === "nat-2-1" ? { ...r, generations: r.generations.map((g) => ({ ...g, cpu_ms: 100_000_000 })) } : r));
    expect(evaluateGenerationWindow(PLAN, outlier).warm?.permille).toBe(10_000);
  });

  describe("K1", () => {
    it("is not passed with a warm ratio below the floor", () => {
      const verdict = evaluateGenerationWindow(PLAN, runs({ warm: { cpu_ms: 101_000 } }));
      expect(verdict.status).toBe("no-go");
      expect(verdict.k1).toMatchObject({ warm_ok: false, ceilings_ok: true, pass: false });
    });
    it("is not passed with an amortised ratio below 9.5x at the planned run length even when the warm ratio is at the floor", () => {
      const plan = { ...PLAN, amortised_floor_permille: 9990 };
      const verdict = evaluateGenerationWindow(plan, runs({}, plan));
      expect(verdict.k1).toMatchObject({ warm_ok: true, amortised_ok: false, pass: false });
      expect(verdict.status).toBe("no-go");
    });
    it("is not passed with a cold fixed CPU above its ceiling, however good the ratios", () => {
      const verdict = evaluateGenerationWindow(PLAN, runs({ cold: { cpu_ms: 160_001 } }));
      expect(verdict.native_cold_fixed_cpu_ms_max).toBe(60_001);
      expect(verdict.k1).toMatchObject({ warm_ok: true, ceilings_ok: false, pass: false });
      expect(verdict.status).toBe("no-go");
      expect(evaluateGenerationWindow(PLAN, runs({ cold: { cpu_ms: 160_000 } })).k1.ceilings_ok).toBe(true);
    });
    it("is not passed with a cold fixed wall time above its ceiling", () => {
      const verdict = evaluateGenerationWindow(PLAN, runs({ cold: { wall_ms: 230_001 } }));
      expect(verdict.native_cold_fixed_wall_ms_max).toBe(180_001);
      expect(verdict.k1.ceilings_ok).toBe(false);
      expect(evaluateGenerationWindow(PLAN, runs({ cold: { wall_ms: 230_000 } })).k1.ceilings_ok).toBe(true);
    });
    it("holds the ceilings against every native run, not their median, and never against Showdown's cold generation", () => {
      const one = runs().map((r) => (r.run_id === "nat-4-3" ? { ...r, generations: [{ ...(r.generations[0] as GenerationReport), cpu_ms: 400_000 }, ...r.generations.slice(1)] } : r));
      expect(evaluateGenerationWindow(PLAN, one).k1.ceilings_ok).toBe(false);
      expect(evaluateGenerationWindow(PLAN, runs({ sdCold: { cpu_ms: 9_000_000, wall_ms: 9_000_000 } })).k1.ceilings_ok).toBe(true);
    });
    it("never lets a cold generation cheaper than its warm games count as a negative fixed cost", () => {
      expect(evaluateGenerationWindow(PLAN, runs({ cold: { cpu_ms: 50_000, wall_ms: 10_000 } })).native_cold_fixed_cpu_ms_max).toBe(0);
    });
    it("reads a baseline rate of 0 as no ratio", () => {
      const verdict = evaluateGenerationWindow(PLAN, runs({ sdWarm: { cpu_ms: 9e15 }, sdCold: { cpu_ms: 9e15 } }));
      expect(verdict.warm?.permille).toBeNull();
      expect(verdict.status).toBe("no-go");
    });
  });

  describe("a void window", () => {
    it("is void when a generation played fewer native games than the plan's", () => {
      const verdict = evaluateGenerationWindow(PLAN, runs({ warm: { native_games: 1279 } }));
      expect(verdict.status).toBe("void");
      expect(only(verdict)).toContain("nat-2-1 generation 2: 1279 natively played games, below 1280");
      expect(verdict).toMatchObject({ warm: null, all: null, cold: null, amortised: [] });
      expect(evaluateGenerationWindow(PLAN, runs({ cold: { native_games: 1279, cpu_ms: 130_000, wall_ms: 150_000 } })).reasons[0]).toContain("generation 1: 1279 natively played games");
    });
    it("applies the 2,000 games and 28,000 decisions to the total of the warm generations of a run, not to each", () => {
      // six warm generations of 1,280 games and 5,000 decisions: 7,680 games and 30,000 decisions in all
      expect(evaluateGenerationWindow(PLAN, runs({ warm: { games: 1280, decisions: 5000 }, sdWarm: { games: 1280, decisions: 5000 } })).status).not.toBe("void");
      expect(only(evaluateGenerationWindow(PLAN, runs({ warm: { games: 300, native_games: 300 } })))).toContain("the warm generations total 1800 games and 180000 decisions, below the protocol's 2000 and 28000");
      expect(only(evaluateGenerationWindow(PLAN, runs({ warm: { decisions: 4666 } })))).toContain("27996 decisions");
      expect(evaluateGenerationWindow(PLAN, runs({ warm: { decisions: 4667 } })).status).not.toBe("void");
      expect(evaluateGenerationWindow(PLAN, runs({ cold: { games: 10, decisions: 10, cpu_ms: 130_000, wall_ms: 150_000 } })).status).not.toBe("void");
      expect(evaluateGenerationWindow(PLAN, runs({ sdWarm: { decisions: 100 } })).status).toBe("void");
    });
    it("is void when the battle shadow is under max(5% of the native games, 64)", () => {
      expect(only(evaluateGenerationWindow(PLAN, runs({ warm: { native_games: 1280, shadow_games: 63 } })))).toContain("checked 63 games, below the floor of 64");
      expect(evaluateGenerationWindow(PLAN, runs({ warm: { native_games: 1280, shadow_games: 64 } })).status).toBe("go");
      expect(only(evaluateGenerationWindow(PLAN, runs({ warm: { native_games: 2000, shadow_games: 99 } })))).toContain("below the floor of 100");
      expect(evaluateGenerationWindow(PLAN, runs({ warm: { native_games: 2000, shadow_games: 100 } })).status).toBe("go");
    });
    it("is void on a single battle shadow difference", () => {
      const verdict = evaluateGenerationWindow(PLAN, runs({ cold: { shadow_diffs: 1, cpu_ms: 130_000, wall_ms: 150_000 } }));
      expect(verdict.status).toBe("void");
      expect(only(verdict)).toContain("generation 1: the battle shadow found 1 differences, not 0");
    });
    it("is void when a generation was audited in another mode, audited nothing, or sampled under the floor", () => {
      expect(only(evaluateGenerationWindow(PLAN, runs({ warm: { audit_stride: 0 } })))).toContain("audited in full mode, but the window plan's audit mode is sampled:13");
      expect(only(evaluateGenerationWindow(PLAN, runs({ warm: { audit_stride: 7 } })))).toContain("sampled:7");
      expect(only(evaluateGenerationWindow(PLAN, runs({ warm: { audit_checked: 0 } })))).toContain("no decision was audited");
      expect(only(evaluateGenerationWindow(PLAN, runs({ warm: { audit_checked: 1023 } })))).toContain("below the sampled audit's floor of 1024");
      expect(only(evaluateGenerationWindow(PLAN, runs({ warm: { audit_checked: 1999, audit_eligible: 40_000 } })))).toContain("floor of 2000");
      const full = { ...PLAN, audit_mode: "full" };
      expect(evaluateGenerationWindow(full, runs({ cold: { audit_stride: 0, audit_checked: 5, cpu_ms: 130_000, wall_ms: 150_000 }, warm: { audit_stride: 0, audit_checked: 5 } }, full)).status).toBe("go");
    });
    it("is void for an empty generation, a wrong generation count, an unknown setting and a repeated run id", () => {
      expect(only(evaluateGenerationWindow(PLAN, runs({ warm: { cpu_ms: 0 } })))).toContain("0 ms of CPU");
      const all = runs();
      const short = all.map((r, i) => (i === 0 ? { ...r, generations: r.generations.slice(1) } : r));
      expect(evaluateGenerationWindow(PLAN, short).reasons).toEqual(["sd-4-1: 6 generations, not the plan's 7"]);
      expect(evaluateGenerationWindow(PLAN, [...all, { ...(all[0] as GenerationRun), setting: 99 }]).reasons).toEqual(["sd-4-1: the run id appears twice", "sd-4-1: game_processes 99 is not a point of the plan"]);
      expect(evaluateGenerationWindow(PLAN, [...all, { ...(all[7] as GenerationRun), run_id: "x", setting: 99 }]).reasons).toEqual(["x: native_threads 99 is not a point of the plan"]);
    });
  });

  it("is incomplete while a setting has fewer runs than the plan's repeats", () => {
    const verdict = evaluateGenerationWindow(PLAN, runs().filter((r) => r.run_id !== "nat-4-3"));
    expect(verdict).toMatchObject({ status: "incomplete", reasons: ["native-wave 4: 2 runs of 3"], warm: null });
    expect(evaluateGenerationWindow(PLAN, []).reasons).toHaveLength(4);
  });

  it("prints the same record for the same input in any order, from whole numbers", () => {
    const text = renderGenerationVerdict(evaluateGenerationWindow(PLAN, runs()), PLAN);
    expect(renderGenerationVerdict(evaluateGenerationWindow(PLAN, [...runs()].reverse()), PLAN)).toBe(text);
    expect(renderGenerationVerdict(evaluateGenerationWindow(PLAN, runs()), PLAN)).toBe(text);
    const verdict = evaluateGenerationWindow(PLAN, runs());
    const numbers: number[] = [];
    JSON.stringify(verdict, (_key, value: unknown) => { if (typeof value === "number") numbers.push(value); return value; });
    expect(numbers.length).toBeGreaterThan(20);
    expect(numbers.every(Number.isInteger)).toBe(true);
    expect(text).toContain("**K1 PASS**");
    expect(text).toContain("| warm generations 2 to 7 | 10.000x | 2 | 1,080,000 | 4 | 108,000 |");
    expect(text).toContain("| amortised over 100 generations | 9.970x |");
    expect(text).toContain("| all 7 generations | 9.589x |");
    expect(text).toContain("| cold generation alone | 7.692x |");
    expect(text).toContain("| nat-2-1 | native-wave | 2 | 130,000 | 150,000 | 30,000 | 100,000 |");
    expect(text).toContain("Ceilings hold.");
    expect(text).toContain("Seat shadow: rate 100000 ppm");
    expect(text).toContain(`Plan hash: ${planHashOf(PLAN)}.`);
  });
  it("renders every status and the shared improvements, none included", () => {
    const void_ = renderGenerationVerdict(evaluateGenerationWindow(PLAN, runs({ warm: { shadow_diffs: 2 } })), PLAN);
    expect(void_).toContain("**WINDOW VOID**");
    expect(void_).toContain("- nat-2-1 generation 2: the battle shadow found 2 differences");
    expect(void_).not.toContain("## Ratios");
    expect(renderGenerationVerdict(evaluateGenerationWindow(PLAN, []), PLAN)).toContain("**INCOMPLETE**");
    const plan = { ...PLAN, shared_improvements: [] };
    const breached = renderGenerationVerdict(evaluateGenerationWindow(plan, runs({ cold: { cpu_ms: 400_000 } }, plan)), plan);
    expect(breached).toContain("**K1 NOT PASSED**");
    expect(breached).toContain("Ceilings BREACHED.");
    expect(breached).toContain("Shared improvements: none.");
    expect(renderGenerationVerdict(evaluateGenerationWindow(PLAN, runs()), PLAN)).toContain(`Shared improvements: ${PLAN.shared_improvements.join("; ")}.`);
  });
});

describe("readGenerationRuns", () => {
  it("returns well-formed runs and refuses any other shape", () => {
    const good = runs();
    expect(readGenerationRuns(JSON.parse(JSON.stringify(good)) as unknown)).toEqual(good);
    expect(() => readGenerationRuns({})).toThrow(WindowReportError);
    expect(() => readGenerationRuns([{ ...(good[0] as object), extra: 1 }])).toThrow(/exactly a run_id/);
    expect(() => readGenerationRuns([{ ...(good[0] as object), arm: "other" }])).toThrow(/exactly a run_id/);
    expect(() => readGenerationRuns([{ ...(good[0] as object), setting: 0 }])).toThrow(/exactly a run_id/);
    expect(() => readGenerationRuns([{ ...(good[0] as object), generations: 1 }])).toThrow(/exactly a run_id/);
    expect(() => readGenerationRuns([{ ...(good[0] as GenerationRun), generations: [{ ...gen(), cpu_ms: 1.5 }] }])).toThrow(/sd-4-1: a generation has exactly/);
    expect(() => readGenerationRuns([{ ...(good[0] as GenerationRun), generations: [{ ...gen(), extra: 1 }] }])).toThrow(/a generation has exactly/);
    expect(() => readGenerationRuns([{ ...(good[0] as GenerationRun), generations: [{ ...gen(), cpu_ms: -1 }] }])).toThrow(/a generation has exactly/);
    expect(() => readGenerationRuns([{ ...(good[0] as GenerationRun), generations: [null] }])).toThrow(/a generation has exactly/);
  });
});
