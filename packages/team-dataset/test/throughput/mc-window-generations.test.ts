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
      format: "mc-window/4", generations: { cold: 1, warm: 6 }, min_native_games_per_generation: 1280, min_games: 2000, min_decisions: 28_000, native_workers: 3, service_slots: 512, repeats: 3, game_processes: [4, 6],
      seat_shadow: { rate_ppm: 100_000, seed: expect.any(Number) }, cold_fixed_cpu_ms_max: 60_000, cold_fixed_wall_ms_max: 180_000, restart_hours: 24, floor_permille: 10_000, amortised_floor_permille: 9500, audit_mode: "sampled:13",
    });
    expect(PLAN.native_threads).toHaveLength(2);
    expect(PLAN.planned_run_generations).toBe(200);
    expect(PLAN.amortised_generations).toEqual([100]);
    expect(PLAN.shared_improvements.length).toBeGreaterThan(0);
  });
  it("has a stable plan hash that any field of the generations changes", () => {
    const hash = planHashOf(PLAN);
    expect(planHashOf(readWindowPlan(TEXT))).toBe(hash);
    expect(planHashOf({ ...PLAN, restart_hours: 12 })).not.toBe(hash);
    expect(planHashOf({ ...PLAN, seat_shadow: { rate_ppm: 100_000, seed: PLAN.seat_shadow.seed + 1 } })).not.toBe(hash);
    expect(planHashOf({ ...PLAN, shared_improvements: [] })).not.toBe(hash);
    expect(planHashOf({ ...PLAN, service_slots: 64 })).not.toBe(hash);
  });
  it("is closed: a missing or extra field, a wrong shape or a non-integer is refused", () => {
    expect(() => readWindowPlan(edit((p) => { delete p.restart_hours; }))).toThrow(/exactly its fields/);
    expect(() => readWindowPlan(edit((p) => { p.extra = 1; }))).toThrow(/exactly its fields/);
    for (const [key, bad] of [["generations", { cold: 2, warm: 6 }], ["generations", { cold: 1 }], ["generations", { cold: 1, warm: 0 }], ["generations", 7], ["seat_shadow", { rate_ppm: 1_000_001, seed: 1 }], ["seat_shadow", { rate_ppm: 1 }], ["seat_shadow", { rate_ppm: 5, seed: -1 }], ["cold_fixed_wall_ms_max", 1.5], ["cold_fixed_cpu_ms_max", 0], ["restart_hours", "24"], ["amortised_floor_permille", null]] as const) {
      expect(() => readWindowPlan(edit((p) => { p[key] = bad; })), `${key} ${JSON.stringify(bad)}`).toThrow(/generations are one cold/);
    }
    expect(() => readWindowPlan(edit((p) => { delete p.service_slots; }))).toThrow(/exactly its fields/);
    for (const bad of [0, -1, 1.5, "512", null, 1025]) expect(() => readWindowPlan(edit((p) => { p.service_slots = bad; })), String(bad)).toThrow(/service_slots/);
    expect(readWindowPlan(edit((p) => { p.service_slots = 1024; })).format).toBe("mc-window/4");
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
      const verdict = evaluateGenerationWindow(PLAN, runs({ sdCold: { decisions: 0 } }));
      expect(verdict.cold?.permille).toBeNull();
      expect(verdict.warm?.permille).toBe(10_000);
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
      expect(evaluateGenerationWindow(PLAN, runs({ cold: { decisions: 10, cpu_ms: 130_000, wall_ms: 150_000 } })).status).not.toBe("void");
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
      expect(evaluateGenerationWindow(PLAN, [...all, { ...(all[0] as GenerationRun), setting: 99 }]).reasons).toEqual(["sd-4-1: game_processes 99 is not a point of the plan", "sd-4-1: the run id appears twice"]);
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
    const timed = [{ ...(good[0] as GenerationRun), generations: [{ ...gen(), audit_ms: 5 }, { ...gen(), audit_ms: 5, audit_sheet_ms: 0 }] }];
    expect(readGenerationRuns(timed)).toEqual(timed);
    expect(() => readGenerationRuns([{ ...(good[0] as GenerationRun), generations: [{ ...gen(), audit_sheet_ms: 0.5 }] }])).toThrow(/a generation has exactly/);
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

const bump = (all: GenerationRun[], pick: (r: GenerationRun) => boolean, change: (generations: GenerationReport[]) => GenerationReport[]): GenerationRun[] => all.map((r) => (pick(r) ? { ...r, generations: change(r.generations) } : r));
const withCpu = (cold: number | null, warm: number | null) => (generations: GenerationReport[]): GenerationReport[] => generations.map((g, i) => ({ ...g, cpu_ms: i === 0 ? (cold ?? g.cpu_ms) : (warm ?? g.cpu_ms) }));

describe("one setting per arm", () => {
  it("uses the warm-best setting of each arm for every ratio and for K1, even where another setting is best under another measure", () => {
    const [nA, nB] = PLAN.native_threads as [number, number];
    const [sA, sB] = PLAN.game_processes as [number, number];
    // native nA: best warm (100,000) but a 600,000 cold generation; nB: 101,000 warm and 130,000 cold, so best over all 7, amortised and cold
    let all = bump(runs(), (r) => r.arm === "native-wave" && r.setting === nA, withCpu(600_000, null));
    all = bump(all, (r) => r.arm === "native-wave" && r.setting === nB, withCpu(null, 101_000));
    // showdown sB: best warm (1,000,000 against sA's 1,200,000) but a 5,000,000 cold generation, so sA is best over all 7, amortised and cold
    all = bump(all, (r) => r.arm === "showdown" && r.setting === sA, withCpu(null, 1_200_000));
    all = bump(all, (r) => r.arm === "showdown" && r.setting === sB, withCpu(5_000_000, null));
    const verdict = evaluateGenerationWindow(PLAN, all);
    const points = [verdict.warm, verdict.all, verdict.cold, ...verdict.amortised];
    expect(points.map((p) => [p?.native_setting, p?.showdown_setting])).toEqual(points.map(() => [nA, sB]));
    expect(verdict.k1.warm_ok).toBe(true);
  });
});

describe("determinism and report invariants", () => {
  it("gives the same void verdict, reasons sorted, for the runs in any order", () => {
    const all = bump(runs(), (r) => r.run_id === "nat-4-2" || r.run_id === "nat-2-3" || r.run_id === "sd-6-1", (g) => g.map((x, i) => (i === 3 ? { ...x, cpu_ms: 0 } : x)));
    const forward = evaluateGenerationWindow(PLAN, all);
    expect(forward.status).toBe("void");
    expect(forward.reasons).toHaveLength(3);
    expect(evaluateGenerationWindow(PLAN, [...all].reverse())).toEqual(forward);
    expect(forward.reasons).toEqual([...forward.reasons].sort());
  });
  it("is void on counts that cannot be true", () => {
    const bad = (pick: string, change: Partial<GenerationReport>): string => only(evaluateGenerationWindow(PLAN, bump(runs(), (r) => r.run_id === pick, (g) => g.map((x, i) => (i === 2 ? { ...x, ...change } : x)))));
    expect(bad("nat-2-1", { native_games: 2001 })).toContain("nat-2-1 generation 3: 2001 natively played games of 2000 games");
    expect(bad("nat-2-1", { shadow_games: 1281 })).toContain("nat-2-1 generation 3: the battle shadow checked 1281 games of 1280 native games");
    expect(bad("nat-2-1", { audit_checked: 20_001 })).toContain("nat-2-1 generation 3: 20001 decisions audited of 20000 eligible");
    for (const change of [{ native_games: 1 }, { shadow_games: 1 }, { shadow_diffs: 1 }, { audit_stride: 13 }, { audit_checked: 1 }, { audit_eligible: 1 }]) {
      expect(bad("sd-4-1", change), JSON.stringify(change)).toContain("sd-4-1 generation 3: a Showdown run reports no native, shadow or audit counts");
    }
    expect(bad("nat-2-1", {})).toBe("");
  });
  it("refuses more runs of a setting than the plan's repeats", () => {
    const all = runs();
    const verdict = evaluateGenerationWindow(PLAN, [...all, { ...(all[8] as GenerationRun), run_id: "nat-2-4" }]);
    expect(verdict.status).toBe("void");
    expect(verdict.reasons).toEqual(["native-wave 2: 4 runs, more than the plan's 3"]);
  });
});

describe("exact gate arithmetic", () => {
  const warmAt = (cpu: number) => runs({ warm: { cpu_ms: cpu } });
  it("passes the warm floor at exactly 10x and fails one CPU ms above it, over the sum of the warm generations", () => {
    // native 6 x 100,000 = 600,000 ms for the 180,000 decisions of Showdown's 6,000,000: exactly 10x
    expect(evaluateGenerationWindow(PLAN, warmAt(100_000)).k1.warm_ok).toBe(true);
    const one = bump(runs(), (r) => r.arm === "native-wave", (g) => g.map((x, i) => (i === 6 ? { ...x, cpu_ms: 100_001 } : x)));
    const verdict = evaluateGenerationWindow(PLAN, one);
    expect(verdict.k1.warm_ok).toBe(false);
    expect(verdict.warm?.permille).toBe(9999);
  });
  it("decides on totals past 2^53 ms without rounding", () => {
    const huge = (cpu: number) => bump(runs(), (r) => r.arm === "showdown", withCpu(null, 9_000_000_000_000_000)).map((r) => (r.arm === "native-wave" ? { ...r, generations: withCpu(130_000, cpu)(r.generations) } : r));
    expect(evaluateGenerationWindow(PLAN, huge(900_000_000_000_000)).k1.warm_ok).toBe(true);
    const over = huge(900_000_000_000_000).map((r) => (r.arm === "native-wave" ? { ...r, generations: r.generations.map((g, i) => (i === 6 ? { ...g, cpu_ms: 900_000_000_000_001 } : g)) } : r));
    expect(evaluateGenerationWindow(PLAN, over).k1.warm_ok).toBe(false);
  });
  it("charges a restart exactly when the run's wall time reaches restart_hours, and no sooner", () => {
    const plan = { ...PLAN, restart_hours: 1, amortised_generations: [100] } as WindowPlanV4;
    const wall = (warm: number) => runs({ cold: { cpu_ms: 130_000, wall_ms: 150_000 }, warm: { wall_ms: warm } }, plan);
    // 100 generations at the mean wall time of 7 generations of 252,000 ms in all is exactly one hour of 3,600,000 ms per 7 x ... one restart
    const at = (warm: number) => evaluateGenerationWindow(plan, wall(warm)).amortised.find((a) => a.generations === 100)?.permille;
    expect(at(17_000)).toBe(9940);
    expect(at(16_999)).toBe(9970);
  });
  it("names its cold ceiling as the cold FIXED wall and takes every native run against it", () => {
    expect(readWindowPlan(edit((p) => { p.cold_fixed_wall_ms_max = 180_000; })).format).toBe("mc-window/4");
  });
});

describe("the run's own rules in the plan", () => {
  it("carries the CPU tolerance, the cost run's generations and the generation timeout, whole numbers, with a tolerance of at most 1000 parts per thousand", () => {
    expect(PLAN).toMatchObject({ cpu_tolerance_permille: 20, cpu_tolerance_floor_ms: 1000, full_audit_cost_generations: 5, generation_timeout_minutes: 240 });
    for (const key of ["cpu_tolerance_permille", "cpu_tolerance_floor_ms", "full_audit_cost_generations", "generation_timeout_minutes"]) {
      expect(() => readWindowPlan(edit((p) => { Reflect.deleteProperty(p, key); })), key).toThrow(/exactly its fields/);
      expect(() => readWindowPlan(edit((p) => { p[key] = 1.5; })), key).toThrow(/generations are one cold/);
    }
    expect(() => readWindowPlan(edit((p) => { p.cpu_tolerance_permille = 1001; }))).toThrow(/CPU tolerance/);
    expect(() => readWindowPlan(edit((p) => { p.generation_timeout_minutes = 0; }))).toThrow(/generations are one cold/);
    expect(planHashOf({ ...PLAN, cpu_tolerance_floor_ms: 999 })).not.toBe(planHashOf(PLAN));
  });
  it("lets a run carry its teardown, closed, and ignores it in the verdict", () => {
    const run = { run_id: "a", arm: "showdown", setting: 4, generations: [], teardown: { cpu_ms: 3, wall_ms: 4 } };
    expect(readGenerationRuns([run])).toEqual([run]);
    expect(() => readGenerationRuns([{ ...run, teardown: { cpu_ms: 3 } }])).toThrow(/teardown has exactly/);
    expect(() => readGenerationRuns([{ ...run, teardown: { cpu_ms: -1, wall_ms: 4 } }])).toThrow(/teardown has exactly/);
    expect(() => readGenerationRuns([{ ...run, teardown: null }])).toThrow(/teardown has exactly/);
  });
});

describe("the plan's lengths and limits", () => {
  it("takes the first amortised length from the generations and the rest from the plan, with no length in code", () => {
    const plan = { ...PLAN, amortised_generations: [150], planned_run_generations: 300 } as WindowPlanV4;
    expect(evaluateGenerationWindow(plan, runs({}, plan)).amortised.map((a) => a.generations)).toEqual([7, 150, 300]);
    const none = { ...PLAN, amortised_generations: [] } as WindowPlanV4;
    expect(evaluateGenerationWindow(none, runs({}, none)).amortised.map((a) => a.generations)).toEqual([7, 200]);
  });
  it("is refused with a bad amortised list, an even repeat count or a shadow share above 1000", () => {
    for (const bad of [[6], [100, 100], "100", [1.5]]) expect(() => readWindowPlan(edit((p) => { p.amortised_generations = bad; })), JSON.stringify(bad)).toThrow(/amortised/);
    expect(() => readWindowPlan(edit((p) => { p.repeats = 2; }))).toThrow(/odd/);
    expect(() => readWindowPlan(edit((p) => { p.shadow_min_share_permille = 1001; }))).toThrow(/1000/);
    expect(readWindowPlan(edit((p) => { p.shadow_min_share_permille = 1000; })).format).toBe("mc-window/4");
  });
  it("words its sources plainly", () => {
    expect(PLAN.floor_source).not.toMatch(/ADR/);
    expect(PLAN.audit_floor_source).not.toMatch(/ADR/);
  });
});

describe("the cold fixed cost against a slow warm generation", () => {
  it("uses the median warm cost per game, so one slow warm generation cannot lower it under the ceiling", () => {
    // cold 160,001 ms for 2,000 games; warm generations 50 ms per game but one at 100 ms per game: the median is 50 (fixed 60,001, over the ceiling), the pooled mean 58.3 would give 43,334
    const slow = bump(runs({ cold: { cpu_ms: 160_001 } }), (r) => r.arm === "native-wave", (g) => g.map((x, i) => (i === 3 ? { ...x, cpu_ms: 200_000 } : x)));
    const verdict = evaluateGenerationWindow(PLAN, slow);
    expect(verdict.native_cold_fixed_cpu_ms_max).toBe(60_001);
    expect(verdict.ceilings_ok).toBe(false);
  });
  it("averages the middle two of an even count exactly, rounding the fixed cost up", () => {
    // three warm generations at 50 ms per game and three at 50.0005: the middle two are 50 and 50.0005, mean 50.00025, times 2,000 cold games 100,000.5; fixed 160,000 - 100,000.5 = 59,999.5, rounded up to 60,000
    const mixed = bump(runs({ cold: { cpu_ms: 160_000 } }), (r) => r.arm === "native-wave", (g) => g.map((x, i) => (i >= 4 ? { ...x, cpu_ms: 100_001 } : x)));
    expect(evaluateGenerationWindow(PLAN, mixed).native_cold_fixed_cpu_ms_max).toBe(60_000);
  });
});

describe("a run's start-up breakdown", () => {
  const startup = { roles: [{ role: "service", cold_cpu_ms: 31_000, warm_cpu_ms: 9000 }], phases: [{ process: "service", phase: "gate_cross", cpu_ms: 10_000, wall_ms: 12_000 }] };
  const withStartup = (): GenerationRun[] => runs().map((r) => (r.run_id === "nat-2-1" || r.run_id === "sd-4-1" ? { ...r, startup } : r));

  it("is read with the run, closed, beside the teardown", () => {
    const good = withStartup();
    expect(readGenerationRuns(JSON.parse(JSON.stringify(good)) as unknown)).toEqual(good);
    const both = { ...(good.find((r) => r.run_id === "nat-2-1") as GenerationRun), teardown: { cpu_ms: 1, wall_ms: 1 } };
    expect(readGenerationRuns([both])).toEqual([both]);
    expect(() => readGenerationRuns([{ ...both, startup: { roles: [] } }])).toThrow(/nat-2-1: the startup has exactly roles and phases/);
  });

  it("goes with its native run's cold breakdown into the verdict and its text, and is absent where the record has none", () => {
    const verdict = evaluateGenerationWindow(PLAN, withStartup());
    expect(verdict.cold_runs.find((c) => c.run_id === "nat-2-1")?.startup).toEqual(startup);
    expect(verdict.cold_runs.find((c) => c.run_id === "nat-2-2")).not.toHaveProperty("startup");
    const text = renderGenerationVerdict(verdict, PLAN);
    expect(text).toContain("## Native cold start, by role and phase");
    expect(text).toContain("### nat-2-1");
    expect(text).not.toContain("### sd-4-1");
    expect(text).toContain("| service | 31000 | 9000 | 22000 |");
    expect(renderGenerationVerdict(evaluateGenerationWindow(PLAN, runs()), PLAN)).not.toContain("Native cold start");
  });
});
