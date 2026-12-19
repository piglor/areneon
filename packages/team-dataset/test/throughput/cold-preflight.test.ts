// The cold-start preflight: one short native run of a copy of the window's plan, judged on the cold fixed CPU against a share of the plan's ceiling.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { judgePreflight, PREFLIGHT_PLAN_FILE, preflightPlan, renderPreflight, runColdPreflight } from "../../src/throughput/cold-preflight.ts";
import { UsageError } from "../../src/throughput/errors.ts";
import type { GenerationLauncherIo, LauncherResult } from "../../src/throughput/generation-launcher.ts";
import { type GenerationReport, type GenerationRun, readWindowPlan, type WindowPlanV4 } from "../../src/throughput/mc-window.ts";
import { tempDir } from "./support.ts";

const repo = new URL("../../../../", import.meta.url).pathname;
const plan = readWindowPlan(readFileSync(join(repo, "config/throughput/mc-window-generations.json"), "utf8")) as WindowPlanV4;

const gen = (cpu: number, games = 100): GenerationReport => ({ games, native_games: games, decisions: games * 30, cpu_ms: cpu, wall_ms: cpu, shadow_games: 0, shadow_diffs: 0, audit_stride: 13, audit_checked: 1, audit_eligible: 1 });
const run = (cpus: number[], extra: Partial<GenerationRun> = {}): GenerationRun => ({ run_id: "pre", arm: "native-wave", setting: 2, generations: cpus.map((c) => gen(c)), ...extra });

describe("the preflight's plan", () => {
  it("is the window's plan with its warm generations set, the cold one kept", () => {
    const own = preflightPlan(plan, 1);
    expect(own.generations).toEqual({ cold: 1, warm: 1 });
    expect({ ...own, generations: plan.generations }).toEqual(plan);
  });
});

describe("the preflight's judgement", () => {
  it("is the cold fixed CPU against the share of the ceiling, rounded down", () => {
    const ceiling = plan.cold_fixed_cpu_ms_max;
    // warm 100 games at 100,000 ms: 1,000 ms a game; the cold generation's fixed CPU is what it spends over that
    expect(judgePreflight(run([100_000 + 50_000, 100_000]), plan, 900)).toEqual({ fixed_cpu_ms: 50_000, ceiling_ms: ceiling, limit_ms: Math.floor((ceiling * 900) / 1000), ok: 50_000 <= Math.floor((ceiling * 900) / 1000) });
    expect(judgePreflight(run([100_000 + ceiling, 100_000]), plan, 900).ok).toBe(false);
    expect(judgePreflight(run([100_000 + ceiling, 100_000]), plan, 1000).ok).toBe(true);
  });

  it("needs a warm generation", () => {
    expect(() => judgePreflight(run([100_000]), plan, 900)).toThrow(UsageError);
  });

  it("is reported with the generations and, when the record has one, the start-up breakdown", () => {
    const plainRun = run([150_000, 100_000]);
    const reading = judgePreflight(plainRun, plan, 900);
    expect(renderPreflight(plainRun, reading, 900)).toMatch(/^cold preflight (PASS|FAIL): pre cold fixed CPU 50000 ms, limit \d+ ms \(900 per mille of the ceiling \d+ ms\)\ngenerations \(CPU ms \/ games\): 150000\/100, 100000\/100\n$/);
    const withStartup = run([150_000, 100_000], { startup: { roles: [{ role: "service", cold_cpu_ms: 9, warm_cpu_ms: 2 }], phases: [] } });
    expect(renderPreflight(withStartup, reading, 900)).toContain("| service | 9 | 2 | 7 |");
  });
});

describe("runColdPreflight", () => {
  const io = { repoRoot: repo, env: {}, run: () => "" } as GenerationLauncherIo;
  const argv = (work: string, extra: string[] = []): string[] => ["--arm", "native-wave", "--setting", "2", "--run-id", "pre", "--out", "/o", "--work-dir", work, "--config", "/c.json", "--shared-machine", ...extra];
  const launching = (outcome: LauncherResult["outcome"]) => {
    const calls: string[][] = [];
    const launch = async (args: readonly string[]): Promise<LauncherResult> => {
      calls.push([...args]);
      return { outcome, path: "/o/pre/x.json" };
    };
    return { calls, launch };
  };

  it("runs the launcher once on the preflight plan with every other argument forwarded, and passes a run under the limit", async () => {
    const work = tempDir();
    const { calls, launch } = launching({ status: "ok", run: run([150_000, 100_000]) });
    const result = await runColdPreflight(argv(work), io, launch);
    expect(result.code).toBe(0);
    expect(result.text).toMatch(/^cold preflight PASS/);
    const args = calls[0] as string[];
    const at = (name: string): string | undefined => args[args.indexOf(name) + 1];
    expect(at("--plan")).toBe(join(work, PREFLIGHT_PLAN_FILE));
    expect(at("--work-dir")).toBe(work);
    expect(at("--config")).toBe("/c.json");
    expect(args).toContain("--shared-machine");
    expect(args).not.toContain("--warm");
    expect(args).not.toContain("--max-permille");
    expect(JSON.parse(readFileSync(join(work, PREFLIGHT_PLAN_FILE), "utf8")).generations).toEqual({ cold: 1, warm: 1 });
  });

  it("fails a run above the limit, and a void run (no reading)", async () => {
    const over = launching({ status: "ok", run: run([100_000 + plan.cold_fixed_cpu_ms_max, 100_000, 100_000]) });
    const result = await runColdPreflight(argv(tempDir(), ["--warm", "2", "--max-permille", "800"]), io, over.launch);
    expect(result.code).toBe(1);
    expect(result.text).toMatch(/^cold preflight FAIL: .* \(800 per mille/);
    const work = tempDir();
    await runColdPreflight(argv(work, ["--warm", "2"]), io, over.launch);
    expect(JSON.parse(readFileSync(join(work, PREFLIGHT_PLAN_FILE), "utf8")).generations).toEqual({ cold: 1, warm: 2 });
    const voided = launching({ status: "void", run_id: "pre", reason: "the host was not idle" });
    expect(await runColdPreflight(argv(tempDir()), io, voided.launch)).toMatchObject({ code: 1, text: "cold preflight VOID: pre: the host was not idle\n" });
  });

  it("refuses the Showdown arm, a cost run, bad numbers, a missing work directory and unknown flags before anything runs", async () => {
    const { calls, launch } = launching({ status: "void", run_id: "pre", reason: "x" });
    const work = tempDir();
    await expect(runColdPreflight(["--arm", "showdown", "--work-dir", work], io, launch)).rejects.toThrow(/native arm/);
    await expect(runColdPreflight(argv(work, ["--full-audit-cost"]), io, launch)).rejects.toThrow(/full-audit/);
    await expect(runColdPreflight(argv(work, ["--warm", "0"]), io, launch)).rejects.toThrow(/--warm is a whole number/);
    await expect(runColdPreflight(argv(work, ["--max-permille", "1001"]), io, launch)).rejects.toThrow(/--max-permille/);
    await expect(runColdPreflight(["--arm", "native-wave"], io, launch)).rejects.toThrow(/--work-dir is required/);
    await expect(runColdPreflight(argv(work, ["--nope"]), io, launch)).rejects.toThrow(UsageError);
    await expect(runColdPreflight(argv(work, ["--plan", "config/throughput/mc-window.json"]), io, launch)).rejects.toThrow();
    expect(calls).toHaveLength(0);
  });
});
