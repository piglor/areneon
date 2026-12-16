// The M-C arm (#1539): the wave command with the thread count in its arguments and environment, the harness's own identity for every run of
// the sweep, and the roles of the wave's processes.
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { ThroughputRecord } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { classifyMc, McArmError, mcArm, NATIVE_WAVE_ARM } from "../../src/throughput/mc-arm.ts";
import { evaluateWindow, readWindowPlan } from "../../src/throughput/mc-window.ts";
import { tempDir } from "./support.ts";

const options = (dir: string, extra: Partial<Parameters<typeof mcArm>[0]> = {}) => ({
  command: "wave",
  args: ["--native-wave", "--threads", "{threads}", "--report", "{report}", "--tag={threads}-{threads}"],
  cwd: dir,
  threads: 3,
  reportPath: join(dir, "report.json"),
  poolId: "train-v1",
  poolHash: "7".repeat(64),
  gpu: true,
  ...extra,
});

describe("mcArm", () => {
  it("puts the thread count and the report path in every argument that names them and the thread count in the engine's environment", () => {
    const dir = tempDir();
    const arm = mcArm(options(dir));
    expect(arm.command).toBe("wave");
    expect(arm.args).toEqual(["--native-wave", "--threads", "3", "--report", join(dir, "report.json"), "--tag=3-3"]);
    expect(arm.env).toEqual({ RAYON_NUM_THREADS: "3", ARENEON_NATIVE_THREADS: "3" });
    expect(arm.cwd).toBe(dir);
  });

  it("describes itself by the harness: the native wave arm, its thread count, the pool and whether it uses the GPU", () => {
    const one = mcArm(options(tempDir(), { threads: 1, gpu: false }));
    expect(one.description.arm).toEqual({ id: NATIVE_WAVE_ARM, label: expect.stringContaining("1 native thread,"), parameters: [{ name: "native_threads", value: 1 }] });
    expect(one.description.gpu_used).toBe(false);
    const eight = mcArm(options(tempDir(), { threads: 8 }));
    expect(eight.description.arm.label).toContain("8 native threads");
    expect(eight.description.plan).toEqual({ pool_id: "train-v1", pool_hash: "7".repeat(64), plan_hash: null, config_hash: null });
    expect(eight.description.gpu_used).toBe(true);
  });

  it("reads the command's report but records the run under the harness's arm, whatever the command names itself", async () => {
    const dir = tempDir();
    const arm = mcArm(options(dir));
    const hash = "1".repeat(64);
    writeFileSync(join(dir, "report.json"), JSON.stringify({
      schema_version: 1,
      arm: { id: "own-name", label: "Own", parameters: [] },
      plan: { pool_id: "p", pool_hash: hash, plan_hash: hash, config_hash: null },
      counts: { games: 2, games_forfeited: 0, games_on_showdown: 0, decisions: 70, scripted_decisions: 0 },
      phases: [],
      stages: [{ name: "engine", ms: 5 }],
      gpu_used: true,
    }));
    const report = await arm.collect({ runDir: dir, stdoutPath: "", stderrPath: "", exitCode: 0, wallMs: 1 });
    expect(report.arm).toEqual(arm.description.arm);
    expect(report.counts.decisions).toBe(70);
    expect(report.plan.plan_hash).toBe(hash);
    expect(report.plan.pool_id).toBe("train-v1"); // the pool is the harness's (the baseline plays the same one), not the command's
    expect(report.plan.pool_hash).toBe("7".repeat(64));
  });

  it("throws when the command left no report, and refuses a thread count that is not a positive integer", async () => {
    const dir = tempDir();
    await expect(Promise.resolve().then(() => mcArm(options(dir)).collect({ runDir: dir, stdoutPath: "", stderrPath: "", exitCode: 0, wallMs: 1 }))).rejects.toThrow("no arm report");
    expect(() => mcArm(options(dir, { threads: 0 }))).toThrow("positive integer");
    expect(() => mcArm(options(dir, { threads: 1.5 }))).toThrow("positive integer");
  });
});

const SHADOW = ["seat_shadow_differences", "seat_shadow_missing_reports", "seat_shadow_reference_errors", "shadow_count_mismatches", "shadow_differences", "shadow_reference_errors", "shadow_unsampled"];
const AUDIT = [{ name: "audit_checked", value: 4000 }, { name: "audit_eligible", value: 40_000 }, { name: "audit_ms", value: 5 }, { name: "audit_stride", value: 13 }];
const hash = "1".repeat(64);
const commandReport = (parameters: { name: string; value: number }[]) => ({
  schema_version: 1,
  arm: { id: "own-name", label: "Own", parameters },
  plan: { pool_id: "p", pool_hash: hash, plan_hash: hash, config_hash: null },
  counts: { games: 2, games_forfeited: 0, games_on_showdown: 0, decisions: 70, scripted_decisions: 0 },
  phases: [],
  stages: [{ name: "engine", ms: 5 }],
  gpu_used: true,
});
const context = (dir: string) => ({ runDir: dir, stdoutPath: "", stderrPath: "", exitCode: 0, wallMs: 1 });

describe("mcArm parameters", () => {
  it("keeps the command's shadow parameters next to the harness's native_threads, sorted by name", async () => {
    const dir = tempDir();
    writeFileSync(join(dir, "report.json"), JSON.stringify(commandReport(SHADOW.map((name) => ({ name, value: 0 })))));
    const report = await mcArm(options(dir)).collect(context(dir));
    expect(report.arm.parameters.map((p) => p.name)).toEqual([...SHADOW, "native_threads"].sort());
    expect(report.arm.parameters.find((p) => p.name === "native_threads")?.value).toBe(3);
    expect(report.arm.id).toBe(NATIVE_WAVE_ARM);
  });

  it("passes every parameter and value through to evaluateWindow: none void for missing shadow params, a nonzero value reported, native_threads alone void", async () => {
    const root = new URL("../../../../", import.meta.url);
    const sample = JSON.parse(readFileSync(new URL("fixtures/contracts/v1/throughput-record/valid/showdown-idle-4-processes.json", root), "utf8")) as ThroughputRecord;
    const plan = readWindowPlan(readFileSync(new URL("packages/team-dataset/test/throughput/mc-window-3.plan.json", root), "utf8"));
    const verdictOf = async (parameters: { name: string; value: number }[]) => {
      const dir = tempDir();
      writeFileSync(join(dir, "report.json"), JSON.stringify(commandReport(parameters)));
      const report = await mcArm(options(dir)).collect(context(dir));
      return { report, verdict: evaluateWindow(plan, [{ ...sample, run_id: "mc-t3-r1", report: { ...sample.report, arm: report.arm } }]) };
    };
    const clean = await verdictOf([...AUDIT, ...SHADOW.map((name) => ({ name, value: 0 }))]);
    expect(clean.report.arm.parameters).toEqual([...AUDIT.map((p) => p.name), ...SHADOW, "native_threads"].sort().map((name) => ({ name, value: name === "native_threads" ? 3 : (AUDIT.find((p) => p.name === name)?.value ?? 0) })));
    expect(clean.verdict.reasons.filter((r) => /shadow|ArmReport|audit/.test(r))).toEqual([]);
    const one = await verdictOf(SHADOW.map((name) => ({ name, value: name === "shadow_differences" ? 1 : 0 })));
    expect(one.verdict.reasons).toContain("mc-t3-r1: shadow_differences is 1, not 0");
    const missing = await verdictOf([]);
    expect(missing.report.arm.parameters).toEqual([{ name: "native_threads", value: 3 }]);
    expect(missing.verdict.reasons.some((r) => r.startsWith("mc-t3-r1: the ArmReport has no seat_shadow_differences, "))).toBe(true);
  });

  it("accepts the command naming native_threads with the harness's own value and fails closed with a typed error on another value, never overwriting", async () => {
    const dir = tempDir();
    writeFileSync(join(dir, "report.json"), JSON.stringify(commandReport([{ name: "native_threads", value: 3 }])));
    expect((await mcArm(options(dir)).collect(context(dir))).arm.parameters).toEqual([{ name: "native_threads", value: 3 }]);
    writeFileSync(join(dir, "report.json"), JSON.stringify(commandReport([{ name: "native_threads", value: 99 }])));
    await expect(mcArm(options(dir)).collect(context(dir))).rejects.toThrow(McArmError);
  });
});

describe("the {run} placeholder", () => {
  it("puts the run id in the arguments so every repeat can have its own work directory", () => {
    const dir = tempDir();
    const arm = mcArm(options(dir, { runId: "mc-t3-r2", args: ["--work-dir", "work/{threads}-{run}"] }));
    expect(arm.args).toEqual(["--work-dir", "work/3-mc-t3-r2"]);
    expect(() => mcArm(options(dir, { args: ["{run}"] }))).toThrow(McArmError);
  });
});

describe("native workers", () => {
  it("names the count in the record's parameters and label, and puts it in the arguments that name {workers}", () => {
    const dir = tempDir();
    const arm = mcArm(options(dir, { workers: 12, args: ["--native-workers", "{workers}"] }));
    expect(arm.args).toEqual(["--native-workers", "12"]);
    expect(arm.description.arm.parameters).toEqual([{ name: "native_threads", value: 3 }, { name: "native_workers", value: 12 }]);
    expect(arm.description.arm.label).toContain("12 Rust workers");
    expect(mcArm(options(dir, { workers: 1, args: ["{workers}"] })).description.arm.label).toContain("1 Rust worker,");
  });
  it("adds no parameter for the in-process host, and refuses {workers} then, or a count out of range", () => {
    const dir = tempDir();
    expect(mcArm(options(dir)).description.arm.parameters).toEqual([{ name: "native_threads", value: 3 }]);
    expect(mcArm(options(dir, { workers: 0 })).description.arm.parameters).toEqual([{ name: "native_threads", value: 3 }]);
    expect(() => mcArm(options(dir, { args: ["{workers}"] }))).toThrow(McArmError);
    for (const bad of [-1, 1000, 1.5]) expect(() => mcArm(options(dir, { workers: bad }))).toThrow(McArmError);
  });
  it("voids a run whose command reports another worker count, and keeps the command's own value when it agrees", async () => {
    const dir = tempDir();
    writeFileSync(join(dir, "report.json"), JSON.stringify(commandReport([{ name: "native_threads", value: 3 }, { name: "native_workers", value: 4 }])));
    expect((await mcArm(options(dir, { workers: 4, args: ["{workers}"] })).collect(context(dir))).arm.parameters).toEqual([{ name: "native_threads", value: 3 }, { name: "native_workers", value: 4 }]);
    await expect(mcArm(options(dir, { workers: 6, args: ["{workers}"] })).collect(context(dir))).rejects.toThrow(McArmError);
  });
  it("refuses workers that the command line does not take, and a report that does not name its workers", async () => {
    const dir = tempDir();
    expect(() => mcArm(options(dir, { workers: 12 }))).toThrow(/do not use \{workers\}/);
    writeFileSync(join(dir, "report.json"), JSON.stringify(commandReport([{ name: "native_threads", value: 3 }])));
    await expect(mcArm(options(dir, { workers: 4, args: ["{workers}"] })).collect(context(dir))).rejects.toThrow(/reports no native_workers/);
  });
});

describe("classifyMc", () => {
  it("names the inference service and every Rust worker, however the program is spelled out, before the wave host", () => {
    expect(classifyMc(["/repo/.venv/bin/python", "-m", "areneon_ml.native_play.service", "--worker-bin", "/repo/.tmp/loop-py/bin/areneon-wave-worker"], "python")).toBe("wave_service");
    expect(classifyMc(["/repo/.tmp/loop-py/bin/areneon-wave-worker", "--index", "3"], "areneon-wave-wo")).toBe("wave_worker");
    expect(classifyMc(["areneon-wave-worker"], "areneon-wave-wo")).toBe("wave_worker");
    // the launcher carries the host command as one argument: it is still the launcher
    expect(classifyMc(["node", "native-wave-arm.ts", "--native-wave", "--wave-host-command", '["py","-m","areneon_ml.native_play.service"]'], "node")).toBe("wave_host");
  });
  it("names the wave host, the engine's server, the policy worker and any other process by its program", () => {
    expect(classifyMc(["node", "play-generation.ts", "--native-wave"], "node")).toBe("wave_host");
    expect(classifyMc(["python3", "/x/battle_server.py", "--native-wave"], "python3")).toBe("native_server");
    expect(classifyMc(["python", "-m", "areneon_ml.worker"], "python")).toBe("policy_worker");
    expect(classifyMc(["/usr/bin/ninjask-probe"], "ninjask-probe")).toBe("ninjask-probe");
  });
});
