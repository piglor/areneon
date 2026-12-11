// The M-C arm (#1539): the wave command with the thread count in its arguments and environment, the harness's own identity for every run of
// the sweep, and the roles of the wave's processes.
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { classifyMc, mcArm, NATIVE_WAVE_ARM } from "../../src/throughput/mc-arm.ts";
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

describe("classifyMc", () => {
  it("names the wave host, the engine's server, the policy worker and any other process by its program", () => {
    expect(classifyMc(["node", "play-generation.ts", "--native-wave"], "node")).toBe("wave_host");
    expect(classifyMc(["python3", "/x/battle_server.py", "--native-wave"], "python3")).toBe("native_server");
    expect(classifyMc(["python", "-m", "areneon_ml.worker"], "python")).toBe("policy_worker");
    expect(classifyMc(["/usr/bin/ninjask-probe"], "ninjask-probe")).toBe("ninjask-probe");
  });
});
