// The generation launcher: one session process plays the window's generations for both arms, each measured from the process tree. The session is a stand-in
// (`fake-session-play.ts`, a real process speaking `generation-session/1`); the process tree's CPU, the launcher's reaped CPU and the clock are scripted.
import { existsSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { readLeagueRunRecord } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { UsageError } from "../../src/throughput/errors.ts";
import { GenerationRefusal } from "../../src/throughput/generation-facts.ts";
import { COST_FILE, CPU_TOLERANCE_FLOOR_MS, cpuConsistencyProblem, type GenerationLauncherIo, type LaunchPorts, type LaunchOutcome, playGenerations, readShowdownGeneration, realPorts, RUN_FILE, runGenerationLauncher, type SessionSpec, VOID_FILE } from "../../src/throughput/generation-launcher.ts";
import { evaluateGenerationWindow, type GenerationRun, readGenerationRuns, readWindowPlan, type WindowPlanV4 } from "../../src/throughput/mc-window.ts";
import { Proc, type ProcStat } from "../../src/throughput/procfs.ts";
import { BATTLE_A, BATTLE_B, FAKE_SESSION, PREVIEW_A, PREVIEW_B, windowDir, writeGeneration } from "./generation-fixture.ts";
import { tempDir } from "./support.ts";

const repo = new URL("../../../../", import.meta.url).pathname;
const PLAN_PATH = join(repo, "config/throughput/mc-window-generations.json");
const plan = readWindowPlan(readFileSync(PLAN_PATH, "utf8")) as WindowPlanV4;

const stat = (pid: number, ms: number): ProcStat => ({ pid, comm: "node", state: "S", ppid: 1, pgrp: pid, session: pid, utime: ms / 10, stime: 0, cutime: 0, cstime: 0, threads: 1, starttime: 1, rssPages: 0 });

/**
 * Scripted ports over the real spawn: the tree's CPU at each snapshot (cumulative ms; the first is the one taken at the spawn, then one at the end of each
 * generation and one before the next), the launcher's reaped CPU before the session and after it, and a clock that moves 100 ms a reading.
 */
function ports(snapshots: number[], reaped: [number, number], over: Partial<LaunchPorts> = {}): LaunchPorts & { taken: () => number } {
  let root = 0;
  let taken = 0;
  let reads = 0;
  let clock = 0;
  const real = realPorts();
  return {
    start: (command, args, options) => {
      const handle = real.start(command, args, options);
      root = handle.pid;
      return handle;
    },
    tree: { pids: () => [root], stat: (pid) => { const ms = snapshots[Math.min(taken, snapshots.length - 1)] as number; taken += 1; return pid === root ? stat(pid, ms) : null; } },
    reapedMs: () => reaped[reads++ % 2] as number,
    mono: () => (clock += 100),
    taken: () => taken,
    ...over,
  };
}

/** Cumulative snapshots for generations of the given CPU costs: spawn, then (end, next start) of each. */
const snapshotsOf = (costs: number[]): number[] => {
  const out = [0];
  let sum = 0;
  costs.forEach((cost, index) => {
    sum += cost;
    out.push(sum);
    if (index < costs.length - 1) out.push(sum);
  });
  return out;
};
const COSTS = [8000, 1000, 1100, 900, 1000, 1200, 1000];
const TOTAL = COSTS.reduce((a, b) => a + b, 0);

const AUDIT_ENV = { FAKE_AUDIT_MODE: "sampled", FAKE_AUDIT_CHECKED: "11" };
const policyIdsRun = (command: string, args: readonly string[]): string => {
  if (args.includes("areneon_ml.loop.play_ids")) return JSON.stringify({ encoder_version: "enc1:abc", policy_id: `policy:${args[args.indexOf("--preview") + 1]}` });
  return JSON.stringify({ state: args[args.indexOf("--state-out") + 1] });
};

interface Setup {
  dir: string;
  work: string;
  out: string;
  argv: (extra?: string[]) => string[];
  io: (env?: Record<string, string>, p?: LaunchPorts) => GenerationLauncherIo;
  log: () => Record<string, unknown>[];
  w: ReturnType<typeof windowDir>;
}
function setup(arm: "native-wave" | "showdown" = "native-wave", settingValue = arm === "native-wave" ? "2" : "4"): Setup {
  const w = windowDir();
  const work = join(w.dir, "work");
  const out = join(w.dir, "out");
  const sessionLog = join(w.dir, "session.jsonl");
  return {
    dir: w.dir, work, out, w,
    argv: (extra = []) => ["--arm", arm, "--setting", settingValue, "--run-id", `mc-${arm}-r1`, "--out", out, "--work-dir", work, "--config", w.config, "--run-dir", w.runDir, "--engine-data", "/e.json", "--worker-python", "/py", "--ids-python", "/py", "--backend-ledger", "/l.jsonl", "--checkpoint-a", "1", "--checkpoint-b", "2", "--play-script", FAKE_SESSION, ...extra],
    io: (env = {}, p) => ({ repoRoot: repo, env: { ...AUDIT_ENV, FAKE_SESSION_LOG: sessionLog, ARENEON_WAVE_SERVICE_COMMAND: w.service, ...env }, run: policyIdsRun, ports: p ?? ports(snapshotsOf(COSTS), [0, TOTAL + 300]) }),
    log: () => (existsSync(sessionLog) ? readFileSync(sessionLog, "utf8").trim().split("\n").map((l) => JSON.parse(l) as Record<string, unknown>) : []),
  };
}
const readRun = (path: string): GenerationRun => readGenerationRuns([JSON.parse(readFileSync(path, "utf8"))])[0] as GenerationRun;

describe("the native run", () => {
  it("sends one request per generation to ONE session, 1 to 7, alternating the two checkpoints, A on odd generations", async () => {
    const s = setup();
    const { outcome, path } = await runGenerationLauncher(s.argv(), s.io());
    expect(outcome.status).toBe("ok");
    const requests = s.log().slice(1);
    expect(requests.map((r) => r.generation)).toEqual([1, 2, 3, 4, 5, 6, 7]);
    expect(requests.map((r) => r.preview)).toEqual([PREVIEW_A, PREVIEW_B, PREVIEW_A, PREVIEW_B, PREVIEW_A, PREVIEW_B, PREVIEW_A]);
    expect(requests.map((r) => r.battle)).toEqual([BATTLE_A, BATTLE_B, BATTLE_A, BATTLE_B, BATTLE_A, BATTLE_B, BATTLE_A]);
    expect(requests.map((r) => r.policy_id)).toEqual([PREVIEW_A, PREVIEW_B, PREVIEW_A, PREVIEW_B, PREVIEW_A, PREVIEW_B, PREVIEW_A].map((id) => `policy:${id}`));
    expect(new Set(requests.map((r) => r.out)).size).toBe(7);
    expect(requests.every((r) => r.kind === "generation" && typeof r.native_state === "string" && typeof r.native_summary === "string" && typeof r.routed_policy_id === "string")).toBe(true);
    expect(s.log().filter((entry) => "argv" in entry)).toHaveLength(1);
    expect(path).toBe(join(s.out, "mc-native-wave-r1", RUN_FILE));
  });

  it("starts the session with the native flags, the plan's workers and thread setting and the plan's audit mode", async () => {
    const s = setup();
    await runGenerationLauncher(s.argv(), s.io());
    const first = s.log()[0] as { argv: string[]; audit: string; rayon: string; service: string; auditCommand: string };
    const flag = (name: string): string => first.argv[first.argv.indexOf(name) + 1] as string;
    expect(first.argv).toContain("--session");
    expect(first.argv).toContain("--native-wave");
    expect([flag("--native-threads"), flag("--native-workers"), flag("--game-processes")]).toEqual(["2", String(plan.native_workers), "1"]);
    expect(first.argv).not.toContain("--preview");
    expect(first.argv).not.toContain("--policy-id");
    expect(first.audit).toBe(plan.audit_mode);
    expect(first.rayon).toBe("2");
    expect(first.service).toBe(s.w.service);
    expect(JSON.parse(first.auditCommand)).toEqual(["/py", "-m", "areneon_ml.loop.digest_service", "--config", s.w.config, "--engine-data", "/e.json"]);
  });

  it("measures each generation from the tree around its request: the CPU delta of the tree, the wall time, the counts of its own files", async () => {
    const s = setup();
    const { path } = await runGenerationLauncher(s.argv(), s.io());
    const run = readRun(path);
    expect(run).toMatchObject({ run_id: "mc-native-wave-r1", arm: "native-wave", setting: 2 });
    expect(run.generations.map((g) => g.cpu_ms)).toEqual(COSTS);
    expect(run.generations.every((g) => g.wall_ms > 0 && Number.isInteger(g.wall_ms))).toBe(true);
    expect(run.generations[0]).toEqual({ games: 6, native_games: 5, decisions: 122, cpu_ms: 8000, wall_ms: run.generations[0]?.wall_ms, shadow_games: 2, shadow_diffs: 0, audit_stride: 13, audit_checked: 11, audit_eligible: 122 });
  });

  it("counts every kind of shadow evidence of failure as a difference", async () => {
    const s = setup();
    const { path } = await runGenerationLauncher(s.argv(), s.io({ FAKE_DIVERGENCES: "1", FAKE_REFERENCE_LIMIT: "2", FAKE_SEAT_DIFFS: "3", FAKE_SEAT_REF_ERRORS: "4", FAKE_SEAT_MISSING: "5", FAKE_COUNT_MISMATCHES: "6" }));
    expect(readRun(path).generations[0]?.shadow_diffs).toBe(1 + 2 + 3 + 4 + 5 + 6);
  });

  it("ignores the lines of a session that are not records, and reads the real ports' own reaped CPU", async () => {
    const s = setup();
    const { outcome } = await runGenerationLauncher(s.argv(), s.io({ FAKE_STRAY: "1" }));
    expect(outcome.status).toBe("ok");
    expect(realPorts().reapedMs()).toBeGreaterThanOrEqual(0);
    expect(() => realPorts(new Proc("/nonexistent")).reapedMs()).toThrow(/own \/proc stat/);
  });

  it("is a run the window's verdict reads, with the cold generation first", async () => {
    const s = setup();
    const { path } = await runGenerationLauncher(s.argv(), s.io());
    const run = readRun(path);
    const verdict = evaluateGenerationWindow(plan, [run]);
    expect(verdict.status).not.toBe("go");
    expect(verdict.reasons.join("\n")).toMatch(/warm generations total|native games|incomplete|fewer/i);
  });

  it("runs the in-process wave host when the plan has no workers, from the host command", async () => {
    const s = setup();
    const noWorkers = join(s.dir, "plan.json");
    writeFileSync(noWorkers, JSON.stringify({ ...plan, native_workers: 0 }));
    await runGenerationLauncher(s.argv(["--plan", noWorkers]), s.io({ ARENEON_WAVE_HOST_COMMAND: s.w.host, ARENEON_WAVE_SERVICE_COMMAND: "" }));
    const first = s.log()[0] as { argv: string[]; host: string };
    expect(first.argv).not.toContain("--native-workers");
    expect(first.host).toBe(s.w.host);
    const own = setup();
    await runGenerationLauncher(own.argv(["--plan", noWorkers, "--wave-host-command", own.w.host]), own.io({ ARENEON_WAVE_SERVICE_COMMAND: "" }));
    expect((own.log()[0] as { host: string }).host).toBe(own.w.host);
  });

  it("the full-audit cost run is a separate run: full audit, 5 generations, its own file", async () => {
    const s = setup();
    const costs = COSTS.slice(0, 5);
    const total = costs.reduce((a, b) => a + b, 0);
    const { outcome, path } = await runGenerationLauncher(s.argv(["--full-audit-cost"]), s.io({ FAKE_AUDIT_MODE: "full" }, ports(snapshotsOf(costs), [0, total])));
    expect(outcome.status).toBe("ok");
    expect(path).toBe(join(s.out, "mc-native-wave-r1", COST_FILE));
    expect((s.log()[0] as { audit: string }).audit).toBe("full");
    const run = readRun(path);
    expect(run.generations).toHaveLength(5);
    expect(run.generations.every((g) => g.audit_stride === 0)).toBe(true);
  });
});

describe("the Showdown arm through the same loop", () => {
  it("plays 7 generations in one session with the plan's game processes, no native flags and no native fields", async () => {
    const s = setup("showdown");
    const { outcome, path } = await runGenerationLauncher(s.argv(), s.io({}, ports(snapshotsOf(COSTS), [0, TOTAL])));
    expect(outcome.status).toBe("ok");
    const first = s.log()[0] as { argv: string[] };
    expect(first.argv[first.argv.indexOf("--game-processes") + 1]).toBe("4");
    expect(first.argv).not.toContain("--native-wave");
    const requests = s.log().slice(1);
    expect(requests.map((r) => r.preview)).toEqual([PREVIEW_A, PREVIEW_B, PREVIEW_A, PREVIEW_B, PREVIEW_A, PREVIEW_B, PREVIEW_A]);
    expect(requests.every((r) => r.native_state === undefined && r.native_summary === undefined)).toBe(true);
    const run = readRun(path);
    expect(run).toMatchObject({ arm: "showdown", setting: 4 });
    expect(run.generations[1]).toMatchObject({ games: 6, native_games: 0, decisions: 1004, cpu_ms: 1000, shadow_games: 0, shadow_diffs: 0, audit_stride: 0, audit_checked: 0, audit_eligible: 0 });
  });

  it("does not need the service command, the seat configuration or the standing, but still holds the checkpoints to their rule", async () => {
    const s = setup("showdown");
    await expect(runGenerationLauncher(s.argv(), { ...s.io({}, ports(snapshotsOf(COSTS), [0, TOTAL])), env: { FAKE_SESSION_LOG: join(s.dir, "x.jsonl") } })).resolves.toMatchObject({ outcome: { status: "ok" } });
    const bad = setup("showdown");
    await expect(runGenerationLauncher(bad.argv(["--checkpoint-b", "1"]), bad.io())).rejects.toThrow(/checkpoints: .*one generation/);
  });

  it("reads a Showdown generation only when its record is the pair's and has no native counts", () => {
    const dir = tempDir();
    const sample = JSON.parse(readFileSync(join(repo, "fixtures/contracts/v1/league-run-record/valid/tiny.json"), "utf8")) as Record<string, unknown>;
    const line = JSON.stringify({ generation: 1, run_config_hash: sample.run_config_hash, training_set_hash: "d".repeat(64), examples: 10 });
    const P = `policy:${"a".repeat(64)}`;
    const put = (record: object): void => writeFileSync(join(dir, "league-run.json"), JSON.stringify(record));
    put({ ...sample, pair_policy_id: P });
    expect(readShowdownGeneration({ playDir: dir, policyId: P }, line)).toMatchObject({ games: 6, decisions: 10 });
    expect(() => readShowdownGeneration({ playDir: dir, policyId: `policy:${"b".repeat(64)}` }, line)).toThrow(/another pair/);
    expect(() => readShowdownGeneration({ playDir: dir, policyId: P }, line.replace(String(sample.run_config_hash), "0".repeat(64)))).toThrow(/run config hash/);
    const native = readLeagueRunRecord(JSON.parse(readFileSync(join(repo, "fixtures/contracts/v1/league-run-record/valid/native.json"), "utf8")) as unknown);
    put({ ...native, pair_policy_id: P });
    expect(() => readShowdownGeneration({ playDir: dir, policyId: P }, line.replace(String(sample.run_config_hash), String(native.run_config_hash)))).toThrow(/native counts/);
  });
});

describe("a run with no figure is void, with its reason, in its own record", () => {
  const voidOf = async (s: Setup, env: Record<string, string>, p?: LaunchPorts): Promise<{ outcome: LaunchOutcome; path: string }> => runGenerationLauncher(s.argv(), s.io(env, p));
  const reasonOf = (r: { outcome: LaunchOutcome }): string => (r.outcome.status === "void" ? r.outcome.reason : "ok");

  it("when the session dies in the middle of the run", async () => {
    const s = setup();
    const result = await voidOf(s, { FAKE_DIE_AT: "3" });
    expect(reasonOf(result)).toBe("the session exited with code 9 before generation 3 ended");
    expect(result.path).toBe(join(s.out, "mc-native-wave-r1", VOID_FILE));
    expect(JSON.parse(readFileSync(result.path, "utf8"))).toEqual({ run_id: "mc-native-wave-r1", reason: "the session exited with code 9 before generation 3 ended" });
    expect(existsSync(join(s.out, "mc-native-wave-r1", RUN_FILE))).toBe(false);
  });

  it("when the sum of the generations' tree CPU does not agree with the CPU the launcher reaped for the whole session", async () => {
    const s = setup();
    const result = await voidOf(s, {}, ports(snapshotsOf(COSTS), [0, TOTAL * 2]));
    expect(reasonOf(result)).toMatch(/^the generations' tree CPU sums to 14200 ms but the launcher reaped 28400 ms .* tolerance of 1000 ms$/);
    const low = await voidOf(setup(), {}, ports(snapshotsOf(COSTS), [0, 1000]));
    expect(reasonOf(low)).toMatch(/sums to 14200 ms but the launcher reaped 1000 ms/);
  });

  it("accepts a sum within the tolerance of the reaped total, for the session's own end", async () => {
    const s = setup();
    const result = await voidOf(s, {}, ports(snapshotsOf(COSTS), [0, TOTAL + 280]));
    expect(result.outcome.status).toBe("ok");
    expect(cpuConsistencyProblem(10_000, 10_000 + CPU_TOLERANCE_FLOOR_MS)).toBeNull();
    expect(cpuConsistencyProblem(10_000, 10_000 + CPU_TOLERANCE_FLOOR_MS + 1)).toMatch(/tolerance of 1000 ms/);
    expect(cpuConsistencyProblem(100_000, 101_999)).toBeNull();
    expect(cpuConsistencyProblem(100_000, 103_000)).toMatch(/tolerance of 2060 ms/);
  });

  it("when a generation ends with a code other than 0, or names another generation", async () => {
    expect(reasonOf(await voidOf(setup(), { FAKE_FAIL_AT: "2" }))).toBe("generation 2 ended with code 1");
    expect(reasonOf(await voidOf(setup(), { FAKE_WRONG_END: "4" }))).toBe("the session's generation_end names generation 5, not 4");
  });

  it("when a generation's own files cannot be read (a run record of another pair, a missing summary)", async () => {
    expect(reasonOf(await voidOf(setup(), { FAKE_HASH: "0".repeat(64) }))).toMatch(/^generation 1 cannot be read: .*run config hash/);
    expect(reasonOf(await voidOf(setup(), { FAKE_NO_SUMMARY: "1" }))).toMatch(/^generation 1 cannot be read: .*no readable summary/);
  });

  it("when the tree's CPU goes down in a generation, or the session is gone from the tree at the generation's end", async () => {
    expect(reasonOf(await voidOf(setup(), {}, ports([0, 5000, 5000, 4000], [0, 5000])))).toMatch(/^the tree's CPU went down during generation 2/);
    expect(reasonOf(await voidOf(setup(), {}, ports([0], [0, 1], { tree: { pids: () => [], stat: () => null } })))).toBe("the session process was gone when generation 1 ended");
  });

  it("when the session cannot be started", async () => {
    const real = realPorts();
    const result = await voidOf(setup(), {}, { ...real, start: () => { throw new Error("no such program"); }, reapedMs: () => 0, mono: () => 0 });
    expect(reasonOf(result)).toBe("the session could not be started: no such program");
  });
});

describe("playGenerations against a session that misbehaves", () => {
  const spec = (env: Record<string, string>, extra: Partial<SessionSpec> = {}): SessionSpec => {
    const dir = tempDir();
    return {
      run_id: "x", arm: "native-wave", setting: 1, command: process.execPath, args: [FAKE_SESSION, "--session", "--native-wave", "--native-threads", "1"], cwd: dir, env: { ...process.env, ...env },
      generations: [{ generation: 1, request: { preview: "p", battle: "b", policy_id: "q", out: join(dir, "g1"), native_state: "s", native_summary: join(dir, "s1.json"), routed_policy_id: "r" }, read: () => ({ games: 1, native_games: 1, decisions: 1, shadow_games: 0, shadow_diffs: 0, audit_stride: 0, audit_checked: 0, audit_eligible: 0 }) }],
      timeout_ms: 600, ...extra,
    };
  };
  const run = (s: SessionSpec, costs = [100]) => playGenerations(s, ports(snapshotsOf(costs), [0, costs.reduce((a, b) => a + b, 0)]));

  it("voids a generation that does not finish in time, and ends the session", async () => {
    const result = await run(spec({ FAKE_HANG_AT: "1" }));
    expect(result).toEqual({ status: "void", run_id: "x", reason: "generation 1 did not finish within 1 s" });
  });

  it("voids a session that closes its output and does not exit", async () => {
    expect(await run(spec({ FAKE_CLOSE_AT: "1" }))).toEqual({ status: "void", run_id: "x", reason: "the session closed its output and did not exit before generation 1 ended" });
  });

  it("voids a session that does not exit after its end request, or exits with a code", async () => {
    expect(await run(spec({ FAKE_NO_EXIT: "1", FAKE_AUDIT_MODE: "full" }, { timeout_ms: 800 }))).toMatchObject({ status: "void", reason: "the session did not exit within 1 s of its end request" });
    expect(await run(spec({ FAKE_END_CODE: "3" }))).toEqual({ status: "void", run_id: "x", reason: "the session exited with code 3 after its last generation" });
  });
});

describe("the launcher refuses before it starts anything", () => {
  const refused = async (s: Setup, extra: string[], rule: RegExp, env: Record<string, string> = {}): Promise<void> => {
    await expect(runGenerationLauncher(s.argv(extra), s.io(env))).rejects.toThrow(rule);
    await expect(runGenerationLauncher(s.argv(extra), s.io(env))).rejects.toBeInstanceOf(GenerationRefusal);
    expect(s.log()).toEqual([]);
  };

  it("a generation size under the plan's minimum of native games", async () => {
    const s = setup();
    writeFileSync(s.w.config, JSON.stringify({ generation: { games: plan.min_native_games_per_generation - 1 } }));
    await refused(s, [], /^generation size: /);
    writeFileSync(s.w.config, JSON.stringify({}));
    await refused(s, [], /^generation size: /);
  });

  it("checkpoints that are not lineage checkpoints of two generations of one run", async () => {
    await refused(setup(), ["--checkpoint-b", "1"], /one generation/);
    await refused(setup(), ["--checkpoint-b", "9"], /no readable preview checkpoint record/);
    const mixed = setup();
    writeGeneration(mixed.w.runDir, 2, { preview: PREVIEW_B, battle: BATTLE_B }, { lineage: "other" });
    await refused(mixed, [], /not of one lineage/);
    const same = setup();
    writeGeneration(same.w.runDir, 2, { preview: PREVIEW_A, battle: BATTLE_A });
    await refused(same, [], /same pair of checkpoints/);
    const unstored = setup();
    rmSync(join(unstored.w.runDir, "checkpoints", `${BATTLE_B}.safetensors`));
    await refused(unstored, [], /not in the run's checkpoint store/);
  });

  it("a seat configuration that does not set the plan's shadow rate and seed, or a service command that names a checkpoint", async () => {
    const rate = setup();
    writeFileSync(rate.w.seat, JSON.stringify({ shadow_seed: 1 }));
    await refused(rate, [], /shadow_rate_ppm is not set explicitly to the plan's 100000/);
    const seed = setup();
    writeFileSync(seed.w.seat, JSON.stringify({ shadow_rate_ppm: 100000, shadow_seed: 2 }));
    await refused(seed, [], /shadow_seed is not set explicitly to the plan's 1/);
    const named = setup();
    await refused(named, [], /names a checkpoint/, { ARENEON_WAVE_SERVICE_COMMAND: JSON.stringify([process.execPath, "-e", "0", "areneon_ml.native_play.service", "--preview", PREVIEW_A, "--damage-aware-config", named.w.seat]) });
  });

  it("different encoder versions for the two checkpoints", async () => {
    const s = setup();
    let n = 0;
    const io = { ...s.io(), run: (command: string, args: readonly string[]): string => (args.includes("areneon_ml.loop.play_ids") ? JSON.stringify({ encoder_version: `enc${n++}`, policy_id: "policy:x" }) : policyIdsRun(command, args)) };
    await expect(runGenerationLauncher(s.argv(), io)).rejects.toThrow(/different encoder versions/);
  });

  it("a flag that is missing, unknown or out of the plan", async () => {
    const usage = async (extra: string[], rule: RegExp, swap?: [string, string]): Promise<void> => {
      const s = setup();
      const argv = s.argv(extra);
      if (swap !== undefined) argv[argv.indexOf(swap[0]) + 1] = swap[1];
      await expect(runGenerationLauncher(argv, s.io())).rejects.toBeInstanceOf(UsageError);
      await expect(runGenerationLauncher(argv, s.io())).rejects.toThrow(rule);
    };
    await usage(["--nope"], /nope/);
    await usage([], /--arm is native-wave or showdown/, ["--arm", "x"]);
    await usage([], /--setting 3 is not a native_threads point/, ["--setting", "3"]);
    await usage([], /--setting is a whole number/, ["--setting", "0"]);
    await usage([], /--run-id is letters/, ["--run-id", "a b"]);
    await usage([], /--config is not a readable JSON file/, ["--config", "/missing.json"]);
    await usage([], /--run-id is required/, ["--run-id", ""]);
    await usage([], /--checkpoint-a is a whole number/, ["--checkpoint-a", "x"]);
    await expect(runGenerationLauncher(["--arm", "showdown", "--setting", "4", "--full-audit-cost"], setup().io())).rejects.toThrow(/native arm/);
    const v3 = setup();
    await expect(runGenerationLauncher(v3.argv(["--plan", join(repo, "config/throughput/mc-window.json")]), v3.io())).rejects.toThrow(/mc-window\/4 plan/);
    const noService = setup();
    await expect(runGenerationLauncher(noService.argv(), noService.io({ ARENEON_WAVE_SERVICE_COMMAND: "" }))).rejects.toThrow(/service command/);
  });
});
