// The native loop-play arm of the M-A comparison: the command it runs, the ArmReport and the per-game sidecar it leaves, the cases that
// void a run, the standing preparation, and the accounting of every process of its tree (a stand-in play with a child for the engine's server).
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { spawn } from "node:child_process";
import { join } from "node:path";
import { type Proc } from "../../src/throughput/procfs.ts";
import { readArmReport } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { NODE_FLAGS } from "../../src/node-flags.ts";
import { readLoopPlay, routedPolicyIdOf } from "../../src/throughput/loop-play.ts";
import { classifyNative, nativeLoopArm, type NativeLoopArmOptions, prepareStanding, standingServerArgs, startStandingServer } from "../../src/throughput/native-loop-arm.ts";
import { defaultRunOptions, runArm } from "../../src/throughput/runner.ts";
import { fakeDeps, tempDir } from "./support.ts";

const POLICY = `policy:${"a".repeat(64)}`; // the pair id of the league record sample the stand-in play leaves
const FAKE_NATIVE_PLAY = new URL("./fake-native-play.ts", import.meta.url).pathname;

const options = (dir: string, extra: Partial<NativeLoopArmOptions> = {}): NativeLoopArmOptions => ({
  repoRoot: "/repo", node: "/usr/bin/node", nice: null, config: "/runs/config.json", runDir: "/runs/lr1", preview: "p".repeat(64), battle: "b".repeat(64),
  policyId: POLICY, encoderVersion: "enc1:abc", engineData: "/repo/engine-data.json", workerPython: "/repo/.venv/bin/python", generation: 1, gameProcesses: 1,
  policyWorkers: 1, nodeHeapMb: null, poolId: "train-v1", poolHash: "7".repeat(64), outDir: join(dir, "arm"), playScript: "packages/team-dataset/scripts/play-generation.ts",
  statePath: join(dir, "state.json"), summaryPath: join(dir, "arm", "native-summary.json"),
  ninjask: { python: "/py312", data: "/ninjask/data", pythonpath: "/ninjask/python" }, threads: 2, writers: null, ...extra,
});

/** A finished native play on disk, as the stand-in play leaves it. */
function finished(dir: string, summary: unknown, divergences = 0): { runDir: string; stdoutPath: string; stderrPath: string } {
  const out = join(dir, "arm");
  mkdirSync(join(out, "episodes"), { recursive: true });
  const league = JSON.parse(readFileSync(new URL("../../../../fixtures/contracts/v1/league-run-record/valid/native.json", import.meta.url), "utf8")) as Record<string, unknown>;
  writeFileSync(join(out, "league-run.json"), JSON.stringify({ ...league, pair_policy_id: POLICY, native: { ...(league.native as object), divergences } }));
  const games = Array.from({ length: 6 }, (_, game) => ({ game, seed: `s${game}`, ...(game === 5 ? {} : { engine: "native" }) }));
  writeFileSync(join(out, "generation.json"), JSON.stringify({ games }));
  for (const game of [0, 5]) writeFileSync(join(out, "episodes", `${game}.json`), JSON.stringify({ provenance: { behaviour_policy_id: game === 5 ? routedPolicyIdOf(POLICY) : POLICY, collection: { seed: `s${game}` } }, decisions: [{}, {}, {}] }));
  if (summary !== undefined) writeFileSync(join(out, "native-summary.json"), JSON.stringify(summary));
  writeFileSync(join(dir, "arm.out"), `${JSON.stringify({ generation: 1, run_config_hash: league.run_config_hash, training_set_hash: "d".repeat(64), examples: 6 })}\n`);
  return { runDir: dir, stdoutPath: join(dir, "arm.out"), stderrPath: join(dir, "arm.err") };
}
const clean = { committed_attempt: 1, attempts: [{ attempt: 1 }], native: { native_games: 5, routed_games: 1, shadow_games: 2, divergences: 0 } };

describe("nativeLoopArm: the command", () => {
  it("is the loop's own play call, with the standing, the summary and the routed id, and the native module in its environment", () => {
    const arm = nativeLoopArm(options("/x"));
    expect(arm.args).toEqual([
      ...NODE_FLAGS,
      "/repo/packages/team-dataset/scripts/play-generation.ts",
      "--config", "/runs/config.json", "--generation", "1", "--policy-id", POLICY, "--preview", "p".repeat(64), "--battle", "b".repeat(64),
      "--run-dir", "/runs/lr1", "--engine-data", "/repo/engine-data.json", "--encoder-version", "enc1:abc", "--worker-python", "/repo/.venv/bin/python", "--out", "/x/arm",
      "--native-state", "/x/state.json", "--native-summary", "/x/arm/native-summary.json", "--routed-policy-id", routedPolicyIdOf(POLICY),
      "--policy-workers", "1", "--game-processes", "1", "--profile",
    ]);
    expect(arm.env).toEqual({ ARENEON_NINJASK_PYTHON: "/py312", ARENEON_NINJASK_DATA: "/ninjask/data", ARENEON_NINJASK_PYTHONPATH: "/ninjask/python" });
    expect(arm.cwd).toBe("/repo");
  });

  it("names itself native-loop with its knobs sorted, and has no GPU", () => {
    const { description } = nativeLoopArm(options("/x", { writers: 4 }));
    expect(description.arm.id).toBe("native-loop");
    expect(description.arm.parameters.map((p) => `${p.name}=${p.value}`)).toEqual(["game_processes=1", "generation=1", "native_threads=2", "native_writers=4", "policy_workers=1"]);
    expect(nativeLoopArm(options("/x", { threads: null })).description.arm.parameters.map((p) => p.name)).toEqual(["game_processes", "generation", "policy_workers"]);
    expect(description.gpu_used).toBe(false);
  });

  it("refuses more than one game process, which the native generation does not support", () => {
    expect(() => nativeLoopArm(options("/x", { gameProcesses: 2 }))).toThrow("one game process");
  });

  it("names the engine's server as a role of its own", () => {
    expect(classifyNative(["/py312", "/repo/packages/native-engine-bridge/python/battle_server.py"], "python")).toBe("native_server");
    expect(classifyNative(["/repo/.venv/bin/python", "-I", "-m", "areneon_ml.worker"], "python")).toBe("policy_worker");
    expect(classifyNative(["node", "/repo/packages/team-dataset/scripts/play-generation.ts"], "node")).toBe("game_process");
  });
});

describe("nativeLoopArm: the report", () => {
  it("counts the routed games as the games Showdown played, and leaves the per-game split beside the record", async () => {
    const dir = tempDir();
    const report = await nativeLoopArm(options(dir)).collect({ ...finished(dir, clean), exitCode: 0, wallMs: 10_000 });
    expect(readArmReport(JSON.parse(JSON.stringify(report)))).toEqual(report);
    expect(report.arm.id).toBe("native-loop");
    expect(report.counts).toEqual({ games: 6, games_forfeited: 1, games_on_showdown: 1, decisions: 6, scripted_decisions: 0 });
    const sidecar = readLoopPlay(dir);
    expect(sidecar?.native).toEqual({ native_games: 5, routed_games: 1, shadow_games: 2, divergences: 0 });
    expect(sidecar?.per_game.map((g) => `${g.game}:${g.engine}:${g.decisions}`)).toEqual(["0:native:3", "1:native:0", "2:native:0", "3:native:0", "4:native:0", "5:showdown:3"]);
  });

  it("is void when the first attempt did not commit, when a shadow replay differed, when the play aborted or left no summary; the sidecar stays", async () => {
    const dir = tempDir();
    const arm = nativeLoopArm(options(dir));
    await expect(arm.collect({ ...finished(dir, { ...clean, attempts: [{}, {}], committed_attempt: 2 }), exitCode: 0, wallMs: 1 })).rejects.toThrow("first attempt");
    expect(readLoopPlay(dir)?.attempts).toBe(2);
    await expect(arm.collect({ ...finished(dir, { aborted: true, message: "x" }), exitCode: 0, wallMs: 1 })).rejects.toThrow("first attempt");
    await expect(arm.collect({ ...finished(dir, { ...clean, native: { ...clean.native, divergences: 1 } }, 1), exitCode: 0, wallMs: 1 })).rejects.toThrow("shadow check saw a difference");
    expect(readLoopPlay(dir)?.native?.divergences).toBe(1);
    const bare = tempDir();
    await expect(nativeLoopArm(options(bare)).collect({ ...finished(bare, undefined), exitCode: 0, wallMs: 1 })).rejects.toThrow("no readable summary");
  });
});

describe("nativeLoopArm: the decisions", () => {
  it("is void when the Episodes (routed-id ones included) do not add up to the training set's decisions", async () => {
    const dir = tempDir();
    const context = finished(dir, clean);
    writeFileSync(join(dir, "arm.out"), `${JSON.stringify({ generation: 1, run_config_hash: JSON.parse(readFileSync(join(dir, "arm", "league-run.json"), "utf8")).run_config_hash, training_set_hash: "d".repeat(64), examples: 7 })}\n`);
    await expect(nativeLoopArm(options(dir)).collect({ ...context, exitCode: 0, wallMs: 1 })).rejects.toThrow("disagree on the number of decisions");
  });
});

describe("prepareStanding", () => {
  const request = { python: "/venv/bin/python", repoRoot: "/repo", config: "/c.json", engineData: "/e.json", ledger: "/l.jsonl", runDir: "/run", generation: 2, statePath: "/s.json", threads: 6, writers: null };

  it("asks the Python package that builds the driver's standing, with the worktree's code first on the path", () => {
    const calls: { command: string; args: readonly string[]; env: Record<string, string> }[] = [];
    prepareStanding(request, (command, args, env) => {
      calls.push({ command, args, env });
      return `${JSON.stringify({ state: "/s.json" })}\n`;
    });
    expect(calls[0]).toEqual({
      command: "/venv/bin/python",
      args: ["-s", "-P", "-m", "areneon_ml.loop.native_standing", "--config", "/c.json", "--engine-data", "/e.json", "--backend-ledger", "/l.jsonl", "--run-dir", "/run", "--generation", "2", "--state-out", "/s.json", "--threads", "6"],
      env: { PYTHONPATH: "/repo/ml:/repo/packages/schema/python:/repo" },
    });
  });

  it("passes the writers when given and refuses an answer that does not name the file", () => {
    let seen: readonly string[] = [];
    prepareStanding({ ...request, threads: null, writers: 3 }, (_c, args) => ((seen = args), JSON.stringify({ state: "/s.json" })));
    expect(seen.slice(-2)).toEqual(["--writers", "3"]);
    expect(() => prepareStanding(request, () => "garbage")).toThrow("did not report");
    expect(() => prepareStanding(request, () => JSON.stringify({ state: "/other.json" }))).toThrow("did not report");
  });
});

describe("the accounting of the arm's whole tree", () => {
  it("counts the CPU of the engine's server child beside the game process, and keeps the per-game split", async () => {
    const dir = tempDir();
    const outDir = join(dir, "run");
    const arm = nativeLoopArm(options(dir, { node: process.execPath, playScript: FAKE_NATIVE_PLAY, repoRoot: process.cwd(), outDir: join(dir, "arm"), summaryPath: join(dir, "arm", "native-summary.json") }));
    // the stand-in lives outside the repo root's scripts: run it directly, as the harness runs any arm
    const spec = { ...arm, args: arm.args.map((a) => (a.endsWith("play-generation.ts") ? FAKE_NATIVE_PLAY : a)) };
    const { record } = await runArm(spec, defaultRunOptions({ mode: "non-idle", runId: "nat-1", outDir, procIntervalMs: 50, conditionIntervalMs: 150, startWindowMs: 5 }), fakeDeps());
    expect(record.valid).toBe(true);
    const roles = Object.fromEntries(record.cpu.by_role.map((r) => [r.role, r]));
    expect(Object.keys(roles).sort()).toEqual(["native_server", "node"]); // the stand-in is not named play-generation.ts, so the harness calls it by its program
    // the server child measured its own CPU; the accounting must hold at least that much of it, less a clock tick or two (the kernel counts in 10 ms ticks)
    const burned = Math.floor((JSON.parse(readFileSync(join(dir, "arm", "server-cpu.json"), "utf8")) as { cpu_us: number }).cpu_us / 1000);
    expect(burned).toBeGreaterThanOrEqual(200);
    const TICKS_MS = 20;
    expect(roles.native_server?.cpu_ms).toBeGreaterThanOrEqual(burned - TICKS_MS);
    expect(record.cpu.total_ms).toBeGreaterThanOrEqual(burned + 150 - 2 * TICKS_MS); // the server's measured CPU and the game process's 150 ms
    expect(record.report.counts).toMatchObject({ games: 6, games_on_showdown: 1, decisions: 122 });
    const sidecar = readLoopPlay(outDir);
    expect(sidecar?.per_game.reduce((n, g) => n + g.decisions, 0)).toBe(122);
  });
});

describe("the standing server (one Python process for the run)", () => {
  const FAKE_SERVER = new URL("./fake-standing-server.ts", import.meta.url).pathname;
  const request = { python: "/venv/bin/python", repoRoot: "/repo", config: "/c.json", engineData: "/e.json", ledger: "/l.jsonl", runDir: "/run" };
  const spawnFake = (env: Record<string, string> = {}) => () => spawn(process.execPath, [FAKE_SERVER], { env: { ...process.env, ...env }, stdio: ["pipe", "pipe", "inherit"] });

  it("is asked for the driver's standing in serve mode, with no generation and no output file of its own", () => {
    expect(standingServerArgs(request)).toEqual(["-s", "-P", "-m", "areneon_ml.loop.native_standing", "--config", "/c.json", "--engine-data", "/e.json", "--backend-ledger", "/l.jsonl", "--run-dir", "/run", "--serve"]);
  });

  it("answers every generation from the one process, and reports the CPU it used since its last answer, its start in the first", async () => {
    const dir = tempDir();
    const server = startStandingServer(request, spawnFake({ FAKE_START_MS: "300", FAKE_BUILD_MS: "100" }));
    const first = await server.build({ generation: 3, statePath: join(dir, "a.json"), threads: 2, writers: null });
    const second = await server.build({ generation: 4, statePath: join(dir, "b.json"), threads: 2, writers: null });
    // The start (300 ms of CPU) is in the first answer; the second reports only what came after it (the /proc ticks of a busy runner can lag, so only its bounds are asserted).
    expect(first).toBeGreaterThanOrEqual(200);
    expect(second).toBeGreaterThanOrEqual(0);
    expect(second).toBeLessThan(first + 1000);
    expect(readFileSync(join(dir, "a.json"), "utf8").split(" ")[0]).toBe(readFileSync(join(dir, "b.json"), "utf8").split(" ")[0]);
    await server.close();
  });

  it("refuses with the server's own sentence, and with a rule when it is gone", async () => {
    const dir = tempDir();
    const server = startStandingServer(request, spawnFake());
    await expect(server.build({ generation: 0, statePath: join(dir, "x.json"), threads: null, writers: null })).rejects.toThrow("native-standing: --generation must be at least 1");
    await expect(server.build({ generation: 13, statePath: join(dir, "y.json"), threads: null, writers: null })).rejects.toThrow("the standing server ended");
    await server.close();
  });

  it("refuses an answer that is not JSON or does not name the file, whatever the process", async () => {
    const dir = tempDir();
    for (const reply of ["garbage", "wrong"]) {
      const server = startStandingServer(request, spawnFake({ FAKE_REPLY: reply }));
      await expect(server.build({ generation: 3, statePath: join(dir, "z.json"), threads: null, writers: 1 })).rejects.toThrow("did not report the standing file it wrote");
      await server.close();
    }
  });

  it("reports no CPU when its process cannot be read, and starts the real process by default (one that cannot start ends the run with a rule)", async () => {
    const dir = tempDir();
    const unreadable = { stat: () => null } as unknown as Proc;
    const server = startStandingServer(request, spawnFake(), unreadable);
    expect(await server.build({ generation: 3, statePath: join(dir, "p.json"), threads: null, writers: null })).toBe(0);
    await server.close();
    // the default starter runs `python` with the module's arguments: node refuses them and exits, which the server reports as its end
    const gone = startStandingServer({ ...request, python: process.execPath });
    await expect(gone.build({ generation: 3, statePath: join(dir, "q.json"), threads: null, writers: null })).rejects.toThrow("the standing server ended");
    await gone.close();
  });

  it("answers a binary that cannot be started with a rule sentence, never a crash of the launcher", async () => {
    const dir = tempDir();
    const server = startStandingServer({ ...request, python: join(dir, "no-such-python") });
    await expect(server.build({ generation: 3, statePath: join(dir, "n.json"), threads: null, writers: null })).rejects.toThrow("the standing server could not be started");
    await server.close();
  });
});
