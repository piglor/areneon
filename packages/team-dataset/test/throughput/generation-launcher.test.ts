// The generation launcher: one session process plays the window's generations for both arms, each measured from the process tree. The session is a stand-in
// (`fake-session-play.ts`, a real process speaking `generation-session/1`); the process tree's CPU, the launcher's reaped CPU and the clock are scripted.
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { ProcfsError } from "../../src/throughput/procfs.ts";
import { join } from "node:path";
import { readLeagueRunRecord } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { NODE_FLAGS } from "../../src/node-flags.ts";
import { UsageError } from "../../src/throughput/errors.ts";
import { GenerationRefusal } from "../../src/throughput/generation-facts.ts";
import { COST_FILE, cpuConsistencyProblem, type GenerationLauncherIo, LAUNCHER_OPTIONS, type LaunchPorts, type LaunchOutcome, playGenerations, PROFILE_FILE, readShowdownGeneration, realPorts, RUN_FILE, runGenerationLauncher, type SessionHandle, type SessionSpec, VOID_FILE } from "../../src/throughput/generation-launcher.ts";
import { evaluateGenerationWindow, type GenerationRun, readGenerationRuns, readWindowPlan, type WindowPlanV4 } from "../../src/throughput/mc-window.ts";
import { Proc } from "../../src/throughput/procfs.ts";
import type { StandingServer, StandingServerRequest } from "../../src/throughput/native-loop-arm.ts";
import { readLastCommitted as readLastCommittedForTest } from "../../src/throughput/generation-facts.ts";
import { BATTLE_A, BATTLE_B, FAKE_SESSION, hashOfFile, PREVIEW_A, PREVIEW_B, windowDir, writeGeneration } from "./generation-fixture.ts";
import { tempDir } from "./support.ts";

const repo = new URL("../../../../", import.meta.url).pathname;
const PLAN_PATH = join(repo, "config/throughput/mc-window-generations.json");
const plan = readWindowPlan(readFileSync(PLAN_PATH, "utf8")) as WindowPlanV4;

const STAND = 300;
type Ports = LaunchPorts & { stand: () => void; taken: () => number };

describe("the real ports' watch", () => {
  it("looks at the tree of a pid until stopped, and its roles read from what it saw", async () => {
    const real = realPorts(undefined, 10_000, 5);
    const stop = (real.watch as (pid: number) => () => void)(process.pid);
    await new Promise((done) => setTimeout(done, 40));
    stop();
    const roles = (real.roles as (pid: number) => Record<string, number> | null)(process.pid);
    expect(roles).not.toBeNull();
    expect(Object.keys(roles ?? {}).length).toBeGreaterThan(0);
  });
});

/**
 * Scripted ports over the real spawn: the tree's CPU at each boundary (cumulative ms, the first taken when the session starts, then one per generation), the CPU
 * the launcher has reaped (0 until a standing is built, each adding `STAND`, and `exitValue` once the session has exited) and a clock that moves 100 ms a reading.
 */
function ports(snapshots: number[], exitValue: number, over: Partial<LaunchPorts> = {}): Ports {
  let taken = 0;
  let reaped = 0;
  let clock = 0;
  const real = realPorts();
  return {
    start: (command, args, options) => {
      const handle = real.start(command, args, options);
      void handle.exited.then(() => { reaped = exitValue; });
      return handle;
    },
    snapshot: () => snapshots[Math.min(taken++, snapshots.length - 1)] as number,
    reapedMs: () => reaped,
    mono: () => (clock += 100),
    stand: () => { reaped += STAND; },
    taken: () => taken,
    ...over,
  };
}

/** Cumulative boundaries for generations of the given CPU costs: the start, then the end of each. */
const snapshotsOf = (costs: number[]): number[] => costs.reduce<number[]>((out, cost) => [...out, (out.at(-1) as number) + cost], [0]);
const COSTS = [8000, 1000, 1100, 900, 1000, 1200, 1000];
const TOTAL = COSTS.reduce((a, b) => a + b, 0);
/** What the launcher reaps for a native run of 7 generations: the tree, the 7 standings, and 200 ms of the session's end. */
const NATIVE_EXIT = TOTAL + 7 * STAND + 200;
const TOLERANCE = { permille: 20, floor_ms: 1000 };
/** A limit no test should reach, however slowly a loaded machine starts a process; under vitest's own, so that the launcher's reason is what a failure shows. */
const LONG_MS = 30_000;
/** A limit a test waits out. Only for a session that is sure to be in the state under test by then, or that a slow start leaves in it. */
const SHORT_MS = 600;
/** Waits until a process has written the file. */
const written = async (path: string): Promise<void> => {
  for (const end = Date.now() + LONG_MS; Date.now() < end && !(existsSync(path) && readFileSync(path, "utf8").trim() !== ""); ) await new Promise((done) => setTimeout(done, 20));
};

const AUDIT_ENV = { FAKE_AUDIT_MODE: "sampled", FAKE_AUDIT_CHECKED: "11" };
const policyIdsRun = (command: string, args: readonly string[]): string => {
  if (args.includes("areneon_ml.loop.play_ids")) return JSON.stringify({ encoder_version: "enc1:abc", policy_id: `policy:${args[args.indexOf("--preview") + 1]}` });
  return JSON.stringify({ state: args[args.indexOf("--state-out") + 1] });
};

interface StandingCall { request: StandingServerRequest; generation: number; statePath: string; threads: number | null; writers: number | null }

interface Setup {
  dir: string;
  work: string;
  out: string;
  argv: (extra?: string[]) => string[];
  io: (env?: Record<string, string>, p?: LaunchPorts) => GenerationLauncherIo;
  standings: StandingCall[];
  /** How many standing servers were started and how many were closed. */
  servers: { started: number; closed: number };
  log: () => Record<string, unknown>[];
  w: ReturnType<typeof windowDir>;
}
function setup(arm: "native-wave" | "showdown" = "native-wave", settingValue = arm === "native-wave" ? "2" : "4"): Setup {
  const w = windowDir();
  const work = join(w.dir, "work");
  const out = join(w.dir, "out");
  const sessionLog = join(w.dir, "session.jsonl");
  const standings: StandingCall[] = [];
  const servers = { started: 0, closed: 0 };
  return {
    dir: w.dir, work, out, w, standings, servers,
    argv: (extra = []) => ["--arm", arm, "--setting", settingValue, "--run-id", `mc-${arm}-r1`, "--out", out, "--work-dir", work, "--config", w.config, "--run-dir", w.runDir, "--engine-data", "/e.json", "--worker-python", "/py", "--ids-python", "/ids", "--backend-ledger", "/l.jsonl", "--checkpoint-a", "1", "--checkpoint-b", "2", "--play-script", FAKE_SESSION, ...extra],
    io: (env = {}, p) => {
      const own = p ?? ports(snapshotsOf(COSTS), arm === "native-wave" ? NATIVE_EXIT : TOTAL);
      const run = (command: string, args: readonly string[]): string => policyIdsRun(command, args);
      // One server for the run: its CPU (a live process, never reaped until it closes) is what each build reports.
      const standing = (request: StandingServerRequest): StandingServer => {
        servers.started++;
        return {
          build: async (call) => {
            standings.push({ request, ...call });
            return STAND;
          },
          close: async () => { servers.closed++; },
        };
      };
      return { repoRoot: repo, env: { ...AUDIT_ENV, FAKE_SESSION_LOG: sessionLog, ARENEON_WAVE_SERVICE_COMMAND: w.service, ...env }, run, standing, ports: own };
    },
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
    expect(requests.map((r) => r.generation)).toEqual([3, 4, 5, 6, 7, 8, 9]);
    expect(requests.map((r) => r.preview)).toEqual([PREVIEW_A, PREVIEW_B, PREVIEW_A, PREVIEW_B, PREVIEW_A, PREVIEW_B, PREVIEW_A]);
    expect(requests.map((r) => r.battle)).toEqual([BATTLE_A, BATTLE_B, BATTLE_A, BATTLE_B, BATTLE_A, BATTLE_B, BATTLE_A]);
    expect(requests.map((r) => r.policy_id)).toEqual([PREVIEW_A, PREVIEW_B, PREVIEW_A, PREVIEW_B, PREVIEW_A, PREVIEW_B, PREVIEW_A].map((id) => `policy:${id}`));
    expect(new Set(requests.map((r) => r.out)).size).toBe(7);
    expect(requests.every((r) => r.kind === "generation" && typeof r.native_state === "string" && typeof r.native_summary === "string" && typeof r.routed_policy_id === "string")).toBe(true);
    expect(s.log().filter((entry) => "argv" in entry)).toHaveLength(1);
    expect(path).toBe(join(s.out, "mc-native-wave-r1", RUN_FILE));
  });

  it("--skip-generations numbers the run's generations further on, the standing's too, and leaves the checkpoints' order alone", async () => {
    const s = setup();
    const { outcome } = await runGenerationLauncher(s.argv(["--skip-generations", "4"]), s.io());
    expect(outcome.status).toBe("ok");
    const requests = s.log().slice(1);
    expect(requests.map((r) => r.generation)).toEqual([7, 8, 9, 10, 11, 12, 13]);
    expect(s.standings.map((call) => call.generation)).toEqual([7, 8, 9, 10, 11, 12, 13]);
    expect(requests.slice(0, 2).map((r) => r.preview)).toEqual([PREVIEW_A, PREVIEW_B]);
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
    expect(JSON.parse(first.auditCommand)).toEqual(["/ids", "-m", "areneon_ml.loop.digest_service", "--config", s.w.config, "--engine-data", "/e.json"]);
  });

  it("starts the session exactly as the training loop does (fixtures/native-loop/session-command.json; the loop's side is tests/ml/loop/test_native_service.py)", async () => {
    const expected = JSON.parse(readFileSync(new URL("../../../../fixtures/native-loop/session-command.json", import.meta.url), "utf8")) as { run: { native_threads: number }; play_script: string; arguments: string[]; environment: Record<string, string | string[]>; differs: Record<string, string> };
    const s = setup("native-wave", String(expected.run.native_threads));
    const io = s.io();
    await runGenerationLauncher(s.argv(), io);
    const first = s.log()[0] as { argv: string[]; node: string[]; env: Record<string, string> };
    expect(first.node).toEqual(NODE_FLAGS);
    const names = new Map([[s.w.config, "<config>"], [s.w.runDir, "<run-dir>"], ["/e.json", "<engine-data>"], ["/py", "<worker-python>"], ["/ids", "<audit-python>"], ["enc1:abc", "<encoder-version>"]]);
    const named = (list: string[]): string[] => list.map((item) => names.get(item) ?? item);
    expect(named(first.argv)).toEqual(expected.arguments);
    // Every variable the launcher adds or changes, so one that only this side sets is found; the ones that may differ are named in the fixture.
    const changed = Object.fromEntries(Object.entries(first.env).filter(([name, value]) => io.env[name] !== value));
    expect(Object.keys(expected.differs).filter((name) => name.startsWith("ARENEON_") && !(name in changed))).toEqual([]);
    const { ARENEON_WAVE_SERVICE_COMMAND: _service, ...environment } = expected.environment;
    const shown = Object.entries(changed).filter(([name]) => !(name in expected.differs)).map(([name, value]) => [name, value.startsWith("[") ? named(JSON.parse(value) as string[]) : value]);
    expect(Object.fromEntries(shown)).toEqual(environment);
    // The service command is the shell's own on both sides (the launcher refuses the fixture's: it names no seat configuration).
    expect(first.env.ARENEON_WAVE_SERVICE_COMMAND).toBe(s.w.service);
    expect(LAUNCHER_OPTIONS["play-script"].default).toBe(expected.play_script);
  });

  describe("with a native profile", () => {
    const fileOf = (name: string): string => new URL(`../../../../config/native-play/${name}.json`, import.meta.url).pathname;
    const L4 = fileOf("colab-l4-v1");
    /** A service command as the speed test builds it. */
    const service = (s: Setup, ...more: string[]): Record<string, string> => ({
      ARENEON_WAVE_SERVICE_COMMAND: JSON.stringify(["env", "PYTHONPATH=/r/ml:/r/packages/schema/python:/r/.tmp/loop-py/python", "/r/.tmp/gpu-venv/bin/python", "-m", "areneon_ml.native_play.service", "--worker-bin", "/r/.tmp/loop-py/bin/areneon-wave-worker", "--dex", "/r/.tmp/ninjask/data/format/f.json", "--root", "/r", "--engine-data", "/r/fixtures/showdown/f/engine-data.json", "--slots", "512", "--damage-aware-config", s.w.seat, ...more]),
    });
    const launch = (s: Setup, extra: string[], env: Record<string, string> = {}): ReturnType<typeof runGenerationLauncher> => {
      const io = s.io({ ...service(s), ...env });
      return runGenerationLauncher(s.argv(extra), { ...io, run: (command, args, own) => (command === "nvidia-smi" ? "Tesla L4, 23034\n" : io.run(command, args, own)) });
    };
    const kept = (s: Setup, run: string): Record<string, unknown> => JSON.parse(readFileSync(join(s.out, run, PROFILE_FILE), "utf8")) as Record<string, unknown>;

    it("plays each committed profile with the speed test's command, and leaves the profile and the machine beside the record", async () => {
      for (const [name, threads] of [["colab-l4-v1", "2"], ["colab-l4-4-threads-v1", "4"]] as const) {
        const s = setup("native-wave", threads);
        const { outcome } = await launch(s, ["--native-profile", fileOf(name)], { OMP_NUM_THREADS: "2" });
        expect(outcome.status, name).toBe("ok");
        const found = kept(s, "mc-native-wave-r1");
        expect(found).toMatchObject({ name, status: "provisional", machine: { gpu_name: "Tesla L4", gpu_memory_mib: 23034 }, environment: { OMP_NUM_THREADS: "2" } });
        expect(found.sha256).toMatch(/^[0-9a-f]{64}$/);
        expect(Array.isArray(found.differs)).toBe(true);
        const { command, files } = found.service as { command: string[]; files: Record<string, string | null> };
        expect(command).toContain("areneon_ml.native_play.service");
        expect(files["--damage-aware-config"]).toMatch(/^[0-9a-f]{64}$/);
      }
    });

    it("plays with the writers of a profile that names them, as the training loop does", async () => {
      const s = setup("native-wave", "2");
      expect((await launch(s, ["--native-profile", fileOf("colab-l4-v2")])).outcome.status).toBe("ok");
      expect(s.standings.every((call) => call.writers === 4)).toBe(true);
    });

    it("does not start when anything would differ from the profile", async () => {
      const refused = async (s: Setup, extra: string[], rule: RegExp, env: Record<string, string> = {}): Promise<void> => {
        await expect(launch(s, extra, env)).rejects.toThrow(rule);
        expect(s.log()).toEqual([]);
      };
      await refused(setup("native-wave", "4"), ["--native-profile", L4], /would not measure colab-l4-v1: native_threads is 4, not the profile's 2/);
      await refused(setup(), ["--native-profile", L4, "--policy-workers", "4"], /policy_workers is 4/);
      await refused(setup(), ["--native-profile", fileOf("any-machine-v1")], /any-machine-v1 leaves sizes to the machine/);
      await refused(setup(), ["--native-profile", "/absent.json"], /not a readable JSON file/);
      const s = setup();
      await refused(s, ["--native-profile", L4], /gives --rows/, service(s, "--rows", "1"));
      await refused(s, ["--native-profile", L4], /gives --slot:/, service(s, "--slot", "64"));
      const bad = join(s.dir, "bad.json");
      writeFileSync(bad, "{}");
      await refused(setup(), ["--native-profile", bad], /native profile: a native play profile's fields/);
    });

    it("clears what an earlier run of the same id left, so no profile is claimed for figures it did not play", async () => {
      const s = setup();
      await launch(s, ["--native-profile", L4]);
      expect(kept(s, "mc-native-wave-r1").name).toBe("colab-l4-v1");
      const again = s.io();
      await runGenerationLauncher(s.argv(), again);
      expect(existsSync(join(s.out, "mc-native-wave-r1", PROFILE_FILE))).toBe(false);
    });

    it("changes nothing for the baseline, which has none of these settings", async () => {
      const s = setup("showdown");
      await launch(s, ["--native-profile", L4]);
      expect(existsSync(join(s.out, "mc-showdown-r1", PROFILE_FILE))).toBe(false);
    });
  });

  it("measures each generation from the tree around its request: the CPU delta of the tree, the wall time, the counts of its own files", async () => {
    const s = setup();
    const { path } = await runGenerationLauncher(s.argv(), s.io());
    const run = readRun(path);
    expect(run).toMatchObject({ run_id: "mc-native-wave-r1", arm: "native-wave", setting: 2 });
    expect(run.generations.map((g) => g.cpu_ms)).toEqual(COSTS.map((c) => c + STAND));
    expect(run.teardown).toMatchObject({ cpu_ms: 200 });
    expect(run.teardown?.wall_ms).toBeGreaterThan(0);
    expect(run.generations.every((g) => g.wall_ms > 0 && Number.isInteger(g.wall_ms))).toBe(true);
    expect(run.generations[0]).toEqual({ games: 6, native_games: 5, decisions: 122, cpu_ms: 8000 + STAND, wall_ms: run.generations[0]?.wall_ms, shadow_games: 2, shadow_diffs: 0, audit_stride: 13, audit_checked: 11, audit_eligible: 122, audit_ms: 7 });
  });

  it("reports what building the opponent sheet blocks again took, only when the seats read opponent sheets", async () => {
    const first = async (ms: string): Promise<unknown> => {
      const s = setup();
      return readRun((await runGenerationLauncher(s.argv(), s.io({ FAKE_SHEET_MS: ms }))).path).generations[0];
    };
    expect(await first("9")).toMatchObject({ audit_ms: 7, audit_sheet_ms: 9 });
    expect(await first("null")).not.toHaveProperty("audit_sheet_ms");
    const s = setup();
    expect((await runGenerationLauncher(s.argv(), s.io({ FAKE_SHEET_MS: "1.5" }))).outcome).toMatchObject({ status: "void", reason: expect.stringContaining("sheet blocks") as string });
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
    const total = costs.reduce((a, b) => a + b, 0) + 5 * STAND;
    const { outcome, path } = await runGenerationLauncher(s.argv(["--full-audit-cost"]), s.io({ FAKE_AUDIT_MODE: "full" }, ports(snapshotsOf(costs), total)));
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
    const { outcome, path } = await runGenerationLauncher(s.argv(), s.io({}, ports(snapshotsOf(COSTS), TOTAL)));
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
    await expect(runGenerationLauncher(s.argv(), { ...s.io({}, ports(snapshotsOf(COSTS), TOTAL)), env: { FAKE_SESSION_LOG: join(s.dir, "x.jsonl") } })).resolves.toMatchObject({ outcome: { status: "ok" } });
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
    const result = await voidOf(s, { FAKE_DIE_AT: "5" });
    expect(reasonOf(result)).toBe("the session exited with code 9 before generation 5 ended");
    expect(result.path).toBe(join(s.out, "mc-native-wave-r1", VOID_FILE));
    expect(JSON.parse(readFileSync(result.path, "utf8"))).toEqual({ run_id: "mc-native-wave-r1", reason: "the session exited with code 9 before generation 5 ended" });
    expect(existsSync(join(s.out, "mc-native-wave-r1", RUN_FILE))).toBe(false);
  });

  it("when the sum of the generations' tree CPU does not agree with the CPU the launcher reaped for the whole session", async () => {
    const s = setup();
    const result = await voidOf(s, {}, ports(snapshotsOf(COSTS), NATIVE_EXIT * 2));
    expect(reasonOf(result)).toMatch(/^the generations' tree CPU sums to 16300 ms but the launcher reaped 33000 ms .* tolerance of 1000 ms$/);
    const low = await voidOf(setup(), {}, ports(snapshotsOf(COSTS), 1000));
    expect(reasonOf(low)).toMatch(/sums to 16300 ms but the launcher reaped 1000 ms/);
  });

  it("accepts a sum within the tolerance of the reaped total, for the session's own end", async () => {
    const s = setup();
    const result = await voidOf(s, {}, ports(snapshotsOf(COSTS), NATIVE_EXIT + 800));
    expect(result.outcome.status).toBe("ok");
    expect(cpuConsistencyProblem(10_000, 11_000, TOLERANCE)).toBeNull();
    expect(cpuConsistencyProblem(10_000, 11_001, TOLERANCE)).toMatch(/tolerance of 1000 ms/);
    expect(cpuConsistencyProblem(100_000, 101_999, TOLERANCE)).toBeNull();
    expect(cpuConsistencyProblem(100_000, 103_000, TOLERANCE)).toMatch(/tolerance of 2060 ms/);
  });

  it("when a generation ends with a code other than 0, or names another generation", async () => {
    expect(reasonOf(await voidOf(setup(), { FAKE_FAIL_AT: "4" }))).toBe("generation 4 ended with code 1");
    expect(reasonOf(await voidOf(setup(), { FAKE_WRONG_END: "6" }))).toBe("the session's generation_end names generation 7, not 6");
  });

  it("when a generation's own files cannot be read (a run record of another pair, a missing summary)", async () => {
    expect(reasonOf(await voidOf(setup(), { FAKE_HASH: "0".repeat(64) }))).toMatch(/^generation 3 cannot be read: .*run config hash/);
    expect(reasonOf(await voidOf(setup(), { FAKE_NO_SUMMARY: "1" }))).toMatch(/^generation 3 cannot be read: .*no readable summary/);
  });

  it("when the tree's CPU goes down in a generation, or the session is gone from the tree at the generation's end", async () => {
    expect(reasonOf(await voidOf(setup(), {}, ports([0, 5000, 4000], 5000)))).toMatch(/^the tree's CPU went down during generation 4/);
    expect(reasonOf(await voidOf(setup(), {}, ports([0], 1, { snapshot: () => null })))).toBe("the session process was gone when generation 3 ended");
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
      timeout_ms: LONG_MS, tolerance: TOLERANCE, ...extra,
    };
  };
  const run = (s: SessionSpec, costs = [100]) => playGenerations(s, ports(snapshotsOf(costs), costs.reduce((a, b) => a + b, 0)));

  it("voids a generation that does not finish in time, and ends the session", async () => {
    const result = await run(spec({ FAKE_HANG_AT: "1" }, { timeout_ms: SHORT_MS }));
    expect(result).toEqual({ status: "void", run_id: "x", reason: "generation 1 did not finish within 1 s" });
  });

  it("voids a session that closes its output and does not exit", async () => {
    // The output is seen closed before the generation starts, so its limit runs only while the launcher waits for the exit.
    const base = ports(snapshotsOf([100]), 100);
    let session: SessionHandle | undefined;
    const prepare = async (): Promise<number> => {
      while ((await session?.next()) !== null) {
        // the session's own line
      }
      return 0;
    };
    const plain = spec({ FAKE_CLOSE: "1" }, { timeout_ms: SHORT_MS });
    const result = await playGenerations({ ...plain, generations: plain.generations.map((g) => ({ ...g, prepare })) }, { ...base, start: (...given) => (session = base.start(...given)) });
    expect(result).toEqual({ status: "void", run_id: "x", reason: "the session closed its output and did not exit before generation 1 ended" });
  });

  it("voids the same way when the standing server cannot be closed while the run is being voided", async () => {
    let closes = 0;
    const close = async (): Promise<void> => { closes++; throw new Error("close refused"); };
    expect(await run(spec({ FAKE_HANG_AT: "1" }, { close, timeout_ms: SHORT_MS }))).toEqual({ status: "void", run_id: "x", reason: "generation 1 did not finish within 1 s" });
    expect(await run(spec({ FAKE_END_CODE: "3" }, { close }))).toEqual({ status: "void", run_id: "x", reason: "the session exited with code 3 after its last generation" });
    expect(closes).toBe(2);
  });

  it("voids a session that does not exit after its end request, or exits with a code", async () => {
    // No generation is played: it would have to end within the same short limit.
    expect(await run(spec({ FAKE_NO_EXIT: "1" }, { timeout_ms: SHORT_MS, generations: [] }))).toMatchObject({ status: "void", reason: "the session did not exit within 1 s of its end request" });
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
    writeGeneration(mixed.w.runDir, 2, { preview: PREVIEW_B, battle: BATTLE_B }, { lineage: "other", configHash: hashOfFile(mixed.w.config) });
    await refused(mixed, [], /not of one lineage/);
    const same = setup();
    writeGeneration(same.w.runDir, 2, { preview: PREVIEW_A, battle: BATTLE_A }, { configHash: hashOfFile(same.w.config) });
    await refused(same, [], /same pair of checkpoints/);
    const unstored = setup();
    rmSync(join(unstored.w.runDir, "checkpoints", `${BATTLE_B}.safetensors`));
    await refused(unstored, [], /not in the run's checkpoint store/);
  });

  it("a seat configuration that does not set the plan's shadow rate and seed, or a service command that names a checkpoint", async () => {
    const rate = setup();
    writeFileSync(rate.w.seat, JSON.stringify({ shadow_seed: "1" }));
    await refused(rate, [], /shadow_rate_ppm is not set explicitly to the plan's 100000/);
    const seed = setup();
    writeFileSync(seed.w.seat, JSON.stringify({ shadow_rate_ppm: 100000, shadow_seed: "2" }));
    await refused(seed, [], /shadow_seed is not set explicitly to the plan's 1 as the string "1"/);
    // the seat maker reads the seed as a string of lower-case hexadecimal digits and refuses a number
    const number = setup();
    writeFileSync(number.w.seat, JSON.stringify({ shadow_rate_ppm: 100000, shadow_seed: 1 }));
    await refused(number, [], /shadow_seed is not set explicitly to the plan's 1 as the string "1"/);
    const named = setup();
    await refused(named, [], /names a checkpoint/, { ARENEON_WAVE_SERVICE_COMMAND: JSON.stringify([process.execPath, "-e", "0", "areneon_ml.native_play.service", "--preview", PREVIEW_A, "--damage-aware-config", named.w.seat]) });
  });

  it("starts the session with the service command carrying the plan's slots, and refuses a command whose slots differ or are absent before anything starts", async () => {
    const ok = setup();
    await runGenerationLauncher(ok.argv(), ok.io());
    const started = JSON.parse((ok.log()[0] as { service: string }).service) as string[];
    expect(started[started.indexOf("--slots") + 1]).toBe(String(plan.service_slots));
    expect(plan.service_slots).toBe(512);
    const other = setup();
    await refused(other, [], /service slots: .*--slots 64.*512/, { ARENEON_WAVE_SERVICE_COMMAND: JSON.stringify([process.execPath, "-e", "0", "areneon_ml.native_play.service", "--slots", "64", "--damage-aware-config", other.w.seat]) });
    const absent = setup();
    await refused(absent, [], /service slots: .*no --slots/, { ARENEON_WAVE_SERVICE_COMMAND: JSON.stringify([process.execPath, "-e", "0", "areneon_ml.native_play.service", "--damage-aware-config", absent.w.seat]) });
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
    await usage(["--skip-generations", "-1"], /skip-generations/);
    await usage(["--skip-generations", "x"], /--skip-generations is a whole number/);
    await expect(runGenerationLauncher(["--arm", "showdown", "--setting", "4", "--full-audit-cost"], setup().io())).rejects.toThrow(/native arm/);
    const v3 = setup();
    await expect(runGenerationLauncher(v3.argv(["--plan", join(repo, "config/throughput/mc-window.json")]), v3.io())).rejects.toThrow(/mc-window\/4 plan/);
    const noService = setup();
    await expect(runGenerationLauncher(noService.argv(), noService.io({ ARENEON_WAVE_SERVICE_COMMAND: "" }))).rejects.toThrow(/service command/);
  });
});

const alive = (pid: number): boolean => {
  try {
    return !/\) Z /.test(readFileSync(`/proc/${pid}/stat`, "utf8"));
  } catch {
    return false;
  }
};
const pidsIn = (dir: string): number[] => ["plain", "grouped"].map((name) => Number(readFileSync(join(dir, name), "utf8").trim()));
const waitForPids = (dir: string): Promise<void> => written(join(dir, "grouped"));

describe("a void run ends the whole session, not only its first process", () => {
  it("kills the session's group and every other member of its session, and returns only when none is left", async () => {
    const s = setup();
    const children = join(s.dir, "children");
    mkdirSync(children);
    const result = await runGenerationLauncher(s.argv(), s.io({ FAKE_CHILDREN: children, FAKE_FAIL_AT: "4" }));
    expect(result.outcome.status).toBe("void");
    await waitForPids(children);
    expect(pidsIn(children).map(alive)).toEqual([false, false]);
  });
  it("does the same for a generation that never finishes", async () => {
    const dir = tempDir();
    const children = join(dir, "children");
    mkdirSync(children);
    const prepare = async (): Promise<number> => {
      await waitForPids(children); // there is something to end before the limit starts to run
      return 0;
    };
    const spec: SessionSpec = {
      run_id: "x", arm: "native-wave", setting: 1, command: process.execPath, args: [FAKE_SESSION, "--session", "--native-wave", "--native-threads", "1"], cwd: dir, env: { ...process.env, FAKE_CHILDREN: children, FAKE_HANG_AT: "1" },
      generations: [{ generation: 1, request: { out: join(dir, "g1") }, prepare, read: () => { throw new Error("unreachable"); } }], timeout_ms: SHORT_MS, tolerance: TOLERANCE,
    };
    const result = await playGenerations(spec, ports(snapshotsOf([100]), 100));
    expect(result).toMatchObject({ status: "void", reason: "generation 1 did not finish within 1 s" });
    expect(pidsIn(children).map(alive)).toEqual([false, false]);
  });
  it("voids a session that exits and leaves a process of its session behind, and ends it", async () => {
    const s = setup("showdown");
    const children = join(s.dir, "children");
    mkdirSync(children);
    const result = await runGenerationLauncher(s.argv(), s.io({ FAKE_CHILDREN: children }, ports(snapshotsOf(COSTS), TOTAL)));
    expect(result.outcome).toMatchObject({ status: "void", reason: "a process of the session was left behind when it exited" });
    await waitForPids(children);
    expect(pidsIn(children).map(alive)).toEqual([false, false]);
  });
});

describe("the real ports without timing", () => {
  it("reads the monotonic clock", () => {
    const first = realPorts().mono();
    expect(realPorts().mono()).toBeGreaterThanOrEqual(first);
  });

  it("keeps killing, with a pause between rounds, while a member of the session is still listed, and stops when none is", async () => {
    // The tree source lists the session's own process for one round (as if it had not yet died), then nothing: the rounds are counted, not timed.
    let pid = 0;
    let listings = 0;
    const source = {
      pids: (): number[] => (listings++ < 1 ? [pid] : []),
      stat: (id: number) => ({ pid: id, comm: "sleep", state: "S", ppid: 1, pgrp: id, session: pid, utime: 0, stime: 0, cutime: 0, cstime: 0, threads: 1, starttime: 1, rssPages: 0 }),
    } as unknown as Proc;
    const session = realPorts(source, 5000).start("sleep", ["30"], { cwd: tempDir(), env: process.env });
    pid = session.pid;
    await expect(session.kill()).resolves.toBe(false);
    expect(listings).toBeGreaterThanOrEqual(2);
  });

  it("ignores a write to a session that no longer reads its input", async () => {
    // The session closes its input and says so on its output: the write that follows meets a closed pipe, and its error is the session's to explain.
    const session = realPorts(undefined, 5000).start("sh", ["-c", "exec 0<&-; echo ready; sleep 30"], { cwd: tempDir(), env: process.env });
    expect(await session.next()).toBe("ready");
    session.send("a line\n");
    await new Promise((done) => setImmediate(done));
    await new Promise((done) => setImmediate(done));
    await session.kill();
  });
});

describe("kill() is bounded", () => {
  it("returns within its bound when a member left the session holding the output pipe, and says whether it timed out", async () => {
    const dir = tempDir();
    const pidFile = join(dir, "away");
    const real = realPorts(undefined, 5000);
    // `setsid` puts the sleeper in a session of its own; it keeps the inherited stdout pipe open, so the session's output never closes by itself
    const session = real.start("sh", ["-c", `setsid sh -c 'echo $$ > ${pidFile}; exec sleep 30' & sleep 30`], { cwd: dir, env: process.env });
    await written(pidFile);
    const away = Number(readFileSync(pidFile, "utf8").trim());
    try {
      const started = Date.now();
      const timedOut = await session.kill();
      expect(Date.now() - started).toBeLessThan(15_000); // the sleeper holds the pipe for 30 s
      expect(timedOut).toBe(false); // the dropped pipe is what closes the output: with the destroy removed this is true after the 5 s wait
      expect(session.killWaitMs).toBe(5000);
      expect(alive(away)).toBe(true); // out of the session's reach: the bound, not a hang, is what is promised
    } finally {
      process.kill(away, "SIGKILL");
    }
  });
  it("says it did not time out when the session's processes close their output", async () => {
    const dir = tempDir();
    const session = realPorts(undefined, 5000).start("sh", ["-c", "sleep 30 & sleep 30"], { cwd: dir, env: process.env });
    await expect(session.kill()).resolves.toBe(false);
  });
});

describe("the between-run guard", () => {
  const idle = { code: 0, detail: "idle: every condition holds" };
  it("re-runs the idle guard before the run starts anything, and a run that passes it is played", async () => {
    const s = setup();
    const calls: string[] = [];
    const io = { ...s.io(), guard: () => { calls.push(`guard after ${s.standings.length} standings, ${s.log().length} session lines`); return idle; } };
    const result = await runGenerationLauncher(s.argv(), io);
    expect(result.outcome.status).toBe("ok");
    expect(calls).toEqual(["guard after 0 standings, 0 session lines"]);
  });
  it("voids a run, with the guard's rule in its record, when the host is not idle: nothing is started", async () => {
    const s = setup();
    const io = { ...s.io(), guard: () => ({ code: 3, detail: "not idle: another run is going: play-generation.ts" }) };
    const result = await runGenerationLauncher(s.argv(), io);
    expect(result.outcome).toMatchObject({ status: "void", run_id: "mc-native-wave-r1", reason: "the host was not idle before the run (the idle guard exited 3): not idle: another run is going: play-generation.ts" });
    expect(result.path).toBe(join(s.out, "mc-native-wave-r1", VOID_FILE));
    expect(JSON.parse(readFileSync(result.path, "utf8"))).toEqual({ run_id: "mc-native-wave-r1", reason: result.outcome.status === "void" ? result.outcome.reason : "" });
    expect(s.log()).toEqual([]);
    expect(s.standings).toEqual([]);
  });
  it("--shared-machine plays the run without asking the idle guard (a shared host, for relative figures only)", async () => {
    const s = setup();
    let asked = 0;
    const io = { ...s.io(), guard: () => { asked++; return { code: 3, detail: "not idle" }; } };
    const result = await runGenerationLauncher(s.argv(["--shared-machine"]), io);
    expect(result.outcome.status).toBe("ok");
    expect(asked).toBe(0);
  });
  it("runs the harness's own guard through the launcher's command runner when none is given, and reads its stderr when it fails", async () => {
    const s = setup();
    const seen: string[][] = [];
    const base = s.io();
    const failing = { ...base, run: (command: string, args: readonly string[]): string => {
      if (args.some((a) => a.endsWith("throughput-bench.ts")) && args.includes("guard")) {
        seen.push([...args]);
        throw Object.assign(new Error("Command failed"), { status: 3, stdout: "load average 0.1\n", stderr: "not idle: the 1-minute load average is 2.5, above 1\n" });
      }
      return base.run(command, args, {});
    } };
    const result = await runGenerationLauncher(s.argv(), failing);
    expect(seen).toHaveLength(1);
    expect(result.outcome).toMatchObject({ status: "void", reason: "the host was not idle before the run (the idle guard exited 3): not idle: the 1-minute load average is 2.5, above 1" });
    const passing = { ...base, run: (command: string, args: readonly string[]): string => (args.includes("guard") ? "load average 0.1\nidle: every condition holds\n" : base.run(command, args, {})) };
    expect((await runGenerationLauncher(s.argv(), passing)).outcome.status).toBe("ok");
  });
  it("a run that is played again replaces the record a void left", async () => {
    const s = setup();
    const notIdle = { ...s.io(), guard: () => ({ code: 3, detail: "not idle: x" }) };
    const first = await runGenerationLauncher(s.argv(), notIdle);
    expect(existsSync(first.path)).toBe(true);
    const again = await runGenerationLauncher(s.argv(), { ...s.io(), guard: () => idle });
    expect(again.outcome.status).toBe("ok");
    expect(existsSync(first.path)).toBe(false);
    expect(existsSync(again.path)).toBe(true);
  });
  it("refuses a run's rules before it asks the guard anything", async () => {
    const s = setup();
    let asked = 0;
    await expect(runGenerationLauncher(s.argv(["--checkpoint-b", "1"]), { ...s.io(), guard: () => { asked++; return idle; } })).rejects.toThrow(/one generation/);
    expect(asked).toBe(0);
  });
});

describe("a void run's reason says when its session would not end", () => {
  const stuck = (members: number[]): LaunchPorts => {
    const base = ports(snapshotsOf(COSTS), TOTAL);
    return { ...base, start: (command, args, options) => {
      const handle = base.start(command, args, options);
      return { ...handle, killWaitMs: 10_000, members: () => members, kill: async () => { await handle.kill(); return true; } };
    } };
  };
  it("appends that its output did not close within the bound, and the session pids still present", async () => {
    const s = setup("showdown");
    const result = await runGenerationLauncher(s.argv(), s.io({ FAKE_FAIL_AT: "3" }, stuck([4242, 4243])));
    expect(result.outcome).toMatchObject({ status: "void", reason: "generation 3 ended with code 1; the session's output did not close within 10 s of ending its processes; session pids still present: 4242, 4243" });
  });
  it("names the pids that are still present even when the wait did not time out, and nothing when none is", async () => {
    const s = setup("showdown");
    const base = ports(snapshotsOf(COSTS), TOTAL);
    const quiet: LaunchPorts = { ...base, start: (c, a, o) => ({ ...base.start(c, a, o), killWaitMs: 10_000, members: () => [], kill: async () => false }) };
    const clean = await runGenerationLauncher(s.argv(), s.io({ FAKE_FAIL_AT: "3" }, quiet));
    expect(clean.outcome).toMatchObject({ status: "void", reason: "generation 3 ended with code 1" });
  });
});

describe("the boundaries of the generations", () => {
  it("are contiguous: each generation's end is the next one's start, and what a session does after generation_end lands in the next generation", async () => {
    const s = setup("showdown");
    const { path } = await runGenerationLauncher(s.argv(), s.io({}, ports([10, 110, 410, 460, 960, 1000, 1500, 2000], 2000)));
    expect(readRun(path).generations.map((g) => g.cpu_ms)).toEqual([100, 300, 50, 500, 40, 500, 500]);
    expect(readRun(path).teardown).toMatchObject({ cpu_ms: 10 });
  });
  it("count the session's end apart as the teardown, and void a tree that does not hold still", async () => {
    const s = setup("showdown");
    const { path } = await runGenerationLauncher(s.argv(), s.io({}, ports(snapshotsOf(COSTS), TOTAL + 400)));
    expect(readRun(path).teardown?.cpu_ms).toBe(400);
    const moving = await runGenerationLauncher(setup("showdown").argv(), setup("showdown").io({}, ports([0], 1, { snapshot: () => { throw new ProcfsError("the process tree did not hold still: x"); } })));
    expect(moving.outcome).toMatchObject({ status: "void", reason: "the session's tree cannot be read: the process tree did not hold still: x" });
    let calls = 0;
    const late = await runGenerationLauncher(setup("showdown").argv(), setup("showdown").io({}, ports([0], 1, { snapshot: () => { if (calls++ > 0) throw new ProcfsError("again"); return 0; } })));
    expect(late.outcome).toMatchObject({ status: "void", reason: "the session's tree cannot be read when generation 3 ended: again" });
  });
});

describe("a native generation's standing", () => {
  it("is built per request by the driver's own code for that generation, after the run's last committed one, with the threads, and its CPU is the generation's", async () => {
    const s = setup();
    const { path } = await runGenerationLauncher(s.argv(), s.io());
    expect(s.standings.map((call) => call.generation)).toEqual([3, 4, 5, 6, 7, 8, 9]);
    expect(s.standings.every((call) => call.threads === 2 && call.writers === null && call.request.runDir === s.w.runDir)).toBe(true);
    const states = s.log().slice(1).map((r) => r.native_state);
    expect(new Set(states).size).toBe(7);
    expect(states[0]).toBe(join(s.work, "play", "native-state-g3.json"));
    expect(readRun(path).generations.every((g, i) => g.cpu_ms === (COSTS[i] as number) + STAND)).toBe(true);
  });
  it("is built by ONE server for the whole run, started in the cold generation and closed once the session has ended", async () => {
    const s = setup();
    const { outcome } = await runGenerationLauncher(s.argv(), s.io());
    expect(outcome.status).toBe("ok");
    expect(s.servers).toEqual({ started: 1, closed: 1 });
    expect(new Set(s.standings.map((call) => call.request)).size).toBe(1);
  });
  it("counts the server's start in the cold generation: its CPU is the generation's, and the run still agrees with the reaped total", async () => {
    const s = setup();
    const own = ports(snapshotsOf(COSTS), NATIVE_EXIT + 4000);
    let builds = 0;
    const io = { ...s.io({}, own), standing: (): StandingServer => ({ build: async () => (builds++ === 0 ? STAND + 4000 : STAND), close: async () => undefined }) };
    const { path, outcome } = await runGenerationLauncher(s.argv(), io);
    expect(outcome.status).toBe("ok");
    const run = readRun(path);
    expect(run.generations.map((g) => g.cpu_ms)).toEqual(COSTS.map((c, i) => c + STAND + (i === 0 ? 4000 : 0)));
    expect(run.teardown?.cpu_ms).toBe(200);
  });
  it("closes the server before the run's reaped total is read, so its CPU is in the total", async () => {
    const s = setup();
    const order: string[] = [];
    const own = ports(snapshotsOf(COSTS), NATIVE_EXIT);
    const reaped = own.reapedMs;
    const io = { ...s.io({}, { ...own, reapedMs: () => { order.push("reaped"); return reaped(); } }), standing: (): StandingServer => ({ build: async () => STAND, close: async () => { order.push("close"); } }) };
    await runGenerationLauncher(s.argv(), io);
    expect(order.lastIndexOf("close")).toBeGreaterThan(-1);
    expect(order.slice(order.lastIndexOf("close") + 1)).toEqual(["reaped"]);
  });
  it("is closed too when the run is void", async () => {
    const s = setup();
    const io = { ...s.io(), standing: (): StandingServer => ({ build: async () => { throw new Error("native-standing: refused"); }, close: async () => { s.servers.closed++; } }) };
    const result = await runGenerationLauncher(s.argv(), io);
    expect(result.outcome).toMatchObject({ status: "void", reason: "generation 3 cannot be prepared: native-standing: refused" });
    expect(s.servers.closed).toBe(1);
  });
  it("is closed when the session exits non-zero after its last generation", async () => {
    const s = setup();
    const result = await runGenerationLauncher(s.argv(), s.io({ FAKE_END_CODE: "3" }));
    expect(result.outcome).toMatchObject({ status: "void", reason: "the session exited with code 3 after its last generation" });
    expect(s.servers).toEqual({ started: 1, closed: 1 });
  });
  it("is not part of the Showdown arm, which the real loop does not give one", async () => {
    const s = setup("showdown");
    await runGenerationLauncher(s.argv(), s.io());
    expect(s.standings).toEqual([]);
  });
  it("a standing that cannot be built voids the run, with its generation", async () => {
    const s = setup();
    const io = { ...s.io(), standing: (): StandingServer => ({ build: async () => { throw new Error("native-standing: refused"); }, close: async () => undefined }) };
    const result = await runGenerationLauncher(s.argv(), io);
    expect(result.outcome).toMatchObject({ status: "void", reason: "generation 3 cannot be prepared: native-standing: refused" });
  });
});

describe("a generation's shadow evidence and the checkpoints' config", () => {
  it("counts a shadow check that sampled no game as a failure", async () => {
    const s = setup();
    const { path } = await runGenerationLauncher(s.argv(), s.io({ FAKE_NO_SAMPLE: "1" }));
    expect(readRun(path).generations[0]?.shadow_diffs).toBe(1);
  });
  it("refuses checkpoints of another run config than the --config given, and a --config that is not JSON", async () => {
    const s = setup();
    writeFileSync(s.w.config, JSON.stringify({ generation: { games: 1501 } }));
    await expect(runGenerationLauncher(s.argv(), s.io())).rejects.toThrow(/run_config_hash is not the hash of the --config/);
    const t = setup();
    writeGeneration(t.w.runDir, 1, { preview: PREVIEW_A, battle: BATTLE_A }, { configHash: hashOfFile(t.w.config) });
    expect(readLastCommittedForTest(t.w.runDir)).toBe(2);
  });
});

describe("a real tree of busy processes", () => {
  it("matches the reaped total: the tree's CPU while its parts run and exit, and the teardown, within a small bound", async () => {
    // burns until the process itself has used `ms` of CPU, so the figure asserted below holds however loaded the machine is
    const burn = (ms: number): string => `${process.execPath} -e "while(process.cpuUsage().user+process.cpuUsage().system<${ms * 1000}){}"`;
    const real = realPorts();
    const reapedBefore = real.reapedMs();
    const dir = tempDir();
    const done = join(dir, "done");
    // two busy children, one exiting early (reaped by the shell, so its CPU moves to the shell's), then the shell idles in a sleep
    const session = real.start("sh", ["-c", `${burn(150)} & ${burn(450)} & wait; touch ${done}; sleep 5`], { cwd: dir, env: process.env });
    for (let i = 0; i < 400 && !existsSync(done); i++) await new Promise((resolve) => setTimeout(resolve, 25));
    expect(existsSync(done)).toBe(true);
    const settled = real.snapshot(session.pid) as number;
    expect(settled).toBeGreaterThanOrEqual(500);
    await session.kill();
    await session.exited;
    const reaped = real.reapedMs() - reapedBefore;
    expect(Math.abs(reaped - settled)).toBeLessThanOrEqual(150);
  });
});

describe("the start-up breakdown of a run", () => {
  it("keeps the phase lines the run's processes wrote during the cold generation, summed per process and phase, and skips a malformed line", async () => {
    const s = setup();
    const { path } = await runGenerationLauncher(s.argv(), s.io());
    const run = readRun(path);
    expect(run.startup?.phases).toEqual([
      { process: "fake", phase: "play", cpu_ms: 3, wall_ms: 2 },
      { process: "fake", phase: "start", cpu_ms: 7, wall_ms: 9 },
    ]);
    expect(run.startup?.roles).toEqual([]);
    expect(s.standings[0]?.request.env).toEqual({ ARENEON_PHASE_LOG: join(s.work, "phases.jsonl") });
  });

  it("gives each role its CPU in the cold generation and its median in the warm ones, the standing server's from what each generation adds for it", async () => {
    const s = setup();
    let reading = 0;
    // cumulative per role: the service spends 5000 ms in the cold generation and 100 in each warm one; the play process 50 a generation; a worker appears in the second
    const roles = (): Record<string, number> => {
      const n = reading++;
      return n === 0 ? { play: 0 } : { service: 5000 + 100 * (n - 1), play: 50 * n, ...(n >= 2 ? { wave_worker: 30 * (n - 1) } : {}) };
    };
    const own = ports(snapshotsOf(COSTS), NATIVE_EXIT, { roles });
    const { path } = await runGenerationLauncher(s.argv(), s.io({}, own));
    const run = readRun(path);
    expect(run.startup?.roles).toEqual([
      { role: "play", cold_cpu_ms: 50, warm_cpu_ms: 50 },
      { role: "service", cold_cpu_ms: 5000, warm_cpu_ms: 100 },
      { role: "standing", cold_cpu_ms: STAND, warm_cpu_ms: STAND },
      { role: "wave_worker", cold_cpu_ms: 0, warm_cpu_ms: 30 },
    ]);
  });

  it("is absent when neither the roles nor the phases are read, and a session that is gone reads as no roles", async () => {
    const dir = tempDir();
    const spec: SessionSpec = {
      run_id: "x", arm: "native-wave", setting: 1, command: process.execPath, args: [FAKE_SESSION, "--session", "--native-wave", "--native-threads", "1"], cwd: dir, env: { ...process.env, ...AUDIT_ENV, ARENEON_PHASE_LOG: "" },
      generations: [{ generation: 1, request: { preview: "p", battle: "b", policy_id: "q", out: join(dir, "g1"), native_state: "s", native_summary: join(dir, "s1.json"), routed_policy_id: "r" }, read: () => ({ games: 1, native_games: 1, decisions: 1, shadow_games: 0, shadow_diffs: 0, audit_stride: 0, audit_checked: 0, audit_eligible: 0 }) }],
      timeout_ms: LONG_MS, tolerance: TOLERANCE,
    };
    const quiet = await playGenerations(spec, ports([0, 100], 100));
    expect(quiet).toMatchObject({ status: "ok" });
    expect(quiet.status === "ok" && quiet.run.startup).toBe(undefined);
    const gone = await playGenerations({ ...spec, generations: spec.generations.map((g) => ({ ...g, request: { ...g.request, out: join(dir, "g1b") } })) }, ports([0, 100], 100, { roles: () => null }));
    expect(gone.status === "ok" && gone.run.startup).toEqual({ roles: [], phases: [] });

    // a port that watches the tree is started with the session's pid and stopped before the run ends
    let watched: number | undefined;
    let stopped = 0;
    const watching = await playGenerations({ ...spec, generations: spec.generations.map((g) => ({ ...g, request: { ...g.request, out: join(dir, "g1c") } })) }, ports([0, 100], 100, { roles: () => ({ play: 1 }), watch: (pid) => { watched = pid; return () => { stopped += 1; }; } }));
    expect(watching).toMatchObject({ status: "ok" });
    expect(watched).toBeGreaterThan(0);
    expect(stopped).toBe(1);
  });
});
