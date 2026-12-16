// The loop launcher of the M-C window of generations (plan format `mc-window/4`): ONE `play-generation.ts --session` process plays all the generations of
// a run, for either arm, and the launcher measures each generation from the live process tree. Usage:
//
//   mc-generations.ts --arm native-wave|showdown --setting N --run-id ID --out DIR --work-dir DIR --config C --run-dir R --engine-data E --worker-python W --ids-python PY
//     --checkpoint-a GEN --checkpoint-b GEN [--backend-ledger L (native)] [--plan P] [--full-audit-cost]
//
// The session gets one request per generation (1 is the cold one), alternating the two checkpoints, A on odd generations and B on even ones. Around each
// request the launcher reads the CPU of the session and all its descendants (`treeCpuMs`: utime, stime, cutime and cstime summed, the service, the workers,
// the policy workers and the shards included) and the wall time; the counts come from the generation's own files. A run is one JSON record
// (`OUT/<run id>/generation-run.json`, the `GenerationRun` the verdict reads), or, when it cannot be trusted, a void record
// (`generation-void.json`, with the reason). The sum of the generations' CPU must agree with the CPU the launcher itself reaped for the whole session
// (its own children's cutime and cstime) within `CPU_TOLERANCE_PERMILLE` of it or `CPU_TOLERANCE_FLOOR_MS`, whichever is larger: the generations leave out
// only the session's end, and a gap beyond that means a process of the tree went unmeasured, so the run is void.
// `--full-audit-cost` is a separate run (native only): the audit is full and 5 generations are played; its record is `generation-cost-run.json`, which the
// verdict reports apart and never judges.
import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { createInterface } from "node:readline";
import { parseArgs } from "node:util";
import { jcs, type Json, readLeagueRunRecord } from "@areneon/showdown-bridge";
import { UsageError } from "./errors.ts";
import { GenerationRefusal, generationChecks, readGenerationFacts, requireGenerationFacts } from "./generation-facts.ts";
import { type GenerationReport, type GenerationRun, readWindowPlan } from "./mc-window.ts";
import { prepareStanding } from "./native-loop-arm.ts";
import { Proc, ticksToMs, treeCpuMs, type TreeSource } from "./procfs.ts";
import { parsePlayOutput, poolOf, type RunCommand, resolveIds } from "./showdown-arm.ts";
import { routedPolicyIdOf } from "./loop-play.ts";
import { auditCommandOf, parseHostCommand, parseServiceCommand, waveReport } from "./wave-launcher.ts";

/** The sum of the generations' CPU may differ from the reaped total by this share of it (parts per thousand) or by `CPU_TOLERANCE_FLOOR_MS`, whichever is larger. */
export const CPU_TOLERANCE_PERMILLE = 20;
export const CPU_TOLERANCE_FLOOR_MS = 1000;
/** The generations of the full-audit cost run. */
export const FULL_AUDIT_COST_GENERATIONS = 5;
/** The files of a run's directory. */
export const RUN_FILE = "generation-run.json";
export const VOID_FILE = "generation-void.json";
export const COST_FILE = "generation-cost-run.json";

/** Why the sum of the generations' CPU cannot be the run's: null when it agrees with the reaped total within the tolerance. */
export function cpuConsistencyProblem(sumMs: number, reapedMs: number): string | null {
  const tolerance = Math.max(CPU_TOLERANCE_FLOOR_MS, Math.floor((reapedMs * CPU_TOLERANCE_PERMILLE) / 1000));
  if (Math.abs(sumMs - reapedMs) <= tolerance) return null;
  return `the generations' tree CPU sums to ${sumMs} ms but the launcher reaped ${reapedMs} ms for the whole session, a gap above the tolerance of ${tolerance} ms`;
}

/** One session process: its requests go in as lines, its output comes out as lines. */
export interface SessionHandle {
  pid: number;
  send(line: string): void;
  /** The next line of its stdout; null at the end of the stream. */
  next(): Promise<string | null>;
  /** Its exit code, once it has exited and been reaped. */
  exited: Promise<number>;
  kill(): void;
}

export interface LaunchPorts {
  start(command: string, args: readonly string[], options: { cwd: string; env: Record<string, string | undefined> }): SessionHandle;
  tree: TreeSource;
  /** What this process's reaped children have used (cutime + cstime), in ms. */
  reapedMs(): number;
  /** A monotonic clock in ms (a measurement, never part of a hashed record). */
  mono(): number;
}

/** The real ports: a spawned process, the real /proc and `performance.now`. */
export function realPorts(proc: Proc = new Proc()): LaunchPorts {
  return {
    start: (command, args, options) => {
      const child = spawn(command, [...args], { cwd: options.cwd, env: options.env, stdio: ["pipe", "pipe", "inherit"] });
      if (child.pid === undefined) throw new Error(`cannot start ${command}`);
      child.stdin?.on("error", () => undefined); // a session that is gone: its exit says why
      const lines = createInterface({ input: child.stdout as NodeJS.ReadableStream })[Symbol.asyncIterator]();
      const exited = new Promise<number>((done) => child.on("close", (code) => done(code ?? 1)));
      return { pid: child.pid, send: (line) => void child.stdin?.write(line), next: async () => ((await lines.next()).value as string | undefined) ?? null, exited, kill: () => void child.kill("SIGKILL") };
    },
    tree: proc,
    reapedMs: () => {
      const stat = proc.stat(process.pid);
      if (stat === null) throw new Error("this process's own /proc stat cannot be read");
      return ticksToMs(stat.cutime + stat.cstime);
    },
    mono: () => performance.now(),
  };
}

/** What a generation reports besides its CPU and wall time. */
export type Outcome = Omit<GenerationReport, "cpu_ms" | "wall_ms">;

/** One generation to play: its request line and how to read what the session left. */
export interface PlannedGeneration {
  generation: number;
  request: Record<string, string | number>;
  /** Reads the generation's own lines and files (the lines are what the session printed for it, `generation_end` apart); throws a rule sentence when they cannot be trusted. */
  read(stdout: string): Outcome;
}

export interface SessionSpec {
  run_id: string;
  arm: GenerationRun["arm"];
  setting: number;
  command: string;
  args: readonly string[];
  cwd: string;
  env: Record<string, string | undefined>;
  generations: readonly PlannedGeneration[];
  /** How long one generation (or the session's end) may take before the run is void, in ms. */
  timeout_ms: number;
}

export type LaunchOutcome = { status: "ok"; run: GenerationRun } | { status: "void"; run_id: string; reason: string };

const isObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);

/** The reason a read of the session's lines gave up, or the generation's exit code. */
type EndRead = { code: number } | { problem: string };

const TIMED_OUT = Symbol("timed out");

async function readEnd(session: SessionHandle, generation: number, timeoutMs: number, lines: string[]): Promise<EndRead> {
  let timer: NodeJS.Timeout | undefined;
  const timeout = new Promise<typeof TIMED_OUT>((done) => {
    timer = setTimeout(() => done(TIMED_OUT), timeoutMs);
  });
  try {
    for (;;) {
      const line = await Promise.race([session.next(), timeout]);
      if (line === TIMED_OUT) return { problem: `generation ${generation} did not finish within ${Math.round(timeoutMs / 1000)} s` };
      if (line === null) {
        const exit = await Promise.race([session.exited, timeout]);
        return { problem: exit === TIMED_OUT ? `the session closed its output and did not exit before generation ${generation} ended` : `the session exited with code ${exit} before generation ${generation} ended` };
      }
      let record: { kind?: unknown; generation?: unknown; code?: unknown } | null = null;
      try {
        const value: unknown = JSON.parse(line);
        record = isObject(value) ? value : null;
      } catch {
        record = null;
      }
      if (record?.kind === "generation_end") {
        if (record.generation !== generation || typeof record.code !== "number") return { problem: `the session's generation_end names generation ${String(record.generation)}, not ${generation}` };
        return { code: record.code };
      }
      if (record?.kind !== "session") lines.push(line);
    }
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Plays the generations of one run through one session process and measures each from the process tree. Returns the run's record, or why it is void: the
 * session could not start, died, left a generation that cannot be read, a generation took too long, the tree's CPU went backwards, or the sum of the generations'
 * CPU does not agree with the CPU the launcher reaped for the whole session.
 */
export async function playGenerations(spec: SessionSpec, ports: LaunchPorts): Promise<LaunchOutcome> {
  const reapedBefore = ports.reapedMs();
  const started = ports.mono();
  let session: SessionHandle;
  try {
    session = ports.start(spec.command, spec.args, { cwd: spec.cwd, env: spec.env });
  } catch (error) {
    return { status: "void", run_id: spec.run_id, reason: `the session could not be started: ${(error as Error).message}` };
  }
  const voided = async (reason: string): Promise<LaunchOutcome> => {
    session.kill();
    await session.exited;
    return { status: "void", run_id: spec.run_id, reason };
  };
  const snapshot = (): number | null => treeCpuMs(ports.tree, session.pid);
  // The cold generation starts with the session: its CPU and wall time include the start-up.
  let cpuBefore = snapshot() ?? 0;
  let wallBefore = started;
  const reports: GenerationReport[] = [];
  for (const planned of spec.generations) {
    if (reports.length > 0) {
      cpuBefore = snapshot() ?? cpuBefore;
      wallBefore = ports.mono();
    }
    session.send(`${JSON.stringify({ kind: "generation", generation: planned.generation, ...planned.request })}\n`);
    const lines: string[] = [];
    const end = await readEnd(session, planned.generation, spec.timeout_ms, lines);
    const wallAfter = ports.mono();
    const cpuAfter = snapshot();
    if ("problem" in end) return voided(end.problem);
    if (end.code !== 0) return voided(`generation ${planned.generation} ended with code ${end.code}`);
    if (cpuAfter === null) return voided(`the session process was gone when generation ${planned.generation} ended`);
    if (cpuAfter < cpuBefore) return voided(`the tree's CPU went down during generation ${planned.generation}: a process of it was reaped from outside the tree`);
    let outcome: Outcome;
    try {
      outcome = planned.read(lines.join("\n"));
    } catch (error) {
      return voided(`generation ${planned.generation} cannot be read: ${(error as Error).message}`);
    }
    reports.push({ ...outcome, cpu_ms: cpuAfter - cpuBefore, wall_ms: Math.round(wallAfter - wallBefore) });
  }
  session.send(`${JSON.stringify({ kind: "end" })}\n`);
  const exit = await Promise.race([session.exited, new Promise<null>((done) => setTimeout(() => done(null), spec.timeout_ms))]);
  if (exit === null) return voided(`the session did not exit within ${Math.round(spec.timeout_ms / 1000)} s of its end request`);
  if (exit !== 0) return { status: "void", run_id: spec.run_id, reason: `the session exited with code ${exit} after its last generation` };
  const problem = cpuConsistencyProblem(reports.reduce((sum, r) => sum + r.cpu_ms, 0), ports.reapedMs() - reapedBefore);
  if (problem !== null) return { status: "void", run_id: spec.run_id, reason: problem };
  return { status: "ok", run: { run_id: spec.run_id, arm: spec.arm, setting: spec.setting, generations: reports } };
}

export interface NativeRead {
  playDir: string;
  summaryPath: string;
  threads: number;
  workers: number | undefined;
  poolId: string;
  poolHash: string | null;
  policyId: string;
  /** The `ARENEON_NATIVE_AUDIT` the session ran under. */
  auditEnv: string;
}

/**
 * A native generation's counts from its own files: the run record, the native summary and the Episodes (through the wave launcher's own report, which
 * voids on any missing or inconsistent file). A shadow difference of any kind, a reference error or a missing seat report counts as a difference.
 */
export function readNativeGeneration(input: NativeRead, stdout: string): Outcome {
  const report = waveReport({ ...input, stdout, wallMs: 0, gpu: false });
  const record = readLeagueRunRecord(JSON.parse(readFileSync(join(input.playDir, "league-run.json"), "utf8")) as unknown);
  const param = (name: string): number => report.arm.parameters.find((p) => p.name === name)?.value as number;
  const shadowDiffs = ["seat_shadow_differences", "seat_shadow_missing_reports", "seat_shadow_reference_errors", "shadow_count_mismatches", "shadow_differences", "shadow_reference_errors"].reduce((sum, name) => sum + param(name), 0);
  return {
    games: report.counts.games,
    native_games: record.native?.native_games as number,
    decisions: report.counts.decisions,
    shadow_games: record.native?.shadow_games as number,
    shadow_diffs: shadowDiffs,
    audit_stride: param("audit_stride"),
    audit_checked: param("audit_checked"),
    audit_eligible: param("audit_eligible"),
  };
}

/** A Showdown generation's counts from its summary line and run record: no native, shadow or audit count. */
export function readShowdownGeneration(input: { playDir: string; policyId: string }, stdout: string): Outcome {
  const { summary } = parsePlayOutput(stdout);
  const record = readLeagueRunRecord(JSON.parse(readFileSync(join(input.playDir, "league-run.json"), "utf8")) as unknown);
  if (record.native !== undefined) throw new Error("a Showdown generation's run record has native counts");
  if (record.run_config_hash !== summary.run_config_hash) throw new Error("the play's run config hash differs between its summary line and its run record");
  if (record.pair_policy_id !== input.policyId) throw new Error("the generation was played with another pair than the request's");
  return { games: record.games, native_games: 0, decisions: summary.examples, shadow_games: 0, shadow_diffs: 0, audit_stride: 0, audit_checked: 0, audit_eligible: 0 };
}

/** A checkpoint pair a run plays, with the policy id of the pair. */
export interface CheckpointIds {
  preview: string;
  battle: string;
  policyId: string;
}

export interface GenerationLauncherIo {
  repoRoot: string;
  env: Readonly<Record<string, string | undefined>>;
  /** Runs a command to completion and returns its stdout (the standing and the policy ids; before the session starts, so never part of its CPU). */
  run: RunCommand;
  ports?: LaunchPorts;
}

const OPTIONS = {
  arm: { type: "string" }, setting: { type: "string" }, "run-id": { type: "string" }, out: { type: "string" }, "work-dir": { type: "string" },
  plan: { type: "string", default: "config/throughput/mc-window-generations.json" }, config: { type: "string" }, "run-dir": { type: "string" }, "engine-data": { type: "string" },
  "worker-python": { type: "string" }, "ids-python": { type: "string" }, "backend-ledger": { type: "string" }, "checkpoint-a": { type: "string" }, "checkpoint-b": { type: "string" },
  "full-audit-cost": { type: "boolean" }, "play-script": { type: "string", default: "packages/team-dataset/scripts/play-generation.ts" }, node: { type: "string", default: process.execPath },
  "policy-workers": { type: "string", default: "1" }, "wave-host-command": { type: "string" }, "generation-timeout-minutes": { type: "string", default: "240" },
} as const;

const whole = (name: string, text: string | undefined, min: number, max: number): number => {
  if (text === undefined || !/^[0-9]{1,9}$/.test(text) || Number(text) < min || Number(text) > max) throw new UsageError(`--${name} is a whole number from ${min} to ${max}`);
  return Number(text);
};

export interface LauncherResult {
  outcome: LaunchOutcome;
  /** The file the run's record was written to. */
  path: string;
}

/** `mc-generations.ts`: the whole launch of one run. Throws `UsageError` or `GenerationRefusal` before anything starts; a run that fails afterwards is a void record, not an error. */
export async function runGenerationLauncher(argv: readonly string[], io: GenerationLauncherIo): Promise<LauncherResult> {
  let values;
  try {
    ({ values } = parseArgs({ args: [...argv], options: OPTIONS, strict: true }));
  } catch (error) {
    throw new UsageError((error as Error).message);
  }
  const need = (name: keyof typeof OPTIONS): string => {
    const value = values[name];
    if (typeof value !== "string" || value === "") throw new UsageError(`--${name} is required`);
    return value;
  };
  const arm = need("arm");
  if (arm !== "native-wave" && arm !== "showdown") throw new UsageError("--arm is native-wave or showdown");
  const native = arm === "native-wave";
  const cost = values["full-audit-cost"] === true;
  if (cost && !native) throw new UsageError("--full-audit-cost is for the native arm");
  const plan = readWindowPlan(readFileSync(resolve(io.repoRoot, values.plan as string), "utf8"));
  if (plan.format !== "mc-window/4") throw new UsageError("the launcher plays a mc-window/4 plan");
  const setting = whole("setting", values.setting, 1, 1024);
  if (!(native ? plan.native_threads : plan.game_processes).includes(setting)) throw new UsageError(`--setting ${setting} is not a ${native ? "native_threads" : "game_processes"} point of the plan`);
  const runId = need("run-id");
  if (!/^[A-Za-z0-9._-]{1,64}$/.test(runId)) throw new UsageError("--run-id is letters, digits, dots, dashes and underscores");
  const config = resolve(need("config"));
  const runDir = resolve(need("run-dir"));
  const engineData = resolve(need("engine-data"));
  const workDir = resolve(need("work-dir"));
  const outDir = join(resolve(need("out")), runId);
  const python = need("worker-python");
  const idsPython = need("ids-python");
  const timeoutMs = whole("generation-timeout-minutes", values["generation-timeout-minutes"], 1, 100_000) * 60_000;
  const policyWorkers = whole("policy-workers", values["policy-workers"], 1, 64);
  let configJson: unknown;
  try {
    configJson = JSON.parse(readFileSync(config, "utf8"));
  } catch {
    throw new UsageError("--config is not a readable JSON file");
  }
  // The rules of the window, before anything starts.
  const games = isObject(configJson) && isObject(configJson.generation) ? configJson.generation.games : undefined;
  if (typeof games !== "number" || games < plan.min_native_games_per_generation) throw new GenerationRefusal(`generation size: the run config's generation.games is not a number of at least the plan's ${plan.min_native_games_per_generation} native games per generation`);
  const facts = readGenerationFacts({ plan, repoRoot: io.repoRoot, env: { ...io.env, ...(values["wave-host-command"] === undefined ? {} : { ARENEON_WAVE_HOST_COMMAND: values["wave-host-command"] }) }, runDir, a: whole("checkpoint-a", values["checkpoint-a"], 1, 1_000_000), b: whole("checkpoint-b", values["checkpoint-b"], 1, 1_000_000) });
  if (native) requireGenerationFacts(plan, facts);
  else if (generationChecks(plan, facts).some((c) => c.name === "checkpoints" && !c.ok)) throw new GenerationRefusal(`checkpoints: ${generationChecks(plan, facts).find((c) => c.name === "checkpoints")?.detail}`);
  const pair = (generation: "a" | "b"): { preview: string; battle: string } => ({ preview: facts[generation]?.preview?.checkpoint_id as string, battle: facts[generation]?.battle?.checkpoint_id as string });
  const workers = native && plan.native_workers > 0 ? plan.native_workers : undefined;
  const serviceCommand = native && workers !== undefined ? parseServiceCommand(io.env.ARENEON_WAVE_SERVICE_COMMAND) : "";
  const hostCommand = native && workers === undefined ? parseHostCommand(values["wave-host-command"] ?? io.env.ARENEON_WAVE_HOST_COMMAND) : "";
  const { poolId, poolHash } = poolOf(isObject(configJson) ? (configJson as Parameters<typeof poolOf>[0]) : {});
  // The policy ids of the two checkpoints and the standing are made before the session starts: their processes are not part of any generation's CPU.
  const resolved = (generation: "a" | "b"): CheckpointIds & { encoderVersion: string } => {
    const ids = resolveIds({ python: idsPython, repoRoot: io.repoRoot, config, engineData, ...pair(generation) }, io.run);
    return { ...pair(generation), policyId: ids.policyId, encoderVersion: ids.encoderVersion };
  };
  const checkpoints = { a: resolved("a"), b: resolved("b") };
  if (checkpoints.a.encoderVersion !== checkpoints.b.encoderVersion) throw new GenerationRefusal("checkpoints: the two checkpoints have different encoder versions");
  mkdirSync(workDir, { recursive: true });
  rmSync(join(workDir, "play"), { recursive: true, force: true });
  const statePath = join(workDir, "native-state.json");
  if (native) prepareStanding({ python: idsPython, repoRoot: io.repoRoot, config, engineData, ledger: resolve(need("backend-ledger")), runDir, generation: 1, statePath, threads: setting, writers: null }, io.run);
  const auditMode = cost ? "full" : plan.audit_mode;
  const total = cost ? FULL_AUDIT_COST_GENERATIONS : plan.generations.cold + plan.generations.warm;
  const generations: PlannedGeneration[] = Array.from({ length: total }, (_, index) => {
    const generation = index + 1;
    const own = generation % 2 === 1 ? checkpoints.a : checkpoints.b;
    const playDir = join(workDir, "play", `g${generation}`);
    const summaryPath = join(workDir, "play", `summary-g${generation}.json`);
    const common = { preview: own.preview, battle: own.battle, policy_id: own.policyId, out: playDir };
    return native
      ? { generation, request: { ...common, native_state: statePath, native_summary: summaryPath, routed_policy_id: routedPolicyIdOf(own.policyId) }, read: (stdout) => readNativeGeneration({ playDir, summaryPath, threads: setting, workers, poolId, poolHash, policyId: own.policyId, auditEnv: auditMode }, stdout) }
      : { generation, request: common, read: (stdout) => readShowdownGeneration({ playDir, policyId: own.policyId }, stdout) };
  });
  const script = resolve(io.repoRoot, values["play-script"] as string);
  const args = [
    script, "--session", "--config", config, "--run-dir", runDir, "--engine-data", engineData, "--encoder-version", checkpoints.a.encoderVersion, "--worker-python", python, "--policy-workers", String(policyWorkers),
    ...(native ? ["--game-processes", "1", "--native-wave", "--native-threads", String(setting), ...(workers === undefined ? [] : ["--native-workers", String(workers)])] : ["--game-processes", String(setting)]),
  ];
  const auditCommand = io.env.ARENEON_AUDIT_COMMAND !== undefined && io.env.ARENEON_AUDIT_COMMAND !== "" ? io.env.ARENEON_AUDIT_COMMAND : auditCommandOf(idsPython, config, engineData);
  const env: Record<string, string | undefined> = native
    ? { ...io.env, ARENEON_NATIVE_AUDIT: auditMode, ARENEON_AUDIT_COMMAND: auditCommand, RAYON_NUM_THREADS: String(setting), ARENEON_NATIVE_THREADS: String(setting), ...(workers === undefined ? { ARENEON_WAVE_HOST_COMMAND: hostCommand } : { ARENEON_WAVE_SERVICE_COMMAND: serviceCommand }) }
    : { ...io.env };
  const outcome = await playGenerations({ run_id: runId, arm, setting, command: values.node as string, args, cwd: io.repoRoot, env, generations, timeout_ms: timeoutMs }, io.ports ?? realPorts());
  mkdirSync(outDir, { recursive: true });
  const path = join(outDir, outcome.status === "void" ? VOID_FILE : cost ? COST_FILE : RUN_FILE);
  writeFileSync(path, `${jcs((outcome.status === "void" ? { run_id: outcome.run_id, reason: outcome.reason } : outcome.run) as unknown as Json)}\n`);
  return { outcome, path };
}
