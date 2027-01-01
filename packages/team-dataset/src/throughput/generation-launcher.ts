// The loop launcher of the M-C window of generations (plan format `mc-window/4`): ONE `play-generation.ts --session` process plays all the generations of
// a run, for either arm, and the launcher measures each generation from the live process tree. Usage:
//
//   mc-generations.ts --arm native-wave|showdown --setting N --run-id ID --out DIR --work-dir DIR --config C --run-dir R --engine-data E --worker-python W --ids-python PY
//     --checkpoint-a GEN --checkpoint-b GEN [--backend-ledger L (native)] [--plan P] [--full-audit-cost] [--shared-machine] [--skip-generations N] [--native-profile FILE]
//
// The session is started detached (its own session and process group), so everything it starts is of its session and a void run can end all of it. The window's
// generations are numbered after the run directory's last committed generation, so the play accepts each as the next; the checkpoints alternate, A on odd requests
// and B on even ones. The boundaries are contiguous: one snapshot of the tree's CPU (the session and every member of its session or descendant: service, Rust
// workers, policy workers, shards; utime, stime, cutime and cstime summed) and one clock reading per boundary, taken when the tree holds still (`stableTreeCpuMs`),
// are the end of a generation and the start of the next, so work after a `generation_end` lands in the next generation. A native generation also pays its standing inside its window, as the real loop does before each play: ONE `native_standing --serve` process for the run (the
// driver reads and checks the root ledger once and builds only the per-generation parts), started in the cold generation, whose CPU each generation adds from its /proc entry and which is ended before the reaped total is read. The counts come from the
// generation's own files. The session's end after the last boundary is reported apart as the run's `teardown`. The sum of the generations' CPU and the teardown
// must agree with the CPU the launcher reaped for the whole run within the plan's tolerance (`cpu_tolerance_permille`, `cpu_tolerance_floor_ms`), else the run is void.
// Not counted, and the same for both arms: the two policy-id lookups (one process each, before the session starts; the real loop computes them in-process).
// A run is one JSON record (`OUT/<run id>/generation-run.json`, the `GenerationRun` the verdict reads), or a void record (`generation-void.json`, with the reason).
// `--full-audit-cost` is a separate run (native only): the audit is full and the plan's `full_audit_cost_generations` are played; its record is
// `generation-cost-run.json`, which the verdict reports apart and never judges.
import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { createInterface } from "node:readline";
import { parseArgs } from "node:util";
import { NODE_FLAGS } from "../node-flags.ts";
import { jcs, type Json, PHASE_LOG_ENV, readLeagueRunRecord } from "@areneon/showdown-bridge";
import { checkProfiledCommand, machineDifferences, NativeProfileError, type NativeProfile, parseNativeProfile, profileDifferences, readMachine, serviceRecord, speedEnvironment } from "../native-profile.ts";
import { UsageError } from "./errors.ts";
import { GenerationRefusal, generationChecks, readGenerationFacts, readLastCommitted, requireGenerationFacts } from "./generation-facts.ts";
import { type GenerationReport, type GenerationRun, readWindowPlan } from "./mc-window.ts";
import { type StandingServer, type StandingServerRequest, startStandingServer } from "./native-loop-arm.ts";
import { Proc, sessionPids, stableTreeCpuMs, ticksToMs } from "./procfs.ts";
import { type PhaseCost, PhaseLogReader, roleDelta, RoleSampler, rolesOf, STANDING_ROLE, type Startup, sumPhases } from "./startup.ts";
import { parsePlayOutput, poolOf, type RunCommand, resolveIds } from "./showdown-arm.ts";
import { routedPolicyIdOf } from "./loop-play.ts";
import { auditCommandOf, parseHostCommand, parseServiceCommand, waveReport } from "./wave-launcher.ts";

/** The files of a run's directory. */
export const RUN_FILE = "generation-run.json";
export const VOID_FILE = "generation-void.json";
export const COST_FILE = "generation-cost-run.json";
/** The native profile a run was launched with (its name, the hash of its contents and its status), what the machine was, how it differs from the profile's the environment variables that change speed and the inference service with the hashes of its files, beside the run's record. */
export const PROFILE_FILE = "native-profile.json";
/** The run's phase log in its work directory (`startup.ts`). */
export const PHASE_LOG_FILE = "phases.jsonl";

/** A generation's files that cannot be read as the rules need them: the run is void with this rule. */
export class GenerationReadError extends Error {
  override name = "GenerationReadError";
}

export interface Tolerance {
  permille: number;
  floor_ms: number;
}

/** Why the generations' CPU and teardown cannot be the run's: null when they agree with the reaped total within the tolerance (the larger of the share of the reaped total and the floor). */
export function cpuConsistencyProblem(sumMs: number, reapedMs: number, tolerance: Tolerance): string | null {
  const allowed = Math.max(tolerance.floor_ms, Math.floor((reapedMs * tolerance.permille) / 1000));
  if (Math.abs(sumMs - reapedMs) <= allowed) return null;
  return `the generations' tree CPU sums to ${sumMs} ms but the launcher reaped ${reapedMs} ms for the whole session, a gap above the tolerance of ${allowed} ms`;
}

/** One session process: its requests go in as lines, its output comes out as lines. */
export interface SessionHandle {
  pid: number;
  send(line: string): void;
  /** The next line of its stdout; null at the end of the stream. */
  next(): Promise<string | null>;
  /** Its exit code, once it has exited and been reaped. */
  exited: Promise<number>;
  /** The live processes of its session (the session itself included while it runs). */
  members(): number[];
  /** How long `kill` waits for the session's output to close once its processes are gone, in ms. */
  killWaitMs: number;
  /** Ends every process of its group and its session, and returns once none is left; true when the session's output had not closed within `killWaitMs` of that. */
  kill(): Promise<boolean>;
}

export interface LaunchPorts {
  start(command: string, args: readonly string[], options: { cwd: string; env: Record<string, string | undefined> }): SessionHandle;
  /** The CPU of the session's tree (`stableTreeCpuMs`), null when the session is gone; throws a `ProcfsError` for a tree that never holds still. */
  snapshot(pid: number): number | null;
  /** What this process's reaped children have used (cutime + cstime), in ms. */
  reapedMs(): number;
  /** A monotonic clock in ms (a measurement, never part of a hashed record). */
  mono(): number;
  /** The session tree's CPU by process role (`treeCpuByRole`), read at each boundary for the run's start-up breakdown only; absent, the run has no `roles`. */
  roles?(pid: number): Record<string, number> | null;
  /** Starts looking at the session tree now and then, so a child that ends between two boundaries keeps its own role in `roles`; returns what stops it. Absent, only the boundaries look. */
  watch?(pid: number): () => void;
}

/** The promise's value, or null when it has not settled within `ms` (the timer is cleared, so it never holds the process up). */
async function within<T>(promise: Promise<T>, ms: number): Promise<T | null> {
  let timer: NodeJS.Timeout | undefined;
  try {
    return await Promise.race([promise, new Promise<null>((done) => { timer = setTimeout(() => done(null), ms); })]);
  } finally {
    clearTimeout(timer);
  }
}

/** How often the real ports look at the session tree between two boundaries, in ms. */
const WATCH_MS = 1000;

const pause = (ms: number): Promise<void> => new Promise((done) => setTimeout(done, ms));

/** The real ports (`killWaitMs`: how long `kill` waits for the session's output to close once its processes are gone): a spawned detached process, the real /proc and `performance.now`. */
export function realPorts(proc: Proc = new Proc(), killWaitMs = 10_000, watchMs = WATCH_MS): LaunchPorts {
  let sampler = new RoleSampler();
  return {
    start: (command, args, options) => {
      const child = spawn(command, [...args], { cwd: options.cwd, env: options.env, stdio: ["pipe", "pipe", "inherit"], detached: true });
      if (child.pid === undefined) throw new Error(`cannot start ${command}`);
      const pid = child.pid;
      child.stdin?.on("error", () => undefined); // a session that is gone: its exit says why
      const lines = createInterface({ input: child.stdout as NodeJS.ReadableStream })[Symbol.asyncIterator]();
      const exited = new Promise<number>((done) => child.on("close", (code) => done(code ?? 1)));
      const members = (): number[] => sessionPids(proc, pid);
      return {
        pid,
        send: (line) => void child.stdin?.write(line),
        next: async () => ((await lines.next()).value as string | undefined) ?? null,
        exited,
        members,
        killWaitMs,
        kill: async () => {
          // the group first, then whatever of the session is left (a process that left the group stays in the session), until none is
          for (let round = 0; round < 250; round++) {
            try {
              process.kill(-pid, "SIGKILL");
            } catch {
              // the group is gone
            }
            const left = members();
            if (left.length === 0) break;
            for (const member of left) {
              try {
                process.kill(member, "SIGKILL");
              } catch {
                // already gone
              }
            }
            await pause(20);
          }
          // a member that left the session may still hold the inherited output pipe: the pipe is dropped, and the wait is bounded
          child.stdout?.destroy();
          return (await within(exited, killWaitMs)) === null;
        },
      };
    },
    snapshot: (pid) => stableTreeCpuMs(proc, pid),
    reapedMs: () => {
      const stat = proc.stat(process.pid);
      if (stat === null) throw new Error("this process's own /proc stat cannot be read");
      return ticksToMs(stat.cutime + stat.cstime);
    },
    mono: () => performance.now(),
    roles: (pid) => sampler.read(proc, pid),
    watch: (pid) => {
      sampler = new RoleSampler();
      const timer = setInterval(() => sampler.observe(proc, pid), watchMs);
      timer.unref();
      return () => clearInterval(timer);
    },
  };
}

/** What a generation reports besides its CPU and wall time. */
export type Outcome = Omit<GenerationReport, "cpu_ms" | "wall_ms">;

/** One generation to play: its request line and how to read what the session left. */
export interface PlannedGeneration {
  generation: number;
  request: Record<string, string | number>;
  /** What the real loop does before this generation's play (a native generation's standing); its time is the generation's, and so is the CPU it reports (a live helper's, in ms) with whatever the launcher reaped meanwhile. */
  prepare?: () => Promise<number>;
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
  tolerance: Tolerance;
  /** Ends a helper of the run (the standing server) once the session has ended and before the reaped total is read, or when the run is void. */
  close?: () => Promise<void>;
  /** The phase lines the run's processes wrote since the last call (`PhaseLogReader.take`); absent, the run's start-up has no phases. */
  phases?: () => PhaseCost[];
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
 * Plays the generations of one run through one session process and measures each from the process tree, between contiguous boundaries. Returns the run's record,
 * or why it is void: the session could not start, died, left a generation that cannot be read, a generation took too long, the tree would not hold still or its CPU
 * went backwards, a process was left behind, or the generations' CPU and the teardown do not agree with the CPU the launcher reaped for the whole run. A void run ends
 * every process of the session before this returns.
 */
export async function playGenerations(spec: SessionSpec, ports: LaunchPorts): Promise<LaunchOutcome> {
  const reapedBefore = ports.reapedMs();
  let session: SessionHandle;
  try {
    session = ports.start(spec.command, spec.args, { cwd: spec.cwd, env: spec.env });
  } catch (error) {
    return { status: "void", run_id: spec.run_id, reason: `the session could not be started: ${(error as Error).message}` };
  }
  const stopWatching = ports.watch?.(session.pid);
  try {
    return await playStarted(spec, ports, session, reapedBefore);
  } finally {
    stopWatching?.();
  }
}

async function playStarted(spec: SessionSpec, ports: LaunchPorts, session: SessionHandle, reapedBefore: number): Promise<LaunchOutcome> {
  const voided = async (reason: string): Promise<LaunchOutcome> => {
    const timedOut = await session.kill();
    await spec.close?.().catch(() => undefined);
    const left = session.members();
    const seconds = Math.round(session.killWaitMs / 100) / 10;
    const detail = [...(timedOut ? [`the session's output did not close within ${seconds} s of ending its processes`] : []), ...(left.length > 0 ? [`session pids still present: ${left.join(", ")}`] : [])];
    return { status: "void", run_id: spec.run_id, reason: [reason, ...detail].join("; ") };
  };
  // The cold generation starts with the session: its CPU and wall time include the start-up.
  const boundary = (): { cpu: number | null; wall: number } => ({ cpu: ports.snapshot(session.pid), wall: ports.mono() });
  let before: { cpu: number | null; wall: number };
  try {
    before = boundary();
  } catch (error) {
    return voided(`the session's tree cannot be read: ${(error as Error).message}`);
  }
  const first = before.cpu ?? 0;
  const reports: GenerationReport[] = [];
  let extras = 0;
  // The start-up breakdown (diagnostics only): each generation's CPU by role and the cold generation's phase lines.
  const rolesAt = (): Record<string, number> => ports.roles?.(session.pid) ?? {};
  let rolesBefore = rolesAt();
  const roleGenerations: Record<string, number>[] = [];
  let coldPhases: PhaseCost[] | undefined;
  for (const planned of spec.generations) {
    let extra = 0;
    if (planned.prepare !== undefined) {
      const reapedAt = ports.reapedMs();
      let live: number;
      try {
        live = await planned.prepare();
      } catch (error) {
        return voided(`generation ${planned.generation} cannot be prepared: ${(error as Error).message}`);
      }
      extra = ports.reapedMs() - reapedAt + live;
    }
    session.send(`${JSON.stringify({ kind: "generation", generation: planned.generation, ...planned.request })}\n`);
    const lines: string[] = [];
    const end = await readEnd(session, planned.generation, spec.timeout_ms, lines);
    let after: { cpu: number | null; wall: number };
    try {
      after = boundary();
    } catch (error) {
      return voided(`the session's tree cannot be read when generation ${planned.generation} ended: ${(error as Error).message}`);
    }
    if ("problem" in end) return voided(end.problem);
    if (end.code !== 0) return voided(`generation ${planned.generation} ended with code ${end.code}`);
    if (after.cpu === null || before.cpu === null) return voided(`the session process was gone when generation ${planned.generation} ended`);
    if (after.cpu < before.cpu) return voided(`the tree's CPU went down during generation ${planned.generation}: a process of it was reaped from outside the tree`);
    let outcome: Outcome;
    try {
      outcome = planned.read(lines.join("\n"));
    } catch (error) {
      return voided(`generation ${planned.generation} cannot be read: ${(error as Error).message}`);
    }
    reports.push({ ...outcome, cpu_ms: after.cpu - before.cpu + extra, wall_ms: Math.round(after.wall - before.wall) });
    extras += extra;
    before = after;
    const rolesAfter = rolesAt();
    roleGenerations.push({ ...roleDelta(rolesBefore, rolesAfter), ...(planned.prepare === undefined ? {} : { [STANDING_ROLE]: extra }) });
    rolesBefore = rolesAfter;
    const phases = spec.phases?.();
    coldPhases ??= phases;
  }
  const endedAt = ports.mono();
  session.send(`${JSON.stringify({ kind: "end" })}\n`);
  const exit = await within(session.exited, spec.timeout_ms);
  const wallTeardown = Math.round(ports.mono() - endedAt);
  if (exit === null) return voided(`the session did not exit within ${Math.round(spec.timeout_ms / 1000)} s of its end request`);
  if (session.members().length > 0) return voided("a process of the session was left behind when it exited");
  if (exit !== 0) {
    await spec.close?.().catch(() => undefined);
    return { status: "void", run_id: spec.run_id, reason: `the session exited with code ${exit} after its last generation` };
  }
  try {
    await spec.close?.();
  } catch (error) {
    return { status: "void", run_id: spec.run_id, reason: `the standing server could not be ended: ${(error as Error).message}` };
  }
  const reaped = ports.reapedMs() - reapedBefore;
  const counted = ((before.cpu ?? first) - first) + extras;
  const problem = cpuConsistencyProblem(counted, reaped, spec.tolerance);
  if (problem !== null) return { status: "void", run_id: spec.run_id, reason: problem };
  const startup: Startup | undefined = ports.roles === undefined && spec.phases === undefined ? undefined : { roles: ports.roles === undefined ? [] : rolesOf(roleGenerations), phases: sumPhases(coldPhases ?? []) };
  return { status: "ok", run: { run_id: spec.run_id, arm: spec.arm, setting: spec.setting, generations: reports, teardown: { cpu_ms: Math.max(0, reaped - counted), wall_ms: wallTeardown }, ...(startup === undefined ? {} : { startup }) } };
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
 * voids on any missing or inconsistent file). A shadow difference of any kind, a reference error, a missing seat report or a shadow check that sampled no game counts as a difference; a count that is missing or not a whole number is refused.
 */
export function readNativeGeneration(input: NativeRead, stdout: string): Outcome {
  const report = waveReport({ ...input, stdout, wallMs: 0, gpu: false });
  const record = readLeagueRunRecord(JSON.parse(readFileSync(join(input.playDir, "league-run.json"), "utf8")) as unknown);
  const native = record.native;
  if (native === undefined) throw new GenerationReadError("the run record has no native counts");
  const whole = (value: unknown, what: string): number => {
    if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0) throw new GenerationReadError(`${what} is not a whole number`);
    return value;
  };
  const param = (name: string): number => whole(report.arm.parameters.find((p) => p.name === name)?.value, `the report's ${name}`);
  const shadowDiffs = ["seat_shadow_differences", "seat_shadow_missing_reports", "seat_shadow_reference_errors", "shadow_count_mismatches", "shadow_differences", "shadow_reference_errors", "shadow_unsampled"].reduce((sum, name) => sum + param(name), 0);
  return {
    games: whole(report.counts.games, "the games"),
    native_games: whole(native.native_games, "the native games"),
    decisions: whole(report.counts.decisions, "the decisions"),
    shadow_games: whole(native.shadow_games, "the shadow games"),
    shadow_diffs: shadowDiffs,
    audit_stride: param("audit_stride"),
    audit_checked: param("audit_checked"),
    audit_eligible: param("audit_eligible"),
    audit_ms: param("audit_ms"),
    ...(report.arm.parameters.some((p) => p.name === "audit_sheet_ms") ? { audit_sheet_ms: param("audit_sheet_ms") } : {}),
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

/** The idle guard's answer: its exit code (0: every condition holds) and its last line. */
export interface GuardResult {
  code: number;
  detail: string;
}

/** The harness's own idle guard (`throughput-bench.ts guard`, the one the window's start gate runs) through the command runner: a non-zero exit is what `execFileSync` throws, its stderr says which condition broke. */
export function runIdleGuard(io: Pick<GenerationLauncherIo, "repoRoot" | "run">): GuardResult {
  const script = join(io.repoRoot, "packages/team-dataset/scripts/throughput-bench.ts");
  const last = (text: unknown): string => (typeof text === "string" ? (text.trim().split("\n").at(-1) ?? "") : "").slice(0, 300);
  try {
    return { code: 0, detail: last(io.run(process.execPath, [script, "guard"], {})) };
  } catch (error) {
    const failure = error as { status?: unknown; stdout?: unknown; stderr?: unknown };
    return { code: typeof failure.status === "number" ? failure.status : 1, detail: last(failure.stderr) || last(failure.stdout) || "the guard failed without a message" };
  }
}

export interface GenerationLauncherIo {
  repoRoot: string;
  env: Readonly<Record<string, string | undefined>>;
  /** Runs a command to completion and returns its stdout (the standing and the policy ids; before the session starts, so never part of its CPU). */
  run: RunCommand;
  ports?: LaunchPorts;
  /** Starts the run's standing server (default: the real Python process). */
  standing?: (request: StandingServerRequest) => StandingServer;
  /** The idle guard before a run (default: `runIdleGuard`). */
  guard?: () => GuardResult;
}

export const LAUNCHER_OPTIONS = {
  arm: { type: "string" }, setting: { type: "string" }, "run-id": { type: "string" }, out: { type: "string" }, "work-dir": { type: "string" },
  plan: { type: "string", default: "config/throughput/mc-window-generations.json" }, config: { type: "string" }, "run-dir": { type: "string" }, "engine-data": { type: "string" },
  "worker-python": { type: "string" }, "ids-python": { type: "string" }, "backend-ledger": { type: "string" }, "checkpoint-a": { type: "string" }, "checkpoint-b": { type: "string" },
  "full-audit-cost": { type: "boolean" }, "shared-machine": { type: "boolean" }, "play-script": { type: "string", default: "packages/team-dataset/scripts/play-generation.ts" }, node: { type: "string", default: process.execPath },
  "policy-workers": { type: "string" }, "skip-generations": { type: "string", default: "0" }, "native-profile": { type: "string" }, "wave-host-command": { type: "string" }, "generation-timeout-minutes": { type: "string", default: "240" },
} as const;

const whole = (name: string, text: string | undefined, min: number, max: number): number => {
  if (text === undefined || !/^[0-9]{1,9}$/.test(text) || Number(text) < min || Number(text) > max) throw new UsageError(`--${name} is a whole number from ${min} to ${max}`);
  return Number(text);
};

/** A native profile file, or a refusal that names what is wrong with it. */
function readProfileFile(path: string): NativeProfile {
  let raw: unknown;
  try {
    raw = JSON.parse(readFileSync(path, "utf8"));
  } catch {
    throw new UsageError("--native-profile is not a readable JSON file");
  }
  try {
    return parseNativeProfile(raw);
  } catch (error) {
    throw error instanceof NativeProfileError ? new GenerationRefusal(`native profile: ${error.message}`) : error;
  }
}

export interface LauncherResult {
  outcome: LaunchOutcome;
  /** The file the run's record was written to. */
  path: string;
}

/** `mc-generations.ts`: the whole launch of one run. Throws `UsageError` or `GenerationRefusal` before anything starts; a run that fails afterwards is a void record, not an error. */
export async function runGenerationLauncher(argv: readonly string[], io: GenerationLauncherIo): Promise<LauncherResult> {
  let values;
  try {
    ({ values } = parseArgs({ args: [...argv], options: LAUNCHER_OPTIONS, strict: true }));
  } catch (error) {
    throw new UsageError((error as Error).message);
  }
  const need = (name: keyof typeof LAUNCHER_OPTIONS): string => {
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
  const timeoutMs = plan.generation_timeout_minutes * 60_000;
  const skipped = whole("skip-generations", values["skip-generations"], 0, 1_000_000);
  // `--native-profile`: the native arm plays with the settings of that file, the ones the training loop takes from it, or it does not start. The Showdown arm has none of them.
  const profile = native && values["native-profile"] !== undefined ? readProfileFile(resolve(io.repoRoot, values["native-profile"])) : undefined;
  const policyWorkers = whole("policy-workers", values["policy-workers"] ?? String(profile?.policy_workers ?? 1), 1, 64);
  const named = profile?.writers ?? null;
  // The training loop works such sizes out from its machine; what is measured here is written down.
  if (named === "auto" || profile?.native_workers === "auto" || profile?.native_threads === "auto") throw new GenerationRefusal(`native profile: ${profile?.name} leaves sizes to the machine (auto): measure a file that names them`);
  const writers: number | null = named;
  if (profile !== undefined) {
    const differences = profileDifferences(profile, { native_workers: plan.native_workers, native_threads: setting, service_slots: (plan as { service_slots: number }).service_slots, policy_workers: policyWorkers, audit_mode: plan.audit_mode, seat_shadow: plan.seat_shadow });
    if (differences.length > 0) throw new GenerationRefusal(`native profile: this launch would not measure ${profile.name}: ${differences.join("; ")}`);
  }
  let configJson: unknown;
  try {
    configJson = JSON.parse(readFileSync(config, "utf8"));
  } catch {
    throw new UsageError("--config is not a readable JSON file");
  }
  // The rules of the window, before anything starts.
  const games = isObject(configJson) && isObject(configJson.generation) ? configJson.generation.games : undefined;
  if (typeof games !== "number" || games < plan.min_native_games_per_generation) throw new GenerationRefusal(`generation size: the run config's generation.games is not a number of at least the plan's ${plan.min_native_games_per_generation} native games per generation`);
  const facts = readGenerationFacts({ plan, config, repoRoot: io.repoRoot, env: { ...io.env, ...(values["wave-host-command"] === undefined ? {} : { ARENEON_WAVE_HOST_COMMAND: values["wave-host-command"] }) }, runDir, a: whole("checkpoint-a", values["checkpoint-a"], 1, 1_000_000), b: whole("checkpoint-b", values["checkpoint-b"], 1, 1_000_000) });
  if (native) requireGenerationFacts(plan, facts);
  else if (generationChecks(plan, facts).some((c) => c.name === "checkpoints" && !c.ok)) throw new GenerationRefusal(`checkpoints: ${generationChecks(plan, facts).find((c) => c.name === "checkpoints")?.detail}`);
  const pair = (generation: "a" | "b"): { preview: string; battle: string } => ({ preview: facts[generation]?.preview?.checkpoint_id as string, battle: facts[generation]?.battle?.checkpoint_id as string });
  const workers = native && plan.native_workers > 0 ? plan.native_workers : undefined;
  const serviceCommand = native && workers !== undefined ? parseServiceCommand(io.env.ARENEON_WAVE_SERVICE_COMMAND) : "";
  if (profile !== undefined) {
    try {
      checkProfiledCommand(JSON.parse(serviceCommand) as string[]);
    } catch (error) {
      throw new GenerationRefusal(`native profile: ${(error as Error).message}`);
    }
  }
  const hostCommand = native && workers === undefined ? parseHostCommand(values["wave-host-command"] ?? io.env.ARENEON_WAVE_HOST_COMMAND) : "";
  // A run played again replaces what the earlier one of this id left, and the host must be idle before this run starts anything (a run, a worker or a service left over from the
  // one before, the load of its last minutes, too little memory, a busy GPU): the window's own idle guard, run again for every run.
  const write = (outcome: LaunchOutcome): LauncherResult => {
    mkdirSync(outDir, { recursive: true });
    if (profile !== undefined) {
      const machine = readMachine((command, args) => io.run(command, args, {}));
      writeFileSync(join(outDir, PROFILE_FILE), `${jcs({ name: profile.name, sha256: profile.sha256, status: profile.status, machine, differs: machineDifferences(profile, machine), environment: speedEnvironment(io.env, io.repoRoot), service: serviceRecord(JSON.parse(serviceCommand) as string[], io.repoRoot) } as unknown as Json)}\n`);
    }
    const path = join(outDir, outcome.status === "void" ? VOID_FILE : cost ? COST_FILE : RUN_FILE);
    writeFileSync(path, `${jcs((outcome.status === "void" ? { run_id: outcome.run_id, reason: outcome.reason } : outcome.run) as unknown as Json)}\n`);
    return { outcome, path };
  };
  for (const stale of [VOID_FILE, PROFILE_FILE, cost ? COST_FILE : RUN_FILE]) rmSync(join(outDir, stale), { force: true });
  // `--shared-machine`: a rented or shared host (a notebook runtime) is never idle by the guard's rules; its figures are for comparing two runs on it, never a window's verdict.
  const idle = values["shared-machine"] === true ? { code: 0, detail: "" } : (io.guard ?? (() => runIdleGuard(io)))();
  if (idle.code !== 0) return write({ status: "void", run_id: runId, reason: `the host was not idle before the run (the idle guard exited ${idle.code}): ${idle.detail}` });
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
  mkdirSync(join(workDir, "play"), { recursive: true });
  // Every process of the run appends its start-up phase lines here (`startup.ts`); the file is the run's own, written afresh.
  const phaseLog = join(workDir, PHASE_LOG_FILE);
  rmSync(phaseLog, { force: true });
  const phaseReader = new PhaseLogReader(phaseLog);
  // The window's generations come after the run's last committed one, so the play takes each as the next generation of the run.
  // `--skip-generations N` starts N further on: a generation's games are drawn from its number, so runs given the same N play the same games and runs given another N play others.
  const firstGeneration = readLastCommitted(runDir) + 1 + skipped;
  const ledger = native ? resolve(need("backend-ledger")) : "";
  const auditMode = cost ? "full" : plan.audit_mode;
  const total = cost ? plan.full_audit_cost_generations : plan.generations.cold + plan.generations.warm;
  // ONE standing server for the run, as the real loop's driver is one process that reads the root ledger once. It is started inside the cold generation's window (its start and
  // the root's check are that generation's CPU, read from its /proc entry) and ended before the run's reaped total is read, so none of its work is outside the measured run.
  let server: StandingServer | undefined;
  const standingServer = (): StandingServer => (server ??= (io.standing ?? startStandingServer)({ python: idsPython, repoRoot: io.repoRoot, config, engineData, ledger, runDir, env: { [PHASE_LOG_ENV]: phaseLog } }));
  const generations: PlannedGeneration[] = Array.from({ length: total }, (_, index) => {
    const generation = firstGeneration + index;
    const own = index % 2 === 0 ? checkpoints.a : checkpoints.b;
    const playDir = join(workDir, "play", `g${generation}`);
    const summaryPath = join(workDir, "play", `summary-g${generation}.json`);
    const common = { preview: own.preview, battle: own.battle, policy_id: own.policyId, out: playDir };
    // A native generation's standing is what a fresh play of that generation is handed: built per generation, by the driver's own code, inside the generation's window.
    const statePath = join(workDir, "play", `native-state-g${generation}.json`);
    return native
      ? { generation, prepare: () => standingServer().build({ generation, statePath, threads: setting, writers }), request: { ...common, native_state: statePath, native_summary: summaryPath, routed_policy_id: routedPolicyIdOf(own.policyId) }, read: (stdout) => readNativeGeneration({ playDir, summaryPath, threads: setting, workers, poolId, poolHash, policyId: own.policyId, auditEnv: auditMode }, stdout) }
      : { generation, request: common, read: (stdout) => readShowdownGeneration({ playDir, policyId: own.policyId }, stdout) };
  });
  const script = resolve(io.repoRoot, values["play-script"] as string);
  const args = [
    ...NODE_FLAGS, script, "--session", "--config", config, "--run-dir", runDir, "--engine-data", engineData, "--encoder-version", checkpoints.a.encoderVersion, "--worker-python", python, "--policy-workers", String(policyWorkers),
    ...(native ? ["--game-processes", "1", "--native-wave", "--native-threads", String(setting), ...(workers === undefined ? [] : ["--native-workers", String(workers)])] : ["--game-processes", String(setting)]),
  ];
  const auditCommand = io.env.ARENEON_AUDIT_COMMAND !== undefined && io.env.ARENEON_AUDIT_COMMAND !== "" ? io.env.ARENEON_AUDIT_COMMAND : auditCommandOf(idsPython, config, engineData);
  const env: Record<string, string | undefined> = native
    ? { ...io.env, [PHASE_LOG_ENV]: phaseLog, ARENEON_NATIVE_AUDIT: auditMode, ARENEON_AUDIT_COMMAND: auditCommand, RAYON_NUM_THREADS: String(setting), ARENEON_NATIVE_THREADS: String(setting), ...(workers === undefined ? { ARENEON_WAVE_HOST_COMMAND: hostCommand } : { ARENEON_WAVE_SERVICE_COMMAND: serviceCommand }) }
    : { ...io.env, [PHASE_LOG_ENV]: phaseLog };
  const outcome = await playGenerations({ run_id: runId, arm, setting, command: values.node as string, args, cwd: io.repoRoot, env, generations, timeout_ms: timeoutMs, tolerance: { permille: plan.cpu_tolerance_permille, floor_ms: plan.cpu_tolerance_floor_ms }, close: async () => { await server?.close(); }, phases: () => phaseReader.take() }, io.ports ?? realPorts());
  return write(outcome);
}
