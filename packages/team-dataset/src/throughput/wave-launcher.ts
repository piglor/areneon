// The M-C wave launcher (#1539): the command `--arm mc` runs. It prepares the standing (`prepareStanding`, the driver's own Python code), runs
// `play-generation.ts --native-state --native-wave --native-threads N --native-summary --profile` with the wave host command in
// `ARENEON_WAVE_HOST_COMMAND`, and writes the harness's ArmReport from the run record, the play's stdout and the native summary's wave block.
// The launcher is a process of the arm's tree, so the harness counts its CPU, the play script's and the wave host's (role `wave_host`).
// The native module's own environment (`ARENEON_NINJASK_*`) is the launcher's, inherited by the play. The real host is `areneon_ml.native_play`.
import { spawn } from "node:child_process";
import { closeSync, mkdirSync, openSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { type ArmReport, jcs, type Json, readArmReport, readLeagueRunRecord } from "@areneon/showdown-bridge";
import { UsageError } from "./errors.ts";
import { auditModeOf } from "../native-audit-port.ts";
import { buildLoopPlay, routedPolicyIdOf } from "./loop-play.ts";
import { NATIVE_WAVE_ARM, WAVE_SERVICE_MODULE } from "./mc-arm.ts";
import { prepareStanding } from "./native-loop-arm.ts";
import { parsePlayOutput, poolOf, type RunCommand, resolveIds, showdownArm } from "./showdown-arm.ts";

/** A run that has no figure: the play failed, left no summary or stages, or did not commit its first attempt. The harness voids the run (no report is written). */
export class WaveLauncherError extends Error {
  override name = "WaveLauncherError";
}

/** The wave host's stage figures in the summary's wave block (nanoseconds), by the ArmReport stage they feed. `probes` has none: the wave answers its probe rows inside the host's stages, so it is 0. */
const STAGES: readonly (readonly [string, string | null])[] = [["engine", "engine_ns"], ["policy", "policy_ns"], ["probes", null], ["reducer_encoder", "reducer_encoder_ns"], ["sampler", "sampler_ns"]];

/** Nanoseconds to whole milliseconds, rounded half up, in integer arithmetic (the ArmReport holds integer milliseconds). */
export const nsToMs = (ns: number): number => Math.floor((ns + 500_000) / 1_000_000);

const isObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);

/** The ArmReport stages of a native summary: the wave block's `stages` (engine, reducer_encoder, policy, sampler; ns) in ms, `probes` 0, sorted by name. */
export function waveStages(summary: unknown): { name: string; ms: number }[] {
  const wave = isObject(summary) ? summary.wave : undefined;
  if (!isObject(wave)) throw new WaveLauncherError("the native summary has no wave block: the run is void");
  const stages = wave.stages;
  if (!isObject(stages)) throw new WaveLauncherError("the native summary's wave block has no stages: the run is void");
  return STAGES.map(([name, key]) => {
    const ns = key === null ? 0 : stages[key];
    if (typeof ns !== "number" || !Number.isSafeInteger(ns) || ns < 0) throw new WaveLauncherError(`the wave block's stages lack ${key ?? name} as a whole number of nanoseconds: the run is void`);
    return { name, ms: nsToMs(ns) };
  });
}

export interface WaveReportInput {
  /** The play's `--out` directory and its `--native-summary` file. */
  playDir: string;
  summaryPath: string;
  stdout: string;
  threads: number;
  /** The Rust game workers the play ran with (`--native-workers`); absent: the in-process wave host. */
  workers?: number | undefined;
  wallMs: number;
  poolId: string;
  poolHash: string | null;
  policyId: string;
  gpu: boolean;
  /** The `ARENEON_NATIVE_AUDIT` the play ran under (unset: full). */
  auditEnv?: string | undefined;
}

const count = (value: unknown): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= 0;

/**
 * What the run's shadow checks saw, as ArmReport parameters (sorted by name) for the window's verdict to judge: the differences and the reference errors (sampled games
 * the pinned reference could not replay), the shadow's count mismatches, whether it sampled any game, and the damage-aware seats' own shadow (the host's `seat_shadow`, with the seats the request seated that no report came back for; 0 when no such seat played).
 * Nothing is judged here: a run with a difference still has its report, and the window is void on it.
 */
function shadowCounts(summary: unknown): { name: string; value: number }[] {
  const s = summary as { native?: { divergences?: unknown }; shadow?: unknown; wave?: { seat_shadow?: { differences?: unknown; missing_reports?: unknown; reference_errors?: unknown } } };
  if (!count(s.native?.divergences)) throw new WaveLauncherError("the native summary has no whole-number shadow divergence count: the run is void");
  if (!Array.isArray(s.shadow)) throw new WaveLauncherError("the native summary has no shadow list: the run is void");
  const checks = s.shadow.map((entry) => (isObject(entry) ? entry : {}));
  const sum = (key: string): number => {
    const values = checks.map((entry) => entry[key]);
    if (!values.every(count)) throw new WaveLauncherError(`the native summary's shadow list lacks a whole-number ${key} per attempt: the run is void`);
    return (values as number[]).reduce((a, b) => a + b, 0);
  };
  const seat = s.wave?.seat_shadow;
  const [seatDifferences, seatMissing, seatErrors] = seat === undefined ? [0, 0, 0] : [seat.differences, seat.missing_reports, seat.reference_errors];
  if (!count(seatDifferences) || !count(seatMissing) || !count(seatErrors)) throw new WaveLauncherError("the wave block's seat shadow counts are whole numbers: the run is void");
  return [
    { name: "seat_shadow_differences", value: seatDifferences },
    { name: "seat_shadow_missing_reports", value: seatMissing },
    { name: "seat_shadow_reference_errors", value: seatErrors },
    { name: "shadow_count_mismatches", value: sum("count_mismatches") },
    { name: "shadow_differences", value: s.native.divergences },
    { name: "shadow_reference_errors", value: sum("reference_limit") },
    // No shadow check, or one that sampled no game, is missing evidence, not a clean one.
    { name: "shadow_unsampled", value: sum("battles") === 0 ? 1 : 0 },
  ];
}

/**
 * The audit the run carried out, as ArmReport parameters for the window's verdict: `audit_stride` (0: full, else the stride of the setting it ran under), the decisions
 * it `audit_checked`, the decisions it could have checked (`audit_eligible`: those of the native games, read from the Episodes by the audit's own seat filter) and the time it took (`audit_ms`), and beside it the time the opponent sheet blocks took to build again (`audit_sheet_ms`, the summary's `sheet_blocks.ms`, only when the seats read opponent sheets): those of every own seat of every native game, which the writers build for the training stream and the hash check whatever is audited, and a second time those of the seats the audit's floor added. The summary's own audit mode must be the setting's: a run that audited otherwise has no figure.
 */
function auditCounts(summary: unknown, auditEnv: string | undefined, eligible: number): { name: string; value: number }[] {
  const audit = isObject(summary) ? summary.tensor_audit : undefined;
  let setting: ReturnType<typeof auditModeOf>;
  try {
    setting = auditModeOf({ ARENEON_NATIVE_AUDIT: auditEnv });
  } catch (error) {
    throw new WaveLauncherError(`${(error as Error).message}: the run is void`);
  }
  if (!isObject(audit) || !count(audit.checked) || !count(audit.ms)) throw new WaveLauncherError("the native summary has no tensor audit with whole-number checked and ms: the run is void");
  if (audit.mode !== setting.mode) throw new WaveLauncherError(`the native summary's tensor audit ran in ${String(audit.mode)} mode, not the ${setting.mode} of ARENEON_NATIVE_AUDIT: the run is void`);
  // null or absent: the seats read no opponent sheet
  const sheets = (summary as Record<string, unknown>).sheet_blocks ?? null;
  if (sheets !== null && (!isObject(sheets) || !count(sheets.ms))) throw new WaveLauncherError("the native summary's sheet blocks have no whole-number ms: the run is void");
  return [
    { name: "audit_checked", value: audit.checked },
    { name: "audit_eligible", value: eligible },
    { name: "audit_ms", value: audit.ms },
    ...(sheets === null ? [] : [{ name: "audit_sheet_ms", value: sheets.ms as number }]),
    { name: "audit_stride", value: setting.mode === "full" ? 0 : setting.stride },
  ];
}

/** The ArmReport of a finished wave play, or a typed error when the run has no figure. */
export function waveReport(input: WaveReportInput): ArmReport {
  let played: ReturnType<typeof parsePlayOutput>;
  try {
    played = parsePlayOutput(input.stdout);
  } catch (error) {
    throw new WaveLauncherError(`${(error as Error).message}: the run is void`);
  }
  const { summary, profile } = played;
  let parsed: unknown;
  try {
    parsed = JSON.parse(readFileSync(input.summaryPath, "utf8")) as unknown;
  } catch {
    throw new WaveLauncherError("the wave play left no readable summary at the path it was given: the run is void");
  }
  let record;
  try {
    record = readLeagueRunRecord(JSON.parse(readFileSync(join(input.playDir, "league-run.json"), "utf8")) as unknown);
  } catch {
    throw new WaveLauncherError("the wave play left no readable league-run.json: the run is void");
  }
  const s = parsed as { aborted?: unknown; attempts?: unknown; native?: { divergences?: unknown } };
  if (!isObject(parsed) || s.aborted === true || !Array.isArray(s.attempts) || s.attempts.length !== 1) throw new WaveLauncherError("the wave generation did not commit its first attempt: the run is void");
  const shadow = shadowCounts(parsed);
  if (record.native === undefined) throw new WaveLauncherError("the wave play's run record has no native counts: the run is void");
  if (record.run_config_hash !== summary.run_config_hash) throw new WaveLauncherError("the play's run config hash differs between its summary line and its run record: the run is void");
  if (record.pair_policy_id !== input.policyId) throw new WaveLauncherError("the play's pair policy id differs from the one the launcher gave it: the run is void");
  const stages = waveStages(parsed);
  let built: ReturnType<typeof buildLoopPlay>;
  try {
    built = buildLoopPlay({ arm: NATIVE_WAVE_ARM, outDir: input.playDir, ownIds: [input.policyId, routedPolicyIdOf(input.policyId)], summary: parsed });
  } catch (error) {
    throw new WaveLauncherError(`the wave play's Episodes cannot be read (${(error as Error).message}): the run is void`);
  }
  const audit = auditCounts(parsed, input.auditEnv, built.per_game.filter((g) => g.engine === "native").reduce((sum, g) => sum + g.decisions, 0));
  if (built.decisions !== summary.examples) throw new WaveLauncherError("the Episodes (routed-id ones included) and the play's training set disagree on the number of decisions: the run is void");
  let phases: ArmReport["phases"] = [];
  if (profile !== undefined) {
    const pool = Math.floor(profile.game_processes.pool_load_ms as number / Math.max(1, profile.game_processes.processes));
    const merge = profile.game_processes.merge_ms as number;
    phases = [
      { name: "pool_load", kind: "warmup", wall_ms: pool, cpu_ms: null },
      { name: "play", kind: "play", wall_ms: Math.max(0, input.wallMs - pool - merge), cpu_ms: null },
      { name: "merge", kind: "teardown", wall_ms: merge, cpu_ms: null },
    ];
  }
  return {
    schema_version: 1,
    arm: { id: NATIVE_WAVE_ARM, label: `Native wave play (M-C): ${input.threads} native thread${input.threads === 1 ? "" : "s"}`, parameters: [...audit, { name: "native_threads", value: input.threads }, ...(input.workers === undefined ? [] : [{ name: "native_workers", value: input.workers }]), ...shadow] },
    plan: { pool_id: input.poolId, pool_hash: input.poolHash, plan_hash: record.plan_hash, config_hash: record.run_config_hash },
    counts: { games: record.games, games_forfeited: record.forfeits, games_on_showdown: record.native.routed_games, decisions: summary.examples, scripted_decisions: profile === undefined ? 0 : Math.max(0, profile.decisions - summary.examples) },
    phases,
    stages,
    gpu_used: input.gpu,
  };
}

/** The wave host command as `ARENEON_WAVE_HOST_COMMAND` takes it: a JSON list of strings, the program then its arguments. */
export function parseHostCommand(text: string | undefined): string {
  if (text === undefined || text === "") throw new UsageError("the wave host command is not set: give --wave-host-command or ARENEON_WAVE_HOST_COMMAND");
  let list: unknown;
  try {
    list = JSON.parse(text);
  } catch {
    list = null;
  }
  if (!Array.isArray(list) || list.length === 0 || !list.every((item) => typeof item === "string")) throw new UsageError("the wave host command is a JSON list of strings: the program, then its arguments");
  return text;
}

/** The inference service command as `ARENEON_WAVE_SERVICE_COMMAND` takes it: a JSON list of strings, the program then its fixed arguments (the module `areneon_ml.native_play.service` among them). */
export function parseServiceCommand(text: string | undefined): string {
  if (text === undefined || text === "") throw new UsageError("the inference service command is not set: --native-workers needs ARENEON_WAVE_SERVICE_COMMAND");
  let list: unknown;
  try {
    list = JSON.parse(text);
  } catch {
    list = null;
  }
  if (!Array.isArray(list) || list.length === 0 || !list.every((item) => typeof item === "string")) throw new UsageError("the inference service command is a JSON list of strings: the program, then its fixed arguments");
  if (!list.includes(WAVE_SERVICE_MODULE)) throw new UsageError(`the inference service command does not run ${WAVE_SERVICE_MODULE}`);
  return text;
}

/** The tensor audit's digest process as `ARENEON_AUDIT_COMMAND` takes it: the Python package's `digest_service` over the run config and the engine data (a JSON list of strings). */
export const auditCommandOf = (python: string, config: string, engineData: string): string => JSON.stringify([python, "-m", "areneon_ml.loop.digest_service", "--config", config, "--engine-data", engineData]);

export interface WaveLauncherIo {
  repoRoot: string;
  env: Readonly<Record<string, string | undefined>>;
  /** Runs a command to completion and returns its stdout (the standing and the policy ids). */
  run: RunCommand;
}

const OPTIONS = {
  "native-wave": { type: "boolean" }, "native-threads": { type: "string" }, "native-workers": { type: "string" }, "arm-report": { type: "string" }, "work-dir": { type: "string" },
  config: { type: "string" }, "run-dir": { type: "string" }, preview: { type: "string" }, battle: { type: "string" }, "engine-data": { type: "string" },
  "worker-python": { type: "string" }, "ids-python": { type: "string" }, "backend-ledger": { type: "string" }, generation: { type: "string", default: "1" },
  "policy-id": { type: "string" }, "encoder-version": { type: "string" }, "play-script": { type: "string", default: "packages/team-dataset/scripts/play-generation.ts" },
  node: { type: "string", default: process.execPath }, "wave-host-command": { type: "string" }, writers: { type: "string" }, "policy-workers": { type: "string", default: "1" }, gpu: { type: "boolean" }, "prepare-only": { type: "boolean" }, standing: { type: "string" },
} as const;

const whole = (name: string, text: string | undefined, min: number, max: number): number => {
  if (text === undefined || !/^[0-9]{1,6}$/.test(text) || Number(text) < min || Number(text) > max) throw new UsageError(`--${name} is a whole number from ${min} to ${max}`);
  return Number(text);
};

/** What the play's stderr ended with: its last non-empty line (a rule sentence the play script prints), at most this many characters. */
const TAIL_CHARS = 300;

/** Runs the play and returns its exit code and the last line of its stderr (also passed on to this process's stderr); the stdout goes to `stdoutPath`. */
function play(command: string, args: readonly string[], cwd: string, env: Record<string, string | undefined>, stdoutPath: string): Promise<{ code: number; reason: string }> {
  const fd = openSync(stdoutPath, "w");
  return new Promise<{ code: number; reason: string }>((done, fail) => {
    const child = spawn(command, [...args], { cwd, env, stdio: ["ignore", fd, "pipe"] });
    let tail = "";
    child.stderr?.on("data", (chunk: Buffer) => {
      process.stderr.write(chunk);
      tail = (tail + chunk.toString("utf8")).slice(-4 * TAIL_CHARS);
    });
    child.on("error", (error) => fail(new WaveLauncherError(`cannot start the wave play: ${error.message}`)));
    child.on("close", (code) => {
      const lines = tail.split("\n").map((line) => line.trim()).filter((line) => line !== "");
      done({ code: code ?? 1, reason: (lines.at(-1) ?? "").slice(0, TAIL_CHARS) });
    });
  }).finally(() => closeSync(fd));
}

/** `native-wave-arm.ts`: the whole launch. Resolves when the ArmReport is written; throws (and writes none) when the run is void. */
export async function runWaveLauncher(argv: readonly string[], io: WaveLauncherIo): Promise<void> {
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
  const prepareOnly = values["prepare-only"] === true;
  if (values["native-wave"] !== true) throw new UsageError("--native-wave is required: this launcher plays the native wave path");
  const threads = whole("native-threads", values["native-threads"], 1, 1024);
  // With `--native-workers` the inference service and the Rust workers play (`ARENEON_WAVE_SERVICE_COMMAND`); without it the in-process wave host does.
  const workers = values["native-workers"] === undefined ? undefined : whole("native-workers", values["native-workers"], 1, 999);
  const serviceCommand = prepareOnly || workers === undefined ? "" : parseServiceCommand(io.env.ARENEON_WAVE_SERVICE_COMMAND);
  const hostCommand = prepareOnly || workers !== undefined ? "" : parseHostCommand(values["wave-host-command"] ?? io.env.ARENEON_WAVE_HOST_COMMAND);
  const generation = whole("generation", values.generation, 0, 1_000_000);
  const writers = values.writers === undefined ? null : whole("writers", values.writers, 1, 64);
  const reportPath = resolve(prepareOnly ? (values["arm-report"] ?? "unused") : need("arm-report"));
  const workDir = resolve(need("work-dir"));
  const config = resolve(need("config"));
  const repoRoot = io.repoRoot;
  const policyWorkers = whole("policy-workers", values["policy-workers"], 1, 64);
  let configJson: unknown;
  try {
    configJson = JSON.parse(readFileSync(config, "utf8"));
  } catch {
    throw new UsageError("--config is not a readable JSON file");
  }
  const { poolId, poolHash } = poolOf(isObject(configJson) ? (configJson as Parameters<typeof poolOf>[0]) : {});
  const given = values["policy-id"] !== undefined && values["encoder-version"] !== undefined;
  // The standing and the policy ids are made before the harness starts the arm (`--prepare-only`, then `--standing`): their processes must not be counted in the arm's CPU or sweep with the thread count.
  if (values.standing !== undefined && !given) throw new UsageError("--standing needs --policy-id and --encoder-version: resolving them is a process the arm's tree would count");
  const ids = given !== undefined && values["encoder-version"] !== undefined
    ? { policyId: values["policy-id"] as string, encoderVersion: values["encoder-version"] as string }
    : resolveIds({ python: need("ids-python"), repoRoot, config, engineData: need("engine-data"), preview: need("preview"), battle: need("battle") }, io.run);
  mkdirSync(workDir, { recursive: true });
  const statePath = join(workDir, "native-state.json");
  const playDir = join(workDir, "play");
  const summaryPath = join(workDir, "native-summary.json");
  const stdoutPath = join(workDir, "play.stdout");
  if (values.standing === undefined) {
    prepareStanding({ python: need("ids-python"), repoRoot, config, engineData: need("engine-data"), ledger: resolve(need("backend-ledger")), runDir: need("run-dir"), generation, statePath, threads, writers }, io.run);
    if (prepareOnly) return;
  }
  // A re-run of a work directory must not read the last run's files: a play that leaves none is void.
  for (const path of [playDir, summaryPath, stdoutPath]) rmSync(path, { recursive: true, force: true });
  const base = showdownArm({
    repoRoot, node: values.node, nice: null, config, runDir: need("run-dir"), preview: need("preview"), battle: need("battle"), policyId: ids.policyId, encoderVersion: ids.encoderVersion,
    engineData: need("engine-data"), workerPython: need("worker-python"), generation, gameProcesses: 1, policyWorkers, nodeHeapMb: null, poolId, poolHash, outDir: playDir, playScript: values["play-script"],
  });
  const at = base.args.indexOf("--policy-workers");
  const args = [...base.args.slice(0, at), "--native-state", values.standing === undefined ? statePath : resolve(values.standing), "--native-wave", "--native-threads", String(threads), ...(workers === undefined ? [] : ["--native-workers", String(workers)]), "--native-summary", summaryPath, "--routed-policy-id", routedPolicyIdOf(ids.policyId), ...base.args.slice(at)];
  const started = Date.now();
  // The wave path refuses to start without the tensor audit's digest process: by default the run's own config and engine data through the Python package (an `ARENEON_AUDIT_COMMAND` of the environment wins).
  const auditCommand = io.env.ARENEON_AUDIT_COMMAND !== undefined && io.env.ARENEON_AUDIT_COMMAND !== "" ? io.env.ARENEON_AUDIT_COMMAND : auditCommandOf(values["ids-python"] ?? need("worker-python"), config, resolve(need("engine-data")));
  const { code, reason } = await play(base.command, args, repoRoot, { ...io.env, ...(workers === undefined ? { ARENEON_WAVE_HOST_COMMAND: hostCommand } : { ARENEON_WAVE_SERVICE_COMMAND: serviceCommand }), ARENEON_AUDIT_COMMAND: auditCommand, RAYON_NUM_THREADS: String(threads) }, stdoutPath);
  if (code !== 0) throw new WaveLauncherError(`the wave play exited with code ${code}${reason === "" ? "" : ` (${reason})`}: the run is void`);
  const report = waveReport({ playDir, summaryPath, stdout: readFileSync(stdoutPath, "utf8"), threads, workers, wallMs: Date.now() - started, poolId, poolHash, policyId: ids.policyId, gpu: values.gpu === true, auditEnv: io.env.ARENEON_NATIVE_AUDIT });
  try {
    readArmReport(report);
  } catch (error) {
    throw new WaveLauncherError(`the report does not validate: ${(error as Error).message}`);
  }
  writeFileSync(reportPath, `${jcs(report as unknown as Json)}\n`);
}
