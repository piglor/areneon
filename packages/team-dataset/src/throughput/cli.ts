// The throughput harness's command line (`scripts/throughput-bench.ts`): measure an arm, check the machine, read records, compare runs.
//
//   run        measure an arm, once per repeat (the Showdown path at one or more numbers of game processes, the native loop play, both of them
//              interleaved as the M-A comparison (`--arm ma`), the same with native probe routing in the native arm (`--arm mb`, M-B),
//              the native wave play against the Showdown path at 4 and 6 game processes and a sweep of the native threads (`--arm mc`, M-C),
//              or any command that leaves an ArmReport)
//   guard      check the ADR-028 idle-machine conditions now
//   verify     read records with the contract reader and print their hashes
//   profile    the phase split per decision (engine, probes, reducer and encoder, policy, sampler) of records or run directories; `run --profile`
//              measures non-idle by default and prints it after the runs
//   summarise  the median and range per arm over records or run directories
//   ratios     the native loop play against the Showdown loop play: the effective ratio and the attributed same-admitted-pool ratio
//
// Exit codes: 0 done and every run valid, 1 a run is void or a record is refused, 2 usage, 3 the machine is not idle (nothing was started), 130 interrupted.
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { PINNED_NINJASK_COMMIT, readThroughputRecord, type ThroughputRecord, throughputRecordHash } from "@areneon/showdown-bridge";
import { buildRecordProblem } from "../native-build-record.ts";
import { probeLedgerProblem } from "../native-run.ts";
import { type ArmSpec, commandArm } from "./arms.ts";
import { UsageError } from "./errors.ts";
import { checkStart, GIB_KIB, type Mode, ownLineage, thresholdsFor } from "./guard.ts";
import { ConditionsNotMet, type Deps, defaultRunOptions, type RunOptions, runArm } from "./runner.ts";
import { readLoopPlay } from "./loop-play.ts";
import { mcArm, WORKERS_PLACEHOLDER } from "./mc-arm.ts";
import { nativeLoopArm, prepareStanding } from "./native-loop-arm.ts";
import { renderPhaseSplit } from "./phase-split.ts";
import { computeRatios, renderRatios } from "./ratios.ts";
import { poolOf, resolveIds, type RunCommand, showdownArm } from "./showdown-arm.ts";
import { defaultDeps } from "./system.ts";
import { readNativeProbe, type NativeProbeShare } from "./probe-share.ts";
import { renderComparison } from "./summary.ts";

/** Between two looks at a machine that is not idle yet (`--wait-idle-minutes`). */
export const RETRY_MS = 15_000;

export interface CliIo {
  out(line: string): void;
  err(line: string): void;
  /** The checkout the arm runs from by default (and git reads the commit of). */
  repoRoot: string;
  /** The machine; the real one by default. */
  deps?: (options: { repoRoot: string; busyPatterns: readonly string[] }) => Deps;
  /** Runs the Python helpers that make the policy ids and the native standing; the real one spawns the process. A test seam. */
  runCommand?: RunCommand;
}

const FLAGS = {
  arm: { type: "string" }, out: { type: "string" }, "run-id": { type: "string" }, repeats: { type: "string" }, mode: { type: "string" },
  "min-mem-gib": { type: "string" }, "max-swap-growth-mib": { type: "string" }, "busy-pattern": { type: "string", multiple: true }, "no-abort": { type: "boolean" },
  "proc-interval-ms": { type: "string" }, "condition-interval-ms": { type: "string" }, "start-window-ms": { type: "string" },
  "wait-idle-minutes": { type: "string" }, "pool-id": { type: "string" }, "pool-hash": { type: "string" }, "keep-arm-output": { type: "boolean" },
  "repo-root": { type: "string" }, profile: { type: "boolean" },
  // the command arm
  "arm-id": { type: "string" }, "arm-label": { type: "string" }, "arm-report": { type: "string" }, "arm-param": { type: "string", multiple: true }, gpu: { type: "boolean" },
  // the Showdown arm
  config: { type: "string" }, "run-dir": { type: "string" }, preview: { type: "string" }, battle: { type: "string" }, "engine-data": { type: "string" },
  "worker-python": { type: "string" }, generation: { type: "string" }, "game-processes": { type: "string" }, "policy-workers": { type: "string" },
  "policy-id": { type: "string" }, "encoder-version": { type: "string" }, "ids-python": { type: "string" }, "node-heap-mb": { type: "string" },
  nice: { type: "string" }, node: { type: "string" }, "play-script": { type: "string" },
  // the native loop arm
  "backend-ledger": { type: "string" }, "native-threads": { type: "string" }, "native-workers": { type: "string" }, "native-writers": { type: "string" },
  // the M-C arm (the native wave): the baseline is the Showdown arm at --game-processes (4 and 6 by default); --native-threads is the sweep, 1 to 8 by default
  "no-baseline": { type: "boolean" },
  // the M-B arm (native probe routing)
  "native-probe-ledger": { type: "string" }, "native-probe-admission-hash": { type: "string" }, "ninjask-probe": { type: "string" },
  "ninjask-python": { type: "string" }, "ninjask-data": { type: "string" }, "ninjask-pythonpath": { type: "string" },
} as const;
type Values = ReturnType<typeof parseArgs<{ options: typeof FLAGS; allowPositionals: true; strict: true }>>["values"];

const defaultRun: RunCommand = (command, args, env) => execFileSync(command, [...args], { env: { ...process.env, ...env }, encoding: "utf8" });

const USAGE = "usage: throughput-bench.ts run|guard|verify|summarise|ratios|profile [options] (see docs/architecture/throughput.md)";

function integer(name: string, text: string | undefined, fallback: number, min: number, max = Number.MAX_SAFE_INTEGER): number {
  if (text === undefined) return fallback;
  const value = Number(text);
  if (!/^\d+$/.test(text) || value < min || value > max) throw new UsageError(`--${name} must be an integer from ${min} to ${max}`);
  return value;
}

function need(values: Values, name: keyof Values & string): string {
  const value = values[name];
  if (typeof value !== "string" || value === "") throw new UsageError(`--${name} is required`);
  return value;
}

const modeOf = (values: Values): Mode => {
  const mode = values.mode ?? (values.profile === true ? "non-idle" : "idle");
  if (mode !== "idle" && mode !== "non-idle") throw new UsageError("--mode must be idle or non-idle");
  return mode;
};

/** The thresholds of the mode; `--min-mem-gib` changes the memory MemAvailable must have at the start and `--max-swap-growth-mib` the swap growth a run may show (both end up in the record). */
function thresholdsOf(values: Values, mode: Mode): RunOptions["thresholds"] {
  const gib = integer("min-mem-gib", values["min-mem-gib"], 8, 1);
  const swap = values["max-swap-growth-mib"] === undefined ? {} : { max_swap_growth_kib: integer("max-swap-growth-mib", values["max-swap-growth-mib"], 0, 0, 1_000_000) * 1024 };
  return thresholdsFor(mode, { min_mem_available_start_kib: gib * GIB_KIB, ...swap });
}

interface Setup {
  /** One arm per run to make, in the order to run them (interleaved rounds), with the id of the run. */
  runs: { id: string; arm: ArmSpec }[];
}

function commandSetup(values: Values, positionals: readonly string[], runId: string, repeats: number, repoRoot: string): Setup {
  const reportPath = resolve(need(values, "arm-report"));
  const id = need(values, "arm-id");
  const label = need(values, "arm-label");
  const parameters = (values["arm-param"] ?? []).map((text) => {
    const match = /^([A-Za-z0-9][A-Za-z0-9._:-]*)=(\d+)$/.exec(text);
    if (match === null) throw new UsageError("--arm-param must be name=integer");
    return { name: match[1] as string, value: Number(match[2]) };
  });
  const [command, ...args] = positionals;
  if (command === undefined) throw new UsageError("the command to run follows --");
  const plan = { pool_id: values["pool-id"] ?? "unnamed", pool_hash: values["pool-hash"] ?? null, plan_hash: null, config_hash: null };
  const description = { arm: { id, label, parameters: parameters.sort((a, b) => (a.name < b.name ? -1 : 1)) }, plan, gpu_used: values.gpu === true };
  return { runs: Array.from({ length: repeats }, (_, i) => ({ id: `${runId}-r${i + 1}`, arm: commandArm({ command, args, cwd: repoRoot, reportPath, description }) })) };
}

type Ids = { policyId: string; encoderVersion: string };

/** What the Showdown and the native loop arms share: the play script's inputs, read once. */
function loopCommon(values: Values, repoRoot: string, makeIds: () => Ids) {
  const configPath = resolve(need(values, "config"));
  let configJson: { team_dataset?: { path: string; dataset_hash: string } };
  try {
    configJson = JSON.parse(readFileSync(configPath, "utf8")) as typeof configJson;
  } catch {
    throw new UsageError("cannot read the run config");
  }
  const nice = values.nice === undefined ? null : integer("nice", values.nice, 0, 0, 19);
  const nodeHeapMb = values["node-heap-mb"] === undefined ? null : integer("node-heap-mb", values["node-heap-mb"], 0, 64);
  const ids = values["policy-id"] !== undefined && values["encoder-version"] !== undefined ? { policyId: values["policy-id"], encoderVersion: values["encoder-version"] } : undefined;
  if (ids === undefined && values["ids-python"] === undefined) throw new UsageError("give --policy-id and --encoder-version, or --ids-python");
  const pool = poolOf(configJson);
  const common = {
    repoRoot,
    node: values.node ?? process.execPath,
    nice,
    config: configPath,
    runDir: need(values, "run-dir"),
    preview: need(values, "preview"),
    battle: need(values, "battle"),
    engineData: need(values, "engine-data"),
    workerPython: need(values, "worker-python"),
    generation: integer("generation", values.generation, 1, 1),
    policyWorkers: integer("policy-workers", values["policy-workers"], 1, 1, 16),
    nodeHeapMb,
    poolId: values["pool-id"] ?? pool.poolId,
    poolHash: values["pool-hash"] ?? pool.poolHash,
    playScript: values["play-script"] ?? "packages/team-dataset/scripts/play-generation.ts",
  };
  return { common, resolved: ids ?? makeIds() };
}

const processCounts = (values: Values, fallback: string): number[] => (values["game-processes"] ?? fallback).split(",").map((text) => integer("game-processes", text.trim(), 4, 1, 64));

function showdownSetup(values: Values, runId: string, repeats: number, repoRoot: string, outDir: string, makeIds: () => Ids): Setup {
  const processes = processCounts(values, "4");
  const { common, resolved } = loopCommon(values, repoRoot, makeIds);
  const runs: Setup["runs"] = [];
  for (let round = 1; round <= repeats; round++) {
    for (const gameProcesses of processes) {
      const id = `${runId}-gp${gameProcesses}-r${round}`;
      runs.push({ id, arm: showdownArm({ ...common, ...resolved, gameProcesses, outDir: join(outDir, id, "arm") }) });
    }
  }
  return { runs };
}

/**
 * `--arm mc` (M-C): the native wave command (the positionals after `--`, with `{threads}`, `{workers}`, `{report}` and `{run}` (the run's id, for a per-run work directory) in its arguments) at each native thread count of
 * the sweep, interleaved with the Showdown baseline at 4 and 6 game processes (`--no-baseline` leaves the baseline out). Round r runs the baseline then the
 * sweep, round r + 1 the sweep then the baseline, so a drift of the machine does not favour one side.
 */
function mcSetup(values: Values, positionals: readonly string[], runId: string, repeats: number, repoRoot: string, outDir: string, makeIds: () => Ids): Setup {
  const [command, ...args] = positionals;
  if (command === undefined) throw new UsageError("the native wave command follows --");
  const threads = (values["native-threads"] ?? "1,2,3,4,5,6,7,8").split(",").map((text) => integer("native-threads", text.trim(), 1, 1, 256));
  if (new Set(threads).size !== threads.length) throw new UsageError("--native-threads names a thread count twice");
  // The Rust game workers of every native run (0: the in-process wave host); the command takes them as `{workers}` and the record carries them.
  const workers = integer("native-workers", values["native-workers"], 0, 0, 999);
  if (workers === 0 && args.some((arg) => arg.includes(WORKERS_PLACEHOLDER))) throw new UsageError("the wave command uses {workers}: give --native-workers (the run has no native workers)");
  const baseline = values["no-baseline"] !== true;
  const shared = baseline ? loopCommon(values, repoRoot, makeIds) : undefined;
  const processes = baseline ? processCounts(values, "4,6") : [];
  if (shared === undefined) need(values, "pool-id"); // without the baseline the plan's pool is named by hand
  const pool = shared === undefined ? { poolId: need(values, "pool-id"), poolHash: values["pool-hash"] ?? null } : { poolId: shared.common.poolId, poolHash: shared.common.poolHash };
  if (existsSync(outDir) && !statSync(outDir).isDirectory()) throw new UsageError("--out is not a directory");
  const reports = join(outDir, ".wave-reports");
  mkdirSync(reports, { recursive: true });
  const runs: Setup["runs"] = [];
  for (let round = 1; round <= repeats; round++) {
    const sd = shared === undefined ? [] : processes.map((gameProcesses) => {
      const id = `${runId}-gp${gameProcesses}-r${round}`;
      return { id, arm: showdownArm({ ...shared.common, ...shared.resolved, gameProcesses, outDir: join(outDir, id, "arm") }) };
    });
    const waves = threads.map((count) => {
      const id = `${runId}-t${count}-r${round}`;
      return { id, arm: mcArm({ command, args, cwd: repoRoot, threads: count, workers, reportPath: join(reports, `${id}.json`), runId: id, poolId: pool.poolId, poolHash: pool.poolHash, gpu: values.gpu === true }) };
    });
    runs.push(...(round % 2 === 1 ? [...sd, ...waves] : [...waves, ...sd]));
  }
  return { runs };
}

/**
 * What `--arm mb` needs before anything starts: the router's ledger (a readable file; the admission hash is optional), the probe binary held to a clean build
 * record of the pinned fork commit, the data directory, and a run config that names a candidate feature set (without one the play asks no probe query).
 */
function probeSetup(values: Values, configPath: string, dataDir: string): { ledger: string; admissionHash: string | null; bin: string } {
  const ledger = values["native-probe-ledger"];
  if (ledger === undefined || ledger === "") throw new UsageError("--native-probe-ledger is required for --arm mb");
  let ledgerText: string;
  try {
    ledgerText = readFileSync(ledger, "utf8");
  } catch {
    throw new UsageError("the native probe ledger file cannot be read");
  }
  const admissionHash = values["native-probe-admission-hash"] ?? null;
  if (admissionHash !== null && !/^[0-9a-f]{64}$/.test(admissionHash)) throw new UsageError("--native-probe-admission-hash is 64 hex digits (lowercase)");
  const bin = values["ninjask-probe"] ?? process.env.ARENEON_NINJASK_PROBE ?? "";
  if (bin === "") throw new UsageError("the native probe binary is not named: give --ninjask-probe (or ARENEON_NINJASK_PROBE)");
  if (dataDir === "") throw new UsageError("the native data directory is not named: give --ninjask-data (or ARENEON_NINJASK_DATA)");
  // the layout `make ninjask` and the native-module artifact leave: <root>/target/release/ninjask-probe beside <root>/build.json
  const problem = buildRecordProblem(dirname(dirname(dirname(resolve(bin)))), PINNED_NINJASK_COMMIT);
  if (problem !== null) throw new UsageError(`the native probe binary ${problem}`);
  let config: { format_id?: unknown; model?: { encoder?: { options?: { candidate_features?: unknown } } } };
  try {
    config = JSON.parse(readFileSync(configPath, "utf8")) as typeof config;
  } catch {
    throw new UsageError("cannot read the run config");
  }
  // the ledger is read as the runner reads it, so a malformed, foreign or hash-mismatched one is refused here and not inside the play
  const ledgerProblem = probeLedgerProblem(ledgerText, admissionHash);
  if (ledgerProblem !== null) throw new UsageError(`the native probe ledger is refused: ${ledgerProblem}`);
  if (typeof config.format_id !== "string" || !existsSync(join(dataDir, "format", `${config.format_id}.json`))) throw new UsageError("the native data directory has no format/<format_id>.json for the run config's format");
  if (config.model?.encoder?.options?.candidate_features === undefined) throw new UsageError("--arm mb measures the candidate features path: the run config names no candidate feature set in model.encoder.options");
  return { ledger: resolve(ledger), admissionHash, bin: resolve(bin) };
}

/** The native loop arm, alone (`native-loop`) or interleaved with the matching Showdown loop arm on the same plan (`ma`): round r plays Showdown then native before round r + 1. `mb` is `ma` with the native arm's probe queries answered through the ledger router. */
function nativeSetup(values: Values, kind: "native-loop" | "ma" | "mb", runId: string, repeats: number, repoRoot: string, outDir: string, makeIds: () => Ids, run: RunCommand): Setup {
  const { common, resolved } = loopCommon(values, repoRoot, makeIds);
  const python = need(values, "ids-python");
  const threads = values["native-threads"] === undefined ? null : integer("native-threads", values["native-threads"], 1, 1, 256);
  const writers = values["native-writers"] === undefined ? null : integer("native-writers", values["native-writers"], 2, 1, 64);
  const ninjask = {
    python: values["ninjask-python"] ?? process.env.ARENEON_NINJASK_PYTHON ?? "",
    data: values["ninjask-data"] ?? process.env.ARENEON_NINJASK_DATA ?? "",
    pythonpath: values["ninjask-pythonpath"] ?? process.env.ARENEON_NINJASK_PYTHONPATH ?? "",
  };
  if (ninjask.python === "" || ninjask.data === "" || ninjask.pythonpath === "") throw new UsageError("the native module is not named: give --ninjask-python, --ninjask-data and --ninjask-pythonpath (or ARENEON_NINJASK_PYTHON, _DATA and _PYTHONPATH)");
  const probe = kind === "mb" ? probeSetup(values, common.config, ninjask.data) : undefined;
  const statePath = join(outDir, "native-state.json");
  try {
    mkdirSync(outDir, { recursive: true });
    prepareStanding({ python, repoRoot, config: common.config, engineData: common.engineData, ledger: resolve(need(values, "backend-ledger")), runDir: common.runDir, generation: common.generation, statePath, threads, writers }, run);
  } catch (error) {
    throw new UsageError(`cannot build the native standing: ${(error as Error).message.split("\n")[0]}`);
  }
  const gameProcesses = integer("game-processes", values["game-processes"], 1, 1, 64);
  if (gameProcesses !== 1) throw new UsageError("--game-processes must be 1: a native generation is played by one game process, and the Showdown arm must match it");
  const runs: Setup["runs"] = [];
  const native = (id: string) => {
    const dir = join(outDir, id, "arm");
    try {
      return nativeLoopArm({ ...common, ...resolved, gameProcesses: 1, outDir: dir, statePath, summaryPath: join(dir, "native-summary.json"), ninjask, threads, writers, ...(probe === undefined ? {} : { probe }) });
    } catch (error) {
      throw new UsageError((error as Error).message);
    }
  };
  for (let round = 1; round <= repeats; round++) {
    const nat = { id: `${runId}-nat-r${round}`, arm: native(`${runId}-nat-r${round}`) };
    const sdId = `${runId}-sd-r${round}`;
    const sd = { id: sdId, arm: showdownArm({ ...common, ...resolved, gameProcesses, outDir: join(outDir, sdId, "arm") }) };
    // alternate the order per round (Showdown first in round 1, native first in round 2, ...) so a drift of the machine does not favour one arm
    if (kind !== "native-loop") runs.push(...(round % 2 === 1 ? [sd, nat] : [nat, sd]));
    else runs.push(nat);
  }
  return { runs };
}

/** The native probe share of each run that left one, by run id. */
const sharesOf = (outDir: string, records: readonly ThroughputRecord[], io: CliIo): Map<string, NativeProbeShare> =>
  new Map(records.flatMap((record) => {
    try {
      const share = readNativeProbe(join(outDir, record.run_id));
      return share === null ? [] : [[record.run_id, share] as const];
    } catch (error) {
      io.err(`${record.run_id}: ${(error as Error).message}: the run has no native probe share`);
      return [];
    }
  }));

const seconds = (ms: number): string => `${(ms / 1000).toFixed(1)} s`;

async function run(values: Values, positionals: readonly string[], io: CliIo): Promise<number> {
  const armKind = need(values, "arm");
  if (armKind !== "showdown" && armKind !== "command" && armKind !== "native-loop" && armKind !== "ma" && armKind !== "mb" && armKind !== "mc") throw new UsageError("unknown arm: it is showdown, native-loop, ma, mb, mc or command");
  if (armKind !== "mb" && (values["native-probe-ledger"] !== undefined || values["native-probe-admission-hash"] !== undefined || values["ninjask-probe"] !== undefined)) throw new UsageError("--native-probe-ledger, --native-probe-admission-hash and --ninjask-probe are for --arm mb");
  const outDir = resolve(need(values, "out"));
  const mode = modeOf(values);
  const repeats = integer("repeats", values.repeats, 1, 1, 1000);
  const runId = values["run-id"] ?? armKind;
  if (!/^[A-Za-z0-9][A-Za-z0-9._:-]{0,100}$/.test(runId)) throw new UsageError("--run-id must be letters, digits and . _ : -");
  const repoRoot = resolve(values["repo-root"] ?? io.repoRoot);
  const busyPatterns = values["busy-pattern"] ?? [];
  const waitMinutes = integer("wait-idle-minutes", values["wait-idle-minutes"], 0, 0, 24 * 60);
  const options = {
    mode,
    thresholds: thresholdsOf(values, mode),
    procIntervalMs: integer("proc-interval-ms", values["proc-interval-ms"], 1000, 10),
    conditionIntervalMs: integer("condition-interval-ms", values["condition-interval-ms"], 60_000, 10),
    startWindowMs: integer("start-window-ms", values["start-window-ms"], 5000, 1),
    abortOnMemory: values["no-abort"] !== true,
  };
  const runCommand = io.runCommand;
  const makeIds = (): Ids => {
    try {
      return resolveIds({ python: need(values, "ids-python"), repoRoot, config: resolve(need(values, "config")), engineData: need(values, "engine-data"), preview: need(values, "preview"), battle: need(values, "battle") }, runCommand);
    } catch (error) {
      if (error instanceof UsageError) throw error;
      throw new UsageError(`cannot compute the policy ids: ${(error as Error).message.split("\n")[0]}`);
    }
  };
  const setup =
    armKind === "command"
      ? commandSetup(values, positionals, runId, repeats, repoRoot)
      : armKind === "showdown"
        ? showdownSetup(values, runId, repeats, repoRoot, outDir, makeIds)
        : armKind === "mc"
          ? mcSetup(values, positionals, runId, repeats, repoRoot, outDir, makeIds)
          : nativeSetup(values, armKind, runId, repeats, repoRoot, outDir, makeIds, runCommand ?? defaultRun);
  if (existsSync(outDir) && !statSync(outDir).isDirectory()) throw new UsageError("--out is not a directory");
  const deps = (io.deps ?? ((o) => defaultDeps(o.repoRoot, o.busyPatterns)))({ repoRoot, busyPatterns });
  // the comparison and, with --profile, the phase split of the same runs
  const report = (records: readonly ThroughputRecord[]): string => `${renderComparison(records, sharesOf(outDir, records, io))}${values.profile === true ? `\n${renderPhaseSplit(records)}` : ""}`;
  try {
    const records: ThroughputRecord[] = [];
    let code = 0;
    for (const { id, arm } of setup.runs) {
      const runOptions = defaultRunOptions({ ...options, runId: id, outDir: join(outDir, id) });
      let result: Awaited<ReturnType<typeof runArm>> | undefined;
      for (let attempt = 1; result === undefined; attempt++) {
        try {
          result = await runArm(arm, runOptions, deps);
        } catch (error) {
          if (!(error instanceof ConditionsNotMet)) throw error;
          io.err(`${id}: attempt ${attempt}: ${error.message}`);
          if (attempt > (waitMinutes * 60_000) / RETRY_MS) {
            io.out(report(records));
            return 3;
          }
          await deps.sleep(RETRY_MS);
        }
      }
      const { record } = result;
      records.push(record);
      if (!record.valid) code = 1;
      if (armKind !== "command" && values["keep-arm-output"] !== true) rmSync(join(outDir, id, "arm"), { recursive: true, force: true });
      const rate = record.rates.decisions_per_core_hour.toLocaleString("en-US");
      io.out(`${id}: ${record.valid ? "VALID" : `VOID (${record.void_reasons.join(", ")})`}, ${rate} decisions per host-core-hour (${record.report.counts.decisions} decisions, ${seconds(record.cpu.total_ms)} host CPU, ${seconds(record.window.wall_ms)} wall); record ${join(outDir, id, "record.json")} sha256 ${result.hash}`);
      if (result.collectError !== null) io.err(`${id}: the arm's report could not be read: ${result.collectError}`);
      if (result.interrupted) {
        io.err("interrupted: the runs after it were not started");
        io.out(report(records));
        return 130;
      }
    }
    io.out(report(records));
    return code;
  } finally {
    if (armKind === "mc" && values["keep-arm-output"] !== true) rmSync(join(outDir, ".wave-reports"), { recursive: true, force: true });
    // the standing of the native arms is as big as the ledger: it is the harness's scratch file, not a result
    if (armKind === "native-loop" || armKind === "ma" || armKind === "mb") rmSync(join(outDir, "native-state.json"), { force: true });
  }
}

async function guard(values: Values, io: CliIo): Promise<number> {
  const mode = modeOf(values);
  const thresholds = thresholdsOf(values, mode);
  const repoRoot = resolve(values["repo-root"] ?? io.repoRoot);
  const busyPatterns = values["busy-pattern"] ?? [];
  const deps = (io.deps ?? ((o) => defaultDeps(o.repoRoot, o.busyPatterns)))({ repoRoot, busyPatterns });
  const sample = await deps.machine.sampleOverWindow(await deps.gpu.once(), integer("start-window-ms", values["start-window-ms"], 5000, 1), deps.sleep);
  const failures = checkStart(sample, deps.machine.others(ownLineage(deps.proc), null), thresholds, await deps.gpu.apps(ownLineage(deps.proc)));
  io.out(`load average ${sample.load1_centi / 100}, MemAvailable ${(sample.mem_available_kib / GIB_KIB).toFixed(1)} GiB, swap in use ${sample.swap_used_kib} KiB, cpu busy ${sample.cpu_busy_ppm === null ? "n/a" : `${sample.cpu_busy_ppm / 10_000}%`}`);
  if (failures.length === 0) {
    io.out(`${mode}: every condition holds`);
    return 0;
  }
  for (const failure of failures) io.err(`not idle: ${failure.detail}`);
  return 3;
}

function recordFiles(paths: readonly string[]): string[] {
  return paths.flatMap((path) => {
    if (!statSync(path).isDirectory()) return [path];
    const here = join(path, "record.json");
    return existsSync(here) ? [here] : readdirSync(path).sort().map((name) => join(path, name, "record.json")).filter((file) => existsSync(file));
  });
}

function verify(paths: readonly string[], io: CliIo): number {
  if (paths.length === 0) throw new UsageError("verify takes record files");
  let code = 0;
  for (const path of paths) {
    try {
      io.out(`${throughputRecordHash(readThroughputRecord(JSON.parse(readFileSync(path, "utf8")) as unknown))} ${path}`);
    } catch (error) {
      io.err(`${path}: ${(error as Error).message}`);
      code = 1;
    }
  }
  return code;
}

function summarise(paths: readonly string[], io: CliIo): number {
  if (paths.length === 0) throw new UsageError("summarise takes record files or run directories");
  try {
    const files = recordFiles(paths);
    const records = files.map((file) => readThroughputRecord(JSON.parse(readFileSync(file, "utf8")) as unknown));
    io.out(renderComparison(records, new Map(files.flatMap((file, i) => { const share = readNativeProbe(dirname(file)); return share === null ? [] : [[(records[i] as ThroughputRecord).run_id, share] as const]; }))));
    return 0;
  } catch (error) {
    io.err((error as Error).message);
    return 1;
  }
}

function profile(paths: readonly string[], io: CliIo): number {
  if (paths.length === 0) throw new UsageError("profile takes record files or run directories");
  try {
    io.out(renderPhaseSplit(recordFiles(paths).map((file) => readThroughputRecord(JSON.parse(readFileSync(file, "utf8")) as unknown))));
    return 0;
  } catch (error) {
    io.err((error as Error).message);
    return 1;
  }
}

function ratios(paths: readonly string[], io: CliIo): number {
  if (paths.length === 0) throw new UsageError("ratios takes record files or run directories");
  try {
    const runs = recordFiles(paths).map((file) => ({ record: readThroughputRecord(JSON.parse(readFileSync(file, "utf8")) as unknown), play: readLoopPlay(dirname(file)) }));
    io.out(renderRatios(computeRatios(runs)));
    return 0;
  } catch (error) {
    io.err((error as Error).message);
    return 1;
  }
}

export async function runThroughputCli(argv: readonly string[], io: CliIo): Promise<number> {
  try {
    const { values, positionals } = parseArgs({ args: [...argv], options: FLAGS, allowPositionals: true, strict: true });
    const [command, ...rest] = positionals;
    switch (command) {
      case "run":
        return await run(values, rest, io);
      case "guard":
        return await guard(values, io);
      case "verify":
        return verify(rest, io);
      case "summarise":
        return summarise(rest, io);
      case "ratios":
        return ratios(rest, io);
      case "profile":
        return profile(rest, io);
      case undefined:
        throw new UsageError(USAGE);
      default:
        throw new UsageError(`unknown command ${command}; ${USAGE}`);
    }
  } catch (error) {
    if (error instanceof UsageError || (error instanceof TypeError && /option|argument/i.test(error.message))) {
      io.err(`throughput-bench: ${(error as Error).message}`);
      return 2;
    }
    throw error;
  }
}
