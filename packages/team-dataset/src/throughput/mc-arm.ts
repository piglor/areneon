// The M-C arm of the throughput comparison (ADR-031 milestone M-C, #1539): the native wave play, the whole play phase of the native loop
// (native engine, native probes, native reducer and encoder, batched policy), against the Showdown arm. The wave launcher is a command
// (the `--native-wave` entry point of the play script); the harness gives it the thread count and the report path and measures the
// CPU of its whole process tree: every process and every thread of it, the thread that issues the GPU work included (a thread's CPU is
// part of its process's utime and stime, and the harness's own total is read from the reaped tree), so nothing the wave does is left out.
import { type ArmDescription, type ArmSpec, commandArm, defaultClassifier } from "./arms.ts";

/** The arm id of the native wave arm, one per run of the thread sweep (the thread count is the parameter). */
export const NATIVE_WAVE_ARM = "native-wave";

/** The placeholders of the wave command's arguments: the engine's thread count and the path the command writes its ArmReport to. */
export const THREADS_PLACEHOLDER = "{threads}";
export const REPORT_PLACEHOLDER = "{report}";
/** The Rust game workers of the run (`--native-workers`), as the arguments take them. */
export const WORKERS_PLACEHOLDER = "{workers}";
/** The run's id (one per repeat of a thread point): a work or summary location with it in its path is the run's own, so no run overwrites another's files. */
export const RUN_PLACEHOLDER = "{run}";

/** The harness and the command's report disagree, or the options are unusable: the run is void, never repaired by choosing one side silently. */
export class McArmError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "McArmError";
  }
}

export interface McArmOptions {
  /** The wave launcher and its arguments, with `{threads}` and `{report}` where they go. */
  command: string;
  args: readonly string[];
  cwd: string;
  /** The engine's thread count of this run (the sweep runs 1 to 8). */
  threads: number;
  /** The Rust game workers of every run (the plan's `native_workers`): the inference service and this many `areneon-wave-worker` processes play, and the record carries `native_workers`. Absent or 0: the in-process wave host. */
  workers?: number;
  reportPath: string;
  /** The run's id, for `{run}` in the arguments; a command that uses `{run}` needs it. */
  runId?: string;
  poolId: string;
  poolHash: string | null;
  gpu: boolean;
}

/** The program of the Rust game workers, and the Python module of the per-GPU inference service. */
export const WAVE_WORKER_PROGRAM = "areneon-wave-worker";
export const WAVE_SERVICE_MODULE = "areneon_ml.native_play.service";

/**
 * The roles of the wave's processes: the launcher and the wave host (`areneon_ml.native_play`, the Python process that issues the GPU work), the inference service
 * (`wave_service`, the same module's `service`), each Rust game worker (`wave_worker`), the native engine's server and the policy worker; any other process is named by its program.
 * Every one is a descendant of the launcher, so the harness counts its CPU, its threads included, in the arm's host-core time.
 */
export function classifyMc(cmdline: readonly string[], comm: string): string {
  if ((cmdline[0] ?? "").split("/").pop() === WAVE_WORKER_PROGRAM) return "wave_worker";
  if (cmdline.includes(WAVE_SERVICE_MODULE)) return "wave_service";
  const text = cmdline.join(" ");
  if (text.includes("battle_server.py")) return "native_server";
  if (text.includes("areneon_ml.worker")) return "policy_worker";
  if (text.includes("--native-wave") || text.includes("areneon_ml.native_play")) return "wave_host";
  return defaultClassifier(cmdline, comm);
}

const substitute = (arg: string, values: Readonly<Record<string, string>>): string => Object.entries(values).reduce((text, [name, value]) => text.replaceAll(name, value), arg);

/**
 * The arm: the wave command with the thread count in its arguments and in the engine's environment (`RAYON_NUM_THREADS`). Its identity and pool in the record are
 * the harness's (`native-wave`, `native_threads`), whatever the command's own report names, so the runs of a sweep are told apart by the harness alone.
 */
export function mcArm(options: McArmOptions): ArmSpec & { description: ArmDescription } {
  if (!Number.isSafeInteger(options.threads) || options.threads < 1) throw new Error("the native thread count is a positive integer");
  const workers = options.workers ?? 0;
  if (!Number.isSafeInteger(workers) || workers < 0 || workers > 999) throw new McArmError("the native worker count is a whole number from 0 to 999");
  const description: ArmDescription = {
    arm: {
      id: NATIVE_WAVE_ARM,
      label: `Native wave play (M-C): ${options.threads} native thread${options.threads === 1 ? "" : "s"}${workers === 0 ? "" : `, ${workers} Rust worker${workers === 1 ? "" : "s"}`}, native probes, reducer and encoder, batched policy`,
      parameters: [{ name: "native_threads", value: options.threads }, ...(workers === 0 ? [] : [{ name: "native_workers", value: workers }])],
    },
    plan: { pool_id: options.poolId, pool_hash: options.poolHash, plan_hash: null, config_hash: null },
    gpu_used: options.gpu,
  };
  if (workers > 0 && !options.args.some((arg) => arg.includes(WORKERS_PLACEHOLDER))) throw new McArmError(`the run has ${workers} native workers but the arguments do not use ${WORKERS_PLACEHOLDER}: the command would not play with them`);
  if (workers === 0 && options.args.some((arg) => arg.includes(WORKERS_PLACEHOLDER))) throw new McArmError(`the arguments use ${WORKERS_PLACEHOLDER} but the run has no native workers`);
  if (options.runId === undefined && options.args.some((arg) => arg.includes(RUN_PLACEHOLDER))) throw new McArmError(`the arguments use ${RUN_PLACEHOLDER} but the run has no id`);
  const values: Record<string, string> = { [THREADS_PLACEHOLDER]: String(options.threads), [REPORT_PLACEHOLDER]: options.reportPath, [WORKERS_PLACEHOLDER]: String(workers), ...(options.runId === undefined ? {} : { [RUN_PLACEHOLDER]: options.runId }) };
  const own = commandArm({
    command: options.command,
    args: options.args.map((arg) => substitute(arg, values)),
    cwd: options.cwd,
    env: { RAYON_NUM_THREADS: String(options.threads), ARENEON_NATIVE_THREADS: String(options.threads) },
    reportPath: options.reportPath,
    description,
    classify: classifyMc,
  });
  return { ...own, description, collect: async (context) => {
      const report = await own.collect(context);
      if (workers > 0 && !report.arm.parameters.some((p) => p.name === "native_workers")) throw new McArmError("the command's report reports no native_workers although the run has native workers: the run is void");
      // the arm and the pool are the harness's, so the sweep and the baseline are told apart and compared on the pool they were given; the plan and config hashes are the command's
      // the command's own parameters (its shadow counts) stay beside the harness's `native_threads`. The command may repeat a harness parameter with the harness's value (the real launcher does); another value is a conflict, never an overwrite. The contract wants them sorted by name, each once.
      const mine = new Map(description.arm.parameters.map((p) => [p.name, p.value]));
      const clash = report.arm.parameters.find((p) => mine.has(p.name) && mine.get(p.name) !== p.value);
      if (clash !== undefined) throw new McArmError(`the command's report gives the harness's parameter ${clash.name} another value: the run is void`);
      const parameters = [...description.arm.parameters, ...report.arm.parameters.filter((p) => !mine.has(p.name))].sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
      return { ...report, arm: { ...description.arm, parameters }, plan: { ...report.plan, pool_id: description.plan.pool_id, pool_hash: description.plan.pool_hash } };
    },
  };
}
