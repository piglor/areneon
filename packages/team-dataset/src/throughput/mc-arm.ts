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

export interface McArmOptions {
  /** The wave launcher and its arguments, with `{threads}` and `{report}` where they go. */
  command: string;
  args: readonly string[];
  cwd: string;
  /** The engine's thread count of this run (the sweep runs 1 to 8). */
  threads: number;
  reportPath: string;
  poolId: string;
  poolHash: string | null;
  gpu: boolean;
}

/** The roles of the wave's processes: the launcher and the wave host (`areneon_ml.native_play`, the Python process that issues the GPU work), the native engine's server and the policy worker; any other process is named by its program. */
export function classifyMc(cmdline: readonly string[], comm: string): string {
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
  const description: ArmDescription = {
    arm: { id: NATIVE_WAVE_ARM, label: `Native wave play (M-C): ${options.threads} native thread${options.threads === 1 ? "" : "s"}, native probes, reducer and encoder, batched policy`, parameters: [{ name: "native_threads", value: options.threads }] },
    plan: { pool_id: options.poolId, pool_hash: options.poolHash, plan_hash: null, config_hash: null },
    gpu_used: options.gpu,
  };
  const values = { [THREADS_PLACEHOLDER]: String(options.threads), [REPORT_PLACEHOLDER]: options.reportPath };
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
      // the arm and the pool are the harness's, so the sweep and the baseline are told apart and compared on the pool they were given; the plan and config hashes are the command's
      return { ...report, arm: description.arm, plan: { ...report.plan, pool_id: description.plan.pool_id, pool_hash: description.plan.pool_hash } };
    },
  };
}
