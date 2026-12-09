// The native loop-play arm of the M-A comparison (ADR-031 milestone M-A, #1539): ONE generation's play phase through the native loop path,
// exactly as the training loop runs it. `play-generation.ts --native-state` plays the games the full-tier ledger's routing admits on the
// native engine (judge pending, as `PLAY_JUDGE`), sends the rest to Showdown under the routed id, shadow-replays a sample on Showdown and
// commits only a clean first attempt. The policy worker (CPU) serves both seats with features off, as the config says. Load and learner
// phases are not part of it (the loop's play call is the whole arm), and the harness counts the CPU of EVERY process of the tree: the game
// process (native play, routed games, shadow replays), the native engine's server and its rayon threads, the policy workers.
//
// The standing the script resumes from is built by `python -m areneon_ml.loop.native_standing` (the driver's own code) before the arm starts.
import { readFileSync } from "node:fs";
import { type ArmDescription, type ArmSpec, type CollectContext } from "./arms.ts";
import { parseNativeProbe, rowsShadowProblem, writeNativeProbe } from "./probe-share.ts";
import { collectLoop, classifyShowdown, type ShowdownArmOptions, showdownArm } from "./showdown-arm.ts";
import { routedPolicyIdOf } from "./loop-play.ts";
import { type RunCommand } from "./showdown-arm.ts";

/** The arm id of the M-B arm: the M-A native arm plus native probe routing. */
export const NATIVE_PROBE_ARM = "native-loop-probe";

export interface NativeLoopArmOptions extends ShowdownArmOptions {
  /** The standing file `native_standing` wrote and where the play writes its summary (`--native-summary`). */
  statePath: string;
  summaryPath: string;
  /** The native module's interpreter, data directory and Python package (what `scripts/fetch-native-module.sh` installs). */
  ninjask: { python: string; data: string; pythonpath: string };
  /** The engine's thread count and the record writers, as the standing says (null: the script's defaults). */
  threads: number | null;
  writers: number | null;
  /** The M-B arm (`mb`): the native seats answer the candidate features' probe queries through the ledger router (`--native-probe-ledger`); the binary (`ARENEON_NINJASK_PROBE`) and the data directory (`ninjask.data`) go to the game process. Absent: the M-A arm. */
  probe?: { ledger: string; admissionHash: string | null; bin: string };
}

/** The roles of the native loop's processes: the engine's server beside the Showdown path's. */
export function classifyNative(cmdline: readonly string[], comm: string): string {
  return cmdline.join(" ").includes("battle_server.py") ? "native_server" : classifyShowdown(cmdline, comm);
}

export function nativeLoopArm(options: NativeLoopArmOptions): ArmSpec & { description: ArmDescription } {
  if (options.gameProcesses !== 1) throw new Error("a native generation is played by one game process");
  const base = showdownArm(options);
  const probe = options.probe;
  const flags = [
    "--native-state", options.statePath, "--native-summary", options.summaryPath, "--routed-policy-id", routedPolicyIdOf(options.policyId),
    ...(probe === undefined ? [] : ["--native-probe-ledger", probe.ledger, ...(probe.admissionHash === null ? [] : ["--native-probe-admission-hash", probe.admissionHash])]),
  ];
  const at = base.args.indexOf("--policy-workers");
  const args = [...base.args.slice(0, at), ...flags, ...base.args.slice(at)];
  const parameters = [
    ...base.description.arm.parameters,
    ...(options.threads === null ? [] : [{ name: "native_threads", value: options.threads }]),
    ...(options.writers === null ? [] : [{ name: "native_writers", value: options.writers }]),
  ].sort((a, b) => (a.name < b.name ? -1 : 1));
  const description: ArmDescription = {
    ...base.description,
    arm: {
      id: probe === undefined ? "native-loop" : NATIVE_PROBE_ARM,
      label: `Native loop play${probe === undefined ? "" : " with native probe routing"}: play-generation.ts --native-state${probe === undefined ? "" : " --native-probe-ledger"}, judge pending, routed games on Showdown, shadow sample, ${options.policyWorkers} policy worker${options.policyWorkers === 1 ? "" : "s"}`,
      parameters,
    },
  };
  return {
    ...base,
    args,
    env: { ARENEON_NINJASK_PYTHON: options.ninjask.python, ARENEON_NINJASK_DATA: options.ninjask.data, ARENEON_NINJASK_PYTHONPATH: options.ninjask.pythonpath, ...(probe === undefined ? {} : { ARENEON_NINJASK_PROBE: probe.bin }) },
    description,
    classify: classifyNative,
    collect: (context: CollectContext) =>
      Promise.resolve().then(() => {
        // the share is written first, so the evidence stays beside a run the report below voids
        if (probe !== undefined) {
          const share = parseNativeProbe(readFileSync(context.stderrPath, "utf8"));
          writeNativeProbe(context.runDir, share);
          const problem = rowsShadowProblem(share);
          if (problem !== null) throw new Error(problem);
        }
        return collectLoop(options, description, context, { summaryPath: options.summaryPath, routedPolicyId: routedPolicyIdOf(options.policyId) });
      }),
  };
}

export interface StandingRequest {
  python: string;
  repoRoot: string;
  config: string;
  engineData: string;
  ledger: string;
  runDir: string;
  generation: number;
  statePath: string;
  threads: number | null;
  writers: number | null;
}

/** Build the standing file with the Python package that defines it, before the harness starts the arm (it spawns a process, which must not be reaped while an arm's CPU accumulates). */
export function prepareStanding(request: StandingRequest, run: RunCommand): void {
  const root = request.repoRoot;
  const args = [
    "-s", "-P", "-m", "areneon_ml.loop.native_standing",
    "--config", request.config, "--engine-data", request.engineData, "--backend-ledger", request.ledger,
    "--run-dir", request.runDir, "--generation", String(request.generation), "--state-out", request.statePath,
    ...(request.threads === null ? [] : ["--threads", String(request.threads)]),
    ...(request.writers === null ? [] : ["--writers", String(request.writers)]),
  ];
  const out = run(request.python, args, { PYTHONPATH: `${root}/ml:${root}/packages/schema/python:${root}` });
  let found: unknown;
  try {
    found = JSON.parse(out);
  } catch {
    found = undefined;
  }
  if (typeof found !== "object" || found === null || (found as { state?: unknown }).state !== request.statePath) throw new Error("the Python package did not report the standing file it wrote");
}
