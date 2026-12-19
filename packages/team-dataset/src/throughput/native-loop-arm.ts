// The native loop-play arm of the M-A comparison (ADR-031 milestone M-A, #1539): ONE generation's play phase through the native loop path,
// exactly as the training loop runs it. `play-generation.ts --native-state` plays the games the full-tier ledger's routing admits on the
// native engine (judge pending, as `PLAY_JUDGE`), sends the rest to Showdown under the routed id, shadow-replays a sample on Showdown and
// commits only a clean first attempt. The policy worker (CPU) serves both seats with features off, as the config says. Load and learner
// phases are not part of it (the loop's play call is the whole arm), and the harness counts the CPU of EVERY process of the tree: the game
// process (native play, routed games, shadow replays), the native engine's server and its rayon threads, the policy workers.
//
// The standing the script resumes from is built by `python -m areneon_ml.loop.native_standing` (the driver's own code) before the arm starts.
import { type ChildProcessByStdio, spawn } from "node:child_process";
import type { Readable, Writable } from "node:stream";
import { readFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { type ArmDescription, type ArmSpec, type CollectContext } from "./arms.ts";
import { Proc, ticksToMs } from "./procfs.ts";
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

/** What the standing server is started with: the run's files, once. */
export interface StandingServerRequest {
  python: string;
  repoRoot: string;
  config: string;
  engineData: string;
  ledger: string;
  runDir: string;
  /** Extra environment of the server (the run's phase log). */
  env?: Record<string, string>;
}

/** One generation's standing. */
export interface StandingCall {
  generation: number;
  statePath: string;
  threads: number | null;
  writers: number | null;
}

/**
 * The run's standing builder: ONE Python process for the whole run, as the real loop's driver is, which reads and checks the root ledger once and builds only the
 * per-generation parts for each call. It is a live process of the launcher (not of the session's tree), so each build reports the CPU the process used since the
 * last answer (the start and the root's check in the first); the launcher adds it to the generation's CPU, and `close` ends the process so that its CPU is reaped
 * into the run's total.
 */
export interface StandingServer {
  /** Builds the standing file for a generation; the CPU the server used since its last answer, in ms. */
  build(call: StandingCall): Promise<number>;
  close(): Promise<void>;
}

/** The arguments of the standing server's Python module. */
export function standingServerArgs(request: StandingServerRequest): string[] {
  return ["-s", "-P", "-m", "areneon_ml.loop.native_standing", "--config", request.config, "--engine-data", request.engineData, "--backend-ledger", request.ledger, "--run-dir", request.runDir, "--serve"];
}

type SpawnServer = (command: string, args: readonly string[], env: Record<string, string>) => ChildProcessByStdio<Writable, Readable, null>;
const spawnServer: SpawnServer = (command, args, env) => spawn(command, [...args], { env: { ...process.env, ...env }, stdio: ["pipe", "pipe", "inherit"] });

/** Starts the standing server. The process is started now; nothing is asked of it until `build`. */
export function startStandingServer(request: StandingServerRequest, start: SpawnServer = spawnServer, proc: Proc = new Proc()): StandingServer {
  const root = request.repoRoot;
  const child = start(request.python, standingServerArgs(request), { ...request.env, PYTHONPATH: `${root}/ml:${root}/packages/schema/python:${root}` });
  const pid = child.pid;
  // A binary that cannot be started is an 'error' event, not an exit: it is kept as the sentence the run is void with, never left to crash the launcher.
  let failure: string | undefined;
  const exited = new Promise<number>((done) => {
    child.on("close", (code) => done(code ?? 1));
    child.on("error", (error) => {
      failure = `the standing server could not be started: ${error.message}`;
      done(1);
    });
  });
  child.stdin.on("error", () => undefined); // a server that is gone: its end says why
  const lines = createInterface({ input: child.stdout })[Symbol.asyncIterator]();
  let used = 0;
  const cpuSince = (): number => {
    const stat = pid === undefined ? null : proc.stat(pid);
    if (stat === null) return 0;
    const now = ticksToMs(stat.utime + stat.stime);
    const delta = Math.max(0, now - used);
    used = now;
    return delta;
  };
  return {
    build: async (call) => {
      child.stdin.write(`${JSON.stringify({ generation: call.generation, state_out: call.statePath, ...(call.threads === null ? {} : { threads: call.threads }), ...(call.writers === null ? {} : { writers: call.writers }) })}\n`);
      const line = (await lines.next()).value as string | undefined;
      if (line === undefined) {
        await Promise.race([exited, new Promise<void>((done) => setTimeout(done, 50))]);
        throw new Error(failure ?? "the standing server ended before it answered");
      }
      let reply: unknown;
      try {
        reply = JSON.parse(line);
      } catch {
        reply = undefined;
      }
      const answer = typeof reply === "object" && reply !== null ? (reply as { state?: unknown; error?: unknown }) : {};
      if (typeof answer.error === "string") throw new Error(answer.error);
      if (answer.state !== call.statePath) throw new Error("the standing server did not report the standing file it wrote");
      return cpuSince();
    },
    close: async () => {
      child.stdin.end();
      await exited;
    },
  };
}
