// The wave host of the ADR-034 path: one per-GPU inference service (Python, `areneon_ml.native_play.service`) and S Rust game workers (`areneon-wave-worker`) the
// service spawns, instead of one Python process playing the whole wave. To the generation it is a `WaveHost` like the in-process one (`native-wave-process.ts`):
// the same `wave-request/1` goes in, the same record, forfeit and done lines come out, and the records are the ones the in-process host writes for the same plan.
//
// Process shape (`docs/architecture/native-inference-ring.md`, start-up): the driver spawns the service with two pipes per worker after the standard three
// (the service's fds 3 + 2i and 4 + 2i are worker i's stdin and stdout); the service makes the rings, runs R-inv, starts the workers on those pipes and serves the
// forwards until they have exited. The driver speaks to each worker directly: it deals the request's entries round-robin to the workers (`splitWaveRequest`),
// writes each worker its share, and reads its lines. The service relays no game traffic.
//
// Fail closed. A service or a worker that cannot start, dies, exits non-zero, or says something unreadable, a worker whose stream ends without its `done` line or whose
// `done` count is not its share, all end the attempt with a `WaveHostError` naming the rule. Nothing is handed on until every worker has finished and the service has
// exited cleanly, so a failed attempt yields no record at all (a partial generation is never seen by the writers). The service is torn down on every exit: killed if
// it is still alive, its private directory and any ring object it left behind removed. One service lives for one `play` (one attempt); a persistent service across
// attempts needs a weight-reload step and is not part of this path. `warm()` starts that service before the plan is known to be ready, so its start-up runs beside the caller's own
// preparation; the first `play` then uses it when its worker count is the one asked for, and `close` removes it if no `play` ever does.
import { type ChildProcess, spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";
import type { Readable, Writable } from "node:stream";
import { parseWaveEvent, STAGE_KEYS, type WaveEvent, type WaveHost, WaveHostError, type WaveRequest, type WaveSeatReport, type WaveStages } from "./native-wave-host.ts";
import { splitWaveRequest } from "./native-wave-request.ts";

/** The service's descriptor of worker 0's stdin; worker `i` has `BASE + 2i` (stdin) and `BASE + 2i + 1` (stdout). */
export const SERVICE_STDIO_BASE = 3;
/** Where the shared-memory objects of a ring live; the service unlinks them at a clean exit, the driver after a service that did not. */
const SHM_DIRECTORY = "/dev/shm";
const RUN_ID = /^[0-9a-f]{1,32}$/;

export interface RingWaveHostOptions {
  /** The service program and the arguments that do not change from attempt to attempt (`-m areneon_ml.native_play.service --worker-bin ... --dex ... --run-dir ...`). */
  command: string;
  args?: readonly string[];
  /** Workers per attempt, at least 1; an attempt with fewer games uses one worker per game. */
  workers: number;
  env?: NodeJS.ProcessEnv;
  cwd?: string;
  onStderr?: (line: string) => void;
  /** Test seam: the run id of an attempt's rings (lowercase hex, at most 32 characters). Default: eight random bytes; the id names operating-system objects only and is in no record. */
  run_id?: () => string;
}

const ignore = (): void => undefined;
/** How much of the service's (and its workers') stderr an error carries: the last bytes, enough to name what broke. */
const STDERR_TAIL = 4096;
const SETTLE_MS = 1000;
const sum = (parts: readonly (Record<string, number> | undefined)[]): Record<string, number> | undefined => {
  const named = parts.filter((part): part is Record<string, number> => part !== undefined);
  if (named.length === 0) return undefined;
  const total: Record<string, number> = {};
  for (const part of named) for (const [key, value] of Object.entries(part)) total[key] = (total[key] ?? 0) + value;
  return total;
};

type Done = Extract<WaveEvent, { kind: "done" }>;

/** One done line for the attempt: the games, counters and stage times added over the workers' lines, their seat reports in worker order. */
function mergedDone(dones: readonly Done[]): Done {
  const stats = sum(dones.map((done) => done.stats));
  const stages = sum(dones.map((done) => done.stages as Record<string, number> | undefined));
  const reports = dones.flatMap((done) => done.seat_reports ?? []);
  const anyReports = dones.some((done) => done.seat_reports !== undefined);
  return { kind: "done", games: dones.reduce((n, done) => n + done.games, 0), ...(stats === undefined ? {} : { stats }), ...(stages === undefined ? {} : { stages: Object.fromEntries(STAGE_KEYS.map((key) => [key, (stages as Record<string, number>)[key] as number])) as unknown as WaveStages }), ...(anyReports ? { seat_reports: reports as WaveSeatReport[] } : {}) };
}

/** What one worker said: its lines before `done`, and the `done` line. */
async function readWorker(input: Readable, share: WaveRequest): Promise<{ lines: WaveEvent[]; done: Done }> {
  const lines: WaveEvent[] = [];
  let done: Done | undefined;
  for await (const text of createInterface({ input })) {
    let value: unknown;
    try {
      value = JSON.parse(text);
    } catch {
      throw new WaveHostError("a wave host line is not JSON");
    }
    const event = parseWaveEvent(value);
    if (done !== undefined) throw new WaveHostError("a worker sent a line after its done line");
    if (event.kind === "done") {
      if (event.games !== share.entries.length) throw new WaveHostError("a worker's game count is not its share of the plan");
      done = event;
    } else lines.push(event);
  }
  if (done === undefined) throw new WaveHostError("a worker's answer ended without its done line");
  return { lines, done };
}

/** One started service: its process, the pipes of its workers, the directory and ring objects it owns. */
interface Launch {
  count: number;
  runId: string;
  directory: string;
  child: ChildProcess;
  ended: Promise<{ code: number | null; signal: NodeJS.Signals | null }>;
  unstarted: Promise<never>;
  tail: () => string;
}

export function ringWaveHost(options: RingWaveHostOptions): WaveHost {
  if (!Number.isSafeInteger(options.workers) || options.workers < 1) throw new WaveHostError("the ring wave host needs at least one worker");
  const launches = new Set<Launch>();
  let warmed: Launch | undefined;

  /** Starts a service for `count` workers; it begins its start-up (networks, rings, the gates) at once. */
  const launch = (count: number): Launch => {
    const runId = (options.run_id ?? ((): string => randomBytes(8).toString("hex")))();
    if (!RUN_ID.test(runId)) throw new WaveHostError("the ring run id is lowercase hex of at most 32 characters");
    const directory = mkdtempSync(join(tmpdir(), "areneon-ring-"));
    const stdio: ("ignore" | "pipe")[] = ["ignore", "ignore", "pipe", ...Array.from({ length: count }, () => ["pipe", "pipe"] as const).flat()];
    let child: ChildProcess;
    try {
      child = spawn(options.command, [...(options.args ?? []), "--run-id", runId, "--workers", String(count), "--environment-dir", directory, "--stdio-base", String(SERVICE_STDIO_BASE)], { stdio, ...(options.env === undefined ? {} : { env: options.env }), ...(options.cwd === undefined ? {} : { cwd: options.cwd }) });
    } catch (error) {
      rmSync(directory, { recursive: true, force: true });
      throw error;
    }
    let tail = "";
    const ended = new Promise<{ code: number | null; signal: NodeJS.Signals | null }>((resolve) => child.once("close", (code, signal) => resolve({ code, signal })));
    const unstarted = new Promise<never>((_resolve, reject) => child.once("error", () => reject(new WaveHostError("the inference service could not be started"))));
    unstarted.catch(ignore); // raced by the play; an unread rejection must not end the process
    createInterface({ input: child.stderr as Readable }).on("line", (line) => {
      tail = `${tail}${line}\n`.slice(-STDERR_TAIL);
      options.onStderr?.(line);
    });
    for (let index = 0; index < count; index++) (child.stdio[SERVICE_STDIO_BASE + 2 * index] as Writable).on("error", ignore); // a worker that dies before reading its request: its exit says why
    const started: Launch = { count, runId, directory, child, ended, unstarted, tail: () => tail };
    launches.add(started);
    return started;
  };

  /** Ends a service that is still running and removes what it owns. */
  const dispose = (started: Launch): void => {
    launches.delete(started);
    if (started.child.exitCode === null && started.child.signalCode === null) started.child.kill("SIGKILL"); // its workers die with it (PR_SET_PDEATHSIG)
    rmSync(started.directory, { recursive: true, force: true });
    for (let index = 0; index < started.count; index++) rmSync(join(SHM_DIRECTORY, `areneon-ring-${started.runId}-${index}`), { force: true });
  };

  return {
    warm(): void {
      if (warmed !== undefined) return;
      try {
        warmed = launch(options.workers);
      } catch {
        warmed = undefined; // `play` starts its own and fails with the real message
      }
    },
    async *play(request: WaveRequest): AsyncGenerator<WaveEvent> {
      const shares = splitWaveRequest(request, Math.max(1, Math.min(options.workers, request.entries.length)));
      const early = warmed;
      warmed = undefined;
      if (early !== undefined && early.count !== shares.length) dispose(early); // a plan with fewer games than workers needs a service of its own size
      let service = early !== undefined && early.count === shares.length ? early : undefined;
      try {
        service ??= launch(shares.length);
        const { child, ended, unstarted } = service;
        const readers = shares.map((share, index) => {
          const toWorker = child.stdio[SERVICE_STDIO_BASE + 2 * index] as Writable;
          const fromWorker = child.stdio[SERVICE_STDIO_BASE + 2 * index + 1] as Readable;
          toWorker.end(`${JSON.stringify(share)}\n`);
          return readWorker(fromWorker, share);
        });
        const answers = await Promise.race([Promise.all(readers), unstarted]);
        const { code, signal } = await ended;
        if (signal !== null) throw new WaveHostError(`the inference service was stopped by signal ${signal}`);
        if (code !== 0) throw new WaveHostError(`the inference service exited with code ${String(code)}`);
        // Everything finished cleanly: only now does a line leave this host.
        for (const answer of answers) yield* answer.lines;
        yield mergedDone(answers.map((answer) => answer.done));
      } catch (error) {
        // The workers' stderr is the service's (they inherit it): what they said before they died is here, the driver's own words are not enough to find the cause.
        // A service that is dying has its last words still in the pipe: give it a moment to end before they are read.
        if (service !== undefined) await Promise.race([service.ended, new Promise((resolve) => setTimeout(resolve, SETTLE_MS))]);
        const tail = service?.tail() ?? "";
        if (error instanceof WaveHostError && tail !== "") throw new WaveHostError(`${error.message}; stderr of the service and its workers, last ${STDERR_TAIL} characters:\n${tail}`);
        throw error;
      } finally {
        if (service !== undefined) dispose(service);
      }
    },
    close(): Promise<void> {
      warmed = undefined;
      for (const started of [...launches]) dispose(started);
      return Promise.resolve();
    },
  };
}
