// The run-lifetime wave host of the ADR-034 path: one inference service (`areneon_ml.native_play.service --control`) and its Rust workers (session mode) for a whole
// run, where `native-wave-ring.ts` starts a service for each attempt. The service and the rings are made once. Between two generations (nothing in play) the host sends
// `reload` on the service's control channel (`service-control/1`) and waits for `reloaded` with its gate passed; the wave host of the generation then deals each worker
// its share as one more request line on the pipe the worker already has, and reads its lines up to its `done`. The records are those a service started for the generation
// writes.
//
// Fail closed. A refused or failed reload, a reply that is not the one asked for, a service or worker that dies or speaks unasked, a second use of the channel while
// something is pending: each ends the run with a `RunHostError` carrying a code and a rule; the service and its workers are ended and what they made removed, and every
// later call throws the same error. A worker that speaks or ends between waves ends the run at once. A plan with fewer games than the run has workers is played by as many workers as it has games. A wave hands on each record as its worker writes it and says `done` only when every worker has finished: a wave that fails has handed on records, throws, and never says `done`, so its caller discards them. A caller that stops reading early waits until the workers have finished, so the next wave finds them idle. What waits to be read is at most the wave's games. The control channel is written only when no
// wave is in play and no reload is waiting; a wave in play when the run is closed is ended by a signal, not a `stop`.
//
// The parent-death signal of the service follows the thread that spawned it: this host spawns from the thread that calls it, the process's main thread.
import { type ChildProcess, spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";
import type { Readable, Writable } from "node:stream";
import { startPhase } from "@areneon/showdown-bridge";
import type { RecordReader } from "./held-record.ts";
import { parseWaveEvent, type WaveEvent, type WaveHost, WaveHostError, type WaveRequest } from "./native-wave-host.ts";
import { mergedDone, RUN_ID, SERVICE_STDIO_BASE, STDERR_TAIL } from "./native-wave-ring.ts";
import { splitWaveRequest } from "./native-wave-request.ts";

export type RunHostCode = "start" | "reload_refused" | "service_failed" | "service_died" | "worker_died" | "protocol" | "busy" | "closed";

export class RunHostError extends WaveHostError {
  override name = "RunHostError";
  readonly code: RunHostCode;
  constructor(code: RunHostCode, message: string) {
    super(message);
    this.code = code;
  }
}

export interface RunRingHostOptions {
  /** The service program and its fixed arguments (`-m areneon_ml.native_play.service --worker-bin ... --dex ...`); the host adds the run's own. */
  command: string;
  args?: readonly string[];
  /** Workers for the whole run, at least 1. */
  workers: number;
  /** The run directory the checkpoints are served from (`--run-dir`). */
  run_dir: string;
  env?: NodeJS.ProcessEnv;
  cwd?: string;
  onStderr?: (line: string) => void;
  /** Test seam: the run id of the rings (lowercase hex, at most 32 characters). */
  run_id?: () => string;
  /** How long a service gets to end after it was told to, before it is killed. Default 8000. */
  stop_grace_ms?: number;
  /** The longest, in milliseconds, the host waits for the rest of a finished service's stderr before it words an error (default 5000). It ends as soon as stderr closes. A test sets it, so that what it proves does not depend on timing. */
  stderr_drain_ms?: number;
}

/** The digests of the weights the service reloaded, per role. */
export interface ServedDigests {
  preview: string;
  battle: string;
}

export interface RunRingHost {
  /** Starts the service early (before the first generation is known to be ready), for the first generation's pair; a failure is left to `begin`. */
  warm(first: { preview: string; battle: string }): void;
  /** Between generations: reloads the service to the pair and returns the digests it now serves. */
  begin(next: { generation: number; preview: string; battle: string }): Promise<ServedDigests>;
  /** Throws the run's failure when the service has ended or failed, also with nothing in play. */
  check(): void;
  /** The wave host of the run: every `play` is one wave on the run's workers; its `close` ends nothing. */
  readonly wave: WaveHost;
  /** Whether the service was lost while it played: that attempt failed and said so, and the run goes on without the service. */
  readonly lost_in_play: boolean;
  /** Ends the service and its workers and removes what they made; safe to call again. */
  close(): Promise<void>;
}

const DIGEST = /^[0-9a-f]{64}$/;
const isObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);

/** Feeds the lines of a stream to `push` as text, and `null` at its end. */
const asText = (input: Readable, push: (line: string | null) => void): void => {
  const reader = createInterface({ input });
  reader.on("line", push);
  reader.on("close", () => push(null));
};

/** Feeds the lines of a stream to `push` as bytes, and `null` at its end. Each line lies in shared memory of its own, so a thread can be handed it without a copy. */
export const asBytes = (input: Readable, push: (line: Uint8Array | null) => void): void => {
  let parts: Buffer[] = [];
  let ended = false;
  const line = (): Uint8Array => {
    const whole = new Uint8Array(new SharedArrayBuffer(parts.reduce((sum, part) => sum + part.length, 0)));
    let at = 0;
    for (const part of parts) {
      whole.set(part, at);
      at += part.length;
    }
    parts = [];
    return whole;
  };
  input.on("data", (chunk: Buffer) => {
    let from = 0;
    for (let to = chunk.indexOf(NEWLINE); to >= 0; to = chunk.indexOf(NEWLINE, from)) {
      parts.push(chunk.subarray(from, to));
      push(line());
      from = to + 1;
    }
    if (from < chunk.length) parts.push(chunk.subarray(from));
  });
  const end = (): void => {
    if (ended) return;
    ended = true;
    if (parts.length > 0) push(line()); // a last line that was cut off: whoever reads it says what is wrong with it
    push(null);
  };
  input.on("end", end);
  input.on("close", end);
  input.on("error", end);
};
const NEWLINE = 0x0a;

/** The lines of a stream, one at a time; the end of the stream is `null`, for ever after. */
class Lines<Line> {
  #queue: Line[] = [];
  #waiting: ((line: Line | null) => void) | undefined;
  #ended = false;
  /** Called with a line nobody is waiting for, and with the end of the stream when nobody is waiting. */
  onUnasked: ((line: Line | null) => void) | undefined;
  constructor(input: Readable, cut: (input: Readable, push: (line: Line | null) => void) => void) {
    cut(input, (line) => this.#push(line));
  }
  #push(line: Line | null): void {
    if (line === null) this.#ended = true;
    if (this.#waiting !== undefined) {
      const waiting = this.#waiting;
      this.#waiting = undefined;
      waiting(line);
    } else if (line !== null) {
      this.#queue.push(line);
      this.onUnasked?.(line);
    } else this.onUnasked?.(null);
  }
  get ended(): boolean {
    return this.#ended && this.#queue.length === 0;
  }
  get buffered(): number {
    return this.#queue.length;
  }
  next(): Promise<Line | null> {
    const line = this.#queue.shift();
    if (line !== undefined) return Promise.resolve(line);
    if (this.#ended) return Promise.resolve(null);
    return new Promise((resolve) => {
      this.#waiting = resolve;
    });
  }
}

interface Live {
  runId: string;
  directory: string;
  child: ChildProcess;
  ended: Promise<void>;
  isEnded: () => boolean;
  control: Lines<string>;
  workers: Lines<Uint8Array>[];
  tail: () => string;
  settled: () => Promise<void>;
}

/** The longest the host waits, once the service has exited or its control channel has ended, for the rest of what the service wrote to stderr:
 * long enough for a Python process with a loaded model to shut down and write its traceback. The wait ends as soon as stderr closes, so only a stderr that something still holds open costs all of it. */
const STDERR_DRAIN = 5000;
/** The longest the host waits, once a worker has ended between waves, to see whether its service ends as well. A service that lives on closes nothing, so this one is short. */
const SERVICE_END = 200;
/** Wait for `done`, but no longer than `ms`. */
const within = async (ms: number, done: Promise<unknown>): Promise<void> => {
  let timer: NodeJS.Timeout | undefined;
  await Promise.race([done, new Promise((resolve) => (timer = setTimeout(resolve, ms)))]);
  clearTimeout(timer); // a timer left behind would keep the process alive after a normal stop
};
const drain = (options: RunRingHostOptions): number => options.stderr_drain_ms ?? STDERR_DRAIN;

export function runRingHost(options: RunRingHostOptions): RunRingHost {
  if (!Number.isSafeInteger(options.workers) || options.workers < 1) throw new WaveHostError("the ring wave host needs at least one worker");
  const grace = options.stop_grace_ms ?? 8000;
  let live: Live | undefined;
  let broken: RunHostError | undefined;
  let lostInPlay = false;
  let reloads = 0;
  let waves = 0;
  let closed = false;
  let playing = false;
  let reloading = false;
  let stopping = false;
  let failWave: ((error: RunHostError) => void) | undefined;
  // What waits on a failure of the run: each call that races its work against it adds itself here and leaves when it is done. A promise that never settles and
  // is raced again and again keeps every race (and what the race resolved to) alive for the life of the process, so nothing here is shared across calls.
  const watchers = new Set<(error: RunHostError) => void>();
  /** `work`, or the run's failure when that comes first. Every caller checks `usable()` just before and registers in the same turn, so no failure falls between. */
  const unlessFailed = <T>(work: Promise<T>): Promise<T> => {
    let watcher: (error: RunHostError) => void = () => undefined;
    const failure = new Promise<never>((_resolve, reject) => {
      watcher = reject;
    });
    failure.catch(() => undefined);
    watchers.add(watcher);
    // As a race against a promise of the run: whichever of the two is settled first wins. Only this call holds `failure`, and it leaves `watchers` when the call is over.
    return Promise.race([work, failure]).finally(() => watchers.delete(watcher));
  };

  const remove = (done: Live): void => {
    rmSync(done.directory, { recursive: true, force: true });
  };
  /** Ends the service (a signal it handles, then a kill) and removes what it made. */
  const dispose = async (): Promise<void> => {
    const done = live;
    live = undefined;
    if (done === undefined) return;
    stopping = true;
    if (!done.isEnded()) {
      done.child.kill("SIGTERM");
      await Promise.race([done.ended, new Promise((resolve) => setTimeout(resolve, grace))]);
      if (!done.isEnded()) done.child.kill("SIGKILL");
    }
    await Promise.race([done.ended, new Promise((resolve) => setTimeout(resolve, 1000))]);
    for (const stream of done.child.stdio) stream?.destroy(); // a worker that outlived its service sees the end of its input
    remove(done);
  };
  /** The run is over with this error: it is kept, the service is ended, and a wave in play hears of it. */
  const fail = (error: RunHostError): RunHostError => {
    if (broken === undefined && !closed) {
      broken = error;
      lostInPlay ||= playing; // a wave that asked while the service's last words were awaited has said so already
      for (const watcher of [...watchers]) watcher(error);
      failWave?.(error);
      void dispose();
    }
    return broken ?? error;
  };
  const withTail = (message: string): string => {
    const tail = live?.tail() ?? "";
    return tail === "" ? message : `${message}; stderr of the service and its workers, last ${STDERR_TAIL} characters:\n${tail}`;
  };

  const launch = (first: { preview: string; battle: string }): Live => {
    const runId = (options.run_id ?? ((): string => randomBytes(8).toString("hex")))();
    if (!RUN_ID.test(runId)) throw new RunHostError("start", "the ring run id is lowercase hex of at most 32 characters");
    const directory = mkdtempSync(join(tmpdir(), "areneon-ring-"));
    const count = options.workers;
    const stdio: ("pipe")[] = ["pipe", "pipe", "pipe", ...Array.from({ length: count }, () => ["pipe", "pipe"] as const).flat()];
    let child: ChildProcess;
    try {
      child = spawn(options.command, [...(options.args ?? []), "--run-id", runId, "--workers", String(count), "--environment-dir", directory, "--stdio-base", String(SERVICE_STDIO_BASE), "--control", "--parent-pid", String(process.pid), "--run-dir", options.run_dir, "--preview", first.preview, "--battle", first.battle], { stdio, ...(options.env === undefined ? {} : { env: options.env }), ...(options.cwd === undefined ? {} : { cwd: options.cwd }) });
    } catch (error) {
      rmSync(directory, { recursive: true, force: true });
      throw error;
    }
    let tail = "";
    let exited = false;
    const ended = new Promise<void>((resolve) =>
      child.once("exit", () => {
        exited = true;
        resolve();
      }),
    );
    // Its last words, the traceback, can be written after its exit or its control channel is seen to end: they are waited for (for a moment at most) before an error is worded.
    const stderrRead = new Promise<void>((resolve) => {
      child.stderr?.once("close", () => resolve());
    });
    const settled = (): Promise<void> => within(drain(options), Promise.all([ended, stderrRead]));
    child.once("error", () => {
      exited = true;
      fail(new RunHostError("start", "the inference service could not be started"));
    });
    createInterface({ input: child.stderr as Readable }).on("line", (line) => {
      tail = `${tail}${line}\n`.slice(-STDERR_TAIL);
      options.onStderr?.(line);
    });
    (child.stdin as Writable).on("error", () => undefined);
    const control = new Lines(child.stdout as Readable, asText);
    const workers = Array.from({ length: count }, (_, index) => new Lines(child.stdio[SERVICE_STDIO_BASE + 2 * index + 1] as Readable, asBytes));
    for (let index = 0; index < count; index++) (child.stdio[SERVICE_STDIO_BASE + 2 * index] as Writable).on("error", () => undefined);
    // A worker that speaks or ends while nothing was asked of it ends the run now. While a wave plays, its lines and its end are read by that wave.
    for (const lines of workers) {
      lines.onUnasked = (line) => {
        if (playing || stopping || closed) return;
        if (line !== null) {
          fail(new RunHostError("protocol", withTail("a worker spoke before it was asked")));
          return;
        }
        // Workers end with their service: give the service a moment to be seen ending, so the error names the cause.
        void within(SERVICE_END, ended).then(() => (exited ? settled() : undefined)).then(() => {
          fail(exited ? new RunHostError("service_died", withTail("the inference service ended while the run was going")) : new RunHostError("worker_died", withTail("a worker ended while nothing was asked of it")));
        });
      };
    }
    const started: Live = { runId, directory, child, ended, isEnded: () => exited, control, workers, tail: () => tail, settled };
    live = started;
    // A line nobody asked for is the service saying it failed (or nonsense); the end of the stream is the service gone.
    control.onUnasked = (line) => {
      if (stopping || closed) return;
      if (line === null) {
        void settled().then(() => fail(new RunHostError("service_died", withTail("the inference service ended"))));
        return;
      }
      let rule = "an unasked line";
      try {
        const said = JSON.parse(line) as unknown;
        if (isObject(said) && said.kind === "failed" && typeof said.rule === "string") rule = said.rule;
      } catch {
        // not JSON: the rule above
      }
      fail(new RunHostError("service_failed", withTail(`the inference service failed: ${rule}`)));
    };
    // A wave in play hears of it at once; otherwise the run waits (for a moment at most) for the rest of the service's stderr, and `usable` refuses calls meanwhile.
    void ended.then(() => (playing ? undefined : settled())).then(() => {
      if (!stopping && !closed) fail(new RunHostError("service_died", withTail("the inference service ended while the run was going")));
    });
    return started;
  };

  const usable = (): void => {
    if (broken !== undefined) throw broken;
    if (closed) throw new RunHostError("closed", "the run's ring host is closed");
    if (live?.isEnded() === true) throw new RunHostError("service_died", withTail("the inference service ended while the run was going"));
  };

  const reloadReply = async (done: Live, generation: number): Promise<ServedDigests> => {
    const line = await unlessFailed(done.control.next());
    if (line === null) {
      await done.settled();
      throw new RunHostError("service_died", withTail("the inference service ended before it answered the reload"));
    }
    let reply: unknown;
    try {
      reply = JSON.parse(line);
    } catch {
      throw new RunHostError("protocol", "the inference service's reply is not JSON");
    }
    if (!isObject(reply)) throw new RunHostError("protocol", "the inference service's reply is not an object");
    if (reply.kind === "refused" || reply.kind === "failed") throw new RunHostError("reload_refused", withTail(`the inference service refused the reload: ${typeof reply.rule === "string" ? reply.rule : "no rule given"}`));
    const served = reply.served;
    if (reply.kind !== "reloaded" || reply.generation !== generation || reply.passed !== true || (reply.gate !== "full" && reply.gate !== "probe") || !isObject(served) || !DIGEST.test(String(served.preview)) || !DIGEST.test(String(served.battle))) throw new RunHostError("protocol", "the inference service's reply is not a passed reload of the generation asked for");
    return { preview: served.preview as string, battle: served.battle as string };
  };

  const wave: WaveHost = {
    async *play(request: WaveRequest, read?: RecordReader): AsyncGenerator<WaveEvent> {
      try {
        usable();
      } catch (error) {
        lostInPlay = true; // it went between its reload and this wave: the attempt that asked for it fails
        throw error;
      }
      const running = live;
      if (running === undefined || reloading || playing) throw new RunHostError("busy", "a wave is played on the run's workers only after a reload and one at a time");
      const arrived: WaveEvent[] = [];
      let settled = false;
      let leaving = false;
      let leave: () => void = () => undefined;
      const left = new Promise<void>((resolve) => {
        leave = resolve;
      });
      // The reader of the lines is lost, which is no fault of the service or its workers: the wave is heard to its end, and then fails with this.
      let lost: { error: unknown } | undefined;
      let wake: () => void = () => undefined;
      const take = (event: WaveEvent): void => {
        if (leaving) return;
        arrived.push(event);
        wake();
      };
      const reader: ShareReader | undefined =
        read === undefined
          ? undefined
          : {
              left,
              async read(line) {
                if (leaving || lost !== undefined) return;
                try {
                  take({ kind: "read", record: await read(line) });
                } catch (error) {
                  if (error instanceof WaveHostError) throw error;
                  lost ??= { error };
                }
              },
            };
      const dones = (async () => {
        playing = true;
        try {
          // A plan with fewer games than the run has workers is dealt to the first ones, a game each; the others are asked nothing and wait for the next wave.
          const shares = splitWaveRequest(request, Math.max(1, Math.min(options.workers, request.entries.length)));
          for (const lines of running.workers) {
            if (lines.buffered > 0) throw new RunHostError("protocol", "a worker spoke before it was asked");
            if (lines.ended) throw new RunHostError("worker_died", withTail("a worker ended between two generations"));
          }
          const aborted = new Promise<never>((_resolve, reject) => {
            failWave = reject;
          });
          aborted.catch(() => undefined);
          // `wave` lasts until the slowest worker is done, `wave_first_worker` until the fastest one is: between them the finished workers wait.
          const ended = startPhase("play", "wave");
          const firstEnded = startPhase("play", "wave_first_worker");
          const readers = shares.map(async (share, index) => {
            (running.child.stdio[SERVICE_STDIO_BASE + 2 * index] as Writable).write(`${JSON.stringify(share)}\n`);
            const answer = await readShare(running.workers[index] as Lines<Uint8Array>, share, take, reader);
            firstEnded();
            return answer;
          });
          try {
            return await Promise.race([unlessFailed(Promise.all(readers)), aborted]);
          } finally {
            // Also when the wave fails: a phase left open would count what comes after it as covered.
            firstEnded();
            ended();
          }
        } catch (error) {
          const typed = error instanceof RunHostError ? error : new RunHostError("protocol", (error as Error).message);
          // A worker's stderr is the service's: what it said before dying is in the tail, once the service has had a moment to end.
          await Promise.race([running.ended, new Promise((resolve) => setTimeout(resolve, 300))]);
          throw fail(typed.code === "worker_died" || typed.code === "protocol" ? new RunHostError(typed.code, withTail(typed.message)) : typed);
        } finally {
          playing = false;
          failWave = undefined;
          settled = true;
          wake();
        }
      })();
      dones.catch(() => undefined); // it is awaited below, when the wave has settled
      try {
        for (;;) {
          if (settled) await dones; // a failed wave hands on nothing more
          const event = arrived.shift();
          if (event !== undefined) yield event;
          else if (settled) break;
          else {
            await new Promise<void>((resolve) => {
              wake = resolve;
            });
          }
        }
        if (lost !== undefined) throw lost.error;
        waves++;
        yield mergedDone(await dones);
      } finally {
        leaving = true;
        leave();
        arrived.length = 0;
        await dones.catch(() => undefined);
      }
    },
    environment: () => (live === undefined || broken !== undefined || live.isEnded() ? undefined : JSON.parse(readFileSync(join(live.directory, "inference-env.json"), "utf8"))),
    // Its workers do not answer the reload, and one that cannot run is gone long before a second one.
    started: () => waves > 0 || reloads > 1,
    close: () => Promise.resolve(), // the run's host ends with the run
  };

  return {
    wave,
    get lost_in_play() {
      return lostInPlay;
    },
    warm(first): void {
      if (live !== undefined || broken !== undefined || closed) return;
      try {
        launch(first);
      } catch {
        live = undefined; // `begin` starts its own and fails with the real message
      }
    },
    async begin(next): Promise<ServedDigests> {
      usable();
      if (playing || reloading) throw new RunHostError("busy", "a reload is sent only between generations, with nothing in play or waiting");
      reloading = true;
      try {
        let service = live;
        if (service === undefined) {
          try {
            service = launch(next);
          } catch (error) {
            throw error instanceof RunHostError ? error : new RunHostError("start", "the inference service could not be started");
          }
        }
        for (const lines of service.workers) if (lines.ended) throw new RunHostError("worker_died", withTail("a worker ended between two generations"));
        (service.child.stdin as Writable).write(`${JSON.stringify({ kind: "reload", generation: next.generation, preview: next.preview, battle: next.battle })}\n`);
        const served = await reloadReply(service, next.generation);
        reloads++;
        return served;
      } catch (error) {
        if (closed) throw new RunHostError("closed", "the run's ring host was closed during the reload");
        throw fail(error instanceof RunHostError ? error : new RunHostError("protocol", (error as Error).message));
      } finally {
        reloading = false;
      }
    },
    check: usable,
    async close(): Promise<void> {
      if (closed) return;
      closed = true;
      const done = live;
      if (done !== undefined && !playing && !reloading && !done.isEnded()) {
        stopping = true;
        (done.child.stdin as Writable).end(`${JSON.stringify({ kind: "stop" })}\n`);
        await Promise.race([done.ended, new Promise((resolve) => setTimeout(resolve, grace))]);
      }
      stopping = true;
      failWave?.(new RunHostError("closed", "the run's ring host was closed during a wave"));
      await dispose();
    },
  };
}

/** Reads the record lines of a share elsewhere. */
interface ShareReader {
  /** Hands the record on, or rejects with the rule the line breaks. */
  read(line: Uint8Array): Promise<void>;
  /** Settles when nobody takes the wave's events any more. */
  left: Promise<void>;
}

/** How a record's line begins, as the workers write it (sorted keys). Another line is read here, whatever it is. */
const RECORD_LINE = Buffer.from('{"kind":"record",');
const isRecordLine = (line: Uint8Array): boolean => RECORD_LINE.equals(line.subarray(0, RECORD_LINE.length));

/** Reads one worker's answer for its share: each line before `done` goes to `take` as it comes, the `done` line is returned once every line read elsewhere is heard of. */
async function readShare(lines: Lines<Uint8Array>, share: WaveRequest, take: (event: WaveEvent) => void, reader?: ShareReader): Promise<Extract<WaveEvent, { kind: "done" }>> {
  const reading: Promise<void>[] = [];
  let refused: { error: unknown } | undefined;
  const readElsewhere = ({ read }: ShareReader, line: Uint8Array): void => {
    reading.push(
      read(line).catch((error: unknown) => {
        refused ??= { error };
      }),
    );
  };
  const noneRefused = (): void => {
    if (refused !== undefined) throw new RunHostError("protocol", (refused.error as Error).message);
  };
  for (;;) {
    const line = await lines.next();
    noneRefused();
    if (line === null) throw new RunHostError("worker_died", "a worker's answer ended without its done line");
    if (reader !== undefined && isRecordLine(line)) {
      readElsewhere(reader, line);
      continue;
    }
    let value: unknown;
    try {
      value = JSON.parse(Buffer.from(line.buffer, line.byteOffset, line.byteLength).toString("utf8"));
    } catch {
      throw new RunHostError("protocol", "a wave host line is not JSON");
    }
    let event: WaveEvent;
    try {
      event = parseWaveEvent(value);
    } catch (error) {
      throw new RunHostError("protocol", (error as Error).message);
    }
    if (event.kind === "done") {
      // Who has left gives its threads back: a line that waits for one is then never read.
      if (reader !== undefined) await Promise.race([Promise.all(reading), reader.left]);
      noneRefused();
      if (event.games !== share.entries.length) throw new RunHostError("protocol", "a worker's game count is not its share of the plan");
      return event;
    }
    if (event.kind === "record" && reader !== undefined) readElsewhere(reader, line);
    else take(event);
  }
}
