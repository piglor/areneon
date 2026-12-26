// The tensor audit's digest port of the wave path (ADR-032 section 5.4): the writers recompute each audited decision's whole-query digest (ADR-033 section 5.4)
// from the written Episode and hold it to the `tensor_sha256` the loop recorded. The encoder is the Python reference, so the port is a child process
// (`python -m areneon_ml.loop.digest_service`, named by ARENEON_AUDIT_COMMAND): one JSON line per query on its stdin, one answer line on its stdout, in order.
//
// Player perspective only: what the port sends is the seat's own channel up to the request, its own team and the candidates of that request, built here
// field by field. Nothing else of the observation (its identity, manifest, decision context) and nothing of the opponent's team, the seed or the other
// seat's channel is ever put on the wire, whatever the observation object carries. A child that cannot start, exits, hangs (`native-helper-limits.ts`: it is killed), says something unreadable or refuses a
// query is an `AuditPortError` naming the rule that broke, never a message of the child's stderr.
import { type ChildProcess, spawn } from "node:child_process";
import { createInterface } from "node:readline";
import { type AuditExtras, decodeRequestShared, enumerateCandidates, type Observation, withTakenSlots } from "@areneon/showdown-bridge";
import { type HelperLimits, limitName, loadHelperLimits, watchLimit } from "./native-helper-limits.ts";

export class AuditPortError extends Error {
  override name = "AuditPortError";
}

/** The recomputation of an audited decision's tensor digest, and the end of the process behind it. */
export interface DigestPort {
  digest(observation: Observation, extras?: AuditExtras): Promise<string>;
  close(): Promise<void>;
}

/** The audit of a wave run: every decision (full: the first generations) or the decisions of every `stride`-th game of the plan (sampled, the steady state). */
export type AuditSetting = { mode: "full" } | { mode: "sampled"; stride: number };

/**
 * The audit setting from ARENEON_NATIVE_AUDIT: `full` (the default) or `sampled:<stride>`. The wave path is always audited (ADR-032 section 5.4: full in the
 * first clean generations, sampled after), so `off` is not a setting here.
 */
export function auditModeOf(env: NodeJS.ProcessEnv = process.env): AuditSetting {
  const text = env.ARENEON_NATIVE_AUDIT;
  if (text === undefined || text === "" || text === "full") return { mode: "full" };
  const stride = /^sampled:(\d+)$/.exec(text)?.[1];
  if (stride === undefined || Number(stride) < 1) throw new AuditPortError("a native-wave run is audited, full or sampled: ARENEON_NATIVE_AUDIT is full or sampled:<stride>, a stride of at least 1");
  return { mode: "sampled", stride: Number(stride) };
}

export interface AuditQuery extends Omit<AuditExtras, "waiting_switches"> {
  observation: { kind: Observation["kind"]; player: Observation["player"]; log: string[]; team: { team: unknown[] } };
  candidates: { choice: string; pending: boolean }[];
}

const REQUEST = "|request|";

/**
 * The seat's own view of a decision, as the audit encodes it: its channel, its team, the candidates of the request its channel ends in and what else the encoder reads:
 * the opponent sheet block recomputed from the same view (never an oracle's: the type has no such kind) and the feature rows the decision was played with.
 */
export function auditQuery(observation: Observation, { opponent_sheet, candidate_features, waiting_switches }: AuditExtras = {}): AuditQuery {
  const last = observation.log[observation.log.length - 1] as string;
  if (!last.startsWith(REQUEST)) throw new AuditPortError("the audit observation's channel does not end in a request");
  let candidates: AuditQuery["candidates"];
  try {
    candidates = enumerateCandidates(withTakenSlots(decodeRequestShared(last.slice(REQUEST.length)), waiting_switches)).candidates.map(({ choice, pending }) => ({ choice, pending }));
  } catch {
    throw new AuditPortError("the candidates of the audit observation's request cannot be enumerated");
  }
  return { observation: { kind: observation.kind, player: observation.player, log: [...observation.log], team: { team: [...observation.team.team] } }, candidates, ...(opponent_sheet === undefined ? {} : { opponent_sheet }), ...(candidate_features === undefined ? {} : { candidate_features }) };
}

export interface ProcessDigestPortOptions {
  command: string;
  args?: readonly string[];
  env?: NodeJS.ProcessEnv;
  cwd?: string;
  /** What the process may take to say ready and to answer (default the reviewed record). */
  limits?: Pick<HelperLimits, "audit_start_ms" | "audit_answer_ms">;
}

interface Session {
  child: ChildProcess;
  /** Settles when the child has exited (or could not start). */
  ended: Promise<string>;
  /** The next line; a child that takes longer than the limit of this `kind` is killed. */
  next(kind: "audit_start_ms" | "audit_answer_ms"): Promise<string>;
}

const ignore = (): void => undefined;

/** The digest port over a child process, started at the first query and kept for the generation; `close` ends it. */
export function processDigestPort(options: ProcessDigestPortOptions): DigestPort {
  const limits = options.limits ?? loadHelperLimits();
  let session: Session | undefined;
  let counter = 0;
  let queue: Promise<unknown> = Promise.resolve();

  /** Kill the child and wait for it to be gone. */
  const stop = async (): Promise<void> => {
    const old = session;
    session = undefined;
    if (old === undefined) return;
    if (old.child.exitCode === null && old.child.signalCode === null) old.child.kill("SIGKILL");
    await old.ended;
  };

  const start = async (): Promise<Session> => {
    const child = spawn(options.command, [...(options.args ?? [])], { stdio: ["pipe", "pipe", "ignore"], ...(options.env === undefined ? {} : { env: options.env }), ...(options.cwd === undefined ? {} : { cwd: options.cwd }) });
    const ended = new Promise<string>((resolve) => {
      child.once("error", () => resolve("the audit digest process could not be started"));
      child.once("close", (code, signal) => resolve(signal !== null ? `the audit digest process was stopped by signal ${signal}` : `the audit digest process exited with code ${String(code)}`));
    });
    child.stdin.on("error", ignore); // a child that exits before reading: its exit says why
    const lines = createInterface({ input: child.stdout })[Symbol.asyncIterator]();
    const opened: Session = {
      child,
      ended,
      async next(kind) {
        let late: string | undefined;
        const stopClock = watchLimit(limits[kind], () => {
          late = `the audit digest process hangs: it passed ${limitName(kind, limits[kind])}`;
          child.kill("SIGKILL"); // which ends its lines
        });
        try {
          const { done, value } = await lines.next();
          if (done === true) {
            const why = await ended;
            throw new AuditPortError(late ?? why);
          }
          return value as string;
        } finally {
          stopClock();
        }
      },
    };
    session = opened;
    const ready = await opened.next("audit_start_ms");
    let said: { kind?: unknown } | null;
    try {
      said = JSON.parse(ready) as { kind?: unknown } | null;
    } catch {
      said = null;
    }
    if (said?.kind !== "ready") throw new AuditPortError("the audit digest process did not say ready");
    return opened;
  };

  const ask = async (observation: Observation, extras?: AuditExtras): Promise<string> => {
    const query = auditQuery(observation, extras);
    const open = session ?? (await start());
    const id = ++counter;
    open.child.stdin?.write(`${JSON.stringify({ id, query })}\n`);
    const line = await open.next("audit_answer_ms");
    let reply: { id?: unknown; digest?: unknown; error?: unknown };
    try {
      reply = JSON.parse(line) as typeof reply;
    } catch {
      throw new AuditPortError("a line of the audit digest process is not JSON");
    }
    if (reply === null || typeof reply !== "object" || reply.id !== id) throw new AuditPortError("the audit digest process answers another request than the one asked");
    // The child's own words are not repeated: the rule is that it refused (its reason is in its code, never a value of the query).
    if (reply.error !== undefined) throw new AuditPortError("the audit digest process refused the query");
    if (typeof reply.digest !== "string" || !/^[0-9a-f]{64}$/.test(reply.digest)) throw new AuditPortError("the audit digest process answered with neither a digest nor a rule");
    return reply.digest;
  };

  return {
    digest(observation, extras) {
      const answered = queue.then(() => ask(observation, extras));
      // A failure ends the session (the attempt it voids starts a fresh one) and does not poison the queue for the caller that reads it.
      queue = answered.catch(() => stop());
      return answered;
    },
    async close() {
      await queue;
      await stop();
    },
  };
}

/**
 * One digest port over `size` of them, so as many writers are served at once. The decisions of an Episode arrive one after the other over one growing channel, and a
 * process keeps the channels it has reduced: a decision goes to the port that had the one before it, and a new Episode to a port nobody waits for. Which port answers
 * changes the time only: each gives the digest of the query alone.
 */
export function digestPorts(size: number, make: () => DigestPort): DigestPort {
  if (!Number.isInteger(size) || size < 1) throw new AuditPortError("the number of audit digest processes is a whole number of at least 1");
  const ports = Array.from({ length: size }, () => ({ port: make(), waiting: 0, last: undefined as Observation | undefined }));
  type Held = (typeof ports)[number];
  const follows = ({ last }: Held, { player, log }: Observation): boolean => last !== undefined && last.player === player && last.log.length < log.length && last.log.at(-1) === log[last.log.length - 1];
  return {
    async digest(observation, opponent_sheet) {
      const free = [...ports].sort((a, b) => a.waiting - b.waiting)[0] as Held;
      const chosen = ports.find((held) => follows(held, observation)) ?? free;
      chosen.last = observation;
      chosen.waiting++;
      try {
        return await chosen.port.digest(observation, opponent_sheet);
      } finally {
        chosen.waiting--;
      }
    },
    async close() {
      await Promise.all(ports.map(({ port }) => port.close()));
    },
  };
}

/** The digest port of the composition root, over `processes` of them: ARENEON_AUDIT_COMMAND is a JSON list, the program and its arguments. */
export function defaultAuditPort(processes = 1): DigestPort {
  const text = process.env.ARENEON_AUDIT_COMMAND;
  if (text === undefined || text === "") throw new AuditPortError("ARENEON_AUDIT_COMMAND names the audit digest program and is not set");
  let list: unknown;
  try {
    list = JSON.parse(text);
  } catch {
    list = null;
  }
  if (!Array.isArray(list) || list.length === 0 || !list.every((item) => typeof item === "string")) throw new AuditPortError("ARENEON_AUDIT_COMMAND is a JSON list of strings: the program, then its arguments");
  const [command, ...args] = list as [string, ...string[]];
  return digestPorts(processes, () => processDigestPort({ command, args }));
}
