// The request loop of `play-generation --session`: one process plays many generations of a run. The caller writes one JSON line per
// request on stdin and reads the generation's own lines and then `generation_end` on stdout.
//
// Requests (`generation-session/1`, closed: a missing, unknown or mistyped field is refused):
//   {"kind":"generation","generation":N,"preview":ID,"battle":ID,"policy_id":ID,"out":DIR}
//     plus, for a native generation, "native_state", "native_summary" and "routed_policy_id" (all three or none).
//   {"kind":"reload","generation":N,"preview":ID,"battle":ID}  between two generations: the run's host may load and check the pair of
//     generation N now. Nothing is answered: the next request has to be generation N with that pair, and it plays only once the check has passed.
//   {"kind":"end"}  ends the session: a generation still playing is abandoned (its `generation_end` has code 1) and the process closes.
// With `--next-round-early` a generation that is asked for while another one plays begins when the last game of that one is written, beside its checks.
// Its lines and its `generation_end` follow those of the one before. Without the flag it waits for the end of that one.
// Output: first `{"kind":"session","format":"generation-session/1"}`, then for each generation the lines the one-shot command prints and
// `{"kind":"generation_end","generation":N,"code":C}`. A generation that ends with a code other than 0 ends the session with that code
// (the caller starts a new process); a refused request ends it with code 2. The end of stdin ends the session once the generation
// in play is done, unless it ended because the process that started the session died: nobody will commit that generation, and a new driver
// may already be playing it again into the same directory, so it is abandoned at once and the session ends with code 1.

import type { GenerationRequest } from "./generation-cli.ts";
import { type Json, jcs } from "./canonical-json.ts";
import { recordStarted } from "./phase-log.ts";

/** The version of the request and output lines. */
export const GENERATION_SESSION_FORMAT = "generation-session/1";

/** Thrown for a request line that is not valid `generation-session/1`. */
export class SessionRequestError extends Error {
  override name = "SessionRequestError";
}

/** The generation the host is to be ready for, and its checkpoints. */
export type ReloadRequest = Pick<GenerationRequest, "generation" | "preview" | "battle">;

export type SessionMessage = { kind: "generation"; request: GenerationRequest } | { kind: "reload"; request: ReloadRequest } | { kind: "end" };

const RELOAD = ["generation", "preview", "battle"] as const;
const REQUIRED = [...RELOAD, "policy_id", "out"] as const;
const NATIVE = ["native_state", "native_summary", "routed_policy_id"] as const;

function text(value: unknown, name: string): string {
  if (typeof value !== "string" || value === "") throw new SessionRequestError(`${name} must be a non-empty string`);
  return value;
}

/** Read one request line; refuses anything the format does not name. */
export function parseSessionLine(line: string): SessionMessage {
  let value: unknown;
  try {
    value = JSON.parse(line);
  } catch {
    throw new SessionRequestError("a request is one JSON object per line");
  }
  if (typeof value !== "object" || value === null || Array.isArray(value)) throw new SessionRequestError("a request is one JSON object per line");
  const fields = value as Record<string, unknown>;
  if (fields.kind === "end") {
    const extra = Object.keys(fields).filter((name) => name !== "kind");
    if (extra.length > 0) throw new SessionRequestError(`an end request has no field ${extra[0]}`);
    return { kind: "end" };
  }
  const { kind } = fields;
  if (kind !== "generation" && kind !== "reload") throw new SessionRequestError("kind must be generation, reload or end");
  const allowed: readonly string[] = ["kind", ...(kind === "reload" ? RELOAD : [...REQUIRED, ...NATIVE])];
  const unknown = Object.keys(fields).find((name) => !allowed.includes(name));
  if (unknown !== undefined) throw new SessionRequestError(`a ${kind} request has no field ${unknown}`);
  const generation = fields.generation;
  if (typeof generation !== "number" || !Number.isInteger(generation) || generation < 1) throw new SessionRequestError("generation must be a positive integer");
  const pair = { generation, preview: text(fields.preview, "preview"), battle: text(fields.battle, "battle") };
  if (kind === "reload") return { kind, request: pair };
  const native = NATIVE.filter((name) => fields[name] !== undefined);
  if (native.length !== 0 && native.length !== NATIVE.length) throw new SessionRequestError("native_state, native_summary and routed_policy_id come together or not at all");
  return {
    kind: "generation",
    request: {
      ...pair,
      policy_id: text(fields.policy_id, "policy_id"),
      out: text(fields.out, "out"),
      ...(native.length === 0 ? {} : { native_state: text(fields.native_state, "native_state"), native_summary: text(fields.native_summary, "native_summary"), routed_policy_id: text(fields.routed_policy_id, "routed_policy_id") }),
    },
  };
}

function isEnd(line: string): boolean {
  try {
    return parseSessionLine(line).kind === "end";
  } catch {
    return false;
  }
}

/** The generation a line asks for; undefined for any other line, which waits for its turn. */
function generationOf(line: string): GenerationRequest | undefined {
  try {
    const message = parseSessionLine(line);
    return message.kind === "generation" ? message.request : undefined;
  } catch {
    return undefined;
  }
}

const ORPHANED = { code: 1 };
/** How often an input that has ended is held against the parent process, in ms. */
const ORPHAN_POLL_MS = 100;

/** Whether the process that started this one is gone (it was handed to another parent since this module was loaded). */
const STARTED_BY = process.ppid;
const parentGone = (): boolean => process.ppid !== STARTED_BY;

/** Settles once `orphaned` says so; stops looking when `over` settles. */
async function whenOrphaned(orphaned: () => boolean, over: Promise<unknown>): Promise<void> {
  let watching = true;
  const stop = (): void => void (watching = false);
  over.then(stop, stop);
  while (watching) {
    if (orphaned()) return;
    await new Promise((resolve) => setTimeout(resolve, ORPHAN_POLL_MS));
  }
  await new Promise(() => undefined);
}

/** What a generation tells its session while it plays. */
export interface SessionRound {
  /** Takes the generation's own lines. Those of a generation that began beside another one are kept until that one has ended, so the lines of two never mix. */
  print: (line: string) => void;
  /** The last game of the generation is written: with `early`, the next one may begin. */
  written: () => void;
}

interface Playing {
  generation: number;
  ended: Promise<{ code: number }>;
  written: Promise<void>;
  /** Hands on the lines kept so far, and from now on each as it comes. */
  lead: () => void;
}

/**
 * Play the requests of `input` with `play` (which returns the generation's exit code), one after the other; the process's exit code. `reload` starts a reload and returns at once.
 * With `early` a generation that is asked for while another one plays begins as soon as the games of that one are written. Two are in play at most, and they end, for the
 * caller, in the order in which they were asked for: one that fails is heard of when the one before it has ended.
 */
export async function runSession(options: { input: AsyncIterable<string>; print: (line: string) => void; play: (request: GenerationRequest, round: SessionRound) => Promise<number>; early?: boolean; reload?: (request: ReloadRequest) => void; orphaned?: () => boolean; leave?: (code: number) => void }): Promise<number> {
  const { print, play, early = false, reload = () => { throw new SessionRequestError("this session has no host to reload"); }, orphaned = parentGone, leave = (code) => process.exit(code) } = options;
  const say = (value: Record<string, Json>): void => print(jcs(value));
  const begin = (request: GenerationRequest): Playing => {
    let kept: string[] | undefined = [];
    const { promise: games, resolve } = Promise.withResolvers<undefined>();
    const ended = play(request, { print: (line) => (kept === undefined ? print(line) : void kept.push(line)), written: () => resolve(undefined) }).then((code) => ({ code }));
    ended.catch(() => undefined); // it is heard of when it is this generation's turn, or never, when it is abandoned
    return {
      generation: request.generation,
      ended,
      written: games,
      lead: () => {
        const lines = kept ?? [];
        kept = undefined;
        for (const line of lines) print(line);
      },
    };
  };
  const lines = options.input[Symbol.asyncIterator]();
  recordStarted("play");
  say({ kind: "session", format: GENERATION_SESSION_FORMAT });
  let next = lines.next();
  /** With `early`: the generation asked for while another one plays, before and after it has begun. */
  let waiting: GenerationRequest | undefined;
  let beside: Playing | undefined;
  for (;;) {
    let round = beside;
    beside = undefined;
    if (round === undefined && waiting !== undefined) {
      const request = waiting;
      waiting = undefined;
      round = begin(request);
    }
    if (round === undefined) {
      const got = await next;
      if (got.done === true) return 0;
      let message: SessionMessage;
      try {
        message = parseSessionLine(got.value);
        if (message.kind === "reload") reload(message.request);
      } catch (error) {
        console.error(`play-generation: ${(error as Error).message}`);
        return 2;
      }
      if (message.kind === "end") return 0;
      // The next line is read while this generation plays, so an `end` reaches it; any other line waits for its turn.
      next = lines.next();
      if (message.kind === "reload") continue;
      round = begin(message.request);
    }
    const leading = round;
    leading.lead();
    let over = false;
    const interrupted = async (): Promise<typeof ORPHANED | { code: undefined }> => {
      for (;;) {
        const read = await next;
        if (read.done === true) {
          await whenOrphaned(orphaned, leading.ended);
          return ORPHANED;
        }
        if (isEnd(read.value)) return { code: undefined };
        const request = early && !over && waiting === undefined && beside === undefined ? generationOf(read.value) : undefined;
        if (request === undefined) return new Promise<never>(() => undefined);
        waiting = request;
        void leading.written.then(() => {
          if (over || waiting !== request) return;
          waiting = undefined;
          beside = begin(request);
        });
        next = lines.next();
      }
    };
    const outcome = await Promise.race([leading.ended, interrupted()]);
    over = true;
    const { generation } = leading;
    if (outcome === ORPHANED) {
      leave(ORPHANED.code); // now: the generation goes on writing while a session is closed, and what the session started ends with it
      return ORPHANED.code;
    }
    if (outcome.code === undefined) {
      say({ kind: "generation_end", generation, code: 1 }); // abandoned: the process ends with the session
      return 0;
    }
    say({ kind: "generation_end", generation, code: outcome.code });
    if (outcome.code !== 0) return outcome.code;
  }
}
