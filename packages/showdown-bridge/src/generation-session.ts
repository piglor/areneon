// The request loop of `play-generation --session`: one process plays many generations of a run. The caller writes one JSON line per
// request on stdin and reads the generation's own lines and then `generation_end` on stdout.
//
// Requests (`generation-session/1`, closed: a missing, unknown or mistyped field is refused):
//   {"kind":"generation","generation":N,"preview":ID,"battle":ID,"policy_id":ID,"out":DIR}
//     plus, for a native generation, "native_state", "native_summary" and "routed_policy_id" (all three or none).
//   {"kind":"reload","generation":N,"preview":ID,"battle":ID}  between two generations: the run's host may load and check the pair of
//     generation N now. Nothing is answered: the next request has to be generation N with that pair, and it plays only once the check has passed.
//   {"kind":"end"}  ends the session: a generation still playing is abandoned (its `generation_end` has code 1) and the process closes.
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

/** Play the requests of `input` one after the other with `play` (which returns the generation's exit code); the process's exit code. `reload` starts a reload and returns at once. */
export async function runSession(options: { input: AsyncIterable<string>; print: (line: string) => void; play: (request: GenerationRequest) => Promise<number>; reload?: (request: ReloadRequest) => void; orphaned?: () => boolean; leave?: (code: number) => void }): Promise<number> {
  const { print, play, reload = () => { throw new SessionRequestError("this session has no host to reload"); }, orphaned = parentGone, leave = (code) => process.exit(code) } = options;
  const say = (value: Record<string, Json>): void => print(jcs(value));
  const lines = options.input[Symbol.asyncIterator]();
  recordStarted("play");
  say({ kind: "session", format: GENERATION_SESSION_FORMAT });
  let next = lines.next();
  for (;;) {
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
    if (message.kind === "reload") {
      next = lines.next();
      continue;
    }
    // The next line is read while this generation plays, so an `end` reaches it; any other line waits for its turn.
    next = lines.next();
    const playing = play(message.request).then((code) => ({ code }));
    const ended = next.then(async (read) => {
      if (read.done === true) await whenOrphaned(orphaned, playing);
      return read.done === true ? ORPHANED : isEnd(read.value) ? { code: undefined } : new Promise<never>(() => undefined);
    });
    const outcome = await Promise.race([playing, ended]);
    const { generation } = message.request;
    if (outcome === ORPHANED) {
      playing.catch(() => undefined);
      leave(ORPHANED.code); // now: the generation goes on writing while a session is closed, and what the session started ends with it
      return ORPHANED.code;
    }
    if (outcome.code === undefined) {
      playing.catch(() => undefined); // abandoned: the process ends with the session
      say({ kind: "generation_end", generation, code: 1 });
      return 0;
    }
    say({ kind: "generation_end", generation, code: outcome.code });
    if (outcome.code !== 0) return outcome.code;
  }
}
