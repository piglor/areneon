// The backend event log (ADR-031 section 4; `BackendEvent`): a hash chain of JCS lines, one per change of the native backend's
// standing in a run. The Python reader (`areneon_contracts.backend_event`) refuses the same logs; the loop driver, the one
// writer, is Python. This module reads and checks; it never writes a run's files.
import { ajvFor } from "@areneon/schema/ajv";
import schema from "@areneon/schema/contracts/v1/backend-event.schema.json" with { type: "json" };
import type { BackendEvent } from "@areneon/schema/types/v1/backend-event.ts";
import { type Json, jcs } from "./canonical.ts";
import { sha256Jcs } from "./hash.ts";

export type { BackendEvent };

/** The `prev` of the first line. */
export const GENESIS = "0".repeat(64);

export class BackendEventError extends Error {
  override name = "BackendEventError";
}

const CAUSES: Record<BackendEvent["kind"], readonly string[]> = {
  ledger: ["shadow_difference", "reference_limit", "check_difference"],
  taint: ["shadow_difference", "check_difference"],
  clear: ["owner_decision"],
  mode: ["consecutive_differences", "owner_decision", "operator_off", "arm_single_difference", "canary_failure", "host_failure", "check_overdue", "check_difference"],
  check: ["declared", "dropped", "recorded"],
};
const FIELD = { ledger: "admission_hash", taint: "generations", clear: "generations", mode: "backend_mode", check: "state_hash" } as const;
const OPTIONAL = ["admission_hash", "generations", "backend_mode", "state_hash"] as const;

/** SHA-256 of one event's JCS bytes: the `prev` of the next line and the chain head after it. */
export const lineHash = (event: BackendEvent): string => sha256Jcs(event as unknown as Json);

const validate = ajvFor("contract").compile(schema);
const fail = (message: string): never => {
  throw new BackendEventError(message);
};

function checkEvent(event: BackendEvent): void {
  if (!CAUSES[event.kind].includes(event.cause)) fail(`a ${event.kind} event does not take that cause`);
  for (const field of OPTIONAL) if ((field in event) !== (field === FIELD[event.kind])) fail(`a ${event.kind} event carries ${FIELD[event.kind]} and no other kind's field`);
  if (event.kind === "taint" || event.kind === "clear") {
    const gens = event.generations as number[];
    if (!gens.every((g, i) => i === 0 || (gens[i - 1] as number) < g)) fail("generations must be sorted and unique");
    if (gens.some((g) => g >= event.generation)) fail(`a ${event.kind} names earlier generations only`);
  }
  if (event.journal !== undefined && event.cause !== "owner_decision") fail("only an owner_decision names a journal");
  if (event.kind === "mode" && event.cause !== "owner_decision" && event.backend_mode !== "showdown") fail("that cause switches to showdown");
}

/** Read parsed events (and, when given, the lines they came from): the schema, the chain and the order rules. */
export function readBackendEvents(events: readonly unknown[], lines?: readonly string[]): BackendEvent[] {
  const out: BackendEvent[] = [];
  const tainted = new Set<number>();
  const checks = new Set<string>();
  let prev = GENESIS;
  events.forEach((value, i) => {
    if (!validate(value)) return fail(`invalid BackendEvent: ${JSON.stringify(validate.errors)}`);
    const event = value as unknown as BackendEvent;
    if (lines !== undefined && jcs(event as unknown as Json) !== lines[i]) fail("an event line is not canonical (RFC 8785)");
    if (event.seq !== i) fail("seq must count from 0, one per line");
    if (event.prev !== prev) fail("prev must be the hash of the previous line (zeros for the first)");
    const last = out[out.length - 1];
    if (last !== undefined) {
      if (event.at < last.at) fail("time must not go back");
      if (event.generation < last.generation || (event.generation === last.generation && event.attempt < last.attempt)) fail("generation and attempt must not go back");
    }
    checkEvent(event);
    if (event.kind === "mode" && event.backend_mode === "native") {
      if (checks.has("check_difference")) fail("a run whose model check found a difference does not go back to native");
      if (checks.has("check_overdue") && event.journal === undefined) fail("the way back to native after an overdue check names the journal of the owner's decision");
    }
    checks.add(event.cause);
    if (event.kind === "taint") for (const g of event.generations as number[]) tainted.add(g);
    if (event.kind === "clear") {
      const gens = event.generations as number[];
      if (!gens.every((g) => tainted.has(g))) fail("a clear names only generations that are tainted");
      for (const g of gens) tainted.delete(g);
    }
    prev = lineHash(event);
    out.push(event);
  });
  return out;
}

/** Read the log's text: one canonical JSON line per event, each ending with a newline (the empty text is an empty log). */
export function readBackendEventLog(text: string): BackendEvent[] {
  if (text === "") return [];
  if (!text.endsWith("\n")) fail("the event log ends with a newline");
  const lines = text.slice(0, -1).split("\n");
  const events = lines.map((line) => {
    let value: unknown;
    try {
      value = JSON.parse(line);
    } catch {
      return fail("an event line is not JSON");
    }
    if (value === null || typeof value !== "object" || Array.isArray(value)) fail("an event line is an object");
    return value;
  });
  return readBackendEvents(events, lines);
}

/** The log text of events: their canonical lines, each with a newline. */
export const backendEventLogText = (events: readonly BackendEvent[]): string => events.map((e) => `${jcs(e as unknown as Json)}\n`).join("");

/** The chain head: the last event's position and line hash (null for an empty log). */
export function logHead(events: readonly BackendEvent[]): { seq: number; hash: string } | null {
  const last = events[events.length - 1];
  return last === undefined ? null : { seq: last.seq, hash: lineHash(last) };
}

/** The generations tainted and not cleared (adoption refuses a lineage that holds one). */
export function unclearedTaints(events: readonly BackendEvent[]): ReadonlySet<number> {
  const tainted = new Set<number>();
  for (const event of events) {
    if (event.kind === "taint") for (const g of event.generations as number[]) tainted.add(g);
    if (event.kind === "clear") for (const g of event.generations as number[]) tainted.delete(g);
  }
  return tainted;
}

/** Every `clear` needs its chain head journaled outside the run, and no journaled head may disagree with the log. */
export function checkClearHeads(events: readonly BackendEvent[], heads: readonly { seq: number; hash: string }[]): void {
  const journaled = new Map(heads.map((h) => [h.seq, h.hash]));
  for (const [seq, hash] of journaled) {
    const event = events[seq];
    if (event === undefined || lineHash(event) !== hash) fail("a journaled head does not match the log (rollback or fork)");
  }
  for (const event of events) if (event.kind === "clear" && !journaled.has(event.seq)) fail("a clear needs its chain head journaled");
}
