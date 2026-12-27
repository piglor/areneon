// The BackendEvent log reader (ADR-031 section 4; #1544 item 7): the same refusals as the Python reader, and the same bytes.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { type BackendEvent, BackendEventError, backendEventLogText, checkClearHeads, GENESIS, lineHash, logHead, readBackendEventLog, readBackendEvents, unclearedTaints } from "../src/backend-event.ts";

const H = "a".repeat(64);
// SHA-256 of the sample log's text; tests/contracts/test_backend_event.py pins the same digest.
const LOG_SHA256 = "8bfd6f3be95d73a28fb33f41d52e22d3905b97f2f9175e4c81819a6afe36af5e";

type Spec = Omit<BackendEvent, "schema_version" | "seq" | "prev" | "at" | "attempt"> & { attempt?: number };
function chain(...specs: Spec[]): BackendEvent[] {
  const out: BackendEvent[] = [];
  let prev = GENESIS;
  specs.forEach((spec, i) => {
    const event = { schema_version: 1, seq: i, prev, at: 1000 + i, attempt: 1, ...spec } as BackendEvent;
    out.push(event);
    prev = lineHash(event);
  });
  return out;
}
const sample = (): BackendEvent[] =>
  chain(
    { generation: 1, kind: "ledger", cause: "shadow_difference", admission_hash: H },
    { generation: 3, kind: "taint", cause: "shadow_difference", generations: [1, 2] },
    { generation: 4, kind: "mode", cause: "consecutive_differences", backend_mode: "showdown" },
    { generation: 5, kind: "clear", cause: "owner_decision", generations: [1] },
  );
/** The sample with one event changed and the chain linked again after it. */
function withChange(index: number, change: Record<string, unknown>): BackendEvent[] {
  const events = structuredClone(sample()) as unknown as Record<string, unknown>[];
  Object.assign(events[index] as object, change);
  let prev = lineHash(events[index] as unknown as BackendEvent);
  for (const later of events.slice(index + 1)) {
    later.prev = prev;
    prev = lineHash(later as unknown as BackendEvent);
  }
  return events as unknown as BackendEvent[];
}

describe("the backend event log", () => {
  it("reads a well-formed log, round-trips and has the Python bytes", () => {
    const events = sample();
    const text = backendEventLogText(events);
    expect(readBackendEventLog(text)).toEqual(events);
    expect(readBackendEventLog("")).toEqual([]);
    expect(createHash("sha256").update(text).digest("hex")).toBe(LOG_SHA256);
    expect(logHead(events)).toEqual({ seq: 3, hash: lineHash(events[3] as BackendEvent) });
    expect(logHead([])).toBeNull();
  });
  it("lists the uncleared taints", () => {
    expect([...unclearedTaints(sample())]).toEqual([2]);
    expect([...unclearedTaints(sample().slice(0, 2))]).toEqual([1, 2]);
  });
  it.each([
    ["seq", () => [{ ...sample()[0], seq: 1 } as BackendEvent], "seq must count"],
    ["genesis prev", () => [{ ...sample()[0], prev: H } as BackendEvent], "prev must be"],
    ["chain", () => withChange(1, { prev: H }), "prev must be"],
    ["time", () => withChange(1, { at: 5 }), "time must not go back"],
    ["generation order", () => withChange(1, { generation: 0, generations: [0] }), "generation and attempt"],
    ["ledger cause", () => withChange(0, { cause: "owner_decision" }), "does not take that cause"],
    ["taint cause", () => withChange(1, { cause: "reference_limit" }), "does not take that cause"],
    ["mode to native on a showdown cause", () => withChange(2, { backend_mode: "native" }), "switches to showdown"],
    ["unsorted generations", () => withChange(1, { generations: [2, 1] }), "sorted and unique"],
    ["repeated generations", () => withChange(1, { generations: [1, 1] }), "sorted and unique"],
    ["taint of a later generation", () => withChange(1, { generations: [1, 3] }), "earlier generations only"],
    ["clear of a later generation", () => withChange(3, { generations: [7] }), "earlier generations only"],
    ["clear of an untainted one", () => withChange(3, { generations: [3] }), "tainted"],
    ["wrong field on a ledger", () => withChange(0, { generations: [1] }), "carries admission_hash"],
    ["wrong field on a taint", () => withChange(1, { admission_hash: H }), "carries generations"],
    ["wrong field on a mode", () => withChange(2, { generations: [1] }), "carries backend_mode"],
    ["attempt 0", () => withChange(3, { attempt: 0 }), "invalid BackendEvent"],
    ["unknown kind", () => withChange(0, { kind: "other" }), "invalid BackendEvent"],
    ["extra field", () => withChange(0, { note: "x" }), "invalid BackendEvent"],
  ])("refuses %s", (_name, make, message) => {
    expect(() => readBackendEvents(make())).toThrow(BackendEventError);
    expect(() => readBackendEvents(make())).toThrow(message);
  });
  it("takes arm_single_difference on a mode event to Showdown only (E31.1)", () => {
    expect(readBackendEvents(withChange(2, { cause: "arm_single_difference" }))).toHaveLength(4);
    expect(() => readBackendEvents(withChange(2, { cause: "arm_single_difference", backend_mode: "native" }))).toThrow("switches to showdown");
    expect(() => readBackendEvents(withChange(0, { cause: "arm_single_difference" }))).toThrow("does not take that cause");
    expect(() => readBackendEvents(withChange(1, { cause: "arm_single_difference" }))).toThrow("does not take that cause");
  });
  it("takes host_failure on a mode event to Showdown only (the native host crashed)", () => {
    expect(readBackendEvents(withChange(2, { cause: "host_failure" }))).toHaveLength(4);
    expect(() => readBackendEvents(withChange(2, { cause: "host_failure", backend_mode: "native" }))).toThrow("switches to showdown");
    expect(() => readBackendEvents(withChange(0, { cause: "host_failure" }))).toThrow("does not take that cause");
  });

  it("takes canary_failure on a mode event to Showdown only (ADR-031 section 3: a privacy canary failure stops native play)", () => {
    expect(readBackendEvents(withChange(2, { cause: "canary_failure" }))).toHaveLength(4);
    expect(() => readBackendEvents(withChange(2, { cause: "canary_failure", backend_mode: "native" }))).toThrow("switches to showdown");
    expect(() => readBackendEvents(withChange(0, { cause: "canary_failure" }))).toThrow("does not take that cause");
    expect(() => readBackendEvents(withChange(1, { cause: "canary_failure" }))).toThrow("does not take that cause");
  });
  it("allows a mode switch by the owner to native", () => {
    expect(readBackendEvents(withChange(2, { cause: "owner_decision", backend_mode: "native" }))).toHaveLength(4);
  });
  it("holds the check with the run's own model to its causes and ways back, as the Python reader does", () => {
    const { cases } = JSON.parse(readFileSync(new URL("../../../fixtures/native-loop/backend-check-log-cases.json", import.meta.url), "utf8")) as { cases: { case: string; refused: string; events: Spec[] }[] };
    for (const { case: name, refused, events } of cases) {
      const log = chain(...events);
      if (refused === "") expect(readBackendEvents(log), name).toEqual(log);
      else expect(() => readBackendEvents(log), name).toThrow(refused);
    }
  });
  it("refuses a second clear of one generation", () => {
    const events = chain(
      { generation: 3, kind: "taint", cause: "shadow_difference", generations: [1] },
      { generation: 4, kind: "clear", cause: "owner_decision", generations: [1] },
      { generation: 5, kind: "clear", cause: "owner_decision", generations: [1] },
    );
    expect(() => readBackendEvents(events)).toThrow("tainted");
  });
  it.each([
    ["{}", "ends with a newline"],
    ["nope\n", "not JSON"],
    ["[]\n", "an object"],
    ['{"seq": 0}\n', "invalid BackendEvent"],
  ])("refuses the text %j", (text, message) => {
    expect(() => readBackendEventLog(text)).toThrow(message);
  });
  it("refuses a non-canonical line", () => {
    const spaced = backendEventLogText(sample().slice(0, 1)).replace('":', '": ');
    expect(() => readBackendEventLog(spaced)).toThrow("not canonical");
  });
  it("needs the head of every clear journaled, and no head that disagrees", () => {
    const events = sample();
    const head = logHead(events) as { seq: number; hash: string };
    checkClearHeads(events, [head]);
    checkClearHeads(events.slice(0, 3), []);
    expect(() => checkClearHeads(events, [])).toThrow("needs its chain head journaled");
    expect(() => checkClearHeads(events.slice(0, 2), [head])).toThrow("rollback or fork");
    expect(() => checkClearHeads(events, [{ seq: 3, hash: H }])).toThrow("rollback or fork");
  });
});
