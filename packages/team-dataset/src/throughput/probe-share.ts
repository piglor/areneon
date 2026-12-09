// What the M-B arm (`--arm mb`, #1539) leaves beside the harness record: how much of the policy's feature queries the native probe answered.
// The source is the one `native probe: {...}` line a native generation with the ledger router writes to stderr (`probeStatsLine`, the native generation runner);
// the arm's `arm.err` is read once the arm has ended and the counts are kept as `native-probe.json` (operational, like `loop-play.json`: the record
// contract and every hashed record are unchanged). The share is `native / distinct`, in ppm.
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { jcs, type Json } from "@areneon/showdown-bridge";

export const NATIVE_PROBE_FILE = "native-probe.json";
export const NATIVE_PROBE_FORMAT = "native-probe-share/1";
const PREFIX = "native probe: ";
const KEYS = ["queries", "distinct", "native", "ledger_routed", "abstained", "restarts"] as const;

const ROWS_KEYS = ["games", "episodes", "without_sidecar", "rows", "differences", "ms"] as const;

/** The probe-rows shadow's totals of the generation (M-B PD): native games sampled, their Episodes, those with no usable sidecar, rows compared, differing Episodes, and the time it took. */
export type RowsShadowCounts = Record<(typeof ROWS_KEYS)[number], number>;

const readRows = (value: unknown, fail: (what: string) => Error): RowsShadowCounts => {
  if (!isObject(value)) throw fail("the native probe line's rows_shadow is not an object");
  const found = {} as RowsShadowCounts;
  for (const key of ROWS_KEYS) {
    const count = value[key];
    if (typeof count !== "number" || !Number.isSafeInteger(count) || count < 0) throw fail(`the native probe line's rows_shadow has no integer ${key}`);
    found[key] = count;
  }
  return found;
};

export interface NativeProbeShare {
  format: typeof NATIVE_PROBE_FORMAT;
  /** Queries the policy asked, the distinct ones among them, how many the native probe answered, how many the ledger sent to the pinned probe, how many the native probe abstained on, and the probe process's restarts. */
  queries: number;
  distinct: number;
  native: number;
  ledger_routed: number;
  abstained: number;
  restarts: number;
  /** The probe-rows shadow's counts; absent from a line of a play before the shadow existed. */
  rows_shadow?: RowsShadowCounts;
}

const isObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);

/** The counts of the one `native probe:` line of an arm's stderr; throws (the run is void, the evidence is in `arm.err`) when there is not exactly one or its counts are not integers. */
export function parseNativeProbe(stderr: string): NativeProbeShare {
  const lines = stderr.split("\n").filter((line) => line.startsWith(PREFIX));
  if (lines.length !== 1) throw new Error(`the native play wrote ${lines.length} native probe lines instead of one: the run is void`);
  let counts: unknown;
  try {
    counts = JSON.parse((lines[0] as string).slice(PREFIX.length)) as unknown;
  } catch {
    throw new Error("the native probe line is not JSON: the run is void");
  }
  if (!isObject(counts)) throw new Error("the native probe line is not an object: the run is void");
  const found = {} as Record<(typeof KEYS)[number], number>;
  for (const key of KEYS) {
    const value = counts[key];
    if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0) throw new Error(`the native probe line has no integer ${key}: the run is void`);
    found[key] = value;
  }
  if (found.native > found.distinct) throw new Error("the native probe line answers more distinct queries than it counts: the run is void");
  const rows = counts.rows_shadow === undefined ? {} : { rows_shadow: readRows(counts.rows_shadow, (what) => new Error(`${what}: the run is void`)) };
  return { format: NATIVE_PROBE_FORMAT, ...found, ...rows };
}

/** The share of the distinct queries the native probe answered, in ppm; null when no query was asked. */
export const nativeShareOf = (share: NativeProbeShare): number | null => (share.distinct === 0 ? null : Math.floor((share.native * 1_000_000) / share.distinct));

export const writeNativeProbe = (dir: string, share: NativeProbeShare): void => writeFileSync(join(dir, NATIVE_PROBE_FILE), `${jcs(share as unknown as Json)}\n`);

/** The sidecar beside a record, or null when the record has none. Refuses a file of another shape. */
export function readNativeProbe(dir: string): NativeProbeShare | null {
  const path = join(dir, NATIVE_PROBE_FILE);
  if (!existsSync(path)) return null;
  const value = JSON.parse(readFileSync(path, "utf8")) as unknown;
  if (!isObject(value) || value.format !== NATIVE_PROBE_FORMAT || KEYS.some((key) => !Number.isSafeInteger(value[key]))) throw new Error(`${NATIVE_PROBE_FILE} is not a ${NATIVE_PROBE_FORMAT} file`);
  if (value.rows_shadow !== undefined) {
    try {
      readRows(value.rows_shadow, (what) => new Error(what));
    } catch {
      throw new Error(`${NATIVE_PROBE_FILE} is not a ${NATIVE_PROBE_FORMAT} file`);
    }
  }
  return value as unknown as NativeProbeShare;
}

/**
 * What is wrong with an M-B run's probe-rows shadow, as a rule sentence, or null when it ran and found nothing: a difference voids the run (a rows difference
 * already voids it through the second attempt, `collectLoop`; this names the cause), and a shadow that did not run (no game sampled, no row compared, or no counts on
 * the line) is no evidence that the native rows equal the pinned probe's. The arm has the candidate feature set on, so the shadow must have run.
 */
export function rowsShadowProblem(share: NativeProbeShare): string | null {
  const rows = share.rows_shadow;
  if (rows === undefined || rows.games === 0 || rows.rows === 0) return "the probe-rows shadow did not run (no game sampled or no row compared) with the candidate features on: the run is void";
  // The summary does not carry the gap-game count, so the rule is the plain one: more than half of the sampled Episodes with no usable sidecar means the sidecar writer is broken and the shadow compared too little to say anything.
  if (rows.without_sidecar * 2 > rows.episodes) return "the probe-rows shadow found no usable play-time sidecar for more than half of the sampled Episodes, so it compared too little: the run is void";
  if (rows.differences > 0) return "the probe-rows shadow saw a difference between the play-time rows and the pinned probe's: the run is void";
  return null;
}
