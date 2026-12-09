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

export interface NativeProbeShare {
  format: typeof NATIVE_PROBE_FORMAT;
  /** Queries the policy asked, the distinct ones among them, how many the native probe answered, how many the ledger sent to the pinned probe, how many the native probe abstained on, and the probe process's restarts. */
  queries: number;
  distinct: number;
  native: number;
  ledger_routed: number;
  abstained: number;
  restarts: number;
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
  return { format: NATIVE_PROBE_FORMAT, ...found };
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
  return value as unknown as NativeProbeShare;
}
