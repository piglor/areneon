// How long a helper of a native run (a sheet thread, an audit digest process) may take over one piece of work, and how much heap a sheet thread may use. One that
// takes longer hangs: it is ended and fails the generation with its own typed error, instead of holding the run until the limit of the whole generation.
//
// The limits are not a judgement of speed. The reviewed record `config/native/helper-limits.v1.json` holds, for each kind of work, the longest healthy one that was
// measured and a wide factor; a limit is their product. A change is a new file.
//
// The heap limit is the engine's own (`resourceLimits`): it counts objects, not buffers, and it normally ends the thread alone. A thread that fills its heap faster
// than the engine can end it takes the play process with it, as it would without a limit, only sooner; the generation fails either way.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

export class HelperLimitsError extends Error {
  override name = "HelperLimitsError";
}

export const HELPER_LIMITS_FILE = fileURLToPath(new URL("../../../config/native/helper-limits.v1.json", import.meta.url));

/** The kinds of work, as the record names them. */
const KINDS = ["audit_answer_ms", "audit_start_ms", "sheet_heap_mib", "sheet_start_ms", "sheet_task_ms"] as const;
/** For each kind the most that is allowed: milliseconds, or MiB of a thread's heap. */
export type HelperLimits = Record<(typeof KINDS)[number], number>;

const isObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
const isCount = (value: unknown): value is number => Number.isSafeInteger(value) && (value as number) >= 1;
/** A limit is at least this many times the longest healthy piece of work. */
const LEAST_FACTOR = 5;

/** Reads the reviewed record; one of another shape is refused. */
export function loadHelperLimits(path: string = HELPER_LIMITS_FILE): HelperLimits {
  let record: unknown;
  try {
    record = JSON.parse(readFileSync(path, "utf8"));
  } catch {
    throw new HelperLimitsError("the record of the helper limits cannot be read");
  }
  if (!isObject(record) || Object.keys(record).sort().join() !== "format,limits,source" || record.format !== "native-helper-limits/1" || typeof record.source !== "string" || !isObject(record.limits) || Object.keys(record.limits).sort().join() !== KINDS.join()) {
    throw new HelperLimitsError(`the helper limits are not a closed native-helper-limits/1 record of ${KINDS.join(", ")}`);
  }
  const { limits } = record;
  return Object.fromEntries(
    KINDS.map((kind) => {
      const seen = limits[kind];
      if (!isObject(seen) || Object.keys(seen).sort().join() !== "factor,most_measured" || !isCount(seen.most_measured) || !isCount(seen.factor) || seen.factor < LEAST_FACTOR) {
        throw new HelperLimitsError(`the helper limit ${kind} is a whole most_measured of at least 1 and a whole factor of at least ${LEAST_FACTOR}`);
      }
      return [kind, seen.most_measured * seen.factor];
    }),
  ) as HelperLimits;
}

/** How an error names the limit that was passed. */
export const limitName = (kind: keyof HelperLimits, limit: number): string => `the limit ${kind} = ${limit} of config/native/helper-limits.v1.json`;

const TICKS = 20;

/**
 * Calls `late` when `limit_ms` have passed, unless the returned function was called before. The time is counted in ticks of this thread's own event loop: while the
 * thread is busy or its process is stopped it reads no answer, so that time is not held against the helper. The clock keeps no process alive.
 */
export function watchLimit(limit_ms: number, late: () => void): () => void {
  let ticks = 0;
  const timer = setInterval(() => {
    if (++ticks < TICKS) return;
    clearInterval(timer);
    late();
  }, limit_ms / TICKS);
  timer.unref();
  return () => clearInterval(timer);
}
