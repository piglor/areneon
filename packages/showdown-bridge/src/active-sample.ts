// A contract sample re-read for the active regulation. The samples under `fixtures/contracts/` are frozen at the sample
// engine and its format (`SAMPLE_FORMAT`), so a test that runs one against the live engine must not play the frozen
// format: this returns a copy whose `format_id` is the active regulation's (`config/regulation/active.json`). A sample
// that carries a hash bound to the frozen format (a feature set, a dataset, a backend admission, a search config)
// has no active-format equivalent here, so it is refused by name and never passed through. Tests that check the samples
// themselves read them as they are and never call this (`active-sample.test.ts` scans for that).

import { ACTIVE_FORMAT } from "./active-regulation.ts";

export class ActiveSampleError extends Error {
  override name = "ActiveSampleError";
}

/** The sample fields that hold a hash of something bound to the sample's format. */
export const FORMAT_BOUND_KEYS: readonly string[] = ["admission_hash", "backend_commit", "dataset_hash", "feature_set_hash", "search_config_hash", "training_set_hash"];

function findBound(value: unknown, path: string): string | undefined {
  if (Array.isArray(value)) {
    for (const [i, item] of value.entries()) {
      const found = findBound(item, `${path}[${i}]`);
      if (found !== undefined) return found;
    }
  } else if (typeof value === "object" && value !== null) {
    for (const [key, item] of Object.entries(value)) {
      if (FORMAT_BOUND_KEYS.includes(key)) return `${path}/${key}`;
      const found = findBound(item, `${path}/${key}`);
      if (found !== undefined) return found;
    }
  }
  return undefined;
}

/** A deep copy of `sample` for the active format; refuses a sample with a format-bound hash or no `format_id`. */
export function activeFormatSample<T>(sample: T): T {
  if (typeof sample !== "object" || sample === null || typeof (sample as { format_id?: unknown }).format_id !== "string") {
    throw new ActiveSampleError("the sample has no format_id to rebind");
  }
  const bound = findBound(sample, "");
  if (bound !== undefined) throw new ActiveSampleError(`the sample holds ${bound}, a hash bound to its own format: there is no ${ACTIVE_FORMAT} equivalent`);
  return { ...structuredClone(sample), format_id: ACTIVE_FORMAT };
}
