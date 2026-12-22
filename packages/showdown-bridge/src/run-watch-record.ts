// The RunWatchRecord (ADR-008): what the watchdog of a public training run knew
// at one moment, stored in the results bucket beside the generations, so that a
// stop and the hours used hold on the next machine too. The schema checks the
// shape; the rules the contract profile cannot say are checked here:
//   - the plateau results are of ascending generations, none after the last match;
//   - a stop names no more seconds than the record has.
// Reader messages are fixed words that quote no value.

import { ajvFor } from "@areneon/schema/ajv";
import runWatchRecordSchema from "@areneon/schema/contracts/v1/run-watch-record.schema.json" with { type: "json" };
import type { RunWatchRecord } from "@areneon/schema/types/v1/run-watch-record.ts";
import { type Json, jcs } from "./canonical-json.ts";

export type { RunWatchRecord };

export class RunWatchRecordError extends Error {
  override name = "RunWatchRecordError";
}

const validRecord = ajvFor("contract").compile(runWatchRecordSchema);

/** Read a RunWatchRecord: the schema, then the rules above. Returns a copy. */
export function readRunWatchRecord(value: unknown): RunWatchRecord {
  if (!validRecord(value)) throw new RunWatchRecordError(`invalid RunWatchRecord: ${JSON.stringify(validRecord.errors)}`);
  const record = structuredClone(value) as unknown as RunWatchRecord;
  const { done, results } = record.plateau;
  if (results.some(({ generation }, at) => generation > done || (at > 0 && generation <= (results[at - 1] as { generation: number }).generation))) {
    throw new RunWatchRecordError("the plateau results must be of ascending generations, none after the last match");
  }
  if (record.stop !== undefined && record.stop.used_seconds > record.used_seconds) throw new RunWatchRecordError("a stop cannot have used more seconds than the run");
  return record;
}

/** The bytes the record is stored as: its JCS form. */
export const runWatchRecordBytes = (record: RunWatchRecord): Uint8Array => new TextEncoder().encode(jcs(record as unknown as Json));
