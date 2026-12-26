// The RunWatchRecord (ADR-008): what the watchdog of a public training run knew
// at one moment, stored in the results bucket beside the generations, so that a
// stop and the hours used hold on the next machine too. The schema checks the
// shape; the rules the contract profile cannot say are checked here.
//
// For one record: the plateau results are of ascending generations, none after
// the last match; a stop names no more seconds than the record; number 0 names
// no record before it and every other one does.
//
// Which record holds is a question about the whole set (`readRunWatchRecords`):
// it is refused unless every record can be read, the numbers run from 0 without
// a gap, each names the hash of the one before, run, config and limits stay the
// same, nothing that only grows goes down, a stop leaves only by being accepted,
// and the set reaches the number an archived generation knew of. Anything less
// could let a stopped run go on. Reader messages are fixed words that quote no value.

import { ajvFor } from "@areneon/schema/ajv";
import runWatchRecordSchema from "@areneon/schema/contracts/v1/run-watch-record.schema.json" with { type: "json" };
import type { RunWatchRecord } from "@areneon/schema/types/v1/run-watch-record.ts";
import { type Json, jcs } from "./canonical-json.ts";
import { nodeSha256 } from "./player-channel.ts";

export type { RunWatchRecord };

export class RunWatchRecordError extends Error {
  override name = "RunWatchRecordError";
}

const validRecord = ajvFor("contract").compile(runWatchRecordSchema);

const fail = (message: string): never => {
  throw new RunWatchRecordError(message);
};

/** Read one RunWatchRecord: the schema, then the rules for one record. Returns a copy. */
export function readRunWatchRecord(value: unknown): RunWatchRecord {
  if (!validRecord(value)) throw new RunWatchRecordError(`invalid RunWatchRecord: ${JSON.stringify(validRecord.errors)}`);
  const record = structuredClone(value) as unknown as RunWatchRecord;
  const { done, results } = record.plateau;
  if (results.some(({ generation }, at) => generation > done || (at > 0 && generation <= (results[at - 1] as { generation: number }).generation))) {
    fail("the plateau results must be of ascending generations, none after the last match");
  }
  if (record.stop !== undefined && record.stop.used_seconds > record.used_seconds) fail("a stop cannot have used more seconds than the run");
  if (record.accepted_stop_sha256 !== undefined && (record.sequence === 0 || record.stops_accepted === 0)) fail("only a record that accepts a stop names its file");
  if ((record.sequence === 0) !== (record.previous_record_hash === undefined)) fail("record 0 names no record before it and every other record names one");
  return record;
}

/** The bytes the record is stored as: its JCS form. */
export const runWatchRecordBytes = (record: RunWatchRecord): Uint8Array => new TextEncoder().encode(jcs(record as unknown as Json));

/** The record's hash: SHA-256 of its JCS bytes. */
export const runWatchRecordHash = (record: RunWatchRecord): Promise<string> => nodeSha256(runWatchRecordBytes(record));

const same = (a: unknown, b: unknown): boolean => jcs(a as Json) === jcs(b as Json);

/** Refuse a record that cannot follow `last`. */
export function checkFollows(last: RunWatchRecord, next: RunWatchRecord, lastHash: string): void {
  if (next.previous_record_hash !== lastHash) fail("a watch record does not name the one before it");
  if (next.run_key !== last.run_key || next.run_config_hash !== last.run_config_hash || next.limits_hash !== last.limits_hash) fail("the watch records are not of one run under one limits file");
  if (next.used_seconds < last.used_seconds || next.judged_generation < last.judged_generation || next.stops_accepted < last.stops_accepted) fail("the seconds, the judged generation and the accepted stops never go down");
  const accepted = next.stops_accepted - last.stops_accepted;
  if (accepted > (last.stop === undefined ? 0 : 1)) fail("only a stop that is there can be accepted, once");
  if (accepted === 0 && next.accepted_stop_sha256 !== undefined) fail("only a record that accepts a stop names its file");
  const kept = last.stop !== undefined && next.stop !== undefined && same(next.stop, last.stop);
  if (last.stop !== undefined && accepted === 0 && !kept) fail("a stop leaves only when it has been accepted");
  if (accepted === 1 && kept) fail("an accepted stop is no longer in force");
}

/**
 * Read every watch record of a run, in the order of their numbers, and return the newest one: the only way to know which
 * one holds. `known` is the highest number an archived generation names (`newest_watch_sequence`). Null for no record,
 * when none is known of either.
 */
export async function readRunWatchRecords(values: readonly unknown[], known: number | null = null): Promise<RunWatchRecord | null> {
  let last: RunWatchRecord | null = null;
  for (const [sequence, value] of values.entries()) {
    const next = readRunWatchRecord(value);
    if (next.sequence !== sequence) fail("the watch records must be numbered from 0 without a gap");
    if (last !== null) checkFollows(last, next, await runWatchRecordHash(last));
    last = next;
  }
  if (known !== null && (last?.sequence ?? -1) < known) fail("a watch record that an archived generation knew of is missing");
  return last;
}
