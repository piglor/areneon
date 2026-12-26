// The RunWatchRecord's share of the sample corpus (ADR-008 section 2): made-up numbers and hashes of a repeated digit.

type Cases = Record<string, unknown>;

/* eslint-disable @typescript-eslint/no-explicit-any */
type Rec = Record<string, any>;

export function runWatchRecordSamples(): { valid: Cases; invalid: Cases; readerInvalid: Cases } {
  const going: Rec = {
    schema_version: 1,
    data_class: "synthetic",
    run_key: "tiny-run",
    run_config_hash: "a".repeat(64),
    sequence: 0,
    limits_hash: "b".repeat(64),
    used_seconds: 900,
    judged_generation: 0,
    calibrated: false,
    metrics_missed: 0,
    plateau: { done: 0, missed: 0, results: [] },
    stops_accepted: 0,
  };
  const stopped: Rec = {
    ...going,
    sequence: 7,
    previous_record_hash: "c".repeat(64),
    used_seconds: 90_000,
    judged_generation: 52,
    calibrated: true,
    plateau: { done: 50, missed: 0, results: [{ generation: 25, score_ppm: 515_000 }, { generation: 50, score_ppm: 498_000 }] },
    stop: { cause: "plateau", generation: 50, committed_generations: 52, used_seconds: 89_990 },
  };
  const change = (edit: (copy: Rec) => void): Rec => {
    const copy = structuredClone(stopped);
    edit(copy);
    return copy;
  };
  const { stop: _stop, ...goesOn } = stopped;
  const accepted: Rec = { ...goesOn, stops_accepted: 1, accepted_stop_sha256: "d".repeat(64) };
  const valid: Cases = { "run-watch-record/going-on": going, "run-watch-record/stopped": stopped, "run-watch-record/accepted-with-a-check": accepted };
  const invalid: Cases = {
    "run-watch-record/extra-field": change((copy) => (copy.pid = 1)),
    "run-watch-record/next-version": change((copy) => (copy.schema_version = 2)),
    "run-watch-record/not-synthetic": change((copy) => (copy.data_class = "public")),
    "run-watch-record/no-limits-hash": change((copy) => delete copy.limits_hash),
    "run-watch-record/fractional-seconds": change((copy) => (copy.used_seconds = 1.5)),
    "run-watch-record/negative-sequence": change((copy) => (copy.sequence = -1)),
    "run-watch-record/score-above-one": change((copy) => (copy.plateau.results[0].score_ppm = 1_000_001)),
    "run-watch-record/stop-with-words": change((copy) => (copy.stop.cause = "it was too slow")),
    "run-watch-record/accepted-unsaid": change((copy) => delete copy.stops_accepted),
    "run-watch-record/accepted-file-unhashed": { ...accepted, accepted_stop_sha256: "accepted-stop-1.json" },
    "run-watch-record/stop-null": change((copy) => (copy.stop = null)),
  };
  const readerInvalid: Cases = {
    "run-watch-record/results-unordered": change((copy) => copy.plateau.results.reverse()),
    "run-watch-record/result-twice": change((copy) => (copy.plateau.results[0].generation = 50)),
    "run-watch-record/result-after-the-last-match": change((copy) => (copy.plateau.done = 25)),
    "run-watch-record/first-with-previous": { ...going, previous_record_hash: "c".repeat(64) },
    "run-watch-record/later-without-previous": change((copy) => delete copy.previous_record_hash),
    "run-watch-record/file-of-no-accepted-stop": { ...accepted, stops_accepted: 0 },
    "run-watch-record/stop-after-the-record": change((copy) => (copy.stop.used_seconds = 90_001)),
  };
  return { valid, invalid, readerInvalid };
}

/** A set of records as stored, how far an archived generation knew of them, and the words it is refused with (null: read). */
export interface WatchRecordSet {
  readonly records: readonly unknown[];
  readonly known: number | null;
  readonly refused: string | null;
}

/** Sets of records, one refused for each way a stop or the hours could be forgotten. `hash` is the hash of a record. */
export async function runWatchRecordSets(hash: (record: Rec) => Promise<string>): Promise<Record<string, WatchRecordSet>> {
  const { valid } = runWatchRecordSamples();
  const first = valid["run-watch-record/going-on"] as Rec;
  const stop = (valid["run-watch-record/stopped"] as Rec).stop as Rec;
  /** The first record, then one more for each change to the record before. */
  const chain = async (...changes: Rec[]): Promise<Rec[]> => {
    const records = [first];
    for (const change of changes) {
      const last = records.at(-1) as Rec;
      const next: Rec = { ...last, sequence: last.sequence + 1, used_seconds: last.used_seconds + 100_000, previous_record_hash: await hash(last), ...change };
      if (next.stop === null) delete next.stop;
      records.push(next);
    }
    return records;
  };
  const whole = await chain({ judged_generation: 52 }, { stop }, { stop: null, stops_accepted: 1 });
  const set = (records: readonly unknown[], refused: string | null, known: number | null = null): WatchRecordSet => ({ records, known, refused });
  const NOT_ONE = "the watch records are not of one run under one limits file";
  const DOWN = "the seconds, the judged generation and the accepted stops never go down";
  return {
    "none": set([], null),
    "goes-on-after-an-accepted-stop": set(whole, null, 3),
    "stopped": set(whole.slice(0, 3), null, 1),
    "newest-torn": set([...whole.slice(0, 2), '{"calibrated":tr'], "invalid RunWatchRecord"),
    "older-torn": set([whole[0], null, whole[2]], "invalid RunWatchRecord"),
    "gap": set([whole[0], whole[2]], "the watch records must be numbered from 0 without a gap"),
    "without-the-first": set(whole.slice(1), "the watch records must be numbered from 0 without a gap"),
    "listing-ends-early": set(whole.slice(0, 2), "a watch record that an archived generation knew of is missing", 2),
    "none-but-known-of": set([], "a watch record that an archived generation knew of is missing", 0),
    "not-the-one-before": set([...whole.slice(0, 2), { ...whole[2], previous_record_hash: "d".repeat(64) }], "a watch record does not name the one before it"),
    "another-run": set(await chain({ run_key: "another-run" }), NOT_ONE),
    "another-config": set(await chain({ run_config_hash: "e".repeat(64) }), NOT_ONE),
    "other-limits": set(await chain({ limits_hash: "e".repeat(64) }), NOT_ONE),
    "fewer-seconds": set(await chain({ used_seconds: first.used_seconds - 1 }), DOWN),
    "judged-less": set(await chain({ judged_generation: 5 }, { judged_generation: 4 }), DOWN),
    "stop-gone": set(await chain({ stop }, { stop: null }), "a stop leaves only when it has been accepted"),
    "stop-exchanged": set(await chain({ stop }, { stop: { ...stop, cause: "disk" } }), "a stop leaves only when it has been accepted"),
    "accepted-and-still-there": set(await chain({ stop }, { stops_accepted: 1 }), "an accepted stop is no longer in force"),
    "accepted-and-another-stop": set(await chain({ stop }, { stops_accepted: 1, stop: { ...stop, cause: "disk" } }), null),
    "accepted-with-its-file": set(await chain({ stop }, { stop: null, stops_accepted: 1, accepted_stop_sha256: "d".repeat(64) }), null),
    "file-of-a-stop-accepted-before": set(await chain({ stop }, { stop: null, stops_accepted: 1 }, { accepted_stop_sha256: "d".repeat(64) }), "only a record that accepts a stop names its file"),
    "accepted-without-a-stop": set(await chain({ stops_accepted: 1 }), "only a stop that is there can be accepted, once"),
  };
}
