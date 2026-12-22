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
  };
  const stopped: Rec = {
    ...going,
    sequence: 7,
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
  const valid: Cases = { "run-watch-record/going-on": going, "run-watch-record/stopped": stopped };
  const invalid: Cases = {
    "run-watch-record/extra-field": change((copy) => (copy.pid = 1)),
    "run-watch-record/next-version": change((copy) => (copy.schema_version = 2)),
    "run-watch-record/not-synthetic": change((copy) => (copy.data_class = "public")),
    "run-watch-record/no-limits-hash": change((copy) => delete copy.limits_hash),
    "run-watch-record/fractional-seconds": change((copy) => (copy.used_seconds = 1.5)),
    "run-watch-record/negative-sequence": change((copy) => (copy.sequence = -1)),
    "run-watch-record/score-above-one": change((copy) => (copy.plateau.results[0].score_ppm = 1_000_001)),
    "run-watch-record/stop-with-words": change((copy) => (copy.stop.cause = "it was too slow")),
    "run-watch-record/stop-null": change((copy) => (copy.stop = null)),
  };
  const readerInvalid: Cases = {
    "run-watch-record/results-unordered": change((copy) => copy.plateau.results.reverse()),
    "run-watch-record/result-twice": change((copy) => (copy.plateau.results[0].generation = 50)),
    "run-watch-record/result-after-the-last-match": change((copy) => (copy.plateau.done = 25)),
    "run-watch-record/stop-after-the-record": change((copy) => (copy.stop.used_seconds = 90_001)),
  };
  return { valid, invalid, readerInvalid };
}
