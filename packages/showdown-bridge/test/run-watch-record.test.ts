import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { readRunWatchRecord, readRunWatchRecords, type RunWatchRecord, RunWatchRecordError, runWatchRecordBytes, runWatchRecordHash } from "../src/index.ts";
import { runWatchRecordSets } from "../src/run-watch-record-samples.ts";
import { SAMPLES_DIR } from "../src/samples.ts";

const dir = (kind: string): string => join(SAMPLES_DIR, `v1/run-watch-record/${kind}`);
const load = (kind: string, name: string): unknown => JSON.parse(readFileSync(join(dir(kind), `${name}.json`), "utf8"));
const names = (kind: string): string[] => readdirSync(dir(kind)).map((f) => f.slice(0, -5)).sort();

const RESULTS = "the plateau results must be of ascending generations";
const MESSAGES: Record<string, string> = {
  "results-unordered": RESULTS,
  "result-twice": RESULTS,
  "result-after-the-last-match": RESULTS,
  "first-with-previous": "record 0 names no record before it",
  "later-without-previous": "record 0 names no record before it",
  "file-of-no-accepted-stop": "only a record that accepts a stop names its file",
  "stop-after-the-record": "a stop cannot have used more seconds",
};

describe("the RunWatchRecord reader", () => {
  it("reads every valid sample, hands back a copy and stores it as its JCS bytes", () => {
    for (const name of names("valid")) {
      const raw = load("valid", name);
      const record = readRunWatchRecord(raw);
      expect(record).toEqual(raw);
      expect(record).not.toBe(raw);
      const text = new TextDecoder().decode(runWatchRecordBytes(record));
      expect(JSON.parse(text)).toEqual(raw);
      expect(text).toMatch(/^\{"(accepted_stop_sha256|calibrated)":/);
    }
  });

  it("refuses every invalid sample at the schema", () => {
    for (const name of names("invalid")) expect(() => readRunWatchRecord(load("invalid", name)), name).toThrow("invalid RunWatchRecord");
  });

  it("refuses every reader-invalid sample in fixed words", () => {
    expect(names("reader-invalid")).toEqual(Object.keys(MESSAGES).sort());
    for (const name of names("reader-invalid")) {
      expect(() => readRunWatchRecord(load("reader-invalid", name)), name).toThrow(RunWatchRecordError);
      expect(() => readRunWatchRecord(load("reader-invalid", name)), name).toThrow(MESSAGES[name] as string);
    }
  });
});

describe("the whole set of a run's watch records", async () => {
  const sets = await runWatchRecordSets((record) => runWatchRecordHash(record as RunWatchRecord));
  const read = Object.entries(sets).filter(([, set]) => set.refused === null);
  const refused = Object.entries(sets).filter(([, set]) => set.refused !== null);

  it("gives the newest record of a set that holds together", async () => {
    expect(read.map(([name]) => name)).toEqual(["none", "goes-on-after-an-accepted-stop", "stopped", "accepted-and-another-stop", "accepted-with-its-file"]);
    const newest = await Promise.all(read.map(([, set]) => readRunWatchRecords(set.records, set.known)));
    expect(newest.map((record) => [record?.sequence, record?.stop?.cause])).toEqual([[undefined, undefined], [3, undefined], [2, "plateau"], [2, "disk"], [2, undefined]]);
  });

  it.each(refused)("refuses one with %s, so that no stop and no hours are forgotten", async (_, set) => {
    await expect(readRunWatchRecords(set.records, set.known)).rejects.toThrow(RunWatchRecordError);
    await expect(readRunWatchRecords(set.records, set.known)).rejects.toThrow(set.refused as string);
  });
});
