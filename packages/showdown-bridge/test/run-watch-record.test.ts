import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { readRunWatchRecord, RunWatchRecordError, runWatchRecordBytes } from "../src/index.ts";
import { SAMPLES_DIR } from "../src/samples.ts";

const dir = (kind: string): string => join(SAMPLES_DIR, `v1/run-watch-record/${kind}`);
const load = (kind: string, name: string): unknown => JSON.parse(readFileSync(join(dir(kind), `${name}.json`), "utf8"));
const names = (kind: string): string[] => readdirSync(dir(kind)).map((f) => f.slice(0, -5)).sort();

const RESULTS = "the plateau results must be of ascending generations";
const MESSAGES: Record<string, string> = {
  "results-unordered": RESULTS,
  "result-twice": RESULTS,
  "result-after-the-last-match": RESULTS,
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
      expect(text.startsWith('{"calibrated":')).toBe(true);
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
