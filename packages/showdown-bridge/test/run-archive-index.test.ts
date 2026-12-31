import { createHash } from "node:crypto";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { generationName, isArchivedRunFile, isGrowingRunFile, readRunArchiveIndex, RunArchiveIndexError, runArchiveIndexBytes, runArchiveIndexHash, sameArchive } from "../src/index.ts";
import { SAMPLES_DIR } from "../src/samples.ts";

const dir = (kind: string): string => join(SAMPLES_DIR, `v1/run-archive-index/${kind}`);
const load = (kind: string, name: string): unknown => JSON.parse(readFileSync(join(dir(kind), `${name}.json`), "utf8"));
const names = (kind: string): string[] => readdirSync(dir(kind)).map((f) => f.slice(0, -5)).sort();

const PATHS = "paths must be safe relative paths";
const ORDER = "files must be sorted by path, each once";
const FOREIGN = "a file does not belong to this generation";
const NEEDED = "the generation's manifest and the run config must be among the files";
const SEGMENT = "every part but the last must hold one whole segment";
const CHAIN = "generation 0 names no previous index and every other generation names one";
const LEFT_OUT = "only files that hold games may be left out";
// The first refusal each reader-invalid sample draws.
const MESSAGES: Record<string, string> = {
  "path-parent-segment": PATHS,
  "path-absolute": PATHS,
  "path-backslash": PATHS,
  "files-unsorted": ORDER,
  "duplicate-path": ORDER,
  "paths-differ-by-case": "paths must differ ignoring case",
  "file-is-directory": "a path cannot be both a file and a directory",
  "file-is-directory-by-case": "a path cannot be both a file and a directory",
  "other-generation": FOREIGN,
  "other-run-file": FOREIGN,
  "other-generation-summary": FOREIGN,
  "run-record-in-a-directory": FOREIGN,
  "checkpoint-other-name": FOREIGN,
  "no-manifest": NEEDED,
  "no-run-config": NEEDED,
  "short-segment": SEGMENT,
  "long-last-segment": SEGMENT,
  "sizes-differ": "the parts must hold exactly the files' bytes",
  "records-kept-and-not": "an archive that kept no run records cannot hold one",
  "first-with-previous": CHAIN,
  "later-without-previous": CHAIN,
  "left-out-learner-state": LEFT_OUT,
  "left-out-other-generation": LEFT_OUT,
  "left-out-unsorted": LEFT_OUT,
  "left-out-unsafe-path": LEFT_OUT,
  "left-out-and-archived": LEFT_OUT,
};

/** What `import-start-point` writes into a run directory (`areneon_ml.loop.start_point`). */
const START_POINT_FILES = ["adoption.json", "learner.json", "learner.safetensors", "provenance.json", `records/${"a".repeat(64)}.json`, "run-config.json", "sources.json", "team-set.json"].map((name) => `start-point/${name}`);

describe("the RunArchiveIndex reader", () => {
  it("reads every valid sample and hands back a copy", () => {
    for (const name of names("valid")) {
      const raw = load("valid", name);
      const index = readRunArchiveIndex(raw);
      expect(index).toEqual(raw);
      expect(index).not.toBe(raw);
    }
  });

  it("refuses every invalid sample at the schema", () => {
    for (const name of names("invalid")) expect(() => readRunArchiveIndex(load("invalid", name)), name).toThrow("invalid RunArchiveIndex");
  });

  it("holds a message for every reader-invalid sample and refuses it with those words, quoting no path", () => {
    expect(names("reader-invalid")).toEqual(Object.keys(MESSAGES).sort());
    for (const name of names("reader-invalid")) {
      expect(() => readRunArchiveIndex(load("reader-invalid", name)), name).toThrow(RunArchiveIndexError);
      expect(() => readRunArchiveIndex(load("reader-invalid", name)), name).toThrow(MESSAGES[name] as string);
      expect(() => readRunArchiveIndex(load("reader-invalid", name)), name).not.toThrow(/g00000|\.json/);
    }
  });

  it("holds the run's files and this generation's, and every record in native/ by whatever name", () => {
    expect(generationName(12)).toBe("g000012");
    const growing = ["backend-events.jsonl", "native/host.json", "native/ledger-delta.json", "native/profile.json", "native/a-later-record.json"];
    const fixed = ["metrics/g000012.json", "native/g000012.json", "run-config.json", "warm-start/records/battle.json", "warm-start/records/preview.json", ...START_POINT_FILES];
    for (const path of [...growing, ...fixed]) expect(isArchivedRunFile(path, 12), path).toBe(true);
    expect([...growing, ...fixed].filter(isGrowingRunFile)).toEqual(growing);
    for (const path of ["native/g000011.json", "metrics/g000013.json", "native/.summary-g000012.json", "native/x/y.json", "native/x.txt", "teacher/x.json", "notes.json", "start-point/other.json", "start-point/records/battle.json", "start-point/other.safetensors"]) expect(isArchivedRunFile(path, 12), path).toBe(false);
  });

  it("stores the index as its JCS bytes and names it by their hash", async () => {
    const index = readRunArchiveIndex(load("valid", "later-generation"));
    const bytes = runArchiveIndexBytes(index);
    expect(JSON.parse(new TextDecoder().decode(bytes))).toEqual(index);
    expect(await runArchiveIndexHash(index)).toBe(createHash("sha256").update(bytes).digest("hex"));
  });

  it("calls two archives the same when only the compressor, the parts or a growing file differ", () => {
    const index = readRunArchiveIndex(load("valid", "later-generation"));
    const other = structuredClone(index);
    other.codec.library = "1.6.0";
    other.parts = other.parts.map((part) => ({ ...part, sha256: "e".repeat(64), size: 11 })) as typeof other.parts;
    expect(sameArchive(index, other)).toBe(true);
    const events = other.files.shift();
    expect(events?.path).toBe("backend-events.jsonl"); // a growing file: another moment holds more or less of it
    expect(sameArchive(index, other)).toBe(true);
    expect(sameArchive(index, { ...other, run_records_kept: false, newest_watch_sequence: 9 })).toBe(true);
    (other.files[0] as { sha256: string }).sha256 = "f".repeat(64);
    expect(sameArchive(index, other)).toBe(false);
    expect(sameArchive(index, { ...index, previous_index_hash: "c".repeat(64) })).toBe(false);
  });
});
