import { existsSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { SupersededRecordsError, supersededRecords } from "../src/superseded-records.ts";

function listed(content: unknown): string {
  const file = join(mkdtempSync(join(tmpdir(), "superseded-")), "list.json");
  writeFileSync(file, JSON.stringify(content));
  return file;
}

describe("supersededRecords", () => {
  it("reads the committed list: every path is a file kept as history", () => {
    const paths = supersededRecords();
    expect(paths.size).toBeGreaterThan(10);
    for (const path of paths) expect(existsSync(path)).toBe(true);
  });

  it("reads a version 1 list, a record with no replacement included", () => {
    const paths = supersededRecords(listed({ schema_version: 1, records: [{ path: "config/a.json", sha256: "0", replaced_by: null }] }));
    expect([...paths].map((p) => p.endsWith("config/a.json"))).toEqual([true]);
  });

  it("refuses another version, a list that is no array and an entry without a path", () => {
    expect(() => supersededRecords(listed({ schema_version: 2, records: [] }))).toThrow(SupersededRecordsError);
    expect(() => supersededRecords(listed({ schema_version: 1, records: {} }))).toThrow(SupersededRecordsError);
    expect(() => supersededRecords(listed({ schema_version: 1, records: [{ sha256: "0" }] }))).toThrow(SupersededRecordsError);
  });
});
