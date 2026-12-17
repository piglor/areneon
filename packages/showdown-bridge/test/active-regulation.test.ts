import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import {
  ACTIVE_FORMAT,
  ACTIVE_OPEN_FORMAT,
  ACTIVE_REGULATION,
  ACTIVE_REGULATION_FILE,
  ActiveRegulationError,
  parseActiveRegulation,
} from "../src/active-regulation.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { OPEN_SHEET_FORMAT } from "../src/open-sheet-corpus.ts";
import { DEFAULT_RULES_DIR } from "../src/rules.ts";

const text = readFileSync(ACTIVE_REGULATION_FILE, "utf8");
const record = JSON.parse(text) as Record<string, unknown>;
const doctor = (change: (r: Record<string, unknown>) => void): string => {
  const copy = JSON.parse(text) as Record<string, unknown>;
  change(copy);
  return JSON.stringify(copy);
};

describe("the active regulation record", () => {
  it("is what the bridge exports", () => {
    expect(ACTIVE_FORMAT).toBe(record.format_id);
    expect(ACTIVE_OPEN_FORMAT).toBe(record.open_format_id);
    expect(ACTIVE_REGULATION).toBe(record.regulation);
    expect(GOLDEN_FORMAT).toBe(ACTIVE_FORMAT);
    expect(OPEN_SHEET_FORMAT).toBe(ACTIVE_OPEN_FORMAT);
  });

  it("names formats and a regulation the rules records know", () => {
    for (const id of [ACTIVE_FORMAT, ACTIVE_OPEN_FORMAT]) {
      const format = JSON.parse(readFileSync(join(DEFAULT_RULES_DIR, "formats", `${id}.json`), "utf8"));
      expect(format.format_id).toBe(id);
      expect(format.regulation).toBe(ACTIVE_REGULATION);
    }
  });

  it("fails closed on a doctored record (negative control)", () => {
    expect(parseActiveRegulation(text).format_id).toBe(ACTIVE_FORMAT);
    const bad: [string, string][] = [
      ["not json", "{"],
      ["not an object", "[]"],
      ["unknown schema version", doctor((r) => (r.schema_version = 2))],
      ["extra field", doctor((r) => (r.extra = "x"))],
      ["missing field", doctor((r) => delete r.open_format_id)],
      ["non-string id", doctor((r) => (r.format_id = 7))],
      ["id with a path separator", doctor((r) => (r.format_id = "../x"))],
      ["empty regulation", doctor((r) => (r.regulation = ""))],
      ["schema version written as 1.0", text.replace(/"schema_version": 1/, '"schema_version": 1.0')],
      ["schema version written as 1e0", text.replace(/"schema_version": 1/, '"schema_version": 1e0')],
      ["id with a trailing newline", doctor((r) => (r.format_id = "abc\n"))],
      ["open id with a trailing newline", doctor((r) => (r.open_format_id = "abc\n"))],
      ["regulation with a trailing newline", doctor((r) => (r.regulation = "M-C\n"))],
      ["same open and closed id", doctor((r) => (r.open_format_id = r.format_id))],
    ];
    for (const [name, doctored] of bad) {
      expect(() => parseActiveRegulation(doctored), name).toThrow(ActiveRegulationError);
    }
  });

  it("names the record path in an error", () => {
    for (const bad of ["{", "[]", doctor((r) => (r.schema_version = 2)), doctor((r) => (r.format_id = "../x"))]) {
      expect(() => parseActiveRegulation(bad)).toThrow(/config\/regulation\/active\.json/);
    }
  });
});
