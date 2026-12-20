import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { ACTIVE_FORMAT } from "../src/active-regulation.ts";
import { ActiveSampleError, activeFormatSample, FORMAT_BOUND_KEYS } from "../src/active-sample.ts";

const REPO = fileURLToPath(new URL("../../../", import.meta.url));
const SAMPLE = { schema_version: 1, format_id: "gen9championsvgc2026regold", seeds: { run_key: "x" }, list: [{ a: 1 }] };

describe("activeFormatSample", () => {
  it("returns a copy for the active regulation's format and leaves the sample as it is", () => {
    const copy = activeFormatSample(SAMPLE);
    expect(copy.format_id).toBe(ACTIVE_FORMAT);
    expect({ ...copy, format_id: SAMPLE.format_id }).toEqual(SAMPLE);
    expect(SAMPLE.format_id).toBe("gen9championsvgc2026regold");
    copy.list[0] = { a: 2 };
    expect(SAMPLE.list[0]).toEqual({ a: 1 });
  });

  it("refuses a sample with no format_id", () => {
    for (const bad of [null, 3, {}, { format_id: 4 }]) expect(() => activeFormatSample(bad)).toThrow(ActiveSampleError);
  });

  it("refuses a sample holding a hash bound to its own format, naming where, and never falls back", () => {
    for (const key of FORMAT_BOUND_KEYS) {
      expect(() => activeFormatSample({ ...SAMPLE, model: { options: { [key]: "a".repeat(64) } } })).toThrow(`/model/options/${key}`);
      expect(() => activeFormatSample({ ...SAMPLE, list: [{ [key]: "a" }] })).toThrow(`/list[0]/${key}`);
    }
  });
});

describe("the contract-sample checks read the samples as they are", () => {
  it("none of the tests of the samples themselves uses the active-format helper", () => {
    const dirs = [join(REPO, "packages/showdown-bridge/test"), join(REPO, "tests/contracts")];
    const files = dirs.flatMap((dir) => readdirSync(dir).filter((f) => /^samples?(-.*)?\.test\.ts$/.test(f) || /\.py$/.test(f)).map((f) => join(dir, f)));
    expect(files.length).toBeGreaterThan(5);
    for (const file of files) expect([file, /activeFormatSample|active_format_sample|active-sample|active_sample/.test(readFileSync(file, "utf8"))]).toEqual([file, false]);
  });
});
