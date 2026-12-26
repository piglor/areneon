import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { readShareFailure, type ShareFailure, shareFailureBytes, ShareFailureError } from "../src/index.ts";
import { SAMPLES_DIR } from "../src/samples.ts";

const samples = (kind: string): [string, unknown][] => {
  const dir = join(SAMPLES_DIR, `v1/share-failure/${kind}`);
  return readdirSync(dir).map((name) => [name.slice(0, -5), JSON.parse(readFileSync(join(dir, name), "utf8"))]);
};

describe("the ShareFailure reader", () => {
  it("reads a failure of every rule and hands back a copy whose bytes are its JCS form", () => {
    const rules = samples("valid").map(([name, raw]) => {
      const failure: ShareFailure = readShareFailure(raw);
      expect(failure, name).toEqual(raw);
      expect(failure).not.toBe(raw);
      expect(JSON.parse(new TextDecoder().decode(shareFailureBytes(failure)))).toEqual(raw);
      return failure.rule;
    });
    expect(rules.sort()).toEqual(["canary_failure", "host_failure", "other", "rows_difference", "shadow_difference", "tensor_difference"]);
  });

  it("refuses every invalid sample, and says no value of it", () => {
    expect(samples("invalid").length).toBeGreaterThan(0);
    for (const [name, raw] of samples("invalid")) expect(() => readShareFailure(raw), name).toThrow(ShareFailureError);
    expect(() => readShareFailure({ message: "secret-value" })).toThrow(/^(?!.*secret-value)/s);
  });
});
