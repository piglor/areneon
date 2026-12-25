import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { readRunClaim, runClaimBytes, RunClaimError } from "../src/index.ts";
import { SAMPLES_DIR } from "../src/samples.ts";

const load = (kind: string): [string, unknown][] => {
  const dir = join(SAMPLES_DIR, `v1/run-claim/${kind}`);
  return readdirSync(dir).map((name) => [name, JSON.parse(readFileSync(join(dir, name), "utf8"))]);
};

describe("the RunClaim reader", () => {
  it("reads every valid sample, hands back a copy and stores it as its JCS bytes", () => {
    for (const [name, raw] of load("valid")) {
      const claim = readRunClaim(raw);
      expect(claim, name).toEqual(raw);
      expect(claim).not.toBe(raw);
      expect(JSON.parse(new TextDecoder().decode(runClaimBytes(claim)))).toEqual(raw);
    }
  });

  it("refuses every invalid sample", () => {
    const cases = load("invalid");
    expect(cases.length).toBeGreaterThan(5);
    for (const [name, raw] of cases) expect(() => readRunClaim(raw), name).toThrow(RunClaimError);
  });
});
