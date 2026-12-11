// The run-level native-eligible predicate of `native-wave` (ADR-032 section 7), TypeScript side. The Python twin reads the same cases.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { NATIVE_FEATURE_SETS, nativeWaveRefusals } from "../src/native-wave-eligible.ts";

interface Case {
  name: string;
  config: unknown;
  search?: boolean;
  preview_solve?: boolean;
  refusals: string[];
}
const cases = JSON.parse(readFileSync(new URL("../../../fixtures/native-loop/native-eligible.json", import.meta.url), "utf8")) as { cases: Case[] };

describe("nativeWaveRefusals", () => {
  for (const c of cases.cases) {
    it(c.name, () => {
      expect(nativeWaveRefusals({ config: c.config, ...(c.search === undefined ? {} : { search: c.search }), ...(c.preview_solve === undefined ? {} : { preview_solve: c.preview_solve }) })).toEqual(c.refusals);
    });
  }

  it("serves exactly the feature sets of the native path", () => {
    expect(NATIVE_FEATURE_SETS).toEqual(["probe-damage/1", "probe-damage/2", "probe-outcome/1"]);
  });

  it("reads a config that is not an object as one with nothing to refuse", () => {
    expect(nativeWaveRefusals({ config: null })).toEqual([]);
    expect(nativeWaveRefusals({ config: 5 })).toEqual([]);
  });
});
