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

  // A set the worker cannot build would pass this check and end the run at its first native generation, and a set missing here is
  // refused although it is built. Neither twin can import the Rust list, so it is read from the source.
  it("serves exactly the feature sets the Rust worker builds", () => {
    const root = (path: string): string => readFileSync(new URL(`../../../${path}`, import.meta.url), "utf8");
    const names = new Map([...root("crates/areneon-observe/src/rows_driver.rs").matchAll(/pub const (SET_\w+): &str = "([^"]+)";/g)].map((m) => [m[1], m[2]]));
    const arms = /let sets = match feature_set \{([\s\S]*?)_ =>/.exec(root("crates/areneon-loop/src/features.rs"))?.[1] ?? "";
    expect([...arms.matchAll(/(SET_\w+) => Sets::/g)].map((m) => names.get(m[1]))).toEqual(NATIVE_FEATURE_SETS);
    expect(NATIVE_FEATURE_SETS).toEqual(["probe-damage/1", "probe-damage/4", "probe-damage-sheet/1"]);
  });

  it("reads a config that is not an object as one with nothing to refuse", () => {
    expect(nativeWaveRefusals({ config: null })).toEqual([]);
    expect(nativeWaveRefusals({ config: 5 })).toEqual([]);
  });
});
