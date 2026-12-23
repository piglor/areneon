import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { type FeatureBuildCode, FeatureBuildError } from "../src/candidate-features.ts";

/**
 * What the native builder does with each refusal of this builder. The type makes the list whole: a new code fails the
 * typecheck here until it is placed.
 * "forfeit": the seat loses the game with this code, as `policy-actor.ts` does.
 * "stops": the native wave checks that the channel ends in the request before it asks for rows, and stops the attempt if not.
 */
const NATIVE: Record<FeatureBuildCode, "forfeit" | "stops"> = {
  reader_flagged: "forfeit",
  reader_gap: "forfeit",
  assumed_set: "forfeit",
  probe_refused: "forfeit",
  no_request: "stops",
};

const root = (path: string): string => readFileSync(new URL(`../../../${path}`, import.meta.url), "utf8");
const body = (source: string, start: string, end: string): string => {
  const from = source.indexOf(start);
  expect(from, start).toBeGreaterThan(-1);
  const to = source.indexOf(end, from);
  expect(to, end).toBeGreaterThan(from);
  return source.slice(from, to);
};

// The Rust builder cannot import the codes: it names them in one function and their words in another, and this holds both to the type.
describe("the refusals the native feature builder forfeits a game with", () => {
  const driver = root("crates/areneon-observe/src/rows_driver.rs");
  const forfeits = (Object.keys(NATIVE) as FeatureBuildCode[]).filter((code) => NATIVE[code] === "forfeit");

  it("are this builder's codes, all but the one the wave excludes first", () => {
    const listed = [...body(driver, "pub fn build_code(", ".into_iter()").matchAll(/"([a-z_]+)"/g)].map((m) => m[1]);
    expect(listed).toEqual(forfeits);
    expect(root("crates/areneon-loop/src/wave.rs")).toContain("the channel does not end in the seat's request");
  });

  it("have this builder's words", () => {
    const words = body(driver, "fn build_error(", "refusal(");
    const arms = new Map([...words.matchAll(/(?:"([a-z_]+)"|_) => "([^"]+)"/g)].map((m) => [m[1] ?? "_", m[2]]));
    expect(arms.size).toBe(forfeits.length);
    for (const code of forfeits) expect(arms.get(code) ?? arms.get("_"), code).toBe(new FeatureBuildError(code).message);
  });
});
