import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { interimPoolSource, readTrainingRunConfig } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { FRESH_MAX_TURNS, FRESH_MIXES, FreshUsageError, freshRecipe, freshRecipes, parseFreshArgs, playRecipe, runKeyOf, seedHex } from "../src/native-observation-fresh.ts";
import { engine, FORMAT } from "./support.ts";
import { activeFormatSample } from "@areneon/showdown-bridge";

const ROOT = fileURLToPath(new URL("../../..", import.meta.url));
const tiny = readTrainingRunConfig(activeFormatSample(JSON.parse(readFileSync(`${ROOT}fixtures/contracts/v1/training-run-config/valid/tiny.json`, "utf8"))));
const pool = interimPoolSource(engine, tiny);
const COMMIT = "0123456789abcdef0123456789abcdef01234567";

describe("fresh recipes", () => {
  it("derive every seed from the commit, take the mixes in turn and are pure", () => {
    const recipes = freshRecipes(pool, COMMIT, 6);
    expect(recipes.map((r) => r.mix)).toEqual([...FRESH_MIXES, ...FRESH_MIXES]);
    expect(new Set(recipes.map((r) => r.seed)).size).toBe(6);
    expect(freshRecipes(pool, COMMIT, 6)).toEqual(recipes);
    const other = freshRecipes(pool, "f".repeat(40), 6);
    expect(other.map((r) => r.seed)).not.toEqual(recipes.map((r) => r.seed));
    for (const recipe of recipes) {
      expect(recipe.seed).toMatch(/^sodium,[0-9a-f]{32}$/);
      expect(recipe.max_turns).toBe(FRESH_MAX_TURNS);
      expect(seedHex(recipe)).toHaveLength(32);
      expect(pool.teams).toContain(recipe.teams.p1);
      expect(pool.teams).toContain(recipe.teams.p2);
      expect(recipe.actor_seeds.p2).toBe((recipe.actor_seeds.p1 ^ 0x9e3779b9) >>> 0);
    }
    expect(freshRecipe(pool, `native-observation/${COMMIT}`, 0)).toEqual(recipes[0]);
  });

  it("refuse a commit that is not 40 lower-case hex digits and a seed that is not a Showdown seed", () => {
    for (const bad of ["", "abc", COMMIT.toUpperCase(), `${COMMIT}0`, "g".repeat(40)]) expect(() => runKeyOf(bad)).toThrow(FreshUsageError);
    expect(runKeyOf(COMMIT)).toBe(`native-observation/${COMMIT}`);
    expect(() => seedHex({ seed: "sodium,zz" })).toThrow("a seed is sodium");
  });
});

describe("playRecipe", () => {
  it("plays a battle into the shape of the committed corpora and replays it byte for byte", async () => {
    const [recipe] = freshRecipes(pool, COMMIT, 1);
    if (recipe === undefined) throw new Error("no recipe");
    const small = { ...recipe, max_turns: 6 };
    const played = await playRecipe(engine, FORMAT, small);
    expect(played.kind).toBe("played");
    if (played.kind !== "played") return;
    const file = played.file as { channels: Record<string, { lines: string[]; player: string }>; teams: unknown; id: string; seed: string };
    expect(file.id).toBe(seedHex(small));
    expect(file.seed).toBe(small.seed);
    expect(file.teams).toEqual(small.teams);
    for (const seat of ["p1", "p2"]) {
      expect(file.channels[seat]?.player).toBe(seat);
      expect(file.channels[seat]?.lines.some((line) => line.startsWith("|request|"))).toBe(true);
    }
    expect(await playRecipe(engine, FORMAT, JSON.parse(JSON.stringify(small)))).toEqual(played);
  });

  it("reports a battle that does not start as a failure, not a throw", async () => {
    const [recipe] = freshRecipes(pool, COMMIT, 1);
    if (recipe === undefined) throw new Error("no recipe");
    const played = await playRecipe(engine, FORMAT, { ...recipe, teams: { p1: [], p2: recipe.teams.p2 } });
    expect(played.kind).toBe("failed");
    if (played.kind === "failed") expect(played.failure.message.length).toBeGreaterThan(0);
  });
});

describe("parseFreshArgs", () => {
  const good = ["--commit", COMMIT, "--battles", "16", "--out", "o", "--regressions", "r"];
  it("reads the four flags", () => {
    expect(parseFreshArgs(good)).toEqual({ commit: COMMIT, battles: 16, out: "o", regressions: "r" });
  });
  it.each([
    [["--bogus", "x"], "unknown argument"],
    [["--commit"], "needs a value"],
    [["--commit", "--battles"], "needs a value"],
    [[...good, "--out", "p"], "given twice"],
    [good.slice(2), "--commit is required"],
    [["--commit", "nope", "--battles", "1", "--out", "o", "--regressions", "r"], "--commit is 40"],
    [["--commit", COMMIT, "--battles", "0", "--out", "o", "--regressions", "r"], "at least 1"],
    [["--commit", COMMIT, "--battles", "x", "--out", "o", "--regressions", "r"], "whole number"],
    [["--commit", COMMIT, "--out", "o", "--regressions", "r"], "--battles is required"],
  ])("refuses %j", (argv, message) => {
    expect(() => parseFreshArgs(argv)).toThrow(message);
  });
});
