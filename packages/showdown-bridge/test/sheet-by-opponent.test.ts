import { describe, expect, it } from "vitest";
import { gameSheetByOpponent } from "../src/league-generation.ts";

// Stand-in teams only: the pool is described by its size and the count of its private tail, never by a team.
const SHAPE = { size: 10, private: { count: 3, share_permille: 500 } };
const counts = (requests: number, refused: number, ...refusals: [string, number][]) => ({ requests, refused, refusals: refusals.map(([code, count]) => ({ code, count })) });
const plan = (p1: number, p2: number) => ({ teams: { p1, p2 } });

describe("a closed-format game's sheet counts by the class of the opponent's team", () => {
  it("credits a seat to the class of the OTHER seat's team", () => {
    // p1 holds a private team (index 8), p2 a synthetic one (index 2): p2's builder faced the private team, p1's the synthetic one.
    const found = gameSheetByOpponent(plan(8, 2), SHAPE, "closed", [
      { player: "p1", counts: counts(5, 1, ["forme_not_in_prior", 1]) },
      { player: "p2", counts: counts(6, 2, ["evidence_has_no_support", 2]) },
    ]);
    expect(found).toEqual({ private: counts(6, 2, ["evidence_has_no_support", 2]), synthetic: counts(5, 1, ["forme_not_in_prior", 1]) });
  });

  it("has no private entry for a game between synthetic teams, and a synthetic entry only", () => {
    expect(gameSheetByOpponent(plan(1, 2), SHAPE, "closed", [{ player: "p1", counts: counts(4, 0) }])).toEqual({ synthetic: counts(4, 0) });
  });

  it("a private team on both sides makes every reading seat face a private team", () => {
    const found = gameSheetByOpponent(plan(7, 9), SHAPE, "closed", [
      { player: "p1", counts: counts(3, 1, ["a", 1]) },
      { player: "p2", counts: counts(3, 0) },
    ]);
    expect(found).toEqual({ private: counts(6, 1, ["a", 1]) });
  });

  it("a baseline game counts only the pair's seat", () => {
    expect(gameSheetByOpponent(plan(0, 8), SHAPE, "closed", [{ player: "p1", counts: counts(2, 1, ["a", 1]) }])).toEqual({ private: counts(2, 1, ["a", 1]) });
  });

  it("is absent for an open-format game, a pool without a private component and a game with no reading seat", () => {
    const seats = [{ player: "p1" as const, counts: counts(1, 0) }];
    expect(gameSheetByOpponent(plan(8, 9), SHAPE, "open", seats)).toBeUndefined();
    expect(gameSheetByOpponent(plan(8, 9), { size: 10 }, "closed", seats)).toBeUndefined();
    expect(gameSheetByOpponent(plan(8, 9), SHAPE, "closed", [])).toBeUndefined();
  });

  it("carries nothing but counts and fixed codes (no index, hash or team)", () => {
    const found = gameSheetByOpponent(plan(8, 9), SHAPE, "closed", [{ player: "p1", counts: counts(1, 1, ["species_not_in_prior", 1]) }]);
    const text = JSON.stringify(found);
    expect(Object.keys(found as object)).toEqual(["private"]);
    expect(text).not.toMatch(/"(teams|hash|species|team)"/);
  });
});
