import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { groupOf, pickChoices } from "../src/preview-practice/choices.ts";
import { decisionStream, digest, type PracticeDesign, playingOrder, practiceSeed, readDesign, scoringSeed, viewSeed } from "../src/preview-practice/design.ts";
import { plannedGames } from "../src/preview-practice/run.ts";
import { engineDataFile } from "../src/preview-practice/setup.ts";
import { engineDataPath, engineDataVersions } from "../../showdown-bridge/src/engine-data.ts";
import { smallDesign } from "./preview-practice-support.ts";

const read = (name: string): PracticeDesign => readDesign(JSON.parse(readFileSync(new URL(`../../../config/experiments/${name}.json`, import.meta.url), "utf8")));
const committed = read("preview-practice");

describe("the engine-data table of a design's format", () => {
  it("is the one the record names, and version 1 in an older checkout that has no record", () => {
    for (const format of Object.keys(engineDataVersions())) {
      expect(engineDataFile(format)).toBe(engineDataPath(format));
      expect(engineDataFile(format, {})).toMatch(new RegExp(`fixtures/showdown/${format}/engine-data\\.json$`));
    }
    expect(() => engineDataFile("gen9unlisted")).toThrow(/names no engine-data version/);
  });
});

describe("the committed design", () => {
  it("is 200 matchups of 400 teams, half and half, and 41,600 games", () => {
    expect(committed.matchups).toHaveLength(200);
    expect(new Set(committed.matchups.flatMap((m) => [m.own, m.foe])).size).toBe(400);
    expect(new Set(committed.earlier_teams).size).toBe(200);
    for (const half of ["uniform", "role-set"]) for (const seat of ["p1", "p2"]) expect(committed.matchups.filter((m) => m.half === half && m.seat === seat)).toHaveLength(50);
    expect(committed.games).toEqual({ network_choices: 4, random_choices: 4, rounds: 16, scoring: 8, network_scoring: 16, draw_limit: 64 });
    expect(plannedGames(committed)).toBe(41_600);
  });

  it("times 100 decisions, 50 of each half", () => {
    const timed = playingOrder(committed).slice(0, committed.timed_decisions);
    expect(timed).toHaveLength(100);
    expect(timed.filter((m) => committed.matchups[m]?.half === "uniform")).toHaveLength(50);
    expect(new Set(playingOrder(committed)).size).toBe(200);
  });

  it("gives every battle a seed of its own, so practice never sees a scoring seed", () => {
    const seeds = committed.matchups.flatMap((_, m) => [
      viewSeed(committed.key, m),
      ...Array.from({ length: 16 }, (_x, r) => practiceSeed(decisionStream(committed.key, m), r)),
      ...Array.from({ length: 16 }, (_x, g) => scoringSeed(committed.key, m, g)),
    ]);
    expect(new Set(seeds).size).toBe(200 * 33);
    expect(seeds[0]).toMatch(/^sodium,[0-9a-f]{32}$/);
  });
});

describe("the committed design with a schedule", () => {
  const next = read("preview-practice-schedule");

  it("leaves the first design as it was", () => {
    expect(digest(committed)).toBe("4d3a9a668e12c4291be3f21e68d8016293409b60f62a0332b7f19cfe21fd016d");
  });

  it("is the same experiment with 64 practice games, on teams that no earlier test played", () => {
    const { schedule, ...games } = next.games;
    expect(schedule).toEqual([{ rounds: 4, choices: 8 }, { rounds: 4, choices: 4 }, { rounds: 8, choices: 2 }]);
    expect(games).toEqual(committed.games);
    const rest = ({ key: _key, games: _games, earlier_teams: _earlier, matchups: _matchups, ...others }: PracticeDesign) => others;
    expect(rest(next)).toEqual(rest(committed));
    expect(new Set(next.earlier_teams)).toEqual(new Set([...committed.earlier_teams, ...committed.matchups.flatMap((m) => [m.own, m.foe])]));
    expect(next.key).not.toBe(committed.key);
    expect(plannedGames(next)).toBe(200 * (64 + 64 + 16));
  });

  it("has 144 and 56 matchups, both seats alike, and still times 50 decisions of each half", () => {
    const of = (half: string, seat: string): number => next.matchups.filter((m) => m.half === half && m.seat === seat).length;
    expect([of("uniform", "p1"), of("uniform", "p2"), of("role-set", "p1"), of("role-set", "p2")]).toEqual([72, 72, 28, 28]);
    const timed = playingOrder(next).slice(0, next.timed_decisions);
    expect(timed.filter((m) => next.matchups[m]?.half === "uniform")).toHaveLength(50);
  });
});

describe("readDesign", () => {
  const broken = (change: Partial<PracticeDesign>, games: Partial<PracticeDesign["games"]> = {}) => () => readDesign(smallDesign(change, games));
  it("refuses a design the driver could not play as written", () => {
    const [first, second] = smallDesign().matchups as [PracticeDesign["matchups"][number], PracticeDesign["matchups"][number]];
    expect(readDesign(smallDesign())).toEqual(smallDesign());
    expect(() => readDesign(null)).toThrow(/schema version/);
    expect(broken({ schema_version: 2 as never })).toThrow(/schema version/);
    expect(broken({ key: "" })).toThrow(/no key/);
    expect(broken({}, { rounds: 0 })).toThrow(/positive integers/);
    expect(broken({}, { random_choices: 87 })).toThrow(/90 groups/);
    expect(broken({}, { scoring: 2, network_scoring: 3 })).toThrow(/multiple/);
    expect(broken({}, { draw_limit: 1 })).toThrow(/draw limit/);
    const schedule = (...stages: [number, number][]) => broken({}, { schedule: stages.map(([rounds, choices]) => ({ rounds, choices })) });
    expect(schedule([1, 8], [1, 3])).not.toThrow();
    for (const bad of [schedule(), schedule([1, 8], [2, 3]), schedule([2, 7]), schedule([1, 8], [1, 8]), schedule([1, 8], [1, 0]), schedule([2, 8], [0, 3])]) expect(bad).toThrow(/schedule/);
    expect(broken({ timed_decisions: 3 })).toThrow(/timed/);
    expect(broken({ fallback_limit: -1 })).toThrow(/fallbacks/);
    expect(broken({ halves: [smallDesign().halves[0], smallDesign().halves[0]] as never })).toThrow(/named twice/);
    expect(broken({ matchups: [{ ...first, half: "other" }, second] })).toThrow(/unknown half/);
    expect(broken({ matchups: [first, { ...second, foe: first.own }] })).toThrow(/used twice/);
    expect(broken({ earlier_teams: [second.own] })).toThrow(/earlier test/);
  });
});

describe("pickChoices", () => {
  const orders = [1, 2, 3, 4, 5, 6].flatMap((a) => [1, 2, 3, 4, 5, 6].flatMap((b) => [1, 2, 3, 4, 5, 6].flatMap((c) => [1, 2, 3, 4, 5, 6].map((d) => [a, b, c, d])))).filter((o) => new Set(o).size === 4).map((o) => o.join(""));
  const prior = (likely: Record<string, number>): Map<string, number> => new Map(orders.map((o) => [o, likely[o] ?? 1]));
  const stream = decisionStream("test", 0);

  it("takes the network's most likely different groups, then random others", () => {
    // The two most likely orders are one group (3 and 1 lead, 5 and 2 stay back), so it is taken once.
    const picked = pickChoices(prior({ "3152": 400, "1325": 300, "4521": 90, "1234": 80, "6512": 70, "2134": 60 }), stream, 4, 4);
    expect(picked.map((c) => c.source)).toEqual([...Array(4).fill("network"), ...Array(4).fill("random")]);
    expect(picked.slice(0, 4).map((c) => c.order)).toEqual(["3152", "1234", "4521", "6512"]);
    expect(picked[0]?.prior_ppm).toBe(702);
    expect(new Set(picked.map((c) => groupOf(c.order))).size).toBe(8);
  });

  it("plays the lead order that is more likely over both back orders", () => {
    // 21 leads with 50 + 50, 12 with 60 + 1: 21 is the more likely lead order although 1234 is the most likely single order.
    expect(pickChoices(prior({ "1234": 60, "2134": 50, "2143": 50 }), stream, 1, 1)[0]?.order).toBe("2134");
  });

  it("draws the random groups from the decision's stream alone", () => {
    const random = (s: Uint8Array): string[] => pickChoices(prior({}), s, 4, 4).slice(4).map((c) => c.order);
    expect(random(stream)).toEqual(random(decisionStream("test", 0)));
    expect(random(stream)).not.toEqual(random(decisionStream("test", 1)));
  });

  it("plays random groups in a lead order the stream draws, when asked to", () => {
    const pick = (matchup: number, leads: "likely" | "drawn"): string[] => pickChoices(prior({}), decisionStream("test", matchup), 4, 4, leads).map((c) => c.order);
    const pairs = Array.from({ length: 20 }, (_, m) => [pick(m, "likely"), pick(m, "drawn")] as const);
    expect(pairs.every(([a, b]) => a.map(groupOf).join() === b.map(groupOf).join() && a.slice(0, 4).join() === b.slice(0, 4).join())).toBe(true);
    const swapped = pairs.flatMap(([a, b]) => a.slice(4).filter((order, k) => order !== b[k + 4])).length;
    expect(swapped).toBeGreaterThan(20);
    expect(swapped).toBeLessThan(60);
  });

  it("refuses a prior that does not hold every order", () => {
    expect(() => pickChoices(new Map([["1234", 1]]), stream, 4, 4)).toThrow(/not 360/);
    expect(() => pickChoices(new Map([["1123", 1]]), stream, 4, 4)).toThrow(/not an order/);
  });
});
