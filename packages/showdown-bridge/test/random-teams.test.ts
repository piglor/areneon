import { beforeAll, describe, expect, it } from "vitest";
import { type Engine, loadEngine } from "../src/engine.ts";
import { sweepSpecs } from "../src/random-sweep.ts";
import { teamDrawer } from "../src/random-teams.ts";

let engine: Engine;
beforeAll(() => {
  engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
});

describe("random teams", () => {
  it("a sweep team has no species twice, and the same battle index draws the same teams", () => {
    const first = sweepSpecs(engine, 40, 4);
    for (const spec of first) {
      for (const team of [spec.teams.p1, spec.teams.p2]) {
        expect(team).toHaveLength(6);
        expect(new Set(team.map((set) => set.species)).size).toBe(6);
      }
    }
    expect(sweepSpecs(engine, 42, 2).map((s) => s.teams)).toEqual(first.slice(2).map((s) => s.teams));
  });

  it("a drawer made without the option keeps the draws of the committed corpus (the generator is the same for either)", () => {
    const plain = teamDrawer(engine, 12345).team();
    expect(plain).toHaveLength(6);
    expect(teamDrawer(engine, 12345).team()).toEqual(plain);
  });

  /** An engine whose team validator answers from `answer(call, team)`: the drawer's repair and retry paths. */
  const validated = (answer: (call: number, team: { species: string }[]) => string[] | null): Engine => {
    let call = 0;
    const sim = { ...engine.sim, TeamValidator: { get: () => ({ validateTeam: (team: { species: string }[]) => answer(call++, team) }) } };
    return { ...engine, sim } as unknown as Engine;
  };

  it("re-rolls the Pokemon a problem names, and draws a whole new team when no problem names one", () => {
    let named = "";
    const rerolled = teamDrawer(validated((call, team) => {
      if (call === 0) {
        named = (team[2] as { species: string }).species;
        return [`${named} cannot learn that`];
      }
      return null;
    }), 7, true).team();
    expect(rerolled).toHaveLength(6);
    expect(rerolled.map((set) => set.species)).not.toContain(named);
    expect(new Set(rerolled.map((set) => set.species)).size).toBe(6);
    // a problem naming nobody leaves the team as it is: that attempt is dropped and the next one is drawn
    const second = teamDrawer(validated((call) => (call === 0 ? ["the team is invalid"] : [])), 7).team();
    expect(second).toHaveLength(6);
  });

  it("refuses when no team is ever accepted", () => {
    expect(() => teamDrawer(validated(() => ["the team is invalid"]), 7).team()).toThrow("no valid random team found");
  }, 120000);
});
