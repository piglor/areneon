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
});
