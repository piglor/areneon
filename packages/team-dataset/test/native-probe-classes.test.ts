// The class sweep of the native probe: what it crosses, read from the pinned engine alone (the comparison itself runs where the probe is built).
import { ACTIVE_FORMAT, loadEngine, probeBackend } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { harnessConfigs } from "../src/differential-mechanics.ts";
import { CLASS_FAMILIES, type ClassQuery, classSweep } from "../src/native-probe-classes.ts";

const engine = loadEngine();

describe("the class sweep", () => {
  it("meets both cases a campaign of games found by luck: the user's item after a failed move, and a second hit in a blocking terrain", () => {
    const found = [...classSweep(engine, ACTIVE_FORMAT, ["user-item", "user-mega"])];
    const asked = (family: string, effect: string, move: string) => found.filter((q) => q.family === family && q.effect === effect && (q.query.query as { move: string }).move === move);
    const kicks = asked("user-item", "focusband", "highjumpkick");
    const configs = harnessConfigs(engine);
    const probe = probeBackend(engine, { config: configs.oracle, snapshot: configs.snapshot });
    const answers = (queries: ClassQuery[]) => queries.map((q) => probe.run([q.query])[0]).map((a) => (a?.ok === true ? (a.result.kind === "unsupported" ? a.result.reason : a.result.kind) : "refused"));
    // A target the kick has no effect on, and one it reaches.
    expect(answers(kicks)).toEqual(["random_effect", "computed"]);
    const terrain = asked("user-mega", "kangaskhanite", "fakeout").filter((q) => (q.query.query as { state: { terrain: string | null } }).state.terrain === "psychicterrain");
    expect(answers(terrain)).toEqual(["computed"]);
  }, 300_000);

  it("crosses every family, in one fixed order", () => {
    const head = (family: (typeof CLASS_FAMILIES)[number]): string => {
      const out: string[] = [];
      for (const q of classSweep(engine, ACTIVE_FORMAT, [family])) {
        out.push(JSON.stringify(q));
        if (out.length === 40) break;
      }
      return out.join("\n");
    };
    for (const family of CLASS_FAMILIES) {
      expect(head(family).split("\n")).toHaveLength(40);
      expect(head(family)).toBe(head(family));
    }
  }, 120_000);
});
