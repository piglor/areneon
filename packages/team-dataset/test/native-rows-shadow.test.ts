// The probe-rows shadow's sample (M-B PD, #1539): the battle shadow's size rule, max(5% of the native games, 64), and its key discipline (the first 8
// bytes of SHA-256 over a stable key), under a key of its own so the two samples are independent.
import { LEVEL_2_RULE, shadowSample, shadowSize } from "@areneon/differential";
import { describe, expect, it } from "vitest";
import { rowsShadowSample } from "../src/native-rows-shadow.ts";

const ids = (n: number): string[] => Array.from({ length: n }, (_, i) => `game-${i}`);

describe("the probe-rows shadow's sample", () => {
  it("takes every game when there are 64 or fewer, and max(5%, 64) of more", () => {
    expect(rowsShadowSample(ids(10))).toEqual(ids(10));
    expect(rowsShadowSample(ids(64))).toHaveLength(64);
    expect(rowsShadowSample(ids(1000))).toHaveLength(shadowSize(1000, LEVEL_2_RULE));
    expect(rowsShadowSample(ids(2000))).toHaveLength(100);
    expect(rowsShadowSample([])).toEqual([]);
  });

  it("is deterministic and does not depend on the order the games are given in", () => {
    const all = ids(500);
    expect([...rowsShadowSample(all)].sort()).toEqual([...rowsShadowSample([...all].reverse())].sort());
    expect(rowsShadowSample(all)).toEqual(rowsShadowSample(all));
  });

  it("is independent of the battle shadow's unweighted sample: another key, so another set of games", () => {
    const all = ids(1000);
    const battle = new Set(shadowSample(all, LEVEL_2_RULE).map((position) => all[position]));
    const rows = rowsShadowSample(all);
    expect(rows).toHaveLength(battle.size);
    expect(rows.filter((id) => battle.has(id)).length).toBeLessThan(rows.length / 2);
  });
});
