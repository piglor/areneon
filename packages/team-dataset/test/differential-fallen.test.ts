// The battles in which a user falls in its own move: by what a foe answers with, or by recoil.
import { describe, expect, it } from "vitest";
import type { Actor } from "@areneon/showdown-bridge";
import { traceOf } from "../src/differential-battle.ts";
import { type EqualPair, equalPairName, entriesOf, equalParts, fallenPairs, readEqualPair } from "../src/differential-equal-pairs.ts";
import { fallenActor, type FallenPlan, fallenPlan } from "../src/differential-fallen.ts";
import { combinationName, type TargetedPool, targetedPool, targetedSpec } from "../src/differential-targeted.ts";
import { loadItems, loadRoster, loadTargetedList } from "../src/differential-targeted-list.ts";
import { armPoolDetail } from "../src/native-engine-arm-cli.ts";
import { engine } from "./support.ts";

const pool: TargetedPool = targetedPool(engine, loadTargetedList(engine), armPoolDetail(engine).pool);
const { dex } = pool;
const entries = entriesOf(dex, loadRoster(engine), loadItems(engine));
const pairs = new Map(fallenPairs(dex, loadRoster(engine), loadItems(engine)).map((p) => [equalPairName(p), p]));
const pairOf = (name: string): EqualPair => pairs.get(`fallen user > ${name}`) as EqualPair;
const drawer = (seed: number) => {
  let state = seed;
  return (n: number): number => {
    state = (Math.imul(state, 48271) >>> 0) % 2147483647;
    return state % n;
  };
};
const plansOf = (name: string, tries: number): (FallenPlan | undefined)[] => {
  const pair = pairOf(name);
  const parts = equalParts(dex, entries, pair);
  if (parts === undefined) throw new Error("no species");
  const draw = drawer(7);
  return Array.from({ length: tries }, () => fallenPlan(dex, parts, pair, draw));
};

describe("the battles for a user that falls in its own move", () => {
  it.each(["magician:own > rockyhelmet", "magician:own > flareblitz", "shellbell:own > roughskin", "shellbell:own > destinybond", "lifeorb:own > aftermath", "lifeorb:own > innardsout", "lifeorb:own > spikyshield", "lifeorb:own > doubleedge"])("bring %s about often", { timeout: 300_000 }, async (name) => {
    const at = pool.possible.findIndex((p) => combinationName(p.combination) === `fallen user > ${name}`);
    // Life Orb with Spiky Shield comes about in three of four battles (539 of 720). Of 24 battles fewer than 10 would be very unlikely.
    let reached = 0;
    for (let k = 0; k < 24; k++) {
      const { spec, combination } = targetedSpec(engine, "fallen", pool, at + k * pool.possible.length, 20);
      const trace = await traceOf(engine, spec);
      if (readEqualPair(engine, trace, combination.equal as EqualPair)) reached += 1;
      // The same fall is not counted for another cause.
      expect(readEqualPair(engine, trace, { ...(combination.equal as EqualPair), fallen: "own", from_b: { move: "explosion" } })).toBe(false);
    }
    expect(reached).toBeGreaterThanOrEqual(10);
  });

  it("say so when no species has both", () => {
    expect(pool.impossible).toContain("fallen user > magician:own > woodhammer");
  });

  it("give a thief a foe that guards its item, or two foes of one Speed that it hits at once", () => {
    const guarded = plansOf("magician:own > rockyhelmet", 40).filter((p) => p !== undefined && typeof dex.abilities.get(p.leads.foe.ability)["onTakeItem"] === "function");
    expect(guarded.length).toBeGreaterThan(5);
    const wide = plansOf("magician:own > innardsout", 80).filter((p) => p !== undefined && dex.moves.get(p.strike.user).target === "allAdjacentFoes");
    expect(wide.length).toBeGreaterThan(5);
    for (const p of wide) expect(dex.moves.get(p?.strike.partner as string).category).toBe("Status");
  });

  it("let the user wait until it is low, except for Destiny Bond, and leave the rest to the other player when a lead is gone", () => {
    const plan = plansOf("lifeorb:own > rockyhelmet", 20).find((p) => p !== undefined) as FallenPlan;
    const other = (() => ({ choice: "other" })) as unknown as Actor;
    const moves = plan.leads.user.moves.map((id) => ({ id, target: dex.moves.get(id).target }));
    const ask = (actor: Actor, condition: string, ident = "p1: A"): unknown => {
      const choices = [1, 2, 3].flatMap((n) => [`move ${n}, move 1`, `move ${n} 1, move 1`]);
      return actor({ legal: { choices: [], pending: choices }, request: { active: [{ moves }, { moves: [{ id: "protect", target: "self" }] }], side: { pokemon: [{ ident, condition }, { ident: "p1: B", condition: "100/100" }] } } } as unknown as Parameters<Actor>[0]);
    };
    const actor = fallenActor(plan, "mine", other);
    expect(ask(actor, "100/100")).toBe("move 1, move 1");
    expect(ask(actor, "60/100")).toBe("move 3, move 1");
    expect(ask(actor, "60/100")).toBe("move 1, move 1");
    expect(ask(actor, "1/100 par")).toBe("move 2 1, move 1");
    expect(ask(actor, "100/100", "p1: C")).toEqual({ choice: "other" });
    expect(plan.waits).toBe(true);
    expect((plansOf("lifeorb:own > destinybond", 20).find((p) => p !== undefined) as FallenPlan).waits).toBe(false);
  });
});
