// The class sweep of the native probe: what it crosses, read from the pinned engine alone (the comparison itself runs where the probe is built).
import { ACTIVE_FORMAT, loadEngine, probeBackend, readMechanicsQuery } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { harnessConfigs } from "../src/differential-mechanics.ts";
import { CLASS_FAMILIES, type ClassFamily, type ClassQuery, classSweep, maxHpOf } from "../src/native-probe-classes.ts";

const engine = loadEngine();
const configs = harnessConfigs(engine);
const probe = probeBackend(engine, { config: configs.oracle, snapshot: configs.snapshot });
const maxHp = maxHpOf(probe, ACTIVE_FORMAT);
const sweep = (families: readonly ClassFamily[]) => classSweep(engine, ACTIVE_FORMAT, maxHp, families);
interface Damage {
  move: string;
  attacker: { hp: number | null; status: string | null };
  defender: { hp: number | null; status: string | null };
  state: { terrain: string | null; weather: string | null };
}
const damageOf = (q: ClassQuery): Damage => q.query.query as unknown as Damage;
const firstOf = (family: ClassFamily, n: number): ClassQuery[] => {
  const out: ClassQuery[] = [];
  for (const q of sweep([family])) if (out.push(q) === n) break;
  return out;
};

describe("the class sweep", () => {
  it("meets both cases a campaign of games found by luck: the user's item after a failed move, and a second hit in a blocking terrain", () => {
    const found = [...sweep(["user-item", "user-mega"])];
    const asked = (family: string, effect: string, move: string) => found.filter((q) => q.family === family && q.effect === effect && damageOf(q).move === move);
    const answers = (queries: ClassQuery[]) => queries.map((q) => probe.run([q.query])[0]).map((a) => (a?.ok === true ? (a.result.kind === "unsupported" ? a.result.reason : a.result.kind) : "refused"));
    // A target the kick has no effect on, and one it reaches.
    expect(answers(asked("user-item", "focusband", "highjumpkick"))).toEqual(["random_effect", "computed"]);
    const terrain = asked("user-mega", "kangaskhanite", "fakeout").filter((q) => damageOf(q).state.terrain === "psychicterrain");
    expect(answers(terrain)).toEqual(["computed"]);
  }, 300_000);

  it("asks a target's effects at 1 hit point and at half, with a holder the move reaches when there is one", () => {
    const low = firstOf("target-ability-low", 400);
    const hps = low.map((q) => damageOf(q).defender.hp as number);
    expect(hps.filter((hp) => hp === 1).length).toBeGreaterThan(150);
    expect(hps.filter((hp) => hp > 40).length).toBeGreaterThan(150);
    // Levitate's holders are not all out of a Ground move's reach by their type, so the one asked is not.
    const quake = [...sweep(["target-ability"])].filter((q) => damageOf(q).move === "earthquake" && q.effect === "levitate");
    expect(quake).toHaveLength(1);
    expect(maxHp("no set at all")).toBeNull();
  }, 120_000);

  it("wakes effects by every weather, terrain, status and stage on either side", () => {
    const states = (family: ClassFamily) => firstOf(family, 24).map((q) => damageOf(q));
    for (const family of ["user-condition", "target-condition"] as const) {
      const seen = states(family);
      expect(new Set(seen.map((d) => d.state.weather)).size).toBe(5);
      expect(new Set(seen.map((d) => d.state.terrain)).size).toBe(5);
      expect(new Set(seen.map((d) => d.attacker.status)).size).toBe(7);
      expect(new Set(seen.map((d) => d.defender.status)).size).toBe(7);
    }
  });

  it("declares every ability in force on either side in every condition, every set's ability suppressed, and both on a Mega Evolution", () => {
    const now = (q: ClassQuery) => q.query.query as unknown as Record<"attacker" | "defender", { ability?: string; mega: boolean }>;
    for (const [family, side, other] of [["user-declared", "attacker", "defender"], ["target-declared", "defender", "attacker"]] as const) {
      const queries = firstOf(family, 6000).map(now);
      expect(new Set(queries.map((q) => q[side].ability)).size).toBeGreaterThan(150);
      expect(queries.every((q) => q[side].ability !== undefined && q[other].ability === undefined)).toBe(true);
    }
    const suppressed = [...sweep(["suppressed"])].map(now);
    expect(suppressed.every((q) => (q.attacker.ability ?? q.defender.ability) === "noability")).toBe(true);
    expect(suppressed.some((q) => q.attacker.mega) && suppressed.some((q) => q.defender.mega)).toBe(true);
    expect(firstOf("mega-declared", 200).map(now).every((q) => (q.attacker.mega ? q.attacker.ability : q.defender.ability) !== undefined)).toBe(true);
  }, 300_000);

  it("crosses every family in one fixed order, each query one the contract takes", () => {
    for (const family of CLASS_FAMILIES) {
      const head = firstOf(family, 40);
      expect(head, family).toHaveLength(40);
      expect(JSON.stringify(firstOf(family, 40)), family).toBe(JSON.stringify(head));
      for (const q of head) expect(readMechanicsQuery(q.query).query.kind, family).toBe(family === "speed-order" ? "speed_order" : "damage");
    }
    expect(new Set(firstOf("ability-pair", 40).map((q) => q.effect)).size).toBe(40);
  }, 120_000);
});
