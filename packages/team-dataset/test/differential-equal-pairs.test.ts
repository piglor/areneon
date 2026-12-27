// Two handlers of one event that Speed alone would order: the reviewed pairs, the battles built for them, and what counts as reached.
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { beforeAll, describe, expect, it } from "vitest";
import type { PokemonSet } from "@areneon/showdown-bridge";
import { traceOf } from "../src/differential-battle.ts";
import type { SourceDex } from "../src/differential-changed-source.ts";
import { bothCollected, causesOf, type EqualPair, equalPairName, fallenPairs, loadEqualPairs, type Recipe, recipeActor, withCauses } from "../src/differential-equal-pairs.ts";
import { combinationName, reachedOf, type TargetedPool, targetedPool, targetedSpec } from "../src/differential-targeted.ts";
import { loadItems, loadRoster, loadTargetedList } from "../src/differential-targeted-list.ts";
import { armPoolDetail } from "../src/native-engine-arm-cli.ts";
import { engine } from "./support.ts";

const list = loadTargetedList(engine);
const MAXIMUM_TURNS = 20;

// The three faults the group was made for: an event left out at one of its causes, or run where the engine runs none.
const AFTERMATH = "equal Damage > damp:Any > damp:Any by aftermath";
const DOWNLOAD = "equal ModifyBoost > unaware:Any > unaware:Any by download";
const HEAL_PULSE = "equal TryHeal > liquidooze:Source > ripen:own by healpulse";
const SHELL_BELL = "equal TryHeal > liquidooze:Source > ripen:own by shellbell";

const written = (value: unknown): string => {
  const file = join(mkdtempSync(join(tmpdir(), "equal-pairs-")), "pairs.json");
  writeFileSync(file, JSON.stringify(value));
  return file;
};

const dexOf = (): SourceDex => {
  const root = (engine.sim as unknown as { Dex: { mod(name: string): SourceDex; formats: { get(id: string): { mod: string } } } }).Dex;
  return root.mod(root.formats.get(list.format_id).mod);
};

describe("the list of equal pairs", () => {
  it("names what brings each handler, or why the two never meet", () => {
    const { pairs, apart } = loadEqualPairs();
    const names = [...pairs.map(equalPairName), ...Object.keys(apart)];
    expect(new Set(names).size).toBe(names.length);
    expect(pairs.length).toBeGreaterThan(500);
    for (const reason of Object.values(apart)) expect(reason).not.toBe("");
    for (const { from_a, from_b } of pairs) for (const from of [from_a, from_b]) expect(Object.keys(from)).toHaveLength(1);
  });

  it("gives an ability that only one species has, and that meets itself on one side, a battle in which an ally takes it over", () => {
    const dex = dexOf();
    const species = (ability: string): number => new Set(loadRoster(engine).filter((r) => r.abilities.includes(ability)).map((r) => (dex.species.get(r.id) as unknown as { num: number }).num)).size;
    // Handlers of a target's own side, or of the side against it: two of them stand beside each other.
    const beside = loadEqualPairs().pairs.filter((p) => p.a === p.b && /:(Ally|Foe)$/.test(p.a) && p.from_a.ability !== undefined && species(p.from_a.ability) === 1);
    expect(beside.map((p) => p.a)).toEqual(expect.arrayContaining(["steelyspirit:Ally", "shadowtag:Foe", "armortail:Foe", "queenlymajesty:Foe"]));
    expect(beside.filter((p) => p.recipe === undefined).map(equalPairName)).toEqual([]);
  });

  it("refuses a pair with neither", () => {
    expect(() => loadEqualPairs(written({ pairs: [{ event: "Damage", a: "x:own", b: "y:own" }] }))).toThrow("nor a reason");
    expect(loadEqualPairs(written({ pairs: [{ event: "Damage", a: "x:own", b: "y:own", no: "one ability each" }] }), written({ recipes: [] }))).toEqual({ pairs: [], apart: { "equal Damage > x:own > y:own": "one ability each" } });
  });

  it("adds the recipes to their pairs, and refuses one for no pair", () => {
    const pair = { event: "Damage", a: "x:own", b: "y:own", from_a: { ability: "x" }, from_b: { ability: "y" } };
    const recipe: Recipe = { p1: [], p2: [], turns: [["pass", null]] };
    expect(loadEqualPairs(written({ pairs: [pair] }), written({ recipes: [{ event: "Damage", a: "x:own", b: "y:own", ...recipe }] })).pairs).toEqual([{ ...pair, recipe }]);
    expect(() => loadEqualPairs(written({ pairs: [pair] }), written({ recipes: [{ event: "Heal", a: "x:own", b: "y:own", ...recipe }] }))).toThrow("no pair of the list");
    // One that names a cause is for the pair with that cause alone.
    const caused = { ...pair, cause: { move: "z" } };
    expect(loadEqualPairs(written({ pairs: [pair, caused] }), written({ recipes: [{ event: "Damage", a: "x:own", b: "y:own", cause: { move: "z" }, ...recipe }] })).pairs).toEqual([pair, { ...caused, recipe }]);
    expect(loadEqualPairs().pairs.filter((p) => p.recipe !== undefined).length).toBeGreaterThan(50);
  });

  it("takes who acts after its own move, and what can knock it out before, from the engine", () => {
    const names = fallenPairs(dexOf(), loadRoster(engine), loadItems(engine)).map(equalPairName);
    expect(names).toEqual(expect.arrayContaining(["fallen user > magician:own > destinybond", "fallen user > shellbell:own > explosion", "fallen user > lifeorb:own > rockyhelmet", "fallen user > shellbell:own > doubleedge", "fallen user > lifeorb:own > spikyshield"]));
    expect(names.filter((name) => / > (protect|banefulbunker)$/.test(name))).toEqual([]);
    expect(names.filter((name) => name.includes("healingwish"))).toEqual([]);
  });

  it("takes the causes of an event from the engine's own code", () => {
    const dex = dexOf();
    const of = (event: string): unknown[] => causesOf(dex, loadRoster(engine), loadItems(engine), event);
    expect(of("Damage")).toEqual(expect.arrayContaining([{ ability: "aftermath" }, { item: "rockyhelmet" }, { move: "bravebird" }]));
    expect(of("TryHeal")).toEqual(expect.arrayContaining([{ item: "shellbell" }, { move: "healpulse" }, { move: "drainpunch" }]));
    expect(of("ModifyBoost")).toContainEqual({ ability: "download" });
    // A guard against a status only has a handler of that name; it gives none.
    expect(of("SetStatus")).toEqual(expect.arrayContaining([{ ability: "static" }, { move: "toxicspikes" }, { item: "flameorb" }]));
    for (const guard of [{ ability: "insomnia" }, { ability: "flowerveil" }, { move: "mistyterrain" }, { move: "safeguard" }]) expect(of("SetStatus")).not.toContainEqual(guard);
    expect(of("Residual")).toEqual([]);
  });

  it("asks a pair once however its event comes, and once per cause", () => {
    const pair: EqualPair = { event: "TryHeal", a: "x:own", b: "y:own", from_a: { ability: "x" }, from_b: { item: "y" } };
    expect(withCauses([pair, { ...pair, event: "Faint" }], { TryHeal: [{ move: "roost" }, { ability: "z" }] }).map(equalPairName)).toEqual(["equal TryHeal > x:own > y:own", "equal TryHeal > x:own > y:own by roost", "equal TryHeal > x:own > y:own by z", "equal Faint > x:own > y:own"]);
  });
});

describe("whether both handlers were collected", () => {
  const pair: EqualPair = { event: "Damage", a: "x:own", b: "y:Any", from_a: { ability: "x" }, from_b: { ability: "y" } };
  const [own, any] = [(): void => undefined, (): void => undefined];
  const one = { effect: { id: "x", onDamage: own }, callback: own, effectHolder: { speed: 90 }, order: false as const, priority: 0, subOrder: 7 };
  const two = { ...one, effect: { id: "y", onAnyDamage: any }, callback: any };

  it("needs equal Speed, and the handler of the right event of each effect", () => {
    expect(bothCollected([one, two], pair)).toBe(true);
    expect(bothCollected([one, { ...two, effectHolder: { speed: 91 } }], pair)).toBe(false);
    expect(bothCollected([one, { ...two, priority: 1 }], pair)).toBe(false);
    expect(bothCollected([one, { ...two, effect: { id: "y", onDamage: any } }], pair)).toBe(false);
    expect(bothCollected([one], { ...pair, b: "x:own" })).toBe(false);
  });

  it("goes by the place of the target where the engine does", () => {
    const hit: EqualPair = { ...pair, event: "TryHit" };
    const placed = (index: number, speed: number) => ({ effect: { id: "y", onAnyTryHit: any }, callback: any, effectHolder: { speed }, order: false as const, priority: 0, subOrder: 7, index });
    const first = { ...placed(0, 90), effect: { id: "x", onTryHit: own }, callback: own };
    expect(bothCollected([first, placed(0, 50)], hit)).toBe(true);
    expect(bothCollected([first, placed(1, 90)], hit)).toBe(false);
  });
});

describe("the player of a recipe", () => {
  type Asked = Parameters<ReturnType<typeof recipeActor>>[0];
  const recipe: Recipe = { p1: [], p2: [], turns: [["move rest, move 1", null], ["move rest, switch 3", "move 1, move 1", ["switch 4, pass", null]], ["move surf, move 1", null]] };
  const asked = (choices: string[], request: object = { active: [{ moves: [{ id: "protect" }, { id: "rest" }] }, { moves: [{ id: "protect" }] }] }): Asked => ({ legal: { choices, pending: [] }, request }) as unknown as Asked;

  it("plays its choices by the names of the moves, leaves out what the engine does not offer, and then plays on", () => {
    const actor = recipeActor(recipe, "p1", () => "after");
    expect(actor(asked(["team 2134", "team 1234"], { teamPreview: true }))).toBe("team 1234");
    expect(actor(asked(["move 1, move 1", "move 2, move 1"]))).toBe("move 2, move 1");
    expect(actor(asked(["move 2, move 1"]))).toBe("after");
    expect(actor(asked(["switch 3, pass", "switch 4, pass"], { forceSwitch: [true, false] }))).toBe("switch 4, pass");
    expect(actor(asked(["move 1, move 1"]))).toBe("after");
    expect(actor(asked(["move 2, move 1"]))).toBe("after");
  });
});

describe("the battles for an equal pair", () => {
  let pool: TargetedPool;
  // The pairs asked for here are the slow part of a pool, so nothing can be left out. On a busy runner with coverage on it takes many times as long as alone.
  beforeAll(() => {
    pool = targetedPool(engine, list, armPoolDetail(engine).pool);
  }, 600_000);
  const at = (name: string): number => {
    const index = pool.possible.findIndex((p) => combinationName(p.combination) === name);
    expect(index, name).toBeGreaterThanOrEqual(0);
    return index;
  };
  const reachedIn = async (name: string, battles: number): Promise<number> => {
    let reached = 0;
    for (let k = 0; k < battles; k++) {
      const { spec, combination, seat } = targetedSpec(engine, "equal", pool, at(name) + k * pool.possible.length, MAXIMUM_TURNS);
      const said = reachedOf(engine, pool, spec, await traceOf(engine, spec), combination, seat);
      expect(said.fired).toBe(false);
      if (said.reached) reached += 1;
    }
    return reached;
  };

  it("are a function of the seed and the index, on valid teams, with the sides changing places after the three ways to stand", () => {
    const n = pool.possible.length;
    const of = (k: number) => targetedSpec(engine, "s", pool, at(DOWNLOAD) + k * n, MAXIMUM_TURNS);
    const [a, again] = [of(0), of(0)];
    expect([again.spec.seed, again.spec.teams]).toEqual([a.spec.seed, a.spec.teams]);
    expect([0, 1, 2, 3].map((k) => of(k).seat)).toEqual(["p1", "p1", "p1", "p2"]);
    for (const team of Object.values(a.spec.teams)) expect(engine.sim.TeamValidator.get(a.spec.format_id).validateTeam(structuredClone(team) as PokemonSet[])).toBeNull();
  });

  it("reach the causes the known faults needed", { timeout: 300_000 }, async () => {
    expect(await reachedIn(DOWNLOAD, 6)).toBeGreaterThanOrEqual(3);
    expect(await reachedIn(HEAL_PULSE, 24)).toBeGreaterThanOrEqual(1);
    expect(await reachedIn(SHELL_BELL, 24)).toBeGreaterThanOrEqual(1);
    expect(await reachedIn(AFTERMATH, 40)).toBeGreaterThanOrEqual(1);
  });

  it("reach a pair that needs a recipe, and a user that its own move knocks out", { timeout: 300_000 }, async () => {
    expect(await reachedIn("equal BasePower > steelyspirit:Ally > steelyspirit:Ally", 3)).toBe(3);
    expect(await reachedIn("equal DamagingHit > cursedbody:own > mirrorcoat:own", 3)).toBeGreaterThanOrEqual(2);
    expect(await reachedIn("equal LockMove > lockedmove:own > twoturnmove:own", 3)).toBeGreaterThanOrEqual(2);
    for (const move of ["healbell", "afteryou", "block", "roar", "futuresight"]) expect(await reachedIn(`equal Hit > spikyshield:own > focuspunch:own by ${move}`, 5), move).toBeGreaterThanOrEqual(2);
    expect(await reachedIn("fallen user > shellbell:own > explosion", 5)).toBeGreaterThanOrEqual(2);
  });

  it("reach each event that some way of play brings in a sample of its pairs", { timeout: 600_000 }, async () => {
    for (const event of ["Residual", "SwitchIn", "ModifyAtk", "ModifyDamage", "TryAddVolatile", "DisableMove"]) {
      const names = pool.possible.map((p) => combinationName(p.combination)).filter((name) => name.startsWith(`equal ${event} `));
      let reached = 0;
      for (let k = 0; k < 4; k++) reached += await reachedIn(names[Math.floor((k * names.length) / 4)] as string, 3);
      expect(reached, event).toBeGreaterThan(0);
    }
  });
});
