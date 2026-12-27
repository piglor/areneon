import { beforeAll, describe, expect, it } from "vitest";
import type { BattleTrace } from "@areneon/differential/battle";
import type { PokemonSet } from "@areneon/showdown-bridge";
import { traceOf } from "../src/differential-battle.ts";
import { buildable, readSourceReached, type SourceChange, sourceChangeName, sourceChanges, sourceParts } from "../src/differential-changed-source.ts";
import { combinationName, reachedOf, type TargetedPool, targetedPool, targetedSpec } from "../src/differential-targeted.ts";
import { loadRoster, loadTargetedList, type TargetedList } from "../src/differential-targeted-list.ts";
import { armPoolDetail } from "../src/native-engine-arm-cli.ts";
import { engine } from "./support.ts";

const list = loadTargetedList(engine);
const lists = list.changed_sources;
// These tests ask for the ways a source changes and for nothing else. The other combinations take most of the time a pool takes, so it is made without them.
const only: TargetedList = { ...list, second_hit_abilities: [], multi_hit: [], spread: [], equal_handlers: { ...list.equal_handlers, pairs: [], fallen: [] } };

// The kinds that a reading of the engines found before any battle did.
const GUARD = "banefulbunker > given ability:infiltrator > safeguard";
const PRIORITY = "grassyglide > refreshed ability:protean > from type:Flying > quickguard";
const TAKEN = "sparklingaria > received ability:receiver > gains ability:sheerforce";
const STONE = "magician > gained item:delphoxite";
const BOUNCED = "outrage > bounced ability:magicbounce > wideguard";
// Moves that work only as the first one after coming in, or only at a target that is about to attack.
const ENTERING = "fakeout > retyped ability:protean > from type:Dark > psychicterrain";
const ANSWERING = "suckerpunch > refreshed ability:libero > from type:Fighting > wideguard";
const KNOWN = [GUARD, PRIORITY, TAKEN, STONE, BOUNCED, ENTERING, ANSWERING];
const INSTRUCTED = "ragingfury > repeated > protect";

let pool: TargetedPool;
beforeAll(() => {
  pool = targetedPool(engine, only, armPoolDetail(engine).pool);
}, 120_000);

describe("the lists for a changed source", () => {
  it("hold what the known kinds need, all read from the engine", () => {
    expect(lists.exchange_moves).toEqual(["skillswap"]);
    expect(lists.carried_abilities).toEqual(expect.arrayContaining(["infiltrator", "prankster", "protean"]));
    expect(lists.priority_abilities).toEqual(["galewings", "prankster"]);
    expect(lists.effect_moves).toEqual(expect.arrayContaining(["banefulbunker", "spikyshield", "toxic", "yawn"]));
    // A guard that only blocks acts on nobody.
    expect(lists.effect_moves).not.toContain("protect");
    expect(lists.effect_shields).toEqual(["safeguard", "substitute"]);
    expect(lists.start_shields).toEqual(["psychicterrain", "quickguard", "wideguard"]);
    expect(lists.start_fields).toEqual({ expandingforce: "psychicterrain", grassyglide: "grassyterrain" });
    expect([lists.retyping_abilities, lists.inheriting_abilities, lists.status_items]).toEqual([["libero", "protean"], ["receiver"], ["flameorb", "toxicorb"]]);
    expect(lists.inherited_abilities).toContain("sheerforce");
    expect(lists.ally_moves).toContain("sparklingaria");
  });

  it("hold the moves that work only as the first one, and those that need a target about to attack, with such attacks", () => {
    expect(lists.first_moves).toEqual(["fakeout", "firstimpression"]);
    expect(Object.keys(lists.answering_moves)).toEqual(["suckerpunch", "upperhand"]);
    expect(lists.answering_moves.suckerpunch).toContain("bodyslam");
    expect(lists.answering_moves.suckerpunch).not.toContain("quickattack");
    expect(lists.answering_moves.upperhand).toContain("quickattack");
    expect(lists.answering_moves.upperhand).not.toEqual(expect.arrayContaining(["bodyslam", "suckerpunch"]));
  });

  it("hold what gives an item, and the items that change a choice or a later turn", () => {
    expect(lists.gain_moves).toEqual(["covet", "switcheroo", "thief", "trick"]);
    expect(lists.gain_abilities).toEqual({ striking: ["magician"], struck: ["pickpocket"], ally: ["symbiosis"] });
    expect(lists.asks_the_item).toEqual(["covet", "switcheroo", "symbiosis", "thief", "trick"]);
    expect(lists.gained_items).toEqual(expect.arrayContaining(["assaultvest", "choicescarf", "delphoxite", "shedshell", "sitrusberry"]));
    expect(lists.gained_items).not.toContain("leftovers");
    expect(lists.spent_items).toEqual({ normalgem: "Normal" });
  });

  it("hold what makes a user move twice in a turn, and the guards that end a rampage", () => {
    expect([lists.repeating_moves, lists.bouncing_abilities]).toEqual([["instruct"], ["magicbounce"]]);
    expect(lists.rampages).toEqual(["outrage", "petaldance", "ragingfury", "thrash"]);
    expect(lists.repeated_moves).toEqual(expect.arrayContaining([...lists.rampages, "electroshot", "glaiverush", "hyperbeam"]));
    expect(lists.choice_items).toEqual(["choiceband", "choicescarf", "choicespecs"]);
    expect(lists.guards).toEqual(["banefulbunker", "kingsshield", "protect", "quickguard", "spikyshield", "wideguard"]);
    expect([lists.guards_of_priority, lists.guards_of_spread, lists.guards_of_damage]).toEqual([["quickguard"], ["wideguard"], ["kingsshield"]]);
    expect(lists.bounced_moves).toEqual(["corrosivegas", "cottonspore", "stringshot", "sweetscent"]);
  });

  it("ask for a second move only where a guard can stop it, and once for a move that is refused", () => {
    const roster = buildable(pool.dex, loadRoster(engine));
    const able = (move: string, guard = "", item = ""): boolean => sourceParts(pool.dex, lists, roster, { by: "repeated", move, item, guard }) !== undefined;
    expect([able("ragingfury", "protect"), able("ragingfury", "kingsshield"), able("ragingfury", "", "choiceband")]).toEqual([true, true, true]);
    expect([able("ragingfury", "wideguard"), able("ragingfury", "quickguard"), able("roost", "protect")]).toEqual([false, false, false]);
    expect([able("outrage"), able("outrage", "protect"), able("outrage", "", "choiceband")]).toEqual([true, false, false]);
    const back = (guard: string): boolean => sourceParts(pool.dex, lists, roster, { by: "bounced", ability: "magicbounce", move: "outrage", guard }) !== undefined;
    expect([back("protect"), back("wideguard"), back("quickguard"), back("kingsshield")]).toEqual([true, true, false, false]);
  });

  it("name every way once, and the known ones can be formed", () => {
    const names = sourceChanges(lists).map(sourceChangeName);
    expect(new Set(names).size).toBe(names.length);
    expect(pool.possible.length).toBeGreaterThan(1000);
    expect(pool.possible.every((p) => p.combination.source !== undefined)).toBe(true);
    expect(pool.possible.map((p) => combinationName(p.combination))).toEqual(expect.arrayContaining([...KNOWN, INSTRUCTED]));
  });

  it("drop a way whose shield would end the terrain the move asks for, a stone its taker would refuse, and one nobody can play", () => {
    const roster = buildable(pool.dex, loadRoster(engine));
    expect(roster.some((s) => s.id === "gengarmega")).toBe(false);
    const glide = { by: "refreshed", ability: "protean", move: "grassyglide", type: "Flying" } as const;
    expect(sourceParts(pool.dex, lists, roster, { ...glide, shield: "psychicterrain" })).toBeUndefined();
    expect(sourceParts(pool.dex, lists, roster, { ...glide, shield: "quickguard" })).toBeDefined();
    expect(sourceParts(pool.dex, lists, [], { ...glide, shield: "quickguard" })).toBeUndefined();
    expect(sourceParts(pool.dex, lists, roster, { by: "gained", means: "thief", item: "delphoxite" })).toBeUndefined();
    // Only Primarina has the move and the ability, and a team holds one of it.
    const aria = { by: "received", ability: "receiver", move: "sparklingaria" } as const;
    expect(sourceParts(pool.dex, lists, roster, { ...aria, gained: "liquidvoice" })).toBeUndefined();
    expect(sourceParts(pool.dex, lists, roster, { ...aria, gained: "sheerforce" })).toBeDefined();
    const stone = sourceParts(pool.dex, lists, roster, { by: "gained", means: "magician", item: "delphoxite" });
    expect(stone?.candidates.user.map((c) => c.species.id)).toEqual(["delphox"]);
    // The holder must not be the species the stone belongs to: it could not lose it.
    expect(stone?.candidates.swapper.map((c) => c.species.id)).not.toContain("delphox");
  });
});

describe("the battles for a changed source", () => {
  const at = (name: string): number => pool.possible.findIndex((p) => combinationName(p.combination) === name);
  const reachedAt = async (seed: string, index: number): Promise<boolean> => {
    const { spec, combination, seat } = targetedSpec(engine, seed, pool, index, 20);
    const said = reachedOf(engine, pool, spec, await traceOf(engine, spec), combination, seat);
    expect(said.fired).toBe(false);
    return said.reached;
  };

  it("are a function of the seed and the index, on valid teams, with the sides changing places", () => {
    const index = at(GUARD);
    const [a, again, later] = [targetedSpec(engine, "s", pool, index, 20), targetedSpec(engine, "s", pool, index, 20), targetedSpec(engine, "s", pool, index + pool.possible.length, 20)];
    expect([again.spec.seed, again.spec.teams]).toEqual([a.spec.seed, a.spec.teams]);
    expect([a.seat, later.seat]).toEqual(["p1", "p2"]);
    for (const team of Object.values(a.spec.teams)) expect(engine.sim.TeamValidator.get(a.spec.format_id).validateTeam(structuredClone(team) as PokemonSet[])).toBeNull();
  });

  it("reach the known kinds often", { timeout: 300_000 }, async () => {
    for (const name of KNOWN) {
      let reached = 0;
      for (let k = 0; k < 8; k++) if (await reachedAt("reach", at(name) + k * pool.possible.length)) reached += 1;
      expect(reached, name).toBeGreaterThanOrEqual(3);
    }
  });

  it("reach a rampage that is repeated into a guard, which needs the right random target", { timeout: 300_000 }, async () => {
    let reached = 0;
    for (let k = 0; k < 24 && reached === 0; k++) if (await reachedAt("reach", at(INSTRUCTED) + k * pool.possible.length)) reached += 1;
    expect(reached).toBe(1);
  });

  it("reach each way in a sample of its combinations", { timeout: 300_000 }, async () => {
    for (const by of ["given", "retyped", "refreshed", "received", "gained", "repeated", "bounced"]) {
      const of = pool.possible.flatMap((p, i) => (p.combination.source?.by === by ? [i] : []));
      let reached = 0;
      for (let k = 0; k < 10; k++) if (await reachedAt("ways", of[Math.floor((k * of.length) / 10)] as number)) reached += 1;
      expect(reached, by).toBeGreaterThan(0);
    }
  });
});

describe("whether a battle reached its way", () => {
  const LEADS = ["|switch|p1a: U|U, L50|100/100", "|switch|p1b: A|A, L50|100/100", "|switch|p2a: S|S, L50|100/100", "|switch|p2b: P|P, L50|100/100"];
  const reached = (change: SourceChange, ...lines: string[]): boolean => readSourceReached(pool.dex, lists, { steps: [{ channels: { p1: [...LEADS, ...lines], p2: [] } }] } as unknown as BattleTrace, change, "p1");
  const TO_SWAPPER = "|-activate|p2a: S|Skill Swap|||[of] p2b: P";
  const TO_USER = "|-activate|p2a: S|Skill Swap|Infiltrator|Limber|[of] p1a: U";
  const UP = "|-sidestart|p2: x|Safeguard";

  it("given: with the ability passed on and the shield up; a guard must be met too", () => {
    const toxic: SourceChange = { by: "given", ability: "infiltrator", move: "toxic", shield: "safeguard" };
    const use = "|move|p1a: U|Toxic|p2a: S";
    expect(reached(toxic, TO_SWAPPER, TO_USER, UP, use)).toBe(true);
    expect(reached(toxic, TO_SWAPPER, UP, use)).toBe(false);
    expect(reached(toxic, TO_SWAPPER, TO_USER, use)).toBe(false);
    expect(reached(toxic, TO_SWAPPER, TO_USER, UP, "|-sideend|p2: x|Safeguard", use)).toBe(false);
    // The ability goes on to the next holder, and one that comes in later has its own.
    expect(reached(toxic, TO_SWAPPER, TO_USER, TO_USER, UP, use)).toBe(false);
    expect(reached(toxic, TO_SWAPPER, TO_USER, UP, "|switch|p1a: V|V, L50|100/100", use)).toBe(false);
    const bunker: SourceChange = { ...toxic, move: "banefulbunker" };
    const guard = ["|move|p1a: U|Baneful Bunker|p1a: U", "|move|p2b: P|Tackle|p1a: U"];
    expect(reached(bunker, TO_SWAPPER, TO_USER, UP, ...guard)).toBe(false);
    expect(reached(bunker, TO_SWAPPER, TO_USER, UP, ...guard, "|-activate|p1a: U|move: Protect")).toBe(true);
    expect(reached(bunker, TO_SWAPPER, TO_USER, UP, ...guard, "|turn|5", "|-activate|p1a: U|move: Protect")).toBe(false);
  });

  it("retyped and refreshed: with the type changed in that use, under a shield of that turn or a terrain", () => {
    const own = "|-activate|p1b: A|Skill Swap|||[of] p1a: U";
    const jet: SourceChange = { by: "retyped", ability: "protean", move: "aquajet", type: "Ice", shield: "quickguard" };
    const guard = "|-singleturn|p2a: S|Quick Guard";
    const use = ["|move|p1a: U|Aqua Jet|p2a: S", "|-start|p1a: U|typechange|Water|[from] ability: Protean"];
    expect(reached(jet, own, guard, ...use)).toBe(true);
    expect(reached(jet, own, guard, use[0] as string)).toBe(false);
    expect(reached(jet, own, guard, "|turn|3", ...use)).toBe(false);
    expect(reached(jet, own, "|move|p1a: U|Calm Mind|p1a: U", guard, ...use)).toBe(false);
    const terrain: SourceChange = { ...jet, shield: "psychicterrain" };
    expect(reached(terrain, own, "|-fieldstart|move: Psychic Terrain", "|turn|3", ...use)).toBe(true);
    expect(reached(terrain, own, "|-fieldstart|move: Psychic Terrain", "|-fieldstart|move: Misty Terrain", ...use)).toBe(false);
    const again: SourceChange = { ...jet, by: "refreshed" };
    expect(reached(again, guard, ...use)).toBe(false);
    expect(reached(again, TO_USER, TO_USER, guard, ...use)).toBe(true);
  });

  it("retyped by a move that works only as the first one: the user comes in before the ability, not after it", () => {
    const own = "|-activate|p1b: A|Skill Swap|||[of] p1a: U";
    const comes = "|switch|p1a: U|U, L50|100/100";
    const claws: SourceChange = { by: "retyped", ability: "protean", move: "fakeout", type: "Dark", shield: "quickguard" };
    const use = ["|-singleturn|p2a: S|Quick Guard", "|move|p1a: U|Fake Out|p2a: S", "|-start|p1a: U|typechange|Normal|[from] ability: Protean"];
    expect(reached(claws, comes, own, ...use)).toBe(true);
    expect(reached(claws, own, comes, ...use)).toBe(false);
    expect(reached({ ...claws, move: "quickattack" }, comes, own, ...use.map((l) => l.replace("Fake Out", "Quick Attack")))).toBe(false);
  });

  it("received: with the ability of the ally taken in the use of the move", () => {
    const aria: SourceChange = { by: "received", ability: "receiver", move: "sparklingaria", gained: "sheerforce" };
    const use = ["|move|p1a: U|Sparkling Aria|p2a: S|[spread] p1b,p2a,p2b", "|-damage|p1b: A|0 fnt", "|faint|p1b: A"];
    const takes = "|-ability|p1a: U|Sheer Force|Receiver|[from] ability: Receiver|[of] p1b: A";
    expect(reached(aria, TO_SWAPPER, TO_USER, ...use, takes)).toBe(true);
    expect(reached(aria, TO_SWAPPER, TO_USER, ...use)).toBe(false);
    expect(reached(aria, TO_SWAPPER, TO_USER, ...use, "|move|p2a: S|Tackle|p1a: U", takes)).toBe(false);
    expect(reached(aria, TO_SWAPPER, TO_USER, "|move|p1a: U|Haze|p1a: U", ...use, takes)).toBe(true);
  });

  it("gained: with the item brought by its means, and another turn asked with it", () => {
    const stone: SourceChange = { by: "gained", means: "magician", item: "delphoxite" };
    const takes = "|-item|p1a: U|Delphoxite|[from] ability: Magician|[of] p2a: S";
    expect(reached(stone, takes, "|turn|2")).toBe(true);
    expect(reached(stone, takes)).toBe(false);
    expect(reached(stone, takes.replace("Magician", "Pickpocket"), "|turn|2")).toBe(false);
    expect(reached(stone, takes, "|faint|p1a: U", "|turn|2")).toBe(false);
    expect(reached(stone, takes, "|-enditem|p1a: U|Delphoxite", "|turn|2")).toBe(false);
    expect(reached({ by: "gained", means: "trick", item: "choicescarf" }, "|-item|p1a: U|Choice Scarf|[from] move: Trick", "|turn|2")).toBe(true);
    const passed: SourceChange = { by: "gained", means: "symbiosis", item: "sitrusberry" };
    expect(reached(passed, "|-activate|p1b: A|ability: Symbiosis|Sitrus Berry|[of] p1a: U", "|turn|2")).toBe(true);
    expect(reached(passed, "|-activate|p2b: P|ability: Symbiosis|Sitrus Berry|[of] p2a: S", "|turn|2")).toBe(false);
  });

  it("repeated: with the second use in the same turn, stopped by the guard if there is one", () => {
    const fury: SourceChange = { by: "repeated", move: "ragingfury", item: "", guard: "protect" };
    const first = "|move|p1a: U|Raging Fury|p2a: S";
    const asks = "|move|p1b: A|Instruct|p1a: U";
    const second = "|move|p1a: U|Raging Fury|p2b: P";
    const stops = "|-activate|p2b: P|move: Protect";
    expect(reached(fury, first, asks, second, stops)).toBe(true);
    expect(reached(fury, first, asks, second)).toBe(false);
    expect(reached(fury, first, asks, "|turn|2", second, stops)).toBe(false);
    expect(reached(fury, first, second, stops)).toBe(false);
    // Nothing had begun: the first use was stopped too.
    expect(reached(fury, first, stops, asks, second, stops)).toBe(false);
    expect(reached({ ...fury, guard: "" }, first, asks, second)).toBe(true);
    // For another move the first use may be stopped as well: both have the same target.
    const rush: SourceChange = { by: "repeated", move: "glaiverush", item: "", guard: "protect" };
    const use = "|move|p1a: U|Glaive Rush|p2b: P";
    expect(reached(rush, use, stops, asks, use, stops)).toBe(true);
    // A refused move has no second use; the lines then name no target.
    const beam: SourceChange = { by: "repeated", move: "hyperbeam", item: "", guard: "" };
    expect(reached(beam, "|move|p1a: U|Hyper Beam|p2a: S", "|move|p1b: A|Instruct||[still]")).toBe(true);
    expect(reached(beam, "|move|p1b: A|Instruct||[still]")).toBe(false);
  });

  it("bounced: with a move sent back in the turn of the rampage and stopped by the guard", () => {
    const back: SourceChange = { by: "bounced", ability: "magicbounce", move: "outrage", guard: "wideguard" };
    const first = "|move|p1a: U|Outrage|p2a: S";
    const sent = ["|move|p2a: S|Cotton Spore|p1b: A", "|move|p1a: U|Cotton Spore|p2a: S|[from] ability: Magic Bounce"];
    const stops = "|-activate|p2b: P|move: Wide Guard";
    expect(reached(back, first, ...sent, stops)).toBe(true);
    expect(reached(back, ...sent, stops)).toBe(false);
    expect(reached(back, first, ...sent)).toBe(false);
    expect(reached(back, first, stops, ...sent, stops)).toBe(false);
  });
});
