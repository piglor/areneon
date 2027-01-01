/* eslint-disable @typescript-eslint/no-explicit-any */
import { beforeAll, describe, expect, it } from "vitest";
import { type Engine, loadEngine, type PokemonSet } from "../src/engine.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { loadMechanicsConfig } from "../src/mechanics-config.ts";
import { checkScenario } from "../src/mechanics-scenario.ts";
import { createWorldBuilder, type WorldBuilder, type WorldResult } from "../src/world-builder.ts";
import { loadWorldWriters } from "../src/world-writers.ts";
import { inputAtLastRequest } from "./world-builder-support.ts";

// State a position inherits from EARLIER turns, which the position itself does not show: each battle below is played in the engine, and the
// world built from one player's view must hold what the live battle holds, or be refused.

type Player = "p1" | "p2";
type Teams = Record<Player, PokemonSet[]>;

let engine: Engine;
let builder: WorldBuilder;
beforeAll(() => {
  engine = loadEngine();
  builder = createWorldBuilder({ engine, format_id: GOLDEN_FORMAT, scenario_id: checkScenario(engine, loadMechanicsConfig(GOLDEN_FORMAT)), hp_rounding: "ceil", writers: loadWorldWriters(engine, GOLDEN_FORMAT) });
});

const mon = (species: string, ability: string, item: string, moves: string[]): PokemonSet =>
  ({ name: species, species, item, ability, gender: "", nature: "Hardy", evs: { hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 }, ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 }, level: 50, moves }) as PokemonSet;
const SNORLAX = mon("Snorlax", "Thick Fat", "", ["Protect", "Curse"]);
const WHIMSICOTT = mon("Whimsicott", "Prankster", "", ["Protect", "Memento"]);
const MILOTIC = mon("Milotic", "Marvel Scale", "", ["Protect", "Recover"]);
const INCINEROAR = mon("Incineroar", "Blaze", "", ["Fake Out", "Protect"]);
const GARCHOMP = mon("Garchomp", "Rough Skin", "", ["Protect", "Dragon Claw"]);

const settle = async (): Promise<void> => {
  for (let i = 0; i < 6; i += 1) await new Promise((resolve) => setImmediate(resolve));
};

/** Play the turns (each side's choices; a side with an empty choice waits, as at the replacement of a fainted Pokemon) and return the live battle and the world each player's view gives. */
async function play(teams: Teams, turns: readonly (readonly [string, string])[], seed = 1): Promise<{ live: any; world: (player: Player) => WorldResult }> {
  const sim = engine.sim as any;
  const stream = new sim.BattleStream();
  const streams = sim.getPlayerStreams(stream);
  const channels: Record<Player, string[]> = { p1: [], p2: [] };
  const read = async (from: AsyncIterable<string>, into: string[] | null): Promise<void> => {
    for await (const chunk of from) for (const line of chunk.split("\n")) if (!line.startsWith("|t:|")) into?.push(line);
  };
  void read(streams.p1, channels.p1);
  void read(streams.p2, channels.p2);
  void read(streams.omniscient, null);
  const pack = (team: PokemonSet[]): string => sim.Teams.pack(structuredClone(team));
  streams.omniscient.write([`>start ${JSON.stringify({ formatid: GOLDEN_FORMAT, seed: `sodium,${String(seed).padStart(32, "0")}` })}`, `>player p1 ${JSON.stringify({ name: "p1", team: pack(teams.p1) })}`, `>player p2 ${JSON.stringify({ name: "p2", team: pack(teams.p2) })}`].join("\n"));
  await settle();
  for (const [p1, p2] of [["team 1234", "team 1234"], ...turns]) {
    streams.omniscient.write([p1 === "" ? "" : `>p1 ${p1}`, p2 === "" ? "" : `>p2 ${p2}`].filter((line) => line !== "").join("\n"));
    await settle();
  }
  expect(stream.battle.requestState, "every turn was played").toBe("move");
  expect(stream.battle.turn).toBe(1 + turns.filter(([p1, p2]) => p1 !== "" && p2 !== "").length);
  const world = (player: Player): WorldResult => {
    const lines = channels[player].slice();
    while (lines.at(-1) === "") lines.pop();
    const input = inputAtLastRequest(player, lines, teams[player], teams[player === "p1" ? "p2" : "p1"]);
    expect(input).not.toBeNull();
    return builder.build(input as NonNullable<typeof input>);
  };
  return { live: stream.battle, world };
}

const refusedFor = (result: WorldResult): string | null => (result.kind === "world" ? null : (result.refusal.item ?? result.refusal.code));
const battleOf = (result: WorldResult): any => {
  expect(result.kind === "world" ? null : result.refusal).toBeNull();
  return (result as any).world.battle;
};

describe("an item that counts repeats", () => {
  const teams = (): Teams => ({ p1: [mon("Garchomp", "Rough Skin", "Metronome", ["Dragon Claw", "Protect"]), SNORLAX, mon("Gardevoir", "Synchronize", "", ["Protect", "Calm Mind"]), WHIMSICOTT], p2: [MILOTIC, mon("Mimikyu", "Disguise", "", ["Protect", "Swords Dance"]), INCINEROAR, mon("Aerodactyl", "Pressure", "", ["Protect", "Dragon Claw"])] });
  it("is copied after a hit, and refused when its holder could not move in the turn after it", async () => {
    const claw = ["move 1 1, move 2", "move 2, switch 3"] as const;
    const hit = await play(teams(), [claw]);
    expect(hit.live.sides[0].active[0].moveLastTurnResult).toBe(true);
    expect(battleOf(hit.world("p1")).sides[0].active[0].moveLastTurnResult).toBe(true);
    const flinched = await play(teams(), [claw, ["move 1 1, move 2", "move 2, move 1 1"]]);
    expect(flinched.live.sides[0].active[0].moveLastTurnResult).toBeFalsy();
    for (const player of ["p1", "p2"] as const) expect(refusedFor(flinched.world(player)), player).toBe("start_trigger_restore");
  }, 60_000);
});

describe("an ability it was given", () => {
  it("is refused when the ability keeps a state from its own start (Unnerve), from both seats", async () => {
    const { live, world } = await play({ p1: [mon("Gardevoir", "Trace", "", ["Protect", "Calm Mind"]), SNORLAX, GARCHOMP, WHIMSICOTT], p2: [mon("Aerodactyl", "Unnerve", "", ["Protect", "Dragon Claw"]), mon("Mimikyu", "Disguise", "Sitrus Berry", ["Protect", "Swords Dance"]), MILOTIC, INCINEROAR] }, []);
    expect(live.sides[0].active[0].abilityState.unnerved).toBe(true);
    for (const player of ["p1", "p2"] as const) expect(refusedFor(world(player)), player).toBe("ability_changed");
  }, 60_000);
});

describe("the length of a condition", () => {
  const trick = (clay: "p1" | "p2", moves = ["Trick", "Calm Mind", "Magic Room"]): Teams => ({
    p1: [mon("Gardevoir", "Synchronize", clay === "p1" ? "Light Clay" : "", ["Reflect", "Calm Mind", "Protect"]), SNORLAX, GARCHOMP, WHIMSICOTT],
    p2: [mon("Alakazam", "Inner Focus", clay === "p2" ? "Light Clay" : "", moves), mon("Mimikyu", "Disguise", "", ["Swords Dance", "Protect"]), MILOTIC, INCINEROAR],
  });
  const reflect = (battle: any): number => battle.sides.find((side: any) => side.id === "p1").sideConditions.reflect.duration;

  it("is the one of the item its source held then, whatever it holds now and wherever it is", async () => {
    for (const clay of ["p1", "p2"] as const) {
      const turns: [string, string][] = [["move 1, move 2", "move 2, move 1"], ["move 2, move 2", "move 1 1, move 1"]];
      for (const more of [[], [["switch 3, move 2", "move 2, move 1"]] as [string, string][]]) {
        const { live, world } = await play(trick(clay), [...turns, ...more]);
        for (const player of ["p1", "p2"] as const) expect(reflect(battleOf(world(player))), `${clay} ${more.length} ${player}`).toBe(reflect(live));
      }
    }
  }, 120_000);

  it("is taken without giving the source an item it has used up: a Seed works once", async () => {
    const { live, world } = await play({ p1: [mon("Raichu", "Static", "Electric Seed", ["Electric Terrain", "Protect"]), SNORLAX, GARCHOMP, WHIMSICOTT], p2: [MILOTIC, mon("Mimikyu", "Disguise", "", ["Swords Dance", "Protect"]), INCINEROAR, mon("Aerodactyl", "Unnerve", "", ["Protect", "Dragon Claw"])] }, [["move 1, move 2", "move 2, move 1"], ["move 2, move 2", "move 2, move 1"]]);
    const raichu = live.sides[0].active[0];
    expect([raichu.item, raichu.boosts.def, live.field.terrain]).toEqual(["", 1, "electricterrain"]);
    for (const player of ["p1", "p2"] as const) {
      const copy = battleOf(world(player));
      const mine = copy.sides.find((side: any) => side.id === "p1").active[0];
      expect([mine.item, mine.boosts.def, copy.field.terrainState.duration], player).toEqual(["", 1, live.field.terrainState.duration]);
    }
  }, 60_000);

  /** The copy holds the live length, or is refused because its items are not the ones the log shows moved. */
  const sameLength = (world: (player: Player) => WorldResult, owner: Player, left: (battle: any) => number, live: any, where: string): void => {
    for (const player of ["p1", "p2"] as const) {
      const result = world(player);
      if (result.kind === "world") expect(left(result.world.battle), `${where} ${player}`).toBe(left(live));
      else expect([player === owner, result.refusal.item], `${where} ${player}`).toEqual([false, "item_replaced"]);
    }
  };

  it("follows an item another Pokemon took, which only the taker's line names (Covet, Magician)", async () => {
    for (const [taker, first] of [[mon("Snorlax", "Thick Fat", "", ["Curse", "Covet"]), "move 2 1, move 1"], [mon("Klefki", "Magician", "", ["Protect", "Dazzling Gleam"]), "move 2, move 2"]] as const) {
      const { live, world } = await play({ p1: [mon("Raichu", "Static", "Light Clay", ["Facade", "Reflect"]), mon("Gardevoir", "Synchronize", "", ["Protect", "Calm Mind"]), GARCHOMP, WHIMSICOTT], p2: [taker, mon("Mimikyu", "Disguise", "", ["Swords Dance", "Protect"]), MILOTIC, INCINEROAR] }, [["move 1 2, move 2", first], ["move 2, move 2", "move 1, move 1"]]);
      expect(live.sides[1].active[0].item, taker.species).toBe("lightclay");
      sameLength(world, "p1", reflect, live, taker.species);
    }
  }, 60_000);

  it("follows an item an ally passed on (Symbiosis), for the one that gave it and the one that got it", async () => {
    for (const second of ["move 2, move 3", "move 1, move 2"]) {
      const { live, world } = await play({ p1: [mon("Oranguru", "Symbiosis", "Heat Rock", ["Calm Mind", "Sunny Day"]), mon("Lucario", "Inner Focus", "White Herb", ["Close Combat", "Sunny Day", "Protect"]), mon("Gardevoir", "Synchronize", "", ["Protect", "Calm Mind"]), WHIMSICOTT], p2: [mon("Incineroar", "Blaze", "", ["Swords Dance", "Protect"]), mon("Mimikyu", "Disguise", "", ["Swords Dance", "Protect"]), MILOTIC, SNORLAX] }, [["move 1, move 1 1", "move 1, move 1"], [second, "move 1, move 1"]]);
      expect(live.sides[0].active[1].item).toBe("heatrock");
      sameLength(world, "p1", (battle) => battle.field.weatherState.duration, live, second);
    }
  }, 60_000);

  it("is not misled by a second line for a berry that is long gone: one that weakened a hit, or that Cud Chew eats again", async () => {
    const sun = (battle: any): number => battle.field.weatherState.duration;
    const passed: Teams = { p1: [mon("Oranguru", "Symbiosis", "Heat Rock", ["Calm Mind", "Protect"]), mon("Whimsicott", "Infiltrator", "Occa Berry", ["Sunny Day", "Memento", "Cotton Guard"]), mon("Gardevoir", "Synchronize", "", ["Protect", "Calm Mind"]), GARCHOMP], p2: [mon("Incineroar", "Blaze", "", ["Flamethrower", "Swords Dance"]), mon("Mimikyu", "Disguise", "", ["Swords Dance", "Protect"]), MILOTIC, SNORLAX] };
    const set: [string, string][] = [["move 1, move 3", "move 1 2, move 1"], ["move 1, move 1", "move 2, move 1"]];
    const chewed: Teams = { p1: [mon("Farigiraf", "Cud Chew", "Lum Berry", ["Calm Mind", "Reflect"]), mon("Gardevoir", "Synchronize", "Light Clay", ["Calm Mind", "Trick"]), GARCHOMP, SNORLAX], p2: [mon("Gengar", "Cursed Body", "", ["Will-O-Wisp", "Protect", "Nasty Plot"]), mon("Kingambit", "Defiant", "", ["Swords Dance", "Kowtow Cleave"]), MILOTIC, INCINEROAR] };
    const screen: [string, string][] = [["move 1, move 1", "move 1 1, move 1"], ["move 1, move 2 -1", "move 3, move 1"], ["move 2, move 1", "move 3, move 1"]];
    const alive = await play(passed, set);
    sameLength(alive.world, "p1", sun, alive.live, "weakened");
    const gone = await play(passed, [...set, ["move 1, move 2 2", "move 2, move 1"], ["pass, switch 3", ""]]);
    expect(gone.live.sides[0].pokemon.find((m: any) => m.name === "Whimsicott").fainted).toBe(true);
    sameLength(gone.world, "p1", sun, gone.live, "weakened, fainted since");
    const again = await play(chewed, screen, 2);
    expect(again.live.sides[0].active[0].item).toBe("lightclay");
    sameLength(again.world, "p1", reflect, again.live, "eaten again");
  }, 60_000);

  it("is refused when the item came or went in the turn it began and the item matters", async () => {
    const { world } = await play(trick("p2"), [["move 1, move 2", "move 1 1, move 1"]]);
    for (const player of ["p1", "p2"] as const) expect(refusedFor(world(player)), player).toBe("condition_duration");
  }, 60_000);

  it("is refused after a Magic Room when the source's item matters, and copied when it does not", async () => {
    const turns: [string, string][] = [["move 1, move 2", "move 3, move 1"]];
    for (const player of ["p1", "p2"] as const) {
      expect(refusedFor((await play(trick("p1"), turns)).world(player)), player).toBe("condition_duration");
      const { live, world } = await play(trick("p2"), turns);
      expect(reflect(battleOf(world(player))), player).toBe(reflect(live));
    }
  }, 120_000);
});

describe("the PP of a Pokemon that must recharge", () => {
  const teams = (): Teams => ({ p1: [mon("Garchomp", "Rough Skin", "", ["Hyper Beam", "Protect"]), SNORLAX, mon("Gardevoir", "Synchronize", "", ["Protect", "Calm Mind"]), WHIMSICOTT], p2: [MILOTIC, mon("Mimikyu", "Disguise", "", ["Spite", "Protect"]), INCINEROAR, mon("Aerodactyl", "Unnerve", "", ["Protect", "Dragon Claw"])] });
  it("is one use less than before the move, and refused when a move took more of it", async () => {
    const plain = await play(teams(), [["move 1 1, move 2", "move 2, move 2"]], 2);
    expect(battleOf(plain.world("p1")).sides[0].active[0].moveSlots[0].pp).toBe(plain.live.sides[0].active[0].moveSlots[0].pp);
    const spited = await play(teams(), [["move 1 1, move 2", "move 2, move 1 1"]], 2);
    for (const { live } of [plain, spited]) expect(live.sides[0].active[0].volatiles.mustrecharge).toBeDefined();
    expect(spited.live.sides[0].active[0].moveSlots[0].pp).toBeLessThan(plain.live.sides[0].active[0].moveSlots[0].pp);
    expect(refusedFor(spited.world("p1"))).toBe("locked_moves");
  }, 60_000);
});

describe("a Choice item", () => {
  it("makes no lock for a Pokemon whose own ability keeps its item from working (Klutz)", async () => {
    for (const [ability, locked] of [["Klutz", false], ["Limber", true]] as const) {
      const { live, world } = await play({ p1: [mon("Lopunny", ability, "Choice Scarf", ["Facade", "Protect"]), SNORLAX, GARCHOMP, WHIMSICOTT], p2: [MILOTIC, mon("Mimikyu", "Disguise", "", ["Swords Dance", "Protect"]), INCINEROAR, mon("Aerodactyl", "Unnerve", "", ["Protect", "Dragon Claw"])] }, [["move 1 1, move 2", "move 2, move 1"]]);
      expect(live.sides[0].active[0].volatiles.choicelock !== undefined, ability).toBe(locked);
      for (const player of ["p1", "p2"] as const) expect(battleOf(world(player)).sides.find((side: any) => side.id === "p1").active[0].volatiles.choicelock !== undefined, `${ability} ${player}`).toBe(locked);
    }
  }, 60_000);
});
