/* eslint-disable @typescript-eslint/no-explicit-any */
// The held facts against the engine's own state: scenes in which an item or an ability changes hands, and committed random battles. At every
// request of the viewer each opposing Pokemon's facts are compared with what the engine holds and with the set it was built with. A fact may be
// unknown, never wrong; how many are known is counted, and a planted fault has to be seen.
import { beforeAll, describe, expect, it } from "vitest";
import { createHeldFacts, type HeldFacts, type HeldFactsData } from "../../public-state/src/held-facts.ts";
import { emitted } from "../src/battle-trace.ts";
import type { PokemonSet } from "../src/engine.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { heldFactsData } from "../src/held-facts-data.ts";
import { type Engine, loadEngine } from "../src/index.ts";
import { loadRandomCorpus, playRandomBattle } from "../src/random-corpus.ts";
import { randomLegalActor } from "../src/random-legal.ts";
import { noneKnown, type Plant, sweep, wrong } from "./held-facts-sweep.ts";

let engine: Engine;
let data: HeldFactsData;
beforeAll(() => {
  engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
  data = heldFactsData(engine, GOLDEN_FORMAT);
});

const known = noneKnown();

const set = (species: string, ability: string, moves: string[], item = ""): PokemonSet =>
  ({ name: species, species, item, ability, moves, nature: "Hardy", gender: "", evs: { hp: 32, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 }, ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 }, level: 50 }) as unknown as PokemonSet;
const idle = (species: string, ability: string, item = ""): PokemonSet => set(species, ability, ["Calm Mind", "Protect"], item);
const BENCH = [set("Milotic", "Marvel Scale", ["Recover"]), set("Florges", "Flower Veil", ["Synthesis"])];

/** The foe's two, ours, and the choices of each turn (the foe's, ours). The sets are not all legal: only the lines and the state matter. */
type Scene = [name: string, foe: PokemonSet[], own: PokemonSet[], turns: [string, string][]];
const SCENES: Scene[] = [
  ["Mummy: foe hits its own partner", [set("Snorlax", "Thick Fat", ["Crunch"]), idle("Cofagrigus", "Mummy")], [idle("Clefable", "Magic Guard"), idle("Espeon", "Magic Bounce")], [["move 1 -2, move 1", "move 1, move 1"]]],
  ["Mummy: foe hits our holder", [set("Snorlax", "Thick Fat", ["Crunch"]), idle("Clefable", "Magic Guard")], [idle("Cofagrigus", "Mummy"), idle("Espeon", "Synchronize")], [["move 1 1, move 1", "move 1, move 1"]]],
  ["Wandering Spirit: foe hits our holder", [set("Snorlax", "Thick Fat", ["Crunch"]), idle("Clefable", "Magic Guard")], [idle("Runerigus", "Wandering Spirit"), idle("Espeon", "Synchronize")], [["move 1 1, move 1", "move 1, move 1"]]],
  ["Wandering Spirit: foe hits its own partner", [set("Snorlax", "Thick Fat", ["Crunch"]), idle("Runerigus", "Wandering Spirit")], [idle("Clefable", "Magic Guard"), idle("Espeon", "Synchronize")], [["move 1 -2, move 1", "move 1, move 1"]]],
  ["Skill Swap: ours on the foe", [idle("Snorlax", "Thick Fat"), idle("Clefable", "Magic Guard")], [set("Slowbro", "Oblivious", ["Skill Swap"]), idle("Espeon", "Synchronize")], [["move 1, move 1", "move 1 1, move 1"]]],
  ["Skill Swap: between the two foes", [set("Slowbro", "Oblivious", ["Skill Swap"]), idle("Snorlax", "Thick Fat")], [idle("Clefable", "Magic Guard"), idle("Espeon", "Synchronize")], [["move 1 -2, move 1", "move 1, move 1"]]],
  ["Worry Seed on the foe", [idle("Snorlax", "Thick Fat"), idle("Clefable", "Magic Guard")], [set("Meganium", "Overgrow", ["Worry Seed"]), idle("Espeon", "Synchronize")], [["move 1, move 1", "move 1 1, move 1"]]],
  ["Gastro Acid on the foe", [idle("Snorlax", "Thick Fat"), idle("Clefable", "Magic Guard")], [set("Arbok", "Intimidate", ["Gastro Acid"]), idle("Espeon", "Synchronize")], [["move 1, move 1", "move 1 1, move 1"]]],
  ["Simple Beam on the foe", [idle("Snorlax", "Thick Fat"), idle("Clefable", "Magic Guard")], [set("Audino", "Healer", ["Simple Beam"]), idle("Espeon", "Synchronize")], [["move 1, move 1", "move 1 1, move 1"]]],
  ["Entrainment on the foe", [idle("Snorlax", "Thick Fat"), idle("Clefable", "Magic Guard")], [set("Audino", "Healer", ["Entrainment"]), idle("Espeon", "Synchronize")], [["move 1, move 1", "move 1 1, move 1"]]],
  ["Role Play by the foe", [set("Alakazam", "Inner Focus", ["Role Play"]), idle("Snorlax", "Thick Fat")], [idle("Clefable", "Magic Guard"), idle("Espeon", "Synchronize")], [["move 1 1, move 1", "move 1, move 1"]]],
  ["Trace of the foe", [idle("Gardevoir", "Trace"), idle("Snorlax", "Thick Fat")], [idle("Clefable", "Magic Guard"), idle("Espeon", "Magic Guard")], [["move 1, move 1", "move 1, move 1"]]],
  ["Gengar evolves, then gets Mummy from its partner", [set("Gengar", "Cursed Body", ["Shadow Claw"], "Gengarite"), idle("Cofagrigus", "Mummy")], [idle("Clefable", "Magic Guard"), idle("Espeon", "Synchronize")], [["move 1 -2 mega, move 1", "move 1, move 1"]]],
  ["Gengar gets Mummy, then evolves", [set("Gengar", "Cursed Body", ["Shadow Claw"], "Gengarite"), idle("Cofagrigus", "Mummy")], [idle("Clefable", "Magic Guard"), idle("Espeon", "Synchronize")], [["move 1 -2, move 1", "move 1, move 1"], ["move 1 1 mega, move 1", "move 1, move 1"]]],
  ["Worry Seed on the foe, then it evolves", [set("Gengar", "Cursed Body", ["Shadow Claw"], "Gengarite"), idle("Snorlax", "Thick Fat")], [set("Meganium", "Overgrow", ["Worry Seed"]), idle("Espeon", "Synchronize")], [["move 1 1, move 1", "move 1 1, move 1"], ["move 1 2 mega, move 1", "move 1 2, move 1"]]],
  ["Skill Swap on the foe, then it evolves", [set("Gengar", "Cursed Body", ["Shadow Claw"], "Gengarite"), idle("Snorlax", "Thick Fat")], [set("Slowbro", "Oblivious", ["Skill Swap"]), idle("Espeon", "Synchronize")], [["move 1 1, move 1", "move 1 1, move 1"], ["move 1 2 mega, move 1", "move 1 2, move 1"]]],
  ["Mummy, then the foe leaves and returns", [set("Snorlax", "Thick Fat", ["Crunch"]), idle("Clefable", "Magic Guard")], [idle("Cofagrigus", "Mummy"), idle("Espeon", "Synchronize")], [["move 1 1, move 1", "move 1, move 1"], ["switch 3, move 1", "move 1, move 1"], ["switch 3, move 1", "move 1, move 1"]]],
  ["Skill Swap gives the foe Intimidate, which acts at once", [idle("Snorlax", "Thick Fat"), idle("Clefable", "Magic Guard")], [set("Arbok", "Intimidate", ["Skill Swap"]), idle("Espeon", "Synchronize")], [["move 1, move 1", "move 1 1, move 1"]]],
  ["Wandering Spirit gives our Intimidate-holder's ability away: foe Runerigus hit by us", [idle("Runerigus", "Wandering Spirit"), idle("Clefable", "Magic Guard")], [set("Arbok", "Intimidate", ["Crunch"]), idle("Espeon", "Synchronize")], [["move 1, move 1", "move 1 1, move 1"]]],
  ["Entrainment gives the foe Intimidate", [idle("Snorlax", "Thick Fat"), idle("Clefable", "Magic Guard")], [set("Arbok", "Intimidate", ["Entrainment"]), idle("Espeon", "Synchronize")], [["move 1, move 1", "move 1 1, move 1"]]],
  ["Receiver: the foe's partner faints", [idle("Passimian", "Receiver"), set("Clefable", "Magic Guard", ["Memento"])], [idle("Milotic", "Marvel Scale"), idle("Espeon", "Synchronize")], [["move 1, move 1 1", "move 1, move 1"]]],
  ["Known own ability (Intimidate on entry), then Skill Swap", [idle("Arbok", "Intimidate"), idle("Clefable", "Magic Guard")], [set("Slowbro", "Oblivious", ["Skill Swap"]), idle("Espeon", "Synchronize")], [["move 1, move 1", "move 1 1, move 1"]]],
  ["Bug Bite by the foe, our Sitrus Berry, foe hurt", [set("Beedrill", "Swarm", ["Bug Bite"], "Focus Sash"), idle("Espeon", "Synchronize")], [set("Snorlax", "Thick Fat", ["Crunch"], "Sitrus Berry"), idle("Clefable", "Magic Guard")], [["move 1 2, move 1", "move 1 1, move 1"], ["move 1 1, move 1", "move 1 1, move 1"]]],
  ["Pluck by the foe, our Oran Berry, foe hurt", [set("Altaria", "Natural Cure", ["Pluck"], "Leftovers"), idle("Espeon", "Synchronize")], [set("Snorlax", "Thick Fat", ["Crunch"], "Oran Berry"), idle("Clefable", "Magic Guard")], [["move 1 2, move 1", "move 1 1, move 1"], ["move 1 1, move 1", "move 1 1, move 1"]]],
  ["Bug Bite by the foe, our Lum Berry, foe poisoned", [set("Arbok", "Intimidate", ["Coil"]), set("Beedrill", "Swarm", ["Bug Bite"], "Focus Sash")], [set("Snorlax", "Thick Fat", ["Crunch"], "Lum Berry"), set("Clefable", "Magic Guard", ["Thunder Wave"])], [["move 1, move 1 2", "move 1 1, move 1 2"], ["move 1, move 1 1", "move 1 1, move 1 1"]]],
  ["Fling by us, our Sitrus Berry at the foe", [idle("Slowbro", "Oblivious", "Leftovers"), idle("Espeon", "Synchronize")], [set("Snorlax", "Thick Fat", ["Crunch"]), set("Pikachu", "Static", ["Fling"], "Sitrus Berry")], [["move 1, move 1", "move 1 1, move 1 1"]]],
  ["Fling by us, our Life Orb at the foe", [idle("Slowbro", "Oblivious", "Leftovers"), idle("Espeon", "Synchronize")], [set("Snorlax", "Thick Fat", ["Crunch"]), set("Pikachu", "Static", ["Fling"], "Life Orb")], [["move 1, move 1", "move 1 1, move 1 1"]]],
  ["Fling by the foe at its partner", [set("Pikachu", "Static", ["Fling"], "Sitrus Berry"), idle("Slowbro", "Oblivious", "Leftovers")], [set("Snorlax", "Thick Fat", ["Crunch"]), idle("Clefable", "Magic Guard")], [["move 1 -2, move 1", "move 1 2, move 1"]]],
  ["Trick by us on the foe", [idle("Slowbro", "Oblivious", "Leftovers"), idle("Espeon", "Synchronize")], [set("Alakazam", "Inner Focus", ["Trick"], "Choice Scarf"), idle("Clefable", "Magic Guard")], [["move 1, move 1", "move 1 1, move 1"], ["move 1, move 1", "move 1 1, move 1"]]],
  ["Trick by us, the foe holds nothing", [idle("Slowbro", "Oblivious"), idle("Espeon", "Synchronize")], [set("Alakazam", "Inner Focus", ["Trick"], "Life Orb"), idle("Clefable", "Magic Guard")], [["move 1, move 1", "move 1 1, move 1"]]],
  ["Switcheroo by the foe on us", [set("Persian", "Limber", ["Switcheroo"], "Life Orb"), idle("Espeon", "Synchronize")], [idle("Slowbro", "Oblivious", "Leftovers"), idle("Clefable", "Magic Guard")], [["move 1 1, move 1", "move 1, move 1"]]],
  ["Trick between the two foes", [set("Alakazam", "Inner Focus", ["Trick"], "Choice Scarf"), set("Slowbro", "Oblivious", ["Calm Mind"], "Leftovers")], [set("Snorlax", "Thick Fat", ["Crunch"]), idle("Clefable", "Magic Guard")], [["move 1 -2, move 1", "move 1 2, move 1"], ["move 1 -2, move 1", "move 1 2, move 1"]]],
  ["Thief by the foe", [set("Persian", "Limber", ["Thief"]), idle("Espeon", "Synchronize")], [idle("Slowbro", "Oblivious", "Leftovers"), idle("Clefable", "Magic Guard")], [["move 1 1, move 1", "move 1, move 1"]]],
  ["Thief by us", [idle("Slowbro", "Oblivious", "Leftovers"), idle("Espeon", "Synchronize")], [set("Persian", "Limber", ["Thief"]), idle("Clefable", "Magic Guard")], [["move 1, move 1", "move 1 1, move 1"]]],
  ["Covet by the foe", [set("Persian", "Limber", ["Covet"]), idle("Espeon", "Synchronize")], [idle("Slowbro", "Oblivious", "Leftovers"), idle("Clefable", "Magic Guard")], [["move 1 1, move 1", "move 1, move 1"]]],
  ["Knock Off by us", [idle("Slowbro", "Oblivious", "Leftovers"), idle("Espeon", "Synchronize")], [set("Persian", "Limber", ["Knock Off"]), idle("Clefable", "Magic Guard")], [["move 1, move 1", "move 1 1, move 1"]]],
  ["Corrosive Gas by us", [idle("Slowbro", "Oblivious", "Leftovers"), idle("Espeon", "Synchronize")], [set("Garbodor", "Stench", ["Corrosive Gas"]), idle("Clefable", "Magic Guard")], [["move 1, move 1", "move 1, move 1"]]],
  ["Magician: the foe", [set("Delphox", "Magician", ["Psychic"]), idle("Espeon", "Synchronize")], [idle("Slowbro", "Oblivious", "Leftovers"), idle("Clefable", "Magic Guard")], [["move 1 1, move 1", "move 1, move 1"]]],
  ["Pickpocket: the foe", [set("Weavile", "Pickpocket", ["Swords Dance"]), idle("Espeon", "Synchronize")], [set("Snorlax", "Thick Fat", ["Crunch"], "Leftovers"), idle("Clefable", "Magic Guard")], [["move 1, move 1", "move 1 1, move 1"]]],
  ["Symbiosis: the foe's partner hands its item on", [set("Slowbro", "Oblivious", ["Calm Mind"], "Sitrus Berry"), idle("Florges", "Symbiosis", "Leftovers")], [set("Tyranitar", "Unnerve", ["Crunch"]), idle("Clefable", "Magic Guard")], [["move 1, move 1", "move 1 1, move 1"], ["move 1, move 1", "move 1 1, move 1"]]],
  ["Harvest: the foe", [set("Trevenant", "Harvest", ["Sunny Day"], "Sitrus Berry"), idle("Espeon", "Synchronize")], [set("Persian", "Limber", ["Bite"]), idle("Clefable", "Magic Guard")], [["move 1, move 1", "move 1 1, move 1"], ["move 1, move 1", "move 1 1, move 1"], ["move 1, move 1", "move 1 1, move 1"]]],
  ["Recycle: the foe", [set("Snorlax", "Thick Fat", ["Recycle"], "Sitrus Berry"), idle("Espeon", "Synchronize")], [set("Machamp", "Guts", ["Cross Chop", "Superpower"]), idle("Clefable", "Magic Guard")], [["move 1, move 1", "move 2 1, move 1"], ["move 1, move 1", "move 2 1, move 1"]]],
  ["Cud Chew: the foe", [set("Farigiraf", "Cud Chew", ["Calm Mind"], "Sitrus Berry"), idle("Espeon", "Synchronize")], [set("Persian", "Limber", ["Bite"]), idle("Clefable", "Magic Guard")], [["move 1, move 1", "move 1 1, move 1"], ["move 1, move 1", "move 1 1, move 1"], ["move 1, move 1", "move 1 1, move 1"]]],
  ["Rocky Helmet of ours hurts the foe", [set("Snorlax", "Thick Fat", ["Crunch"], "Leftovers"), idle("Espeon", "Synchronize")], [idle("Slowbro", "Oblivious", "Rocky Helmet"), idle("Clefable", "Magic Guard")], [["move 1 1, move 1", "move 1, move 1"]]],
  ["Our Pikachu flings a King's Rock, Light Ball at the foe", [idle("Slowbro", "Own Tempo", "Leftovers"), idle("Espeon", "Synchronize")], [set("Snorlax", "Thick Fat", ["Crunch"]), set("Pikachu", "Static", ["Fling"], "Light Ball")], [["move 1, move 1", "move 1 2, move 1 1"]]],
  ["Our Magician takes the foe's item", [idle("Slowbro", "Oblivious", "Leftovers"), idle("Espeon", "Synchronize")], [set("Delphox", "Magician", ["Psychic"]), idle("Clefable", "Magic Guard")], [["move 1, move 1", "move 1 1, move 1"]]],
  ["Ditto copies ours, uses its moves and Transform, and faints", [set("Ditto", "Imposter", ["Transform"]), idle("Espeon", "Synchronize")], [idle("Clefable", "Magic Guard"), set("Slowbro", "Oblivious", ["Transform", "Psychic", "Calm Mind", "Memento"])], [["move 1 2, move 1", "move 1, move 3"], ["move 3, move 1", "move 1, move 3"], ["move 4 1, move 1", "move 1, move 3"]]],
  ["A foe uses a move, copies ours, uses its moves, leaves and returns", [set("Snorlax", "Thick Fat", ["Crunch", "Transform"]), idle("Espeon", "Synchronize")], [set("Slowbro", "Oblivious", ["Calm Mind", "Psychic"]), idle("Clefable", "Magic Guard")], [["move 1 2, move 1", "move 1, move 1"], ["move 2 1, move 1", "move 1, move 1"], ["move 1, move 1", "move 1, move 1"], ["switch 3, move 1", "move 1, move 1"], ["switch 3, move 1", "move 1, move 1"]]],
  ["Moves called by Sleep Talk and Copycat", [set("Snorlax", "Thick Fat", ["Crunch", "Rest", "Sleep Talk"]), set("Slowbro", "Own Tempo", ["Copycat"])], [idle("Clefable", "Magic Guard"), set("Persian", "Limber", ["Bite"])], [["move 1 1, move 1", "move 1, move 1 1"], ["move 2, move 1", "move 1, move 1 1"], ["move 3, move 1", "move 1, move 1 1"]]],
  ["Ditto copies our Intimidate-holder, then leaves", [idle("Ditto", "Imposter", "Leftovers"), idle("Espeon", "Synchronize")], [set("Arbok", "Intimidate", ["Coil"]), idle("Clefable", "Magic Guard")], [["move 1, move 1", "move 1, move 1"], ["switch 3, move 1", "move 1, move 1"]]],
  ["Trick by us gives a lowered foe White Herb, which acts at once", [idle("Slowbro", "Oblivious", "Leftovers"), idle("Espeon", "Synchronize")], [set("Alakazam", "Inner Focus", ["Trick"], "White Herb"), set("Ninjask", "Speed Boost", ["Screech"])], [["move 1, move 1", "move 1 1, move 1 1"], ["move 1, move 1", "move 1 1, move 1 1"]]],
  ["Trick by us gives the foe Air Balloon, which shows itself at once", [idle("Slowbro", "Oblivious", "Leftovers"), idle("Espeon", "Synchronize")], [set("Alakazam", "Inner Focus", ["Trick"], "Air Balloon"), idle("Clefable", "Magic Guard")], [["move 1, move 1", "move 1 1, move 1"]]],
  ["Trick by us gives the foe a seed in its terrain", [idle("Slowbro", "Oblivious", "Leftovers"), idle("Espeon", "Synchronize")], [set("Alakazam", "Inner Focus", ["Trick"], "Electric Seed"), set("Pikachu", "Static", ["Electric Terrain"])], [["move 1, move 1", "move 1 1, move 1"], ["move 1, move 1", "move 1 1, move 1"]]],
  ["Trick by the foe for our seed in its terrain", [set("Alakazam", "Inner Focus", ["Trick"], "Life Orb"), idle("Espeon", "Synchronize")], [idle("Slowbro", "Oblivious", "Electric Seed"), set("Raichu", "Static", ["Electric Terrain"])], [["move 1 1, move 1", "move 1, move 1"]]],
  ["Thief by the foe takes our Air Balloon", [set("Persian", "Limber", ["Thief"]), idle("Espeon", "Synchronize")], [idle("Slowbro", "Oblivious", "Air Balloon"), idle("Clefable", "Magic Guard")], [["move 1 1, move 1", "move 1, move 1"]]],
  ["Thief by the lowered foe takes our White Herb", [set("Persian", "Limber", ["Thief"]), idle("Espeon", "Synchronize")], [idle("Slowbro", "Oblivious", "White Herb"), set("Ninjask", "Speed Boost", ["Screech"])], [["move 1 1, move 1", "move 1, move 1 1"]]],
  ["Magician: the lowered foe takes our White Herb", [set("Delphox", "Magician", ["Psychic"]), idle("Espeon", "Synchronize")], [idle("Slowbro", "Oblivious", "White Herb"), set("Ninjask", "Speed Boost", ["Screech"])], [["move 1 1, move 1", "move 1, move 1 1"]]],
  ["Symbiosis hands a seed on in its terrain", [set("Slowbro", "Oblivious", ["Calm Mind"], "Sitrus Berry"), idle("Florges", "Symbiosis", "Electric Seed")], [set("Tyranitar", "Sand Stream", ["Crunch"]), set("Pikachu", "Static", ["Calm Mind", "Electric Terrain"])], [["move 1, move 1", "move 1 1, move 1"], ["move 1, move 1", "move 1 1, move 1"]]],
  ["Symbiosis hands White Herb on to a lowered foe", [set("Slowbro", "Oblivious", ["Calm Mind"], "Sitrus Berry"), idle("Florges", "Symbiosis", "White Herb")], [set("Tyranitar", "Sand Stream", ["Dark Pulse"]), set("Ninjask", "Speed Boost", ["Screech"])], [["move 1, move 1", "move 1 1, move 1 1"]]],
  ["Symbiosis hands Air Balloon on", [set("Slowbro", "Oblivious", ["Calm Mind"], "Sitrus Berry"), idle("Florges", "Symbiosis", "Air Balloon")], [set("Tyranitar", "Sand Stream", ["Crunch"]), idle("Clefable", "Magic Guard")], [["move 1, move 1", "move 1 1, move 1"], ["move 1, move 1", "move 1 1, move 1"]]],
  ["Fling by us, our Leppa Berry at a foe that has used a move", [idle("Slowbro", "Oblivious", "Leftovers"), idle("Espeon", "Synchronize")], [set("Snorlax", "Thick Fat", ["Crunch"]), set("Shuckle", "Sturdy", ["Fling"], "Leppa Berry")], [["move 1, move 1", "move 1 1, move 1 1"]]],
  ["Fling by us, our Sitrus Berry at a foe with Cud Chew", [idle("Farigiraf", "Cud Chew", "Leftovers"), idle("Espeon", "Synchronize")], [set("Snorlax", "Thick Fat", ["Crunch"]), set("Pikachu", "Static", ["Fling"], "Sitrus Berry")], [["move 1, move 1", "move 1 2, move 1 1"], ["move 1, move 1", "move 1 2, move 1 1"]]],
];

/** Play a scene; the facts from our channel and the foe's side after the last turn, with everything wrong on the way. */
function play([, foe, own, turns]: Scene): { faults: string[]; facts: HeldFacts[]; side: any; refused: string[] } {
  const battle = new (engine.sim as any).Battle({ formatid: GOLDEN_FORMAT, seed: `sodium,${"0".repeat(31)}1` });
  battle.setPlayer("p1", { name: "a", team: [...foe, ...BENCH] });
  battle.setPlayer("p2", { name: "b", team: [...own, ...BENCH] });
  const tracker = createHeldFacts("p2", data);
  const [faults, refused] = [[] as string[], [] as string[]];
  let seen = 0;
  for (const choices of [["team 1234", "team 1234"], ...turns] as [string, string][]) {
    for (const [k, choice] of choices.entries()) if (!battle.choose(`p${k + 1}`, choice)) refused.push(`${choice}: ${battle.sides[k].choice.error}`);
    for (const line of emitted("update", battle.log.slice(seen).join("\n")).p2) tracker.feed(line);
    seen = battle.log.length;
    faults.push(...wrong(tracker.snapshot(), battle.sides[0], known));
  }
  return { faults, facts: tracker.snapshot(), side: battle.sides[0], refused };
}

describe("held facts against the engine", () => {
  it("are never wrong in a scene where an item or an ability moves", () => {
    for (const scene of SCENES) {
      const { faults, refused } = play(scene);
      expect(refused, scene[0]).toEqual([]);
      expect(faults, scene[0]).toEqual([]);
    }
    for (const [what, count] of Object.entries(known)) expect(count, what).toBeGreaterThan(20);
  });

  it.each<[who: string, turn: [string, string]]>([
    ["foe", ["move 1, move 1 2", "move 1 1, move 1"]],
    ["player", ["move 1, move 2", "move 1 1, move 2 2"]],
  ])("know an item that shows itself at the end of a turn in which a Fling of the %s failed", (_, turn) => {
    const { faults, facts, refused } = play(["", [idle("Snorlax", "Thick Fat", "Leftovers"), set("Shuckle", "Sturdy", ["Fling", "Protect"])], [set("Persian", "Limber", ["Scratch"]), set("Shuckle", "Sturdy", ["Protect", "Fling"])], [turn]]);
    expect([refused, faults]).toEqual([[], []]);
    expect(facts.find((one) => one.name === "Snorlax")).toMatchObject({ item: "leftovers", item_known: true, own_item: "leftovers" });
  });

  it("see a planted fault", () => {
    const { facts, side } = play(SCENES.find(([name]) => name.startsWith("Mummy: foe hits our holder")) as Scene);
    const planted = facts.map((one) => (one.name === "Snorlax" ? { ...one, ability: "thickfat", ability_borrowed: false, own_ability: "mummy", own_moves: ["protect"], item: "leftovers", item_known: true, position: "b" } : one));
    expect(wrong(planted, side, known)).toEqual(["Snorlax item: leftovers for none", "Snorlax ability: thickfat for mummy", "Snorlax own_ability: mummy for thickfat", "Snorlax own_moves: protect", "Snorlax ability_borrowed: false with mummy", "Snorlax position b for a"]);
  });

  it("are never wrong after any ordered pair of the effects that move an item or an ability", { timeout: 1_200_000 }, () => {
    const met = noneKnown();
    const result = sweep(engine, GOLDEN_FORMAT, data, [1], 0, 1, met);
    expect(result.wrong.slice(0, 5)).toEqual([]);
    expect(result.broken).toEqual({});
    expect(result.battles).toBeGreaterThan(10_000);
    for (const [what, count] of Object.entries(met)) expect(count, what).toBeGreaterThan(result.battles);
  });

  it("see a fault in any one fact on the way through the pairs", () => {
    const plants: Record<string, Plant> = {
      item: (facts) => facts.map((one) => (one.item_known ? { ...one, item: "another" } : one)),
      item_lost: (facts) => facts.map((one) => (one.item_known ? { ...one, item_lost: true } : one)),
      ability: (facts) => facts.map((one) => (one.ability === null ? one : { ...one, ability: "another" })),
      ability_borrowed: (facts) => facts.map((one) => ({ ...one, ability_borrowed: false })),
      own_item: (facts) => facts.map((one) => (one.own_item === null ? one : { ...one, own_item: "another" })),
      own_ability: (facts) => facts.map((one) => (one.own_ability === null ? one : { ...one, own_ability: "another" })),
      own_moves: (facts) => facts.map((one) => (one.own_moves.length === 0 ? one : { ...one, own_moves: [...one.own_moves, "another"] })),
      position: (facts) => facts.map((one) => ({ ...one, position: "z" })),
    };
    for (const [what, plant] of Object.entries(plants)) {
      const { battles, wrong: seen } = sweep(engine, GOLDEN_FORMAT, data, [1], 0, 400, noneKnown(), plant);
      expect(seen.length, what).toBeGreaterThan(battles / 10);
      expect(new Set(seen.flatMap((one) => one.faults.map((fault) => (fault.split(" ")[1] as string).replace(":", "")))), what).toEqual(new Set([what]));
    }
  });

  it("are never wrong in the committed random battles, for both players", async () => {
    let stream: any = null;
    const keep = (one: unknown): void => {
      stream = one;
    };
    class Spy extends (engine.sim.BattleStream as unknown as new () => object) {
      constructor() {
        super();
        keep(this);
      }
    }
    const spied: Engine = { ...engine, sim: { ...engine.sim, BattleStream: Spy as never } };
    const faults: string[] = [];
    let looked = 0;
    for (const spec of loadRandomCorpus()) {
      const trackers = { p1: createHeldFacts("p1", data), p2: createHeldFacts("p2", data) };
      const fed = { p1: 0, p2: 0 };
      const shown = { p1: new Set<string>(), p2: new Set<string>() };
      await playRandomBattle(spied, spec, (seed) => {
        const player = spec.actor_seeds.p1 === seed ? "p1" : "p2";
        const inner = randomLegalActor(seed);
        return (request, context) => {
          const lines = context?.channel ?? [];
          for (; fed[player] < lines.length; fed[player]++) trackers[player].feed(lines[fed[player]] as string);
          looked += 1;
          faults.push(...wrong(trackers[player].snapshot(), stream.battle.sides[player === "p1" ? 1 : 0], known, shown[player]).map((one) => `${spec.id} ${player}: ${one}`));
          return inner(request, context);
        };
      });
    }
    expect(faults).toEqual([]);
    expect(looked).toBeGreaterThan(100);
  });
});
