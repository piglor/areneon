// The referee-unplayable battle of the native campaign (#1539), hand-built: battle 172218 of the train-v1 campaign (fork 10f88a12), the
// two synthetic teams the fresh corpus drew for it, the seed it drew, and the choices its actors made in order. The pinned engine
// throws `Choices are done immediately after a request` at the end of turn 10 (p1's Pawmot uses Revival Blessing with its whole bench
// fainted, p1 can only pass, and the next request has nothing to choose). Replayed with scripted actors, it needs no dataset.
import type { Actor, PokemonSet } from "@areneon/showdown-bridge";

export const UNPLAYABLE_SEED = "sodium,3bef06067f9d3d518eaa8e7bb5cd4749";

export const UNPLAYABLE_TEAMS: Record<"p1" | "p2", PokemonSet[]> = {
  "p1": [
    {
      "name": "Aegislash",
      "species": "Aegislash",
      "item": "Black Belt",
      "ability": "Stance Change",
      "gender": "",
      "nature": "Rash",
      "evs": {
        "hp": 30,
        "atk": 0,
        "def": 1,
        "spa": 18,
        "spd": 1,
        "spe": 16
      },
      "ivs": {
        "hp": 31,
        "atk": 31,
        "def": 31,
        "spa": 31,
        "spd": 31,
        "spe": 31
      },
      "level": 50,
      "moves": [
        "Shadow Sneak",
        "Swords Dance",
        "Brutal Swing",
        "Screech"
      ]
    },
    {
      "name": "Farigiraf",
      "species": "Farigiraf",
      "item": "Chesto Berry",
      "ability": "Sap Sipper",
      "gender": "",
      "nature": "Docile",
      "evs": {
        "hp": 9,
        "atk": 12,
        "def": 0,
        "spa": 3,
        "spd": 32,
        "spe": 10
      },
      "ivs": {
        "hp": 31,
        "atk": 31,
        "def": 31,
        "spa": 31,
        "spd": 31,
        "spe": 31
      },
      "level": 50,
      "moves": [
        "Baton Pass",
        "Sleep Talk",
        "Assurance",
        "Wish"
      ]
    },
    {
      "name": "Gyarados",
      "species": "Gyarados",
      "item": "Sharp Beak",
      "ability": "Moxie",
      "gender": "",
      "nature": "Relaxed",
      "evs": {
        "hp": 27,
        "atk": 0,
        "def": 11,
        "spa": 4,
        "spd": 24,
        "spe": 0
      },
      "ivs": {
        "hp": 31,
        "atk": 31,
        "def": 31,
        "spa": 31,
        "spd": 31,
        "spe": 31
      },
      "level": 50,
      "moves": [
        "Bite",
        "Sunny Day",
        "Swagger",
        "Thunderbolt"
      ]
    },
    {
      "name": "Pawmot",
      "species": "Pawmot",
      "item": "Payapa Berry",
      "ability": "Iron Fist",
      "gender": "",
      "nature": "Careful",
      "evs": {
        "hp": 0,
        "atk": 27,
        "def": 0,
        "spa": 30,
        "spd": 1,
        "spe": 8
      },
      "ivs": {
        "hp": 31,
        "atk": 31,
        "def": 31,
        "spa": 31,
        "spd": 31,
        "spe": 31
      },
      "level": 50,
      "moves": [
        "Agility",
        "Quick Attack",
        "Revival Blessing",
        "Electro Ball"
      ]
    },
    {
      "name": "Quaquaval",
      "species": "Quaquaval",
      "item": "Damp Rock",
      "ability": "Torrent",
      "gender": "",
      "nature": "Serious",
      "evs": {
        "hp": 2,
        "atk": 1,
        "def": 23,
        "spa": 0,
        "spd": 8,
        "spe": 32
      },
      "ivs": {
        "hp": 31,
        "atk": 31,
        "def": 31,
        "spa": 31,
        "spd": 31,
        "spe": 31
      },
      "level": 50,
      "moves": [
        "Substitute",
        "Misty Terrain",
        "Fling",
        "Ice Spinner"
      ]
    },
    {
      "name": "Serperior",
      "species": "Serperior",
      "item": "Dragon Fang",
      "ability": "Overgrow",
      "gender": "",
      "nature": "Quiet",
      "evs": {
        "hp": 1,
        "atk": 0,
        "def": 20,
        "spa": 7,
        "spd": 32,
        "spe": 6
      },
      "ivs": {
        "hp": 31,
        "atk": 31,
        "def": 31,
        "spa": 31,
        "spd": 31,
        "spe": 31
      },
      "level": 50,
      "moves": [
        "Round",
        "Iron Tail",
        "Grass Knot",
        "Sweet Scent"
      ]
    }
  ],
  "p2": [
    {
      "name": "Charizard",
      "species": "Charizard",
      "item": "Charizardite Y",
      "ability": "Blaze",
      "gender": "",
      "nature": "Calm",
      "evs": {
        "hp": 30,
        "atk": 5,
        "def": 0,
        "spa": 17,
        "spd": 12,
        "spe": 2
      },
      "ivs": {
        "hp": 31,
        "atk": 31,
        "def": 31,
        "spa": 31,
        "spd": 31,
        "spe": 31
      },
      "level": 50,
      "moves": [
        "Fling",
        "Snore",
        "Protect",
        "Will-O-Wisp"
      ]
    },
    {
      "name": "Diggersby",
      "species": "Diggersby",
      "item": "Scope Lens",
      "ability": "Cheek Pouch",
      "gender": "",
      "nature": "Quiet",
      "evs": {
        "hp": 22,
        "atk": 1,
        "def": 17,
        "spa": 12,
        "spd": 13,
        "spe": 1
      },
      "ivs": {
        "hp": 31,
        "atk": 31,
        "def": 31,
        "spa": 31,
        "spd": 31,
        "spe": 31
      },
      "level": 50,
      "moves": [
        "U-turn",
        "Hammer Arm",
        "Rest",
        "Payback"
      ]
    },
    {
      "name": "Hydreigon",
      "species": "Hydreigon",
      "item": "Magnet",
      "ability": "Levitate",
      "gender": "",
      "nature": "Sassy",
      "evs": {
        "hp": 0,
        "atk": 1,
        "def": 22,
        "spa": 31,
        "spd": 4,
        "spe": 8
      },
      "ivs": {
        "hp": 31,
        "atk": 31,
        "def": 31,
        "spa": 31,
        "spd": 31,
        "spe": 31
      },
      "level": 50,
      "moves": [
        "Fire Blast",
        "Draco Meteor",
        "Double Hit",
        "Payback"
      ]
    },
    {
      "name": "Squawkabilly",
      "species": "Squawkabilly-Yellow",
      "item": "Choice Scarf",
      "ability": "Sheer Force",
      "gender": "",
      "nature": "Rash",
      "evs": {
        "hp": 2,
        "atk": 13,
        "def": 19,
        "spa": 32,
        "spd": 0,
        "spe": 0
      },
      "ivs": {
        "hp": 31,
        "atk": 31,
        "def": 31,
        "spa": 31,
        "spd": 31,
        "spe": 31
      },
      "level": 50,
      "moves": [
        "Hyper Beam",
        "Facade",
        "Fake Tears",
        "Uproar"
      ]
    },
    {
      "name": "Stunfisk",
      "species": "Stunfisk",
      "item": "Twisted Spoon",
      "ability": "Static",
      "gender": "",
      "nature": "Bold",
      "evs": {
        "hp": 24,
        "atk": 31,
        "def": 0,
        "spa": 0,
        "spd": 0,
        "spe": 11
      },
      "ivs": {
        "hp": 31,
        "atk": 31,
        "def": 31,
        "spa": 31,
        "spd": 31,
        "spe": 31
      },
      "level": 50,
      "moves": [
        "Electric Terrain",
        "Earth Power",
        "Thunderbolt",
        "Muddy Water"
      ]
    },
    {
      "name": "Tauros",
      "species": "Tauros-Paldea-Aqua",
      "item": "Iron Ball",
      "ability": "Cud Chew",
      "gender": "M",
      "nature": "Quiet",
      "evs": {
        "hp": 0,
        "atk": 29,
        "def": 12,
        "spa": 8,
        "spd": 9,
        "spe": 8
      },
      "ivs": {
        "hp": 31,
        "atk": 31,
        "def": 31,
        "spa": 31,
        "spd": 31,
        "spe": 31
      },
      "level": 50,
      "moves": [
        "Bulk Up",
        "Dig",
        "Curse",
        "Double-Edge"
      ]
    }
  ]
};

export const UNPLAYABLE_CHOICES: Record<"p1" | "p2", string[]> = {
  "p1": [
    "team 6421",
    "move 3 -2, move 4 -1",
    "move 3 2, move 4 1",
    "move 1 1, move 4 1",
    "move 1 1, move 4 2",
    "move 2 1, switch 4",
    "move 3 2, move 4 -1",
    "move 1 1, switch 3",
    "move 2 2, switch 3",
    "switch 4, pass",
    "move 4 2, move 1 1",
    "pass, switch 3",
    "move 3, move 1",
    "pass, pass"
  ],
  "p2": [
    "team 6345",
    "move 2 -2, switch 3",
    "move 1, move 1 1",
    "move 2 -2, move 1",
    "move 1, switch 4",
    "move 2 -2, move 3 1",
    "switch 3, pass",
    "move 3 -2, move 1",
    "move 1 -2, move 2 1",
    "pass, switch 4",
    "move 4 2, move 1 1",
    "move 4 2, move 1",
    "move 1 1, move 1 -1"
  ]
};

/** An actor that answers each of its seat's requests with the next choice of the script. */
export function scripted(choices: readonly string[]): Actor {
  let next = 0;
  return () => {
    const choice = choices[next];
    next += 1;
    if (choice === undefined) throw new Error("the script of choices ran out");
    return choice;
  };
}
