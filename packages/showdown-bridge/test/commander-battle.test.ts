import { withoutTurnChoice } from "../src/waiting-switches.ts";
import { beforeAll, describe, expect, it } from "vitest";
import { GOLDEN_SEED } from "../src/golden.ts";
import {
  CloneJudge,
  decodeRequest,
  type Engine,
  legalChoiceSet,
  loadEngine,
  type PokemonSet,
  type SimBattle,
} from "../src/index.ts";

// A synthetic gen9 Doubles Custom Game with Tatsugiri (Commander) leading beside Dondozo. The pinned
// engine has Commander in its base data, so it runs at this pin even though the format Areneon plays
// does not allow either species yet. The engine alone says what Tatsugiri may choose while it
// commands: the enumerator proposes, the clone judge asks the engine, and nothing is refused.

const FORMAT = "gen9doublescustomgame";

let engine: Engine;
beforeAll(() => {
  engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
});

const zero = { hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 };
const ivs = { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 };
const set = (species: string, ability: string, moves: string[]): PokemonSet => ({
  name: species,
  species,
  item: "",
  ability,
  moves,
  nature: "Hardy",
  gender: "",
  evs: { ...zero },
  ivs: { ...ivs },
  level: 50,
});

const own = (): PokemonSet[] => [
  set("Tatsugiri", "Commander", ["muddywater", "dracometeor", "icebeam", "protect"]),
  set("Dondozo", "Unaware", ["orderup", "waterfall", "protect", "earthquake"]),
  set("Pikachu", "Static", ["thunderbolt", "protect", "surf", "voltswitch"]),
  set("Snorlax", "Immunity", ["bodyslam", "protect", "rest", "crunch"]),
];
const foe = (): PokemonSet[] => [
  set("Charizard", "Blaze", ["flamethrower", "protect", "airslash", "roost"]),
  set("Blastoise", "Torrent", ["surf", "protect", "icebeam", "darkpulse"]),
  set("Venusaur", "Overgrow", ["gigadrain", "protect", "sludgebomb", "sleeppowder"]),
  set("Gengar", "Cursed Body", ["shadowball", "protect", "sludgebomb", "willowisp"]),
];

/** Both players' lines up to the first turn request, and the live battle. */
async function startBattle(): Promise<{ p1: string[]; p2: string[]; battle: SimBattle; end: () => void }> {
  const stream = new engine.sim.BattleStream();
  const streams = engine.sim.getPlayerStreams(stream);
  streams.omniscient.write(
    [
      `>start ${JSON.stringify({ formatid: FORMAT, seed: GOLDEN_SEED })}`,
      `>player p1 ${JSON.stringify({ name: "p1", team: engine.sim.Teams.pack(own()) })}`,
      `>player p2 ${JSON.stringify({ name: "p2", team: engine.sim.Teams.pack(foe()) })}`,
      ">p1 team 1234",
      ">p2 team 1234",
    ].join("\n"),
  );
  const read = async (side: AsyncIterable<string>): Promise<string[]> => {
    const lines: string[] = [];
    for await (const chunk of side) {
      lines.push(...chunk.split("\n"));
      if (lines.some((l) => l.startsWith("|request|") && l.includes('"active":['))) break;
    }
    return lines;
  };
  const [p1, p2] = await Promise.all([read(streams.p1), read(streams.p2)]);
  return {
    p1,
    p2,
    battle: (stream as unknown as { battle: SimBattle }).battle,
    end: () => streams.omniscient.writeEnd(),
  };
}

describe("Tatsugiri commanding Dondozo", () => {
  it("is asked to pass, and the engine judges every candidate legal", async () => {
    const { p1, battle, end } = await startBattle();
    try {
      const line = p1.filter((l) => l.startsWith("|request|") && l.includes('"active":[')).at(-1) as string;
      const request = { ...decodeRequest(line.slice("|request|".length)), request_seq: 1 };
      const pokemon = request.request.side as unknown as { pokemon: { ident: string; commanding?: boolean }[] };
      expect(pokemon.pokemon[0]?.ident).toContain("Tatsugiri");
      expect(pokemon.pokemon[0]?.commanding).toBe(true);
      expect(pokemon.pokemon[1]?.commanding).not.toBe(true);

      const legal = legalChoiceSet({
        request: withoutTurnChoice(request),
        showdown_commit: engine.commit,
        judge: new CloneJudge(engine, battle, "p1"),
      });
      expect(legal.choices.length).toBeGreaterThan(0);
      expect(legal.pending).toEqual([]);
      expect(legal.choices.every((c) => c.startsWith("pass, "))).toBe(true);
    } finally {
      end();
    }
  }, 60_000);

  it("shows both players the activation and the Dondozo boosts, and the opponent no flag", async () => {
    const { p1, p2, end } = await startBattle();
    try {
      for (const lines of [p1, p2]) {
        expect(lines).toContain("|-activate|p1a: Tatsugiri|ability: Commander|[of] p1b: Dondozo");
        for (const stat of ["atk", "def", "spa", "spd", "spe"]) {
          expect(lines.some((l) => l.startsWith(`|-boost|p1b: Dondozo|${stat}|2`))).toBe(true);
        }
      }
      const foeRequest = p2.filter((l) => l.startsWith("|request|") && l.includes('"active":[')).at(-1) as string;
      expect(foeRequest).not.toContain('"commanding":true');
    } finally {
      end();
    }
  }, 60_000);
});
