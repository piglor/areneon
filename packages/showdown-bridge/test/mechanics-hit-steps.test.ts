import { beforeAll, describe, expect, it } from "vitest";
import { jcs, type Json } from "../src/canonical-json.ts";
import type { Engine, PokemonSet } from "../src/engine.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { loadEngine } from "../src/index.ts";
import { loadMechanicsConfig, type MechanicsConfig } from "../src/mechanics-config.ts";
import { type DamagePath, declaredDamageScenario } from "../src/mechanics-damage.ts";
import { probeMechanics } from "../src/mechanics-probe.ts";
import { type ParsedMechanicsQuery, readMechanicsQuery } from "../src/mechanics-query.ts";
import { checkScenario } from "../src/mechanics-scenario.ts";
import { importPaste } from "../src/teams.ts";

// A damage query with `hit_steps`: the damage after the steps the engine's hit loop runs before it (a move that ends the screens, a gem).
// Without the member the answer is the one on the declared state as it stands, as it always was.

let engine: Engine;
let config: MechanicsConfig;
beforeAll(() => {
  engine = loadEngine();
  config = loadMechanicsConfig(GOLDEN_FORMAT);
});

const set = (species: string, ability: string, moves: readonly string[], item = "", evs = "32 HP / 2 Atk / 32 Spe"): string =>
  `${species}${item === "" ? "" : ` @ ${item}`}\nAbility: ${ability}\nLevel: 50\nEVs: ${evs}\nHardy Nature\n${moves.map((move) => `- ${move}\n`).join("")}`;
const MILOTIC = set("Milotic", "Marvel Scale", ["Icy Wind", "Protect"], "", "32 HP / 32 Def / 2 Spe");
const incineroar = set("Incineroar", "Intimidate", ["Brick Break", "Protect"]);
const arcanine = set("Arcanine", "Intimidate", ["Psychic Fangs", "Protect"]);
const tauros = set("Tauros-Paldea-Blaze", "Intimidate", ["Raging Bull", "Protect"]);
const snorlax = (move: string, item = ""): string => set("Snorlax", "Thick Fat", [move, "Protect"], item);

interface Extra {
  reflect?: boolean;
  light_screen?: boolean;
  aurora_veil?: boolean;
  asleep?: boolean;
}
const zero = { atk: 0, def: 0, spa: 0, spd: 0, spe: 0 };
const off = { aurora_veil: false, light_screen: false, reflect: false, tailwind: false };

function query(attacker: string, move: string, { asleep, ...screens }: Extra, hitSteps: boolean): ParsedMechanicsQuery {
  return readMechanicsQuery({
    schema_version: 1,
    data_class: "synthetic",
    format_id: GOLDEN_FORMAT,
    query: {
      kind: "damage",
      attacker: { set: attacker, boosts: zero, status: null, hp: null, mega: false },
      defender: { set: MILOTIC, boosts: zero, status: asleep ? "slp" : null, hp: null, mega: false },
      move,
      state: { weather: null, terrain: null, trick_room: false, sides: [off, { ...off, ...screens }] },
      ...(hitSteps ? { hit_steps: true } : {}),
    },
  });
}

/** The answer (or the refusal's reason) of a query, the same on both paths. */
function answer(asked: ParsedMechanicsQuery) {
  const on = (damage_path: DamagePath) => probeMechanics({ engine, config, damage_path }, asked).result;
  const [fast, slow] = [on("one-clone"), on("per-roll")];
  expect(jcs(fast as unknown as Json)).toBe(jcs(slow as unknown as Json));
  if (fast.kind === "computed" && fast.answer.kind === "damage") return fast.answer;
  return fast.kind === "unsupported" ? fast.reason : fast.kind;
}
const both = (attacker: string, move: string, extra: Extra) => ({ without: answer(query(attacker, move, extra, false)), withSteps: answer(query(attacker, move, extra, true)) });

const CHANGED = [
  ["Brick Break into Reflect", incineroar, "brickbreak", { reflect: true }],
  ["Brick Break into Aurora Veil", incineroar, "brickbreak", { aurora_veil: true }],
  ["Psychic Fangs into Reflect", arcanine, "psychicfangs", { reflect: true }],
  ["Raging Bull into Reflect", tauros, "ragingbull", { reflect: true }],
  ["Body Slam with a Normal Gem", snorlax("Body Slam", "Normal Gem"), "bodyslam", {}],
  ["Hyper Voice, a spread move, with a Normal Gem", snorlax("Hyper Voice", "Normal Gem"), "hypervoice", {}],
] as const;
const UNCHANGED = [
  ["Brick Break without a screen", incineroar, "brickbreak", {}],
  ["Brick Break into Light Screen", incineroar, "brickbreak", { light_screen: true }],
  ["Body Slam into Reflect (a secondary chance after the hit)", snorlax("Body Slam"), "bodyslam", { reflect: true }],
  ["Crunch with a Normal Gem", snorlax("Crunch", "Normal Gem"), "crunch", {}],
  ["Rock Slide, a spread move that can flinch", snorlax("Rock Slide"), "rockslide", {}],
  ["Uproar into a sleeping target", snorlax("Uproar"), "uproar", { asleep: true }],
] as const;

describe("a damage query with hit_steps", () => {
  it.each(CHANGED)("%s: another number", (_name, attacker, move, extra) => {
    const { without, withSteps } = both(attacker, move, extra);
    if (typeof without === "string" || typeof withSteps === "string") throw new Error(`not computed: ${JSON.stringify({ without, withSteps })}`);
    withSteps.no_crit.forEach((damage, roll) => expect(damage).toBeGreaterThan(without.no_crit[roll] as number));
  });

  it.each(UNCHANGED)("%s: the same answer", (_name, attacker, move, extra) => {
    const { without, withSteps } = both(attacker, move, extra);
    expect(typeof without).not.toBe("string");
    expect(withSteps).toEqual(without);
  });

  it("a broken screen leaves the damage of a target without one, with and without a crit", () => {
    const bare = answer(query(incineroar, "brickbreak", {}, false));
    expect(answer(query(incineroar, "brickbreak", { reflect: true }, true))).toEqual(bare);
    // Two screens that count tie in the damage event, whose order the engine draws: no number while they stand.
    expect(both(incineroar, "brickbreak", { reflect: true, aurora_veil: true })).toEqual({ without: "random_effect", withSteps: bare });
  });

  it("a multi-hit move stays outside the scope", () => {
    expect(both(set("Maushold", "Technician", ["Population Bomb", "Protect"]), "populationbomb", {})).toEqual({ without: "query_kind", withSteps: "query_kind" });
  });

  it("counts the knock-outs of two hits from one vector, a used gem's included", () => {
    const gem = answer(query(snorlax("Body Slam", "Normal Gem"), "bodyslam", {}, true));
    if (typeof gem === "string" || gem.ko.kind !== "counts") throw new Error("not computed");
    expect(gem.ko.thko_no_crit).toBe(gem.no_crit.flatMap((first) => gem.no_crit.filter((second) => first + second >= gem.hp_current)).length);
  });
});

describe("damage with hit_steps equals the HP a real battle takes (ADR-016 section 7)", () => {
  interface Played {
    sides: { pokemon: { hp: number }[] }[];
    log: string[];
    prng: unknown;
    activeMove?: { id: string };
    resetRNG(seed: string): void;
    choose(slot: string, input: string): boolean;
  }

  /** One seeded turn from the declared state: the HP the target lost, the damage roll the move drew and whether it crit. */
  function playTurn(asked: ParsedMechanicsQuery, seed: number): { loss: number; roll: number | undefined; crit: boolean } {
    const q = asked.query;
    if (q.kind !== "damage") throw new Error("not a damage query");
    const [attacker, defender] = [q.attacker, q.defender].map((mon) => importPaste(engine, mon.set)[0] as PokemonSet) as [PokemonSet, PokemonSet];
    const battle = declaredDamageScenario(engine, checkScenario(engine, config), q, attacker, defender) as unknown as Played;
    battle.resetRNG(`sodium,${seed.toString(16).padStart(32, "0")}`);
    const rolls: number[] = [];
    battle.prng = new Proxy(battle.prng as Record<string, (...args: unknown[]) => unknown>, {
      get(target, name: string) {
        const member = target[name] as (...args: unknown[]) => unknown;
        return (...args: unknown[]) => {
          const value = member.apply(target, args);
          if (name === "random" && args[0] === 16 && battle.activeMove?.id === q.move) rolls.push(value as number);
          return value;
        };
      },
    });
    const hp = (): number => battle.sides[1]?.pokemon[0]?.hp as number;
    const before = hp();
    expect(battle.choose("p1", "move 1 1, move 2")).toBe(true);
    expect(battle.choose("p2", "move 1, move 2")).toBe(true);
    return { loss: before - hp(), roll: rolls[0], crit: battle.log.some((line) => line.startsWith("|-crit|p2a")) };
  }

  const SINGLE = [...CHANGED, ...UNCHANGED].filter(([, , move]) => ["brickbreak", "psychicfangs", "ragingbull", "bodyslam", "crunch"].includes(move));
  it.each(SINGLE)("%s", (_name, attacker, move, extra) => {
    const asked = query(attacker, move, extra, true);
    const expected = answer(asked);
    if (typeof expected === "string") throw new Error(expected);
    let [compared, crits] = [0, 0];
    for (let seed = 1; seed <= 200 && (compared < 20 || crits === 0); seed++) {
      const turn = playTurn(asked, seed);
      if (turn.roll === undefined) continue;
      expect(turn.loss, `seed ${seed}`).toBe((turn.crit ? expected.crit : expected.no_crit)[turn.roll]);
      compared++;
      if (turn.crit) crits++;
    }
    expect(compared).toBeGreaterThanOrEqual(20);
    expect(crits).toBeGreaterThan(0);
  });
});
