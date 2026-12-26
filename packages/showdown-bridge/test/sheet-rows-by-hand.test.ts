// `probe-damage-sheet/1` in open-sheet games built by hand: what is asked about an opponent, field by field, against a question written out here,
// what the battle shows over the sheet, and the opponents a sheet gives no set for. Then every committed open-sheet game against the opponent's
// true team, which only this test reads, with the Stat Points and IVs a sheet does not show replaced by the record's.
import { withoutTurnChoice } from "../src/waiting-switches.ts";
import { createInterpreter, type PublicMon, type PublicState } from "@areneon/public-state";
import { describe, expect, it } from "vitest";
import { battleDocument, openSheetFiles } from "../scripts/native-rows-ref.ts";
import { emitted } from "../src/battle-trace.ts";
import { candidateFeatures4 } from "../src/candidate-features-4.ts";
import { candidateFeaturesSheet } from "../src/candidate-features-sheet.ts";
import { candidateFeatures, createFeatureMemo, type FeatureConfigs, type FeatureRow } from "../src/candidate-features.ts";
import { enumerateCandidates } from "../src/choices.ts";
import type { AssumedSet } from "../src/damage-aware-assumed-set.ts";
import { defaultIvs, type PokemonSet, type StatTable } from "../src/engine.ts";
import { probeMechanics } from "../src/mechanics-probe.ts";
import { OPEN_SHEET_FORMAT } from "../src/open-sheet-corpus.ts";
import { playerChannel } from "../src/player-channel.ts";
import { decodeRequest } from "../src/request.ts";
import { exportPaste, importPaste } from "../src/teams.ts";
import { config, engine, mechanics, snapshot, toId, vocabulary } from "./damage-aware-support.ts";

type Seat = "p1" | "p2";
type Defender = { set: string; mega: boolean; status: string | null; ability?: string };
const configs = (change: Partial<FeatureConfigs> = {}): FeatureConfigs => ({ vocabulary, config, mechanics, snapshot, data_class: "synthetic", ...change });

/** The features at the last request of `lines`, and every opposing Pokemon a damage query asked about, by its base species. */
function ask(lines: string[], seat: Seat, team: PokemonSet[], assume?: FeatureConfigs["assume"]) {
  const channel = playerChannel({ schema_version: 1, data_class: "synthetic", player: seat, lines }, "open");
  const { candidates } = enumerateCandidates(withoutTurnChoice(decodeRequest((lines.at(-1) as string).slice("|request|".length))));
  const asked = new Map<string, Defender>();
  const probe: NonNullable<FeatureConfigs["probe"]> = (context, query) => {
    const { query: body } = query;
    if (body.kind === "damage" && body.attacker.set !== body.defender.set) asked.set(toId((importPaste(engine, body.defender.set)[0] as PokemonSet).species), body.defender as Defender);
    return probeMechanics(context, query);
  };
  const memo = createFeatureMemo();
  const change = { probe, ...(assume === undefined ? {} : { assume }) };
  const { rows } = candidateFeaturesSheet(engine, configs(change), channel, team, candidates, memo);
  return { rows, asked, unpriced: memo.unpriced, plain: () => candidateFeatures4(engine, configs(), channel, team, candidates).rows };
}
const stateAfter = (lines: readonly string[], seat: Seat): PublicState => {
  const reader = createInterpreter({ player: seat });
  for (const line of lines) reader.feed(line);
  return reader.snapshot();
};

// ---------------------------------------------------------------- games built by hand

const points = (): StatTable => ({ ...config.assumed_set.stat_points }) as StatTable;
const setOf = (species: string, ability: string, moves: string[], change: Partial<PokemonSet> = {}): PokemonSet =>
  ({ name: "", species, item: "", ability, moves, nature: "Hardy", gender: "", evs: points(), ivs: defaultIvs(), level: 50, ...change }) as PokemonSet;
const OURS = [setOf("Garchomp", "Rough Skin", ["Dragon Claw", "Earthquake", "Protect", "Swords Dance"]), setOf("Charizard", "Blaze", ["Flamethrower", "Protect", "Sunny Day"]), setOf("Venusaur", "Overgrow", ["Protect"]), setOf("Clefable", "Magic Guard", ["Protect"])];
const BESIDE = setOf("Milotic", "Marvel Scale", ["Protect"]);
const BENCH = [setOf("Gengar", "Cursed Body", ["Protect"]), setOf("Pikachu", "Static", ["Protect"])];

interface Sim { log: string[]; sides: { activeRequest: unknown }[]; setPlayer(side: string, options: unknown): void; makeChoices(...choices: string[]): void }
/** Our channel of an open-sheet game against `foe` and Milotic, after `choices`, up to the request that follows. The real opponent has Stat Points of its own. */
function against(foe: PokemonSet, { happened = [], sheet = (line) => line, choices = [], bench = BENCH }: { happened?: string[]; sheet?: (line: string) => string; choices?: [string, string][]; bench?: PokemonSet[] } = {}): string[] {
  const battle = new (engine.sim as unknown as { Battle: new (options: unknown) => Sim }).Battle({ formatid: OPEN_SHEET_FORMAT, seed: `sodium,${"05".repeat(16)}` });
  const request = (): string => `|request|${JSON.stringify(battle.sides[0]?.activeRequest)}`;
  const lines: string[] = [];
  let from = 0;
  const read = (): void => {
    lines.push(...emitted("update", battle.log.slice(from).join("\n")).p1.filter((line) => line !== ""), request());
    from = battle.log.length;
  };
  battle.setPlayer("p1", { name: "a", team: OURS });
  battle.setPlayer("p2", { name: "b", team: [{ ...foe, evs: { hp: 32, atk: 0, def: 2, spa: 0, spd: 32, spe: 0 } }, BESIDE, ...bench] });
  read();
  battle.makeChoices("team 1234", "team 1234");
  read();
  for (const [ours, theirs] of choices) {
    battle.makeChoices(ours, theirs);
    read();
  }
  const last = lines.pop() as string;
  return [...lines.map((line) => (line.startsWith("|showteam|p2|") ? sheet(line) : line)), ...happened, last];
}
const HOLDS = setOf("Garchomp", "Rough Skin", ["Earthquake", "Protect"], { item: "Haban Berry", nature: "Impish" });
const CHARIZARD = setOf("Charizard", "Blaze", ["Flamethrower", "Protect"], { item: "Charizardite X", nature: "Bold" });
const MARVEL = setOf("Dragonite", "Multiscale", ["Protect", "Extreme Speed"], { nature: "Bold" });
const paste = (set: PokemonSet): string => exportPaste(engine, [structuredClone(set)]);
const first = (rows: readonly FeatureRow[], move = 1): number => {
  const row = rows.find((one) => one.slot === 0 && one.move === move && one.target === 1 && !one.mega);
  if (row?.kind !== "computed") throw new Error(`no number: ${JSON.stringify(row)}`);
  return row.max_ppm;
};

describe("the question about an opponent in an open-sheet game", () => {
  it.each([
    ["the sheet's item, ability and nature", HOLDS, [], { set: paste(HOLDS), mega: false, status: null }],
    ["a berry it has eaten is gone", HOLDS, ["|-enditem|p2a: Garchomp|Haban Berry|[eat]"], { set: paste({ ...HOLDS, item: "" }), mega: false, status: null }],
    ["an item knocked off is gone", HOLDS, ["|-enditem|p2a: Garchomp|Haban Berry|[from] move: Knock Off|[of] p1a: Garchomp"], { set: paste({ ...HOLDS, item: "" }), mega: false, status: null }],
    ["an item it was given by Trick", HOLDS, ["|-item|p2a: Garchomp|Leftovers|[from] move: Trick"], { set: paste({ ...HOLDS, item: "Leftovers" }), mega: false, status: null }],
    ["a Mega Evolution is its base species with the stone", CHARIZARD, ["|detailschange|p2a: Charizard|Charizard-Mega-X, L50, M", "|-mega|p2a: Charizard|Charizard|Charizardite X"], { set: paste(CHARIZARD), mega: true, status: null }],
    ["a status", MARVEL, ["|-status|p2a: Dragonite|brn"], { set: paste(MARVEL), mega: false, status: "brn" }],
    ["another ability in force is declared beside the sheet's", MARVEL, ["|-ability|p2a: Dragonite|Levitate|[from] move: Skill Swap|[of] p2b: Milotic"], { set: paste(MARVEL), mega: false, status: null, ability: "levitate" }],
  ] as [string, PokemonSet, string[], Defender][])("%s", (_name, foe, happened, want) => {
    const { rows, asked, unpriced } = ask(against(foe, { happened }), "p1", OURS);
    const found = asked.get(toId(foe.species)) as Defender & { [key: string]: unknown };
    const { set, mega, status, ability } = found;
    const gender = (importPaste(engine, set)[0] as PokemonSet).gender;
    // The battle shows the gender, which the sheet leaves to it.
    expect({ set, mega, status, ...(ability === undefined ? {} : { ability }) }).toEqual({ ...want, set: paste({ ...(importPaste(engine, want.set)[0] as PokemonSet), gender }) });
    expect(unpriced).toBeUndefined();
    expect(first(rows)).toBeGreaterThan(0);
  });

  it("the sheet's berry and nature lower the number, the berry only while it is held, and the assumed set knows neither", () => {
    const held = ask(against(HOLDS), "p1", OURS);
    const eaten = ask(against(HOLDS, { happened: ["|-enditem|p2a: Garchomp|Haban Berry|[eat]"] }), "p1", OURS);
    expect(first(held.rows)).toBeLessThan(first(eaten.rows));
    expect(first(eaten.rows)).toBeLessThan(first(held.plain()));
  });

  it("the sheet's ability changes the number where the assumed one does not", () => {
    const halved = ask(against(MARVEL), "p1", OURS);
    expect(vocabulary.roster.find((entry) => entry.id === "dragonite")?.abilities[0]).not.toBe("multiscale");
    expect(first(halved.rows)).toBeLessThan(first(halved.plain()));
  });
});

describe("an unusual opponent in an open-sheet game loses at most its own rows", () => {
  const computed = (rows: readonly FeatureRow[], target: number): number => rows.filter((row) => row.target === target && row.kind === "computed").length;
  const entry = (from: string, to: string) => (line: string): string => {
    expect(line).toContain(from);
    return line.replace(from, to);
  };

  it("a cosmetic form is asked about as its base species", () => {
    const { rows, asked, unpriced } = ask(against(setOf("Florges-Blue", "Flower Veil", ["Moonblast", "Protect"], { gender: "F" })), "p1", OURS);
    expect((importPaste(engine, (asked.get("florges") as Defender).set)[0] as PokemonSet).species).toBe("Florges");
    expect(unpriced).toBeUndefined();
    expect(computed(rows, 1)).toBeGreaterThan(0);
  });

  it("an empty nature is the assumed one", () => {
    const { asked, unpriced } = ask(against(HOLDS, { sheet: entry("|Impish|", "||") }), "p1", OURS);
    expect(toId((importPaste(engine, (asked.get("garchomp") as Defender).set)[0] as PokemonSet).nature)).toBe(config.assumed_set.nature);
    expect(unpriced).toBeUndefined();
  });

  it.each([
    ["a move the species cannot have", HOLDS, { sheet: entry("|Earthquake,Protect|", "|Earthquake,BehemothBlade|") }, "no_legal_set"],
    ["a set the validator refuses", HOLDS, { sheet: entry("|RoughSkin|", "|Levitate|") }, "no_legal_set"],
    ["a paralysis its Limber blocks", setOf("Liepard", "Limber", ["Protect"]), { happened: ["|-status|p2a: Liepard|par"] }, "status_blocked"],
  ] as [string, PokemonSet, Parameters<typeof against>[1], string][])("%s: its rows have no number, and the other opponent keeps its own", (_name, foe, change, cause) => {
    const { rows, unpriced } = ask(against(foe, change), "p1", OURS);
    const own = rows.filter((row) => row.target === 1);
    expect(own.length).toBeGreaterThan(0);
    for (const row of own) expect(row).toMatchObject({ kind: "unsupported", reason: "query_kind" });
    expect(unpriced).toEqual({ [cause]: own.length });
    expect(computed(rows, 2)).toBeGreaterThan(0);
    // The other opponent's rows are those of a game in which nothing is unusual.
    expect(rows.filter((row) => row.target === 2)).toEqual(ask(against(HOLDS), "p1", OURS).rows.filter((row) => row.target === 2));
  });
});

describe("an opponent under Illusion in an open-sheet game", () => {
  const ZOROARK = setOf("Zoroark", "Illusion", ["Dark Pulse", "Protect"]);
  const named = (asked: Map<string, Defender>): string[] => [...asked.keys()].sort();

  it("is asked about as the one it shows, and as itself once the battle unmasks it", () => {
    const masked = ask(against(ZOROARK), "p1", OURS);
    expect(named(masked.asked)).toEqual(["milotic", "pikachu"]);
    expect((importPaste(engine, (masked.asked.get("pikachu") as Defender).set)[0] as PokemonSet).ability).toBe("Static");
    const lines = against(ZOROARK, { choices: [["move dragonclaw 1, move protect", "move darkpulse 1, move protect"]] });
    expect(lines.some((line) => line.startsWith("|replace|p2a: Zoroark|"))).toBe(true);
    const shown = ask(lines, "p1", OURS);
    expect(named(shown.asked)).toEqual(["milotic", "zoroark"]);
    expect([masked.unpriced, shown.unpriced]).toEqual([undefined, undefined]);
  });

  it("the Pokemon the reader adds when one is seen twice: its line is flagged, which refuses that request in every set; after it, its rows alone have no number", () => {
    const twice: [string, string] = ["move protect, move protect", "move darkpulse 1, switch 4"];
    const lines = against(ZOROARK, { choices: [twice] });
    expect(stateAfter(lines, "p1").opponent.roster.filter((mon) => (mon as PublicMon & { phantom?: boolean }).phantom)).toHaveLength(1);
    expect(() => ask(lines, "p1", OURS)).toThrow("the state reader flagged a line");
    const { candidates } = enumerateCandidates(withoutTurnChoice(decodeRequest((lines.at(-1) as string).slice("|request|".length))));
    const channel = playerChannel({ schema_version: 1, data_class: "synthetic", player: "p1", lines }, "open");
    expect(() => candidateFeatures(engine, configs(), channel, OURS, candidates)).toThrow("the state reader flagged a line");
    const { rows, unpriced } = ask(against(ZOROARK, { choices: [twice, ["move swordsdance, move sunnyday", "move protect, move protect"]] }), "p1", OURS);
    const without = rows.filter((row) => row.target === 2);
    expect(without.length).toBeGreaterThan(0);
    for (const row of without) expect(row).toMatchObject({ kind: "unsupported", reason: "query_kind" });
    expect(unpriced).toEqual({ no_sheet_entry: without.length });
    expect(rows.some((row) => row.target === 1 && row.kind === "computed")).toBe(true);
  });
});

// ---------------------------------------------------------------- the committed games, against the true team

/** The opponent's true set at `evs` and `ivs`, as the battle's Pokemon `mon`. */
const trueSet = (team: PokemonSet[], mon: PublicMon, evs?: StatTable): AssumedSet => {
  const real = team.find((one) => [mon.species, mon.base_species].includes(toId(one.species))) as PokemonSet;
  const set = { ...structuredClone(real), name: "", gender: mon.gender ?? real.gender ?? "", evs: evs ?? real.evs, ivs: evs === undefined ? real.ivs : defaultIvs() } as PokemonSet;
  return { set, paste: paste(set), revealed_moves: set.moves.map(toId), filler_moves: [], unplaceable_moves: [], shown_hp_percent: mon.fainted ? 0 : mon.hp_num, mega: mon.mega };
};
/** Whether the battle has changed what the sheet says of it, read without the module this tests. */
const changed = (team: PokemonSet[], mon: PublicMon): boolean => {
  const real = trueSet(team, mon).set;
  const dex = engine.sim.Dex.mod(engine.sim.Dex.formats.get(OPEN_SHEET_FORMAT).mod);
  const form = [mon.temp_species, mon.species].some((id) => id !== null && !mon.mega && (dex.species.get(id) as unknown as { battleOnly?: string }).battleOnly !== undefined);
  const state = mon.volatiles.some((id) => ["transform", "typechange", "typeadd"].includes(id));
  return form || state || mon.ability_received || mon.ability_suppressed || (mon.item_known && toId(real.item) !== (mon.item ?? "")) || (!mon.mega && mon.ability !== null && mon.ability !== toId(real.ability));
};

describe("the committed open-sheet games against the opponent's true team", () => {
  it("every row equals the one about its true set with the record's Stat Points, and its real Stat Points would give others", () => {
    const total = { requests: 0, foes: 0, left_out: 0, rows: 0, other_points: 0 };
    for (const file of openSheetFiles()) {
      const document = battleDocument(file);
      let compared = 0;
      for (const seat of ["p1", "p2"] as const) {
        const { lines } = document.channels[seat] as { lines: string[] };
        const [team, real] = [document.teams[seat], document.teams[seat === "p1" ? "p2" : "p1"]] as [PokemonSet[], PokemonSet[]];
        for (const [index, line] of lines.entries()) {
          if (!line.startsWith("|request|{") || (JSON.parse(line.slice("|request|".length)) as { active?: unknown }).active === undefined) continue;
          const upTo = lines.slice(0, index + 1);
          const { opponent } = stateAfter(upTo, seat);
          const sheet = ask(upTo, seat, team);
          const truth = ask(upTo, seat, team, (mon) => trueSet(real, mon, points())).rows;
          const known = ask(upTo, seat, team, (mon) => trueSet(real, mon)).rows;
          let here = 0;
          for (const [position, letter] of Object.keys(opponent.slots).sort().entries()) {
            const mon = opponent.roster[opponent.slots[letter] ?? -1];
            if (mon === undefined || mon.fainted) continue;
            const into = (rows: readonly FeatureRow[]) => rows.filter((row) => row.target === position + 1);
            if (into(sheet.rows).length === 0) continue;
            total.foes += 1;
            if (changed(real, mon)) {
              total.left_out += 1;
              continue;
            }
            expect(into(sheet.rows), `${file} ${seat} line ${index} ${letter}`).toEqual(into(truth));
            total.rows += into(truth).length;
            if (JSON.stringify(into(known)) !== JSON.stringify(into(truth))) total.other_points += 1;
            here += 1;
          }
          if (here > 0) compared += 1;
        }
      }
      expect(compared, file).toBeGreaterThanOrEqual(3);
      total.requests += compared;
    }
    process.stdout.write(`open-sheet games against the true team: ${JSON.stringify(total)}\n`);
    expect(total.rows).toBeGreaterThan(500);
    expect(total.other_points).toBeGreaterThan(50);
  }, 600_000);
});
