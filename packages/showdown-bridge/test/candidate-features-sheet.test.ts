// `probe-damage-sheet/1`: the opponent's sheet in an open-sheet game, `probe-damage/4`'s rows in a closed one, and what happens where the sheet
// gives no set. The channels are the committed games', some with one line of the engine's put in before the request that is asked.
import { withoutTurnChoice } from "../src/waiting-switches.ts";
import { createInterpreter, type PublicMon, type PublicSheetMon, type PublicState } from "@areneon/public-state";
import { describe, expect, it } from "vitest";
import { battleDocument, openSheetFiles } from "../scripts/native-rows-ref.ts";
import { ACTIVE_FORMAT } from "../src/active-regulation.ts";
import { batchRunnerOf, createFeatureMemo, FEATURE_SET_4, FEATURE_SET_SHEET, type FeatureConfigs, featureSetHash, featureSetIdentity } from "../src/candidate-features.ts";
import { candidateFeatures4 } from "../src/candidate-features-4.ts";
import { candidateFeaturesSheet, candidateFeaturesSheetG } from "../src/candidate-features-sheet.ts";
import { enumerateCandidates } from "../src/choices.ts";
import { AssumedSetError } from "../src/damage-aware-assumed-set.ts";
import type { PokemonSet } from "../src/engine.ts";
import { buildFeatures, buildFeaturesG, isFeatureSetId } from "../src/feature-build.ts";
import { probeMechanics } from "../src/mechanics-probe.ts";
import type { ParsedMechanicsQuery } from "../src/mechanics-query.ts";
import { driveSync } from "../src/probe-batch.ts";
import { playerChannel } from "../src/player-channel.ts";
import { decodeRequest } from "../src/request.ts";
import { buildSheetSet, sheetSetOf } from "../src/sheet-assumed-set.ts";
import { exportPaste } from "../src/teams.ts";
import { config, engine, mechanics, snapshot, toId, vocabulary } from "./damage-aware-support.ts";

type Seat = "p1" | "p2";
type Document = ReturnType<typeof battleDocument>;
const configs = (change: Partial<FeatureConfigs> = {}): FeatureConfigs => ({ vocabulary, config, mechanics, snapshot, data_class: "synthetic", ...change });
const linesOf = (document: Document, seat: Seat): string[] => (document.channels[seat] as { lines: string[] }).lines;
/** What the shared reader shows `seat` after `lines`. */
const stateAfter = (lines: readonly string[], seat: Seat): PublicState => {
  const reader = createInterpreter({ player: seat });
  for (const line of lines) reader.feed(line);
  return reader.snapshot();
};
const foeOf = (seat: Seat): Seat => (seat === "p1" ? "p2" : "p1");
const open = openSheetFiles().map((file) => ({ file, document: battleDocument(file) }));
const game = (id: string): Document => (open.find(({ file }) => file.endsWith(`${id}.json`)) as { document: Document }).document;

/** Both sets' features at the move request on line `index`, `inserted` put in just before it. */
function ask(document: Document, seat: Seat, index: number, regime: "open" | "closed", inserted: string[] = [], change: Partial<FeatureConfigs> = {}) {
  const lines = [...linesOf(document, seat).slice(0, index), ...inserted, linesOf(document, seat)[index] as string];
  const channel = playerChannel({ schema_version: 1, data_class: "synthetic", player: seat, lines }, regime);
  const { candidates } = enumerateCandidates(withoutTurnChoice(decodeRequest((lines.at(-1) as string).slice("|request|".length))));
  const team = document.teams[seat] as PokemonSet[];
  const memo = createFeatureMemo();
  const sheet = candidateFeaturesSheet(engine, configs(change), channel, team, candidates, memo);
  return { sheet, memo, damage: candidateFeatures4(engine, configs(change), channel, team, candidates) };
}
const moveRequests = (document: Document, seat: Seat): number[] =>
  linesOf(document, seat).flatMap((line, index) => (line.startsWith("|request|{") && (JSON.parse(line.slice("|request|".length)) as { active?: unknown }).active !== undefined ? [index] : []));
/** The first move request at which the foe with this base species stands at `a` or `b`, and its position. */
function when(document: Document, seat: Seat, base: string): { index: number; letter: string; name: string; target: number } {
  for (const index of moveRequests(document, seat)) {
    const { opponent } = stateAfter(linesOf(document, seat).slice(0, index + 1), seat);
    for (const [target, letter] of Object.keys(opponent.slots).sort().entries()) {
      const mon = opponent.roster[opponent.slots[letter] ?? -1];
      if (mon?.base_species === base && !mon.fainted) return { index, letter, name: mon.name as string, target: target + 1 };
    }
  }
  throw new Error(`${base} is never in play at a move request`);
}

describe("probe-damage-sheet/1 in a closed-sheet game", () => {
  it.each(["b00", "b01", "b02"])("gives probe-damage/4's rows, every one (%s)", (id) => {
    const document = battleDocument(`fixtures/showdown/${ACTIVE_FORMAT}/random/${id}.json`);
    let rows = 0;
    for (const seat of ["p1", "p2"] as const) {
      for (const index of moveRequests(document, seat)) {
        const { sheet, damage } = ask(document, seat, index, "closed");
        expect(sheet.rows).toEqual(damage.rows);
        expect(sheet.feature_set).toBe(FEATURE_SET_SHEET);
        expect(sheet.feature_set_hash).not.toBe(damage.feature_set_hash);
        rows += sheet.rows.length;
      }
    }
    expect(rows).toBeGreaterThan(100);
  }, 120_000);

  it("never gets the sheet source: a sheet line in its channel is refused before any builder reads it", () => {
    const document = game("o07");
    expect(() => ask(document, "p1", moveRequests(document, "p1")[0] as number, "closed")).toThrow("a closed-sheet format's channel holds a |showteam| line");
  });
});

describe("probe-damage-sheet/1 in an open-sheet game", () => {
  it("asks about the sets the sheets show, and only those", () => {
    let different = 0;
    for (const { document } of open) {
      for (const seat of ["p1", "p2"] as const) {
        const real = document.teams[foeOf(seat)] as PokemonSet[];
        const index = moveRequests(document, seat)[0] as number;
        const defenders: string[] = [];
        const probe: NonNullable<FeatureConfigs["probe"]> = (context, query) => {
          if (query.query.kind === "damage") defenders.push(query.query.defender.set);
          return probeMechanics(context, query);
        };
        const { sheet, damage, memo } = ask(document, seat, index, "open", [], { probe });
        const asked = new Set(defenders);
        expect(memo.unpriced).toBeUndefined();
        if (JSON.stringify(sheet.rows) !== JSON.stringify(damage.rows)) different += 1;
        for (const { mon, set } of foesWithSets(document, seat, index)) {
          const own = real.find((one) => toId(one.species) === mon.species || toId(one.species) === mon.base_species) as PokemonSet;
          expect(asked.has(exportPaste(engine, [set]))).toBe(true);
          expect(set.ability).toBe(own.ability);
          expect(set.nature).toBe(own.nature);
          expect(set.moves).toEqual(own.moves);
          if (!mon.item_known) expect(set.item).toBe(own.item);
          // The sheet shows no Stat Points: the record's stand in, whatever the opponent really has.
          expect(set.evs).toEqual(config.assumed_set.stat_points);
        }
      }
    }
    // Few of these first requests: every committed team has a neutral nature, as the assumed set does, so an ability or an item has to make the difference.
    expect(different).toBeGreaterThanOrEqual(5);
  }, 120_000);

  it("refuses every request when the reader could not take the sheet, and never assumes the sets instead", () => {
    const document = game("o07");
    const broken: Document = { ...document, channels: { p1: { lines: linesOf(document, "p1").map((line) => (line.startsWith("|showteam|p2|") ? line.replace("|||50|]", "|||500|]") : line)) } } };
    expect(linesOf(broken, "p1")).not.toEqual(linesOf(document, "p1"));
    for (const index of moveRequests(document, "p1").slice(0, 2)) expect(() => ask(broken, "p1", index, "open")).toThrow("the state reader flagged a line");
  });

  it("reads the nature of the sheet: a bulkier one lowers the damage of physical moves", () => {
    const document = game("o07");
    const bulky: Document = { ...document, channels: { p1: { lines: linesOf(document, "p1").map((line) => (line.startsWith("|showteam|p2|") ? line.replaceAll("|Serious|", "|Impish|") : line)) } } };
    expect(linesOf(bulky, "p1")).not.toEqual(linesOf(document, "p1"));
    let lower = 0;
    for (const index of moveRequests(document, "p1").slice(0, 4)) {
      const plain = ask(document, "p1", index, "open");
      const sturdy = ask(bulky, "p1", index, "open");
      // Nothing but the sheet changed, and probe-damage/4 does not read it.
      expect(sturdy.damage.rows).toEqual(plain.damage.rows);
      for (const [at, row] of sturdy.sheet.rows.entries()) {
        const before = plain.sheet.rows[at] as typeof row;
        if (row.kind !== "computed" || before.kind !== "computed") continue;
        expect(row.max_ppm).toBeLessThanOrEqual(before.max_ppm);
        if (row.max_ppm < before.max_ppm) lower += 1;
      }
    }
    expect(lower).toBeGreaterThan(0);
  }, 60_000);

  const foesWithSets = (document: Document, seat: Seat, index: number) => {
    const { opponent } = stateAfter(linesOf(document, seat).slice(0, index + 1), seat);
    return Object.values(opponent.slots).flatMap((at) => {
      const mon = opponent.roster[at ?? -1];
      const entry = opponent.sheet?.[at ?? -1];
      return mon === undefined || mon.fainted || entry === undefined ? [] : [{ mon, set: buildSheetSet({ engine, vocabulary, config }, mon, entry).set }];
    });
  };

  /** The rows into the foe at `target` and into the other one, with the counts. */
  const split = (asked: ReturnType<typeof ask>, target: number) => ({ into: asked.sheet.rows.filter((row) => row.target === target), other: asked.sheet.rows.filter((row) => row.target !== target), counts: asked.memo.unpriced });

  it.each([
    ["a transformed Pokemon", "transformed", (at: string) => [`|-transform|${at}|p1a: Nobody`], "o07", "greninja"],
    ["a status the sheet's ability blocks", "status_blocked", (at: string) => [`|-status|${at}|par`], "o00", "liepard"],
  ] as const)("%s has unsupported rows, counted, and the other foe keeps its own", (_name, cause, lines, id, base) => {
    const document = game(id);
    const at = when(document, "p1", base);
    const target = `p2${at.letter}: ${at.name}`;
    const { own } = stateAfter(linesOf(document, "p1").slice(0, at.index + 1), "p1");
    const [letter, slot] = Object.entries(own.slots).find(([, one]) => one !== null) as [string, number];
    const before = split(ask(document, "p1", at.index, "open"), at.target);
    const after = split(ask(document, "p1", at.index, "open", lines(target).map((line) => line.replace("p1a: Nobody", `p1${letter}: ${own.roster[slot]?.name}`))), at.target);
    expect(after.into.length).toBeGreaterThan(0);
    expect(after.into).toEqual(before.into.map(({ slot, move, target: loc, mega }) => ({ slot, move, target: loc, mega, kind: "unsupported", reason: "query_kind" })));
    expect(after.other).toEqual(before.other);
    expect(after.counts).toEqual({ [cause]: after.into.length });
  }, 60_000);

  it("a status the sheet's ability blocks is no riddle once another ability is in force", () => {
    const document = game("o00");
    const at = when(document, "p1", "liepard");
    const foe = `p2${at.letter}: ${at.name}`;
    const { sheet, memo } = ask(document, "p1", at.index, "open", [`|-ability|${foe}|Keen Eye|[from] move: Skill Swap|[of] ${foe}`, `|-status|${foe}|par`]);
    expect(sheet.rows.filter((row) => row.target === at.target).some((row) => row.kind === "computed")).toBe(true);
    expect(memo.unpriced).toBeUndefined();
  });

  it("a Pokemon the sheet cannot make a legal set for is counted, and nothing is assumed in its place", () => {
    const document = game("o07");
    const index = moveRequests(document, "p1")[0] as number;
    const refuse: FeatureConfigs["assume"] = () => { throw new AssumedSetError("no legal set"); };
    const { sheet, memo } = ask(document, "p1", index, "open", [], {});
    const refused = createFeatureMemo();
    const lines = linesOf(document, "p1").slice(0, index + 1);
    const { candidates } = enumerateCandidates(withoutTurnChoice(decodeRequest((lines.at(-1) as string).slice("|request|".length))));
    const rows = candidateFeaturesSheet(engine, configs({ assume: refuse }), playerChannel({ schema_version: 1, data_class: "synthetic", player: "p1", lines }, "open"), document.teams.p1 as PokemonSet[], candidates, refused).rows;
    expect(rows).toHaveLength(sheet.rows.length);
    expect(rows.every((row) => row.kind === "unsupported" && row.reason === "query_kind")).toBe(true);
    expect(refused.unpriced).toEqual({ no_legal_set: rows.length });
    expect(memo.unpriced).toBeUndefined();
  }, 60_000);
});

describe("the set of a sheet entry", () => {
  const entry = (change: Partial<PublicSheetMon> = {}): PublicSheetMon => ({ species: "garchomp", item: "leftovers", ability: "roughskin", moves: ["earthquake", "dragonclaw", "protect", "rockslide"], nature: "jolly", gender: "F", level: 50, ...change });
  const mon = (change: Partial<PublicMon> = {}): PublicMon =>
    ({ own: false, name: "X", base_species: "garchomp", species: "garchomp", temp_species: null, level: 50, gender: "F", hp_num: 100, hp_den: 100, status: null, fainted: false, boosts: {}, volatiles: [], moves_revealed: [], item: null, item_known: false, item_lost: false, item_received: false, ability: null, ability_received: false, ability_suppressed: false, mega: false, mega_stone: null, ...change }) as unknown as PublicMon;
  const built = (shown: Partial<PublicMon>, sheet: Partial<PublicSheetMon> = {}): PokemonSet => buildSheetSet({ engine, vocabulary, config }, mon(shown), entry(sheet)).set;

  it("takes every field the sheet shows, and the record's nature for an empty one", () => {
    expect(built({})).toMatchObject({ species: "Garchomp", item: "Leftovers", ability: "Rough Skin", nature: "Jolly", gender: "F", level: 50, moves: ["Earthquake", "Dragon Claw", "Protect", "Rock Slide"] });
    expect(toId(built({}, { nature: null }).nature)).toBe(config.assumed_set.nature);
  });

  it("takes the item the battle shows over the sheet's: swapped (Trick), or gone", () => {
    expect(built({ item: "choicescarf", item_known: true, item_received: true }).item).toBe("Choice Scarf");
    expect(built({ item: null, item_known: true, item_lost: true }).item).toBe("");
  });

  it("always holds the built ability: another one in force is declared beside the set, not put into it (Skill Swap)", () => {
    expect(built({ ability: "levitate", ability_received: true }).ability).toBe("Rough Skin");
    expect(built({ ability: "sandveil", ability_received: true }).ability).toBe("Rough Skin");
  });

  it("takes a form that exists only in battle, in whichever field the reader shows it, and the sheet's species otherwise", () => {
    const aegislash = { species: "aegislash", ability: "stancechange", moves: ["shadowball", "kingsshield"], item: null };
    const at = { base_species: "aegislash", species: "aegislash" };
    expect(built({ ...at, temp_species: "aegislashblade" }, aegislash).species).toBe("Aegislash-Blade");
    expect(built(at, aegislash).species).toBe("Aegislash");
    expect(built({ base_species: "palafin", species: "palafinhero" }, { species: "palafin", ability: "zerotohero", moves: ["jetpunch"], item: null }).species).toBe("Palafin-Hero");
    // Not a battle form: the sheet says which Greninja it is, though the battle shows the plain one.
    expect(built({ base_species: "greninja", species: "greninja" }, { species: "greninjabond", ability: "battlebond", moves: ["surf"], item: null }).species).toBe("Greninja-Bond");
    // Another species' form is a copy, never this Pokemon's.
    expect(built({ temp_species: "aegislashblade" }).species).toBe("Garchomp");
  });

  it("falls back to the base species for a form the roster does not list (a cosmetic one)", () => {
    expect(vocabulary.roster.some((one) => one.id === "florgesblue")).toBe(false);
    expect(built({ base_species: "florges", species: "florgesblue" }, { species: "florgesblue", ability: "flowerveil", moves: ["moonblast"], item: null }).species).toBe("Florges");
  });

  it("declares a Mega Evolved Pokemon as its base species with the stone", () => {
    const shown = mon({ base_species: "charizard", species: "charizardmegax", mega: true, mega_stone: "charizarditex", ability: "toughclaws", item: "charizarditex", item_known: true });
    expect(buildSheetSet({ engine, vocabulary, config }, shown, entry({ species: "charizard", ability: "blaze", moves: ["flareblitz"], item: "charizarditex" }))).toMatchObject({ mega: true, set: { species: "Charizard", item: "Charizardite X", ability: "Blaze" } });
  });

  it("does not filter the sheet's moves: one the species cannot have makes the set illegal, never a set without it", () => {
    expect(() => built({}, { moves: ["earthquake", "behemothblade"] })).toThrow(AssumedSetError);
    expect(() => built({}, { ability: "levitate" })).toThrow("no legal set holds");
  });

  it("says why there is no set, and lets a defect through", () => {
    const context = { engine, vocabulary, config };
    // An Illusion twin the reader adds stands after the sheet's six.
    expect(sheetSetOf(context, mon({ phantom: true }), undefined)).toBe("no_sheet_entry");
    expect(sheetSetOf(context, mon(), entry({ ability: "levitate" }))).toBe("no_legal_set");
    expect(sheetSetOf(context, mon(), entry())).toEqual(buildSheetSet(context, mon(), entry()));
    expect(() => sheetSetOf(context, mon(), entry(), () => { throw new TypeError("a defect"); })).toThrow(TypeError);
  });

  it("refuses an own Pokemon, a species nobody lists, an unknown nature and hit points not out of 100", () => {
    expect(() => built({ own: true })).toThrow("opponent's");
    expect(() => built({ base_species: "zacian", species: "zaciancrowned" }, { species: "zaciancrowned", ability: "intrepidsword", moves: ["behemothblade"], item: "rustedsword" })).toThrow("not in the team vocabulary's roster");
    expect(() => built({}, { nature: "nosuch" })).toThrow("nature");
    expect(() => built({ hp_den: 48 })).toThrow("out of 100");
  });
});

describe("the feature set's identity", () => {
  it("is probe-damage/4's with its name and the sheet rule, and the dispatch builds it", () => {
    const { sheet_set_format, ...rest } = featureSetIdentity(engine, configs(), FEATURE_SET_SHEET);
    expect(sheet_set_format).toBe("sheet-set/1");
    expect({ ...rest, feature_set: FEATURE_SET_4 }).toEqual(featureSetIdentity(engine, configs(), FEATURE_SET_4));
    expect(isFeatureSetId(FEATURE_SET_SHEET)).toBe(true);
    const document = game("o07");
    const index = moveRequests(document, "p2")[0] as number;
    const lines = linesOf(document, "p2").slice(0, index + 1);
    const { candidates } = enumerateCandidates(withoutTurnChoice(decodeRequest((lines.at(-1) as string).slice("|request|".length))));
    const channel = playerChannel({ schema_version: 1, data_class: "synthetic", player: "p2", lines }, "open");
    const made = buildFeatures(engine, configs({ feature_set: FEATURE_SET_SHEET }), channel, document.teams.p2 as PokemonSet[], candidates, createFeatureMemo());
    expect(made).toEqual(ask(document, "p2", index, "open").sheet);
    // Batched, and without a memo or a rules snapshot given: the same.
    const { snapshot: _given, ...bare } = configs({ feature_set: FEATURE_SET_SHEET });
    const batched = batchRunnerOf(engine, bare);
    const run = (query: ParsedMechanicsQuery) => probeMechanics({ engine, config: mechanics, snapshot }, query).result;
    expect(driveSync(buildFeaturesG(engine, batched.configs, channel, document.teams.p2 as PokemonSet[], candidates, createFeatureMemo()), run)).toEqual(made);
    expect(driveSync(candidateFeaturesSheetG(engine, bare, channel, document.teams.p2 as PokemonSet[], candidates), run)).toEqual(made);
    expect(candidateFeaturesSheet(engine, bare, channel, document.teams.p2 as PokemonSet[], candidates)).toEqual(made);
    expect(made.feature_set_hash).toBe(featureSetHash(featureSetIdentity(engine, configs(), FEATURE_SET_SHEET)));
  });
});
