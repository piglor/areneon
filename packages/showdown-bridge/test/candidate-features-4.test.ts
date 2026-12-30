// `probe-damage/4` against `probe-damage/1`, row by row over the committed random games, and its forms against the engine's own damage.
import { withoutTurnChoice } from "../src/waiting-switches.ts";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { createHeldFacts, createInterpreter, factsOf, type PublicMon, type PublicState } from "@areneon/public-state";
import { describe, expect, it } from "vitest";
import { type BattleDocument, battleDocument, corpusFiles, formatOf, openSheetFiles } from "../scripts/native-rows-ref.ts";
import { emitted } from "../src/battle-trace.ts";
import { candidateFeatures, createFeatureMemo, FEATURE_SET_4, FeatureBuildError, type FeatureConfigs, type FeatureRow, featureSetIdentity } from "../src/candidate-features.ts";
import { candidateFeatures4, candidateFeatures4G } from "../src/candidate-features-4.ts";
import { enumerateCandidates } from "../src/choices.ts";
import type { PokemonSet } from "../src/engine.ts";
import { buildFeatures, buildFeaturesG, isFeatureSetId } from "../src/feature-build.ts";
import { GOLDEN_DIR, GOLDEN_FORMAT } from "../src/golden.ts";
import type { ParsedMechanicsQuery } from "../src/mechanics-query.ts";
import { probeMechanics } from "../src/mechanics-probe.ts";
import { playerChannel } from "../src/player-channel.ts";
import { driveSync } from "../src/probe-batch.ts";
import { decodeRequest } from "../src/request.ts";
import { battleForm, unpricedState } from "../src/shown-state.ts";
import { config, engine, mechanics, snapshot, vocabulary } from "./damage-aware-support.ts";

type Seat = "p1" | "p2";
const configs = (change: Partial<FeatureConfigs> = {}): FeatureConfigs => ({ vocabulary, config, mechanics, snapshot, data_class: "synthetic", ...change });
const stateAfter = (lines: readonly string[], seat: Seat): PublicState => {
  const reader = createInterpreter({ player: seat });
  for (const line of lines) reader.feed(line);
  return reader.snapshot();
};
const requestsOf = (lines: readonly string[]): number[] => lines.flatMap((line, index) => (line.startsWith("|request|{") && (JSON.parse(line.slice("|request|".length)) as { active?: unknown }).active !== undefined ? [index] : []));
const input = (lines: string[], seat: Seat, regime: "closed" | "open" = "closed") => ({
  channel: playerChannel({ schema_version: 1, data_class: "synthetic", player: seat, lines }, regime),
  candidates: enumerateCandidates(withoutTurnChoice(decodeRequest((lines.at(-1) as string).slice("|request|".length)))).candidates,
});
const dex = engine.sim.Dex.mod(engine.sim.Dex.formats.get(GOLDEN_FORMAT).mod);

/** The rows, or the code of the builder's refusal. */
const rowsOr = (build: () => FeatureRow[]): FeatureRow[] | string => {
  try {
    return build();
  } catch (error) {
    if (error instanceof FeatureBuildError) return error.code;
    throw error;
  }
};

/** What the test itself reads of a Pokemon, without the module it tests. */
const stateOf = (mon: PublicMon | undefined): "transformed" | "changed_types" | "form" | null => {
  if (mon === undefined) return null;
  if (mon.volatiles.includes("transform")) return "transformed";
  if (mon.volatiles.some((id) => id === "typechange" || id === "typeadd")) return "changed_types";
  return !mon.mega && [mon.temp_species, mon.species].some((id) => id !== null && (dex.species.get(id) as unknown as { battleOnly?: string }).battleOnly !== undefined) ? "form" : null;
};

const toId = (text: string): string => text.toLowerCase().replace(/[^a-z0-9]/g, "");
/** Whether the player sees another ability in force than the Pokemon's species, or our own team, can give; read without the module this tests. */
const otherAbility = (mon: PublicMon | undefined, ours?: { stated: string; team: PokemonSet[] }): boolean => {
  if (mon === undefined) return false;
  if (mon.ability_suppressed) return true;
  // A Mega form gives its own; a later change (Trace, as a Mega Meowstic has) is another again.
  if (mon.mega) return ours === undefined ? mon.ability_received : toId((dex.species.get(mon.species as string) as unknown as { abilities: Record<string, string> }).abilities["0"] as string) !== ours.stated;
  if (ours !== undefined) return !ours.team.some((set) => [set.species, dex.species.get(set.species).baseSpecies].includes(mon.name as string) && toId(set.ability) === ours.stated);
  const listed = vocabulary.roster.filter((entry) => entry.id === mon.species || entry.id === mon.base_species).flatMap((entry) => entry.abilities);
  return mon.ability_received || (mon.ability !== null && !listed.includes(mon.ability));
};

/** Whether a line names an ability with this opponent in it, but the shared reader shows none (a weather, a terrain, contact damage, a Skill Swap). */
const namedOnly = (lines: readonly string[], mon: PublicMon | undefined): boolean =>
  mon !== undefined && !mon.mega && mon.ability === null && lines.some((line) => !line.startsWith("|request|") && line.includes(`: ${mon.name}`) && /ability: |\|Skill Swap\|/.test(line));

/** Whether the lines tell another item or ability on this opponent than the shared reader does: a berry shown after it was eaten, a swap undone by leaving the field. */
const heldOther = (lines: readonly string[], seat: Seat, mon: PublicMon | undefined): boolean => {
  if (mon === undefined) return false;
  const tracker = createHeldFacts(seat, { mega_abilities: {} });
  for (const line of lines) tracker.feed(line);
  const one = factsOf(tracker.snapshot(), mon);
  return one !== undefined && (one.item !== mon.item || one.item_known !== mon.item_known || (!mon.mega && one.ability !== mon.ability));
};

/** Whether the hit loop does something before this move's damage: it ends the screens of the target's side, or our Pokemon's gem is of its type. */
const stepsBefore = (state: PublicState, request: { active: { moves: { id: string }[] }[]; side: { pokemon: { item: string }[] } }, row: FeatureRow): boolean => {
  const id = request.active[row.slot]?.moves[row.move - 1]?.id as string;
  const gem = `${toId((dex as unknown as { moves: { get(id: string): { type: string } } }).moves.get(id).type)}gem`;
  return (["brickbreak", "psychicfangs", "ragingbull"].includes(id) && ["reflect", "auroraveil"].some((one) => state.opponent.conditions[one] !== undefined)) || request.side.pokemon[row.slot]?.item === gem;
};

/** Whether a terrain that is not in play counts in `probe-damage/1`: another one replaced it, and no line says that it ended. */
const terrainKept = (lines: readonly string[]): boolean => {
  const held = new Set<string>();
  let now: string | null = null;
  for (const line of lines) {
    const found = /^\|-field(start|end)\|move: (\w+ Terrain)(?:\||$)/.exec(line);
    if (found === null) continue;
    const id = found[2] as string;
    if (found[1] === "start") held.add((now = id));
    else held.delete(id);
    if (found[1] === "end") now = null;
  }
  return ([...held].sort()[0] ?? null) !== now;
};

interface Game { id: string; document: BattleDocument; regime: "closed" | "open" }
const gameOf = (file: string): Game => ({ id: file, document: battleDocument(file), regime: formatOf(file) === GOLDEN_FORMAT ? "closed" : "open" });
const release = JSON.parse(readFileSync(new URL("../../../config/native-observation/bit-equality.json", import.meta.url), "utf8")) as Parameters<typeof corpusFiles>[0];
const closedGames = corpusFiles(release).map(gameOf);
const isRandom = ({ id }: Game): boolean => id.includes("/random/");

/** Every row of both sets at every move request of `games`: each is equal, or a rule names why not. */
function compare(games: readonly Game[]) {
  const found = { refused: 0, rows: 0, equal: 0, transformed: 0, changed_types: 0, form: 0, form_equal: 0, steps: 0, steps_equal: 0, terrain: 0, terrain_equal: 0, held: 0, held_equal: 0, ability: 0, ability_equal: 0, named: 0, named_equal: 0, already: 0 };
  const counted: Record<string, number> = {};
  for (const { id, document, regime } of games) {
    for (const seat of Object.keys(document.channels) as Seat[]) {
      const { lines } = document.channels[seat] as { lines: string[] };
      const team = document.teams[seat] as PokemonSet[];
      // The answers are shared: a query both sets ask is one question.
      const old = createFeatureMemo();
      const now = { ...createFeatureMemo(), results: old.results };
      for (const index of requestsOf(lines)) {
        const { channel, candidates } = input(lines.slice(0, index + 1), seat, regime);
        const before = rowsOr(() => candidateFeatures(engine, configs(), channel, team, candidates, old).rows);
        const after = rowsOr(() => candidateFeatures4(engine, configs(), channel, team, candidates, now).rows);
        if (typeof before === "string" || typeof after === "string") {
          // A request the one refuses (a line the reader flags, a hidden cosmetic form) the other refuses alike.
          expect(after, `${id} ${seat} line ${index}`).toEqual(before);
          found.refused += 1;
          continue;
        }
        const state = stateAfter(lines.slice(0, index + 1), seat);
        const { own, opponent } = state;
        const at = (side: typeof own, position: number): PublicMon | undefined => side.roster[side.slots[Object.keys(side.slots).sort()[position] as string] ?? -1];
        const request = JSON.parse((lines[index] as string).slice("|request|".length)) as { active: { moves: { id: string }[] }[]; side: { pokemon: { ability: string; item: string }[] } };
        const stated = request.side.pokemon.map((one) => one.ability);
        const where = (row: FeatureRow) => [row.slot, row.move, row.target, row.mega];
        expect(after.map(where)).toEqual(before.map(where));
        for (const [k, row] of after.entries()) {
          const plain = before[k] as FeatureRow;
          const states = [stateOf(at(own, row.slot)), stateOf(at(opponent, row.target - 1))];
          const rule = states.find((one) => one === "transformed" || one === "changed_types") as "transformed" | "changed_types" | undefined;
          found.rows += 1;
          if (rule !== undefined) {
            expect(row, `${id} ${seat} line ${index}`).toMatchObject({ kind: "unsupported", reason: "query_kind" });
            found[rule] += 1;
            if (plain.kind === "unsupported") found.already += 1;
          } else if (otherAbility(at(own, row.slot), { stated: stated[row.slot] as string, team }) || otherAbility(at(opponent, row.target - 1))) {
            found[JSON.stringify(row) === JSON.stringify(plain) ? "ability_equal" : "ability"] += 1;
          } else if (namedOnly(lines.slice(0, index), at(opponent, row.target - 1))) {
            found[JSON.stringify(row) === JSON.stringify(plain) ? "named_equal" : "named"] += 1;
          } else if (heldOther(lines.slice(0, index), seat, at(opponent, row.target - 1))) {
            found[JSON.stringify(row) === JSON.stringify(plain) ? "held_equal" : "held"] += 1;
          } else if (states.includes("form")) {
            found[JSON.stringify(row) === JSON.stringify(plain) ? "form_equal" : "form"] += 1;
          } else if (stepsBefore(state, request, row)) {
            found[JSON.stringify(row) === JSON.stringify(plain) ? "steps_equal" : "steps"] += 1;
          } else if (terrainKept(lines.slice(0, index))) {
            found[JSON.stringify(row) === JSON.stringify(plain) ? "terrain_equal" : "terrain"] += 1;
          } else {
            expect(row, `${id} ${seat} line ${index}`).toEqual(plain);
            found.equal += 1;
          }
        }
      }
      for (const [cause, count] of Object.entries(now.unpriced ?? {})) counted[cause] = (counted[cause] ?? 0) + count;
    }
  }
  // The builder's own count per cause, which a run reports, is the same.
  expect(counted).toEqual(Object.fromEntries((["transformed", "changed_types"] as const).filter((cause) => found[cause] > 0).map((cause) => [cause, found[cause]])));
  return found;
}

describe("probe-damage/4 on the committed games", () => {
  it("differs from probe-damage/1 only in rows a rule names, and nowhere else: the random games", () => {
    const found = compare(closedGames.filter(isRandom));
    // The rows each rule touches; a change of the rules or of the corpus shows here. The forms in these games (busted Mimikyu, hungry Morpeko,
    // rainy Castform) change no number of these rows: the cases below hold the ones that do.
    expect(found).toMatchInlineSnapshot(`
      {
        "ability": 61,
        "ability_equal": 492,
        "already": 46,
        "changed_types": 186,
        "equal": 6436,
        "form": 0,
        "form_equal": 61,
        "held": 29,
        "held_equal": 731,
        "named": 36,
        "named_equal": 852,
        "refused": 2,
        "rows": 8884,
        "steps": 0,
        "steps_equal": 0,
        "terrain": 0,
        "terrain_equal": 0,
        "transformed": 0,
      }
    `);
  }, 300_000);

  it("so in the games built to reach rare states, and in the open-sheet ones, whose sheets it does not read", () => {
    const found = compare([...closedGames.filter((game) => !isRandom(game)), ...openSheetFiles().map(gameOf)]);
    expect(found).toMatchInlineSnapshot(`
      {
        "ability": 120,
        "ability_equal": 1662,
        "already": 94,
        "changed_types": 483,
        "equal": 36200,
        "form": 176,
        "form_equal": 443,
        "held": 234,
        "held_equal": 5153,
        "named": 193,
        "named_equal": 3758,
        "refused": 0,
        "rows": 48993,
        "steps": 44,
        "steps_equal": 16,
        "terrain": 4,
        "terrain_equal": 105,
        "transformed": 402,
      }
    `);
  }, 1_800_000);
});

// ---------------------------------------------------------------- the forms, against the engine

/** A set as the assumed-set rule makes it, so that the rows of either side can be held to a battle of these very sets. */
const plainSet = (species: string, ability: string, moves: string[]): PokemonSet =>
  ({ name: "", species, item: "", ability, moves, nature: "Hardy", gender: "", evs: { ...config.assumed_set.stat_points }, ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 }, level: 50 }) as unknown as PokemonSet;
const FILL = ["Snorlax", "Venusaur", "Charizard", "Clefable"].map((name) => plainSet(name, dex.abilities.get((vocabulary.roster.find((one) => one.id === name.toLowerCase()) as { abilities: string[] }).abilities[0] as string).name, ["Protect"]));

interface SimPokemon { maxhp: number; formeChange(species: string, source: null, permanent: boolean): unknown }
interface Sim {
  log: string[];
  sides: { active: SimPokemon[]; activeRequest: unknown }[];
  randomizer: (damage: number) => number;
  actions: { getDamage(source: SimPokemon, target: SimPokemon, move: unknown, quiet: boolean): number };
  dex: { getActiveMove(move: string): Record<string, unknown> };
  setPlayer(side: string, options: unknown): void;
  makeChoices(...choices: string[]): void;
  singleEvent(...args: unknown[]): unknown;
}
/** A battle of these two in front, before and after Team Preview. */
function battleOf(own: PokemonSet, foe: PokemonSet, seen: (battle: Sim) => void = () => {}): Sim {
  const battle = new (engine.sim as unknown as { Battle: new (options: unknown) => Sim }).Battle({ formatid: GOLDEN_FORMAT, seed: `sodium,${"02".repeat(16)}` });
  battle.setPlayer("p1", { name: "a", team: [own, ...FILL] });
  battle.setPlayer("p2", { name: "b", team: [foe, ...FILL] });
  seen(battle);
  battle.makeChoices("team 1234", "team 1234");
  return battle;
}

/** The engine's own damage of our first move, lowest and highest roll without a critical hit, in ppm of the target's hit points (a row counts at most all of them), once `form` was taken. */
function engineShare(own: PokemonSet, foe: PokemonSet, form: { side: 0 | 1; name: string }): [number, number] {
  const battle = battleOf(own, foe);
  const [source, target] = battle.sides.map((side) => side.active[0]) as [SimPokemon, SimPokemon];
  (form.side === 0 ? source : target).formeChange(form.name, null, true);
  return [15, 0].map((roll) => {
    const move = battle.dex.getActiveMove(own.moves[0] as string);
    move.willCrit = false;
    if (move.target === "allAdjacent" || move.target === "allAdjacentFoes") move.spreadHit = true;
    battle.randomizer = (damage) => Math.trunc(Math.trunc(damage * (100 - roll)) / 100);
    battle.singleEvent("ModifyType", move, null, source, target, move, move);
    return Math.min(1_000_000, Math.floor((battle.actions.getDamage(source, target, move, true) * 1_000_000) / target.maxhp));
  }) as [number, number];
}

/** Our channel of that battle up to its first move request, with `line` the last thing that happened before it. A lasting change of our own form also stands in the request, as the engine writes it. */
function handmade(own: PokemonSet, foe: PokemonSet, line = ""): { lines: string[]; team: PokemonSet[] } {
  const ours = (log: string[]): string[] => emitted("update", log.join("\n")).p1.filter((one) => one !== "");
  const request = (battle: Sim): string => `|request|${JSON.stringify(battle.sides[0]?.activeRequest)}`;
  let [preview, shown] = ["", 0];
  const battle = battleOf(own, foe, (before) => { preview = request(before); shown = before.log.length; });
  return { team: [own, ...FILL], lines: [...ours(battle.log.slice(0, shown)), preview, ...ours(battle.log.slice(shown)), ...(line === "" ? [] : [line]), asRequested(request(battle), line)] };
}

/** Our channel of a battle in which we made these choices and the opponent protected, up to the request after the last one. */
function played(own: PokemonSet, foe: PokemonSet, choices: string[]): { lines: string[]; team: PokemonSet[] } {
  const start = handmade(own, foe);
  const battle = battleOf(own, foe);
  const lines = [...start.lines];
  for (const choice of choices) {
    const from = battle.log.length;
    battle.makeChoices(choice, "move protect, move protect");
    lines.push(...emitted("update", battle.log.slice(from).join("\n")).p1.filter((one) => one !== ""), `|request|${JSON.stringify(battle.sides[0]?.activeRequest)}`);
  }
  return { lines, team: start.team };
}

const asRequested = (request: string, line: string): string => {
  const [, kind, who, details] = line.split("|");
  return kind === "detailschange" && who?.startsWith("p1") === true ? request.replace(new RegExp(`("ident":"p1: ${who.slice(5)}","details":")[^"]*`), `$1${details}`) : request;
};

const GARCHOMP = plainSet("Garchomp", "Rough Skin", ["Earthquake", "Dragon Claw", "Protect"]);

describe("a form that exists only in battle", () => {
  it.each([
    ["an opposing Aegislash-Blade", plainSet("Garchomp", "Rough Skin", ["Bulldoze"]), plainSet("Aegislash", "Stance Change", ["Shadow Ball"]), "|-formechange|p2a: Aegislash|Aegislash-Blade||[from] ability: Stance Change", { side: 1, name: "Aegislash-Blade" }],
    ["our own Palafin-Hero", plainSet("Palafin", "Zero to Hero", ["Jet Punch", "Wave Crash"]), GARCHOMP, "|detailschange|p1a: Palafin|Palafin-Hero, L50, M", { side: 0, name: "Palafin-Hero" }],
    ["our own Morpeko-Hangry", plainSet("Morpeko", "Hunger Switch", ["Aura Wheel"]), plainSet("Gengar", "Cursed Body", ["Protect"]), "|-formechange|p1a: Morpeko|Morpeko-Hangry||[from] ability: Hunger Switch", { side: 0, name: "Morpeko-Hangry" }],
  ] as const)("%s is priced as the engine's own damage, and probe-damage/1 prices the other form", (_name, own, foe, line, form) => {
    const { lines, team } = handmade(own, foe, line);
    const { channel, candidates } = input(lines, "p1");
    const first = (rows: readonly FeatureRow[]) => rows.find((row) => row.slot === 0 && row.move === 1 && row.target === 1 && !row.mega) as Extract<FeatureRow, { kind: "computed" }>;
    const now = first(candidateFeatures4(engine, configs(), channel, team, candidates).rows);
    expect([now.min_ppm, now.max_ppm]).toEqual(engineShare(own, foe, form));
    expect(first(candidateFeatures(engine, configs(), channel, team, candidates).rows).max_ppm).not.toBe(now.max_ppm);
  });

  const FORMS = [
    ["Aegislash-Blade", "Stance Change", "Iron Head"], ["Palafin-Hero", "Zero to Hero", "Wave Crash"], ["Morpeko-Hangry", "Hunger Switch", "Aura Wheel"], ["Mimikyu-Busted", "Disguise", "Play Rough"],
    ["Castform-Sunny", "Forecast", "Flamethrower"], ["Castform-Rainy", "Forecast", "Hydro Pump"], ["Castform-Snowy", "Forecast", "Ice Beam"],
  ] as const;

  it("these are all of them that the format's Pokemon can take", () => {
    const listed = new Set(vocabulary.roster.map((one) => one.id));
    const all = (dex.species as unknown as { all(): { id: string; name: string; battleOnly?: string | string[]; isMega?: boolean }[] }).all();
    const reachable = all.filter((form) => form.battleOnly !== undefined && form.isMega !== true && !/gmax$/.test(form.id) && [form.battleOnly].flat().some((one) => listed.has(toId(one))));
    // Greninja-Ash comes from Battle Bond, which no longer changes the form at this generation.
    expect(reachable.map(({ name }) => name).filter((name) => name !== "Greninja-Ash").sort()).toEqual(FORMS.map(([name]) => name).sort());
  });

  it.each(FORMS.flatMap(([name, ability, move]) => ([0, 1] as const).map((side) => [side === 0 ? "ours" : "theirs", name, ability, move, side] as const)))("%s, %s, is priced as the engine's own damage", (_whose, name, ability, move, side) => {
    const base = plainSet(name.split("-")[0] as string, ability, [move]);
    const [own, foe] = side === 0 ? [base, plainSet("Milotic", "Marvel Scale", ["Protect"])] : [plainSet("Garchomp", "Rough Skin", ["Bulldoze"]), base];
    const { lines, team } = handmade(own, foe, `|-formechange|p${side + 1}a: ${base.species}|${name}||[from] ability: ${ability}`);
    const { channel, candidates } = input(lines, "p1");
    const row = candidateFeatures4(engine, configs(), channel, team, candidates).rows.find((one) => one.slot === 0 && one.move === 1 && one.target === 1 && !one.mega);
    expect(row).toMatchObject({ kind: "computed" });
    const { min_ppm, max_ppm } = row as Extract<FeatureRow, { kind: "computed" }>;
    expect([min_ppm, max_ppm]).toEqual(engineShare(own, foe, { side, name }));
    expect(max_ppm).toBeGreaterThan(0);
  });

  it("our own Palafin-Hero after the switches that make it one, at every request on the way", () => {
    const own = plainSet("Palafin", "Zero to Hero", ["Jet Punch", "Wave Crash"]);
    const { lines, team } = played(own, GARCHOMP, ["switch 3, move protect", "switch 3, move protect"]);
    const seen = requestsOf(lines).map((index) => {
      const { channel, candidates } = input(lines.slice(0, index + 1), "p1");
      return candidateFeatures4(engine, configs(), channel, team, candidates).rows.filter((row) => row.slot === 0 && row.move === 1 && row.target === 1 && row.kind === "computed").map((row) => (row.kind === "computed" ? [row.min_ppm, row.max_ppm] : []))[0];
    });
    // In play as it was built, then on the bench (another Pokemon stands there), then back as the hero.
    expect(seen[0]).not.toEqual(seen[2]);
    expect(seen[2]).toEqual(engineShare(own, GARCHOMP, { side: 0, name: "Palafin-Hero" }));
  });

  it("an opposing form that lasts (Palafin-Hero) was right in probe-damage/1 already, and stays", () => {
    const foe = plainSet("Palafin", "Zero to Hero", ["Jet Punch"]);
    const { lines, team } = handmade(GARCHOMP, foe, "|detailschange|p2a: Palafin|Palafin-Hero, L50, M");
    const { channel, candidates } = input(lines, "p1");
    const { rows } = candidateFeatures4(engine, configs(), channel, team, candidates);
    expect(rows).toEqual(candidateFeatures(engine, configs(), channel, team, candidates).rows);
    const row = rows.find((one) => one.slot === 0 && one.move === 1 && one.target === 1) as Extract<FeatureRow, { kind: "computed" }>;
    expect([row.min_ppm, row.max_ppm]).toEqual(engineShare(GARCHOMP, foe, { side: 1, name: "Palafin-Hero" }));
  });
});

describe("a Pokemon that has no number", () => {
  const foe = plainSet("Milotic", "Marvel Scale", ["Protect"]);
  it.each([
    ["theirs, transformed", "|-transform|p2a: Milotic|p1a: Garchomp", "transformed", (row: FeatureRow) => row.target === 1],
    ["theirs, its type changed", "|-start|p2a: Milotic|typechange|Fire", "changed_types", (row: FeatureRow) => row.target === 1],
    ["theirs, a type added", "|-start|p2a: Milotic|typeadd|Grass", "changed_types", (row: FeatureRow) => row.target === 1],
    ["ours, transformed", "|-transform|p1a: Garchomp|p2a: Milotic", "transformed", (row: FeatureRow) => row.slot === 0],
    ["ours, its type changed", "|-start|p1a: Garchomp|typechange|Water", "changed_types", (row: FeatureRow) => row.slot === 0],
    ["ours, a type added", "|-start|p1a: Garchomp|typeadd|Grass", "changed_types", (row: FeatureRow) => row.slot === 0],
  ] as const)("%s: its rows are unsupported and counted, the others are untouched", (_name, line, cause, concerns) => {
    const { lines, team } = handmade(GARCHOMP, foe, line);
    const { channel, candidates } = input(lines, "p1");
    const memo = createFeatureMemo();
    const { rows } = candidateFeatures4(engine, configs(), channel, team, candidates, memo);
    const plain = candidateFeatures(engine, configs(), channel, team, candidates).rows;
    const touched = rows.filter(concerns);
    expect(touched.length).toBeGreaterThan(0);
    for (const row of touched) expect(row).toMatchObject({ kind: "unsupported", reason: "query_kind" });
    expect(rows.filter((row) => !concerns(row))).toEqual(plain.filter((row) => !concerns(row)));
    expect(memo.unpriced).toEqual({ [cause]: touched.length });
  });

  // Unnerve keeps a foe from eating its berry, so the player sees a burned Pokemon that still holds a Lum Berry. The probe's own battle has no Unnerve: the
  // berry cures the burn at once, whichever ability is assumed, and no assumed set can hold what was seen.
  it("theirs, a status that every assumed ability seems to block (a berry kept from curing it): its rows are unsupported, and the seat plays on", () => {
    const { lines, team } = handmade(GARCHOMP, plainSet("Regice", "Ice Body", ["Protect"]));
    const request = lines.pop() as string;
    const seen = (item: string) => [...lines, `|-item|p2a: Regice|${item}|[from] ability: Frisk|[of] p1a: Garchomp`, "|-status|p2a: Regice|brn", request];
    const rows = (item: string, memo = createFeatureMemo()) => {
      const { channel, candidates } = input(seen(item), "p1");
      return { memo, now: rowsOr(() => candidateFeatures4(engine, configs(), channel, team, candidates, memo).rows), before: rowsOr(() => candidateFeatures(engine, configs(), channel, team, candidates).rows) };
    };
    const theirs = (row: FeatureRow) => row.target === 1;
    const [held, other] = [rows("Lum Berry"), rows("Leftovers")];
    expect(held.before).toBe("assumed_set");
    expect((held.now as FeatureRow[]).filter(theirs).map(({ kind }) => kind)).toEqual((other.now as FeatureRow[]).filter(theirs).map(() => "unsupported"));
    expect((held.now as FeatureRow[]).filter((row) => !theirs(row))).toEqual((other.now as FeatureRow[]).filter((row) => !theirs(row)));
    expect(held.memo.unpriced).toEqual({ no_legal_set: (held.now as FeatureRow[]).filter(theirs).length });
    // The same burn with an item that cures nothing has its numbers, as before.
    expect((other.now as FeatureRow[]).filter(theirs).some(({ kind }) => kind === "computed")).toBe(true);
    expect(other.memo.unpriced).toBeUndefined();
  });

  it("transformed ends it before a form is read, and a form of another species is never this Pokemon's", () => {
    const mon = (change: Partial<PublicMon>): PublicMon => ({ base_species: "ditto", species: "ditto", temp_species: null, volatiles: [], mega: false, ...change }) as unknown as PublicMon;
    expect(unpricedState(mon({ volatiles: ["transform", "typechange"], temp_species: "aegislashblade" }))).toBe("transformed");
    expect(battleForm(engine, GOLDEN_FORMAT, mon({ temp_species: "aegislashblade" }))).toBeNull();
    expect(battleForm(engine, GOLDEN_FORMAT, mon({ base_species: "aegislash", species: "aegislash", temp_species: "aegislashblade" }))).toBe("aegislashblade");
    expect(battleForm(engine, GOLDEN_FORMAT, mon({ base_species: "aegislash", species: null }))).toBeNull();
    expect(battleForm(engine, GOLDEN_FORMAT, mon({ base_species: "palafinhero", species: "palafinhero" }))).toBe("palafinhero");
    // The engine marks a Mega form as battle-only too: it is never one here, whatever the reader's flag says.
    expect(battleForm(engine, GOLDEN_FORMAT, mon({ base_species: "charizard", species: "charizardmegax" }))).toBeNull();
    expect(battleForm(engine, GOLDEN_FORMAT, mon({ base_species: "charizard", species: "charizardmegax", mega: true }))).toBeNull();
  });
});

describe("the feature set", () => {
  it("is probe-damage/1's identity with its name and the state rule, has its row shape, and the dispatch builds it", () => {
    const { shown_state_format, ...rest } = featureSetIdentity(engine, configs(), FEATURE_SET_4);
    expect(shown_state_format).toBe("shown-state/5");
    expect({ ...rest, feature_set: "probe-damage/1" }).toEqual(featureSetIdentity(engine, configs()));
    expect(isFeatureSetId(FEATURE_SET_4)).toBe(true);
    const { lines, team } = handmade(GARCHOMP, plainSet("Aegislash", "Stance Change", ["Shadow Ball"]));
    const { channel, candidates } = input(lines, "p1");
    const { snapshot: _given, ...bare } = configs({ feature_set: FEATURE_SET_4 });
    const made = buildFeatures(engine, bare, channel, team, candidates, createFeatureMemo());
    expect(Object.keys(made).sort()).toEqual(["feature_set", "feature_set_hash", "rows"]);
    expect(made).toEqual(candidateFeatures4(engine, bare, channel, team, candidates));
    const run = (query: ParsedMechanicsQuery) => probeMechanics({ engine, config: mechanics, snapshot }, query).result;
    expect(driveSync(buildFeaturesG(engine, bare, channel, team, candidates, createFeatureMemo()), run)).toEqual(made);
    expect(driveSync(candidateFeatures4G(engine, bare, channel, team, candidates), run)).toEqual(made);
  });
});

describe("the forms the native twin reads", () => {
  it("are the ones the engine marks as battle-only, but for one that no Pokemon of the format can become", () => {
    const table = JSON.parse(readFileSync(join(GOLDEN_DIR, "form-table.json"), "utf8")) as { battle_formes: Record<string, string[]> };
    const all = (dex.species as unknown as { all(): { id: string; battleOnly?: unknown; isMega?: boolean }[] }).all();
    const battleOnly = all.filter((one) => one.battleOnly !== undefined && one.isMega !== true).map((one) => one.id);
    const listed = new Set(Object.values(table.battle_formes).flat());
    expect(battleOnly.filter((id) => !listed.has(id))).toEqual(["greninjaash"]);
    expect([...listed].filter((id) => !battleOnly.includes(id))).toEqual([]);
  });
});

describe("what the format does not have, so the rules leave it out", () => {
  type Form = { id: string; baseSpecies: string; battleOnly?: string | string[]; isMega?: boolean; abilities: Record<string, string> };
  const roster = new Map(vocabulary.roster.map((entry) => [entry.id, entry]));

  it("no Pokemon has Neutralizing Gas", () => {
    expect(vocabulary.roster.filter((entry) => entry.abilities.includes("neutralizinggas"))).toEqual([]);
  });

  it("no form that exists only in battle, but a Mega, has another ability than its Pokemon", () => {
    const forms = (dex.species as unknown as { all(): Form[] }).all().filter((form) => form.battleOnly !== undefined && form.isMega !== true && !/gmax$/.test(form.id));
    const from = (form: Form) => [form.battleOnly].flat().flatMap((name) => roster.get(toId(name as string)) ?? []);
    const reachable = forms.filter((form) => from(form).length > 0);
    expect(reachable.length).toBeGreaterThanOrEqual(8);
    for (const form of reachable) expect(from(form).flatMap((entry) => entry.abilities), form.id).toEqual(Object.values(form.abilities).map(toId));
  });
});
