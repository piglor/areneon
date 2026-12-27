/* eslint-disable @typescript-eslint/no-explicit-any */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { beforeAll, describe, expect, it } from "vitest";
import { HistoryFactsReader, type HistoryFactsData } from "@areneon/public-state";
import { type Engine, loadEngine, type PokemonSet } from "../src/engine.ts";
import { GOLDEN_DIR, GOLDEN_FORMAT } from "../src/golden.ts";
import { goldenHistoryFactsData } from "../src/history-facts-data.ts";
import { type Actor, type Player, runBattle } from "../src/runner.ts";

// ADR-022 erratum E-22.5.2: the moves that hit more than once, hit more than one target or pick a target of their own, played against
// no Substitute, one and two Substitutes and each target the choice allows, then compared with the live engine's own fields after the
// move (`timesAttacked`, `moveLastTurnResult`, `hurtThisTurn`), for both seats and both sides' Pokemon. The moves are picked by the
// engine's own move data (`multihit`, `smartTarget`, `target`), never by name. The negative control reads the facts with the data
// of the two Substitute rules left out and must see differences.

let engine: Engine;
let data: HistoryFactsData;
let dex: any;
let validator: any;
beforeAll(() => {
  engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
  data = goldenHistoryFactsData();
  const format = engine.sim.Dex.formats.get(GOLDEN_FORMAT);
  dex = engine.sim.Dex.mod(format.mod);
  validator = engine.sim.TeamValidator.get(GOLDEN_FORMAT);
});

interface Named {
  id: string;
  name: string;
}
const table = JSON.parse(readFileSync(join(GOLDEN_DIR, "engine-data.json"), "utf8")) as { species: Named[]; moves: Named[] };
/** A move that changes nothing and needs no target, for the Pokemon that must do something else than the move under test. */
const FILLERS = ["Swords Dance", "Calm Mind", "Agility", "Growl", "Leer", "Tail Whip", "Splash", "Rest"];
const toId = (s: string): string => s.replace(/[^a-z0-9]/gi, "").toLowerCase();
const learns = (species: string, move: string): boolean => toId(move) in (dex.species.getLearnsetData(dex.species.get(species).id)?.learnset ?? {});
const filler = (species: string): string | undefined => FILLERS.find((f) => learns(species, f));
const bulk = (species: string): number => {
  const b = dex.species.get(species).baseStats;
  return b.hp + b.def + b.spd;
};

function set(species: string, moves: string[]): PokemonSet {
  const sp = dex.species.get(species);
  return {
    name: "",
    species: sp.name,
    item: "",
    ability: Object.values(sp.abilities)[0] as string,
    moves,
    nature: "Serious",
    gender: "",
    evs: { hp: 32, atk: 0, def: 32, spa: 0, spd: 2, spe: 0 },
    ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 },
    level: 50,
  };
}
const valid = (species: string, first: string): boolean => (validator.validateSet(set(species, [first, "Substitute"]), {}) ?? []).length === 0;

/** The roster: the bulkiest Pokemon that learn Substitute and a filler, so no foe faints from the move under test. */
let rosterCache: string[] | undefined;
const roster = (): string[] =>
  (rosterCache ??= table.species
    .map((s) => s.name)
    .filter((n) => learns(n, "Substitute") && filler(n) !== undefined && !/Mega|Ditto|Zoroark|Illusion|Palafin|Mimikyu/.test(n))
    .sort((a, b) => bulk(b) - bulk(a)));

/** The damaging moves the engine's own data marks as multi-hit, smart-targeted or aimed beyond one adjacent foe. */
function sweptMoves(): Named[] {
  return table.moves.filter((m) => {
    const move = dex.moves.get(m.id);
    return move.category !== "Status" && m.id !== "struggle" && (move.multihit !== undefined || move.smartTarget === true || !["normal", "self"].includes(move.target));
  });
}

/** How many mid-turn switch requests the sweep compared (the foe's U-turn after the attack). */
const midTurn = { count: 0 };

interface Scenario {
  move: string;
  subs: [boolean, boolean];
  choice: string;
  seed: number;
}

/** One battle: turn 1 every Pokemon that can makes a Substitute (the foes only where the scenario says), turn 2 the attacker uses the move. */
async function play(sc: Scenario, attacker: string, readerData: HistoryFactsData): Promise<{ diffs: string[]; choices: string[] }> {
  const pool = roster().filter((n) => n !== attacker && valid(n, filler(n) as string));
  const p1 = [set(attacker, [sc.move, "Substitute", filler(attacker) as string]), ...pool.slice(0, 5).map((n) => set(n, [filler(n) as string, "Substitute"]))];
  // The foe in slot a also knows U-turn (when one of the pool does): if it moves after the attack its switch request comes mid-turn.
  const pivot = pool.slice(5, 11).findIndex((n) => learns(n, "U-turn") && valid(n, "U-turn"));
  const p2 = pool.slice(5, 11).map((n, i) => set(n, i === pivot ? [filler(n) as string, "Substitute", "U-turn"] : [filler(n) as string, "Substitute"]));
  if (pivot > 0) [p2[0], p2[pivot]] = [p2[pivot] as PokemonSet, p2[0] as PokemonSet];
  let captured: any = null;
  const Base = engine.sim.BattleStream as unknown as new () => { battle: unknown };
  const capture = (stream: unknown): void => {
    captured = stream;
  };
  class Spy extends Base {
    constructor() {
      super();
      capture(this);
    }
  }
  const spy = { ...engine, sim: { ...engine.sim, BattleStream: Spy as never } } as Engine;
  const readers = { p1: new HistoryFactsReader("p1", readerData), p2: new HistoryFactsReader("p2", readerData) };
  const fed = { p1: 0, p2: 0 };
  const diffs: string[] = [];
  const choices: string[] = [];
  const done = new Set<string>();
  const doneMid = new Set<string>();
  const actor =
    (player: Player): Actor =>
    (request, ctx) => {
      const legal = request.legal?.choices ?? [];
      const first = legal[0] as string;
      if (first.startsWith("team")) return legal.includes("team 1234") ? "team 1234" : first;
      if (ctx === undefined || captured?.battle == null) return first;
      const lines = ctx.channel as readonly string[];
      for (; fed[player] < lines.length - 1; fed[player]++) readers[player].feed(lines[fed[player]] as string);
      const facts = readers[player].facts();
      if (facts.turn === 3 && !done.has(player)) {
        done.add(player);
        const seat = player === "p1" ? 0 : 1;
        for (const [label, index] of [["own", seat], ["opponent", 1 - seat]] as const) {
          for (const [letter, entry] of Object.entries(facts[label].active) as [string, any][]) {
            const live = captured.battle.sides[index].active[letter.charCodeAt(0) - 97];
            if (entry === null || entry.unknown || !live || live.fainted) continue;
            const tag = `${sc.move} subs=${sc.subs} ${sc.choice} seed=${sc.seed} ${player}/${label}:${letter} ${entry.name}`;
            if (entry.times_attacked !== live.timesAttacked) diffs.push(`${tag}: times_attacked fact ${entry.times_attacked} engine ${live.timesAttacked}`);
            if (entry.last_move_failed !== null && entry.last_move_failed !== (live.moveLastTurnResult === false)) diffs.push(`${tag}: last_move_failed fact ${entry.last_move_failed}`);
            if (entry.hurt_this_turn !== (live.hurtThisTurn !== null && live.hurtThisTurn !== undefined)) diffs.push(`${tag}: hurt_this_turn fact ${entry.hurt_this_turn}`);
          }
        }
      }
      if (facts.turn === 2 && first.startsWith("switch") && !doneMid.has(player)) {
        // a switch request inside the turn (the foe's U-turn after the attack): the attackers of this turn are still held
        doneMid.add(player);
        midTurn.count += 1;
        const seat = player === "p1" ? 0 : 1;
        for (const [label, index] of [["own", seat], ["opponent", 1 - seat]] as const) {
          for (const [letter, entry] of Object.entries(facts[label].active) as [string, any][]) {
            const live = captured.battle.sides[index].active[letter.charCodeAt(0) - 97];
            if (entry === null || entry.unknown || !live || live.fainted || entry.attackers_this_turn === null) continue;
            const engineSays = live.attackedBy
              .filter((a: any) => a.thisTurn && typeof a.damageValue === "number")
              .map((a: any) => `${String(a.slot).slice(0, 2) === (seat === 0 ? "p1" : "p2") ? "own" : "opponent"}:${String(a.slot).slice(2)}`)
              .sort();
            if (JSON.stringify(entry.attackers_this_turn) !== JSON.stringify(engineSays)) {
              diffs.push(`${sc.move} subs=${sc.subs} ${sc.choice} seed=${sc.seed} ${player}/${label}:${letter} ${entry.name}: attackers_this_turn mid-turn fact ${JSON.stringify(entry.attackers_this_turn)} engine ${JSON.stringify(engineSays)}`);
            }
          }
        }
      }
      if (facts.turn === 1) {
        if (player === "p1") return legal.includes("move 2, move 2") ? "move 2, move 2" : first;
        const want = `${sc.subs[0] ? "move 2" : "move 1"}, ${sc.subs[1] ? "move 2" : "move 1"}`;
        return legal.includes(want) ? want : first;
      }
      if (facts.turn === 2) {
        if (player === "p1") {
          const options = legal.filter((c) => /^move 1( -?\d)?, move 1$/.test(c));
          for (const o of options) if (!choices.includes(o)) choices.push(o);
          return options.find((c) => c === sc.choice) ?? options[0] ?? first;
        }
        const uturn = pivot >= 0 && player === "p2" ? legal.find((c) => /^move 3 -?\d, move 1$/.test(c)) : undefined;
        return uturn ?? (legal.includes("move 1, move 1") ? "move 1, move 1" : first);
      }
      return first;
    };
  await runBattle({
    engine: spy,
    formatId: GOLDEN_FORMAT,
    seed: `sodium,${sc.seed.toString(16).padStart(32, "0")}`,
    teams: { p1, p2 },
    actors: { p1: actor("p1"), p2: actor("p2") },
    maxTurns: 4,
  });
  return { diffs, choices };
}

/** The swept moves no roster Pokemon can use: the list is printed by the sweep and pinned here. */
const SKIPPED: string[] = [];

const SCENARIOS: [boolean, boolean][] = [[false, false], [true, false], [false, true], [true, true]];

async function sweep(readerData: HistoryFactsData, only?: Set<string>, seeds = 2): Promise<{ diffs: string[]; battles: number; moves: number; skipped: string[] }> {
  const diffs: string[] = [];
  const skipped: string[] = [];
  let battles = 0;
  let moves = 0;
  for (const m of sweptMoves()) {
    if (only !== undefined && !only.has(m.id)) continue;
    const attacker = roster().find((n) => learns(n, m.name) && valid(n, m.name));
    if (attacker === undefined) {
      skipped.push(m.id);
      continue;
    }
    moves += 1;
    const probe = await play({ move: m.name, subs: [false, false], choice: "", seed: 1 }, attacker, readerData);
    for (const choice of probe.choices.length > 0 ? probe.choices : [""]) {
      for (const subs of SCENARIOS) {
        for (let seed = 1; seed <= seeds; seed++) {
          battles += 1;
          diffs.push(...(await play({ move: m.name, subs, choice, seed }, attacker, readerData)).diffs);
        }
      }
    }
  }
  return { diffs, battles, moves, skipped };
}

describe("the moves with several hits or several targets, against Substitutes", () => {
  it("the facts equal the engine's fields after every such move", async () => {
    const result = await sweep(data);
    console.log(`${result.moves} moves, ${result.battles} battles, ${midTurn.count} mid-turn switch requests; no suitable attacker: ${result.skipped.join(", ")}`);
    expect(result.moves).toBeGreaterThan(60);
    expect(midTurn.count).toBeGreaterThan(0);
    // The moves left out because no legal Pokemon in the roster learns them: a change of this list is a change of what the sweep covers.
    expect(result.skipped).toEqual(SKIPPED);
    expect(result.diffs).toEqual([]);
  }, 600_000);

  it("negative control: without the two Substitute rules the engine's counts are not met", async () => {
    const without: HistoryFactsData = { ...data, smart_target_moves: [], multiaccuracy_moves: [] };
    const result = await sweep(without, new Set((data.smart_target_moves ?? []).concat((data.multiaccuracy_moves ?? []).map((m) => m.move))));
    expect(result.diffs.length).toBeGreaterThan(0);
    expect(result.diffs.some((d) => d.startsWith("Dragon Darts"))).toBe(true);
    expect(result.diffs.some((d) => d.startsWith("Population Bomb"))).toBe(true);
  }, 600_000);
});
