/* eslint-disable @typescript-eslint/no-explicit-any */
// Short engine battles in which items and abilities change hands, for the held facts. The effects come from the pinned engine's own data: every
// move, ability and item of the format whose code takes, gives, uses up or replaces an item or an ability. Every ordered pair of them is put on
// one Pokemon, on two partners and on two opponents; so is every move that calls another one with every move that goes on in the next turn. The
// rest of each battle is drawn, from the same effects and from everything the format has. After every request both players' facts are compared
// with the engine's state. The sets are not legal; only lines and state matter.
import { createHeldFacts, type HeldFacts, type HeldFactsData } from "../../public-state/src/held-facts.ts";
import { emitted } from "../src/battle-trace.ts";
import type { Engine } from "../src/index.ts";

const id = (text: string): string => text.toLowerCase().replace(/[^a-z0-9]/g, "");
export type Known = Record<"item" | "ability" | "own_item" | "own_ability" | "own_moves", number>;
export const noneKnown = (): Known => ({ item: 0, ability: 0, own_item: 0, own_ability: 0, own_moves: 0 });

/** What is wrong in the facts of one side, given that side in the engine. `shown`: the names a disguised Pokemon has been seen under, which stay out: no line tells the two apart. */
export function wrong(facts: readonly HeldFacts[], side: any, known: Known, shown = new Set<string>()): string[] {
  const out: string[] = [];
  // Until a disguise ends the lines speak of the Pokemon it shows.
  const disguised = side.pokemon.filter((one: any) => one.illusion);
  for (const one of disguised) shown.add(one.illusion.name);
  if (disguised.length > 0) return out;
  for (const one of facts) {
    const real = side.pokemon.find((p: any) => p.name === one.name);
    if (one.phantom || shown.has(one.name) || real === undefined || real.fainted) continue;
    const say = (what: keyof Known, fact: string | null, truth: string): void => {
      known[what] += 1;
      if ((fact ?? "") !== truth) out.push(`${one.name} ${what}: ${fact} for ${truth || "none"}`);
    };
    if (one.item_known) say("item", one.item, real.item);
    if (one.item_lost && real.item !== "") out.push(`${one.name} item_lost while it holds ${real.item}`);
    if (one.ability !== null) say("ability", one.ability, real.ability);
    if (one.own_item !== null) say("own_item", one.own_item, id(real.set.item));
    if (one.own_ability !== null) say("own_ability", one.own_ability, id(real.set.ability));
    for (const move of one.own_moves) {
      known.own_moves += 1;
      if (!real.set.moves.map(id).includes(move)) out.push(`${one.name} own_moves: ${move}`);
    }
    // Of an ability in force that is not borrowed the set or the Mega form is the source.
    if (!one.ability_borrowed && real.ability !== id(real.species.isMega ? real.species.abilities["0"] : real.set.ability)) out.push(`${one.name} ability_borrowed: false with ${real.ability}`);
    const position = real.isActive ? String.fromCharCode(97 + real.position) : null;
    if (one.position !== position) out.push(`${one.name} position ${one.position} for ${position}`);
  }
  return out;
}

type Kind = "move" | "ability" | "item";
export interface Effect {
  readonly kind: Kind;
  readonly name: string;
}
interface Pools {
  readonly effects: readonly Effect[];
  readonly any: Readonly<Record<Kind, readonly string[]>>;
  readonly terrains: readonly string[];
  /** Moves that call another move, moves that go on in the next turn, and the items that lock a move (or none). */
  readonly callers: readonly Effect[];
  readonly lasting: readonly Effect[];
  readonly locks: readonly (Effect | null)[];
  /** Abilities that call a move, or none. */
  readonly reflectors: readonly (Effect | null)[];
  /** Item or ability to the moves its code names: those of the flag, the volatile, the status or the type it answers. */
  readonly answers: Readonly<Record<string, readonly string[]>>;
}

/** All the code in one entry of the engine's data, with that of its conditions. */
function code(entry: unknown): string {
  const [out, seen] = [[] as string[], new Set<unknown>()];
  const walk = (value: unknown): void => {
    if (typeof value === "function") out.push(String(value));
    else if (typeof value === "object" && value !== null && !seen.has(value)) {
      seen.add(value);
      Object.values(value).forEach(walk);
    }
  };
  walk(entry);
  return out.join("\n");
}
const MOVES_SOMETHING = /\b(setItem|takeItem|eatItem|useItem|setAbility|skillSwap|transformInto)\(|"Eat"|'Eat'|"gastroacid"|'gastroacid'/;

/** The effects of the format that move an item or an ability, and everything it has. Illusion stays out: the tracker's documented limit. */
export function pools(engine: Engine, formatId: string): Pools {
  const dex = engine.sim.Dex.mod(engine.sim.Dex.formats.get(formatId).mod) as any;
  const all = (table: any): any[] => table.all().filter((one: any) => !one.isNonstandard && one.id !== "illusion");
  const [moves, abilities, items] = [all(dex.moves), all(dex.abilities), all(dex.items)];
  const moving = (kind: Kind, of: any[]): Effect[] => of.filter((one) => MOVES_SOMETHING.test(code(one))).map((one) => ({ kind, name: one.name as string }));
  const names = (of: any[]): string[] => of.map((one) => one.name as string);
  /** The quoted words and the flags in the code of an item or ability, and the moves that are, inflict or have one of them. */
  const answered = (item: any): string[] => {
    const words = new Set([...code(item).matchAll(/(?:["']|flags\.)(\w+)/g)].map((found) => found[1]));
    const causes = (one: any): unknown[] => [one.id, ...Object.keys(one.flags), one.volatileStatus, one.status, ...(one.category === "Status" ? [] : [one.type]), one.secondary?.status, one.secondary?.volatileStatus];
    return names(moves.filter((one) => causes(one).some((word) => typeof word === "string" && words.has(word))));
  };
  const lasts = (one: any): boolean => one.flags.charge || one.self?.volatileStatus || one.condition?.onLockMove;
  const calls = (of: any[]): any[] => of.filter((one) => /\buseMove\(/.test(code(one)));
  const effect = (kind: Kind, of: any[]): Effect[] => names(of).map((name) => ({ kind, name }));
  return { callers: effect("move", calls(moves)), reflectors: [null, ...effect("ability", calls(abilities))], lasting: effect("move", moves.filter(lasts)), locks: [null, ...effect("item", items.filter((one) => one.isChoice))], answers: Object.fromEntries([...items, ...abilities].map((one) => [one.name, answered(one)])), effects: [...moving("move", moves), ...moving("ability", abilities), ...moving("item", items)], any: { move: names(moves), ability: names(abilities), item: names(items) }, terrains: moves.filter((one) => one.terrain).map((one) => one.terrain as string) };
}

/** The Pokemon of both teams; the last of each can Mega Evolve. */
const SPECIES = [["Snorlax", "Weavile", "Florges", "Gengar"], ["Slowbro", "Persian", "Clefable", "Lopunny"]] as const;
const STONES: Readonly<Record<string, string>> = { Gengar: "Gengarite", Lopunny: "Lopunnite" };
/** The turns of a battle in odd and in even rounds. */
const TURNS = [3, 7] as const;
/** How often each called move is played in a round. */
const CALLS = 2;
export type Placement = "one" | "partners" | "opponents";

export interface Outcome {
  readonly faults: string[];
  /** The channel of the player with the first fault, up to it. */
  readonly lines: string[];
  readonly requests: number;
}

/** What stands between the tracker and the comparison: nothing, or a fault put into the tracker's answer to prove that it is seen. */
export type Plant = (facts: readonly HeldFacts[]) => readonly HeldFacts[];
const asIs: Plant = (facts) => facts;

/** One battle with the two effects at the given places, any more with the first. The same arguments give the same battle. */
export function playPair(engine: Engine, formatId: string, data: HeldFactsData, from: Pools, pair: readonly [Effect, Effect, ...(Effect | null)[]], placement: Placement, round: number, known: Known, plant: Plant = asIs): Outcome {
  const text = JSON.stringify([pair, placement, round]);
  let state = 0x811c9dc5;
  for (const letter of text) state = Math.imul(state ^ letter.charCodeAt(0), 0x01000193) >>> 0;
  // xorshift32
  const below = (n: number): number => {
    state ^= state << 13;
    state ^= state >>> 17;
    state = (state ^ (state << 5)) >>> 0;
    return state % n;
  };
  const pick = <T>(of: readonly T[]): T => of[below(of.length)] as T;
  // The rest of the battle: half from the effects, or in every other round three quarters, for longer chains.
  const [drawnEffects, turns] = round % 2 === 1 ? [2, TURNS[0]] : [3, TURNS[1]];
  const drawn = (kind: Kind): string => (below(4) < drawnEffects ? pick(from.effects.filter((one) => one.kind === kind)).name : pick(from.any[kind]));
  const order = SPECIES.map((names) => names.map((name) => ({ name, at: below(1000) })).sort((a, b) => a.at - b.at).map((one) => one.name));
  const teams = order.map((names) =>
    names.map((species) => ({ name: species, species, ability: drawn("ability"), item: below(4) === 0 ? "" : (below(3) === 0 && STONES[species]) || drawn("item"), moves: [] as string[], nature: "Hardy", gender: pick(["M", "F"]), evs: { hp: 32, atk: 0, def: 0, spa: 0, spd: 0, spe: below(33) }, ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 }, level: 50 })),
  );
  const put = (effect: Effect, side: number, slot: number, move: number): void => {
    const set = (teams[side] as (typeof teams)[number])[slot] as (typeof teams)[number][number];
    if (effect.kind === "move") set.moves[move] = effect.name;
    else set[effect.kind] = effect.name;
  };
  const places: [side: number, slot: number, move: number][] = [[0, 0, 0], placement === "one" ? [0, 0, 1] : placement === "partners" ? [0, 1, 0] : [1, 0, 0], [0, 0, 0], [0, 0, 0]];
  const placed = (moves: boolean): void => {
    for (const [k, place] of places.entries()) {
      const effect = pair[k];
      if (effect != null && (effect.kind === "move") === moves) put(effect, ...place);
    }
  };
  placed(false);
  // A third of the moves are drawn from those the items and abilities on the field answer.
  const asked = teams.flatMap((team) => team.slice(0, 2).flatMap((one) => [from.answers[one.item] ?? [], from.answers[one.ability] ?? []])).filter((one) => one.length > 0);
  for (const one of teams.flat()) one.moves = [0, 1, 2, 3].map(() => (asked.length > 0 && below(3) === 0 ? pick(pick(asked)) : drawn("move")));
  placed(true);

  const battle = new (engine.sim as any).Battle({ formatid: formatId, seed: `sodium,${state.toString(16).padStart(32, "0")}` });
  battle.setPlayer("p1", { name: "a", team: teams[0] });
  battle.setPlayer("p2", { name: "b", team: teams[1] });
  const views = (["p1", "p2"] as const).map((player) => ({ player, tracker: createHeldFacts(player, data), lines: [] as string[] }));
  const [seen, out] = [{ log: 0 }, { faults: [] as string[], lines: [] as string[], requests: 0 }];
  /** Read the new lines and compare. True: something is wrong. */
  const look = (): boolean => {
    const chunk = emitted("update", battle.log.slice(seen.log).join("\n"));
    seen.log = battle.log.length;
    for (const [k, view] of views.entries()) {
      for (const line of chunk[view.player]) view.tracker.feed(line);
      view.lines.push(...chunk[view.player], "--");
      out.requests += 1;
      const faults = wrong(plant(view.tracker.snapshot()), battle.sides[1 - k], known);
      if (faults.length > 0 && out.faults.length === 0) [out.faults, out.lines] = [faults, view.lines];
    }
    return out.faults.length > 0;
  };
  battle.choose("p1", "team 1234");
  battle.choose("p2", "team 1234");
  if (look()) return out;
  for (let turn = 0, asked = 0; turn < turns && !battle.ended && asked < 4 * turns; asked++) {
    if (battle.requestState === "move") {
      turn += 1;
      // What makes items and abilities act: low HP, a lowered stat, a terrain.
      for (const one of battle.getAllActive()) {
        one.hp = below(2) === 0 ? one.maxhp : Math.floor(one.maxhp / 2) + 1;
        if (below(4) === 0) one.boosts[pick(["atk", "spe", "spd"])] = -1;
      }
      if (below(5) === 0) battle.field.setTerrain(pick(from.terrains), battle.sides[0].active[0]);
    }
    for (const side of battle.sides) {
      if (side.requestState === "" || side.isChoiceDone()) continue;
      if (battle.requestState !== "move") {
        side.autoChoose();
        continue;
      }
      side.clearChoice();
      for (const [slot, one] of side.active.entries()) {
        if (one.fainted || side.isChoiceDone()) continue;
        if (turn > 1 && below(10) === 0 && side.chooseSwitch(`${3 + below(2)}`)) continue;
        const move = turn === 1 ? 1 : 1 + below(4);
        const mega = one.canMegaEvo && below(2) === 0 ? "mega" : "";
        const targets = [`${1 + below(2)}`, `-${2 - slot}`, ""].slice(below(3) === 0 ? 1 : 0);
        if (!targets.some((target) => side.chooseMove(move, Number(target), mega))) side.chooseMove();
      }
      if (!side.isChoiceDone()) side.autoChoose();
    }
    battle.commitChoices();
    if (look()) return out;
  }
  return out;
}

export interface Sweep {
  battles: number;
  requests: number;
  broken: Record<string, number>;
  wrong: { title: string; faults: string[]; lines: string[] }[];
}

/** Every ordered pair at every place, and every caller with every move that goes on in the next turn, in each round; `part` of `parts`. */
export function sweep(engine: Engine, formatId: string, data: HeldFactsData, rounds: readonly number[], part: number, parts: number, known: Known, plant: Plant = asIs): Sweep {
  const from = pools(engine, formatId);
  const out: Sweep = { battles: 0, requests: 0, broken: {}, wrong: [] };
  const placements = ["one", "partners", "opponents"] as const;
  const scenes: { pair: [Effect, Effect, ...(Effect | null)[]]; placement: Placement; round: number }[] = [];
  for (const round of rounds)
    for (const placement of placements) {
      for (const first of from.effects)
        for (const second of from.effects) if (placement !== "one" || first.kind !== second.kind || first.kind === "move") scenes.push({ pair: [first, second], placement, round });
      for (const first of from.callers) for (const second of from.lasting) for (const lock of from.locks) for (const reflector of from.reflectors) for (let k = 0; k < CALLS; k++) scenes.push({ pair: [first, second, lock, reflector], placement, round: CALLS * round + k });
    }
  for (const { pair, placement, round } of scenes.filter((_, index) => index % parts === part)) {
    const title = `${pair.flatMap((one) => one?.name ?? []).join(", ")} (${placement}, ${round})`;
    out.battles += 1;
    try {
      const { faults, lines, requests } = playPair(engine, formatId, data, from, pair, placement, round, known, plant);
      out.requests += requests;
      if (faults.length > 0) out.wrong.push({ title, faults, lines });
    } catch (error) {
      const what = String(error).slice(0, 120);
      out.broken[what] = (out.broken[what] ?? 0) + 1;
    }
  }
  return out;
}
