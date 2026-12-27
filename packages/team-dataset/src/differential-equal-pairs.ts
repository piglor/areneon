// The targeted battles for two handlers of one event that the engine's comparison leaves equal when their holders are equally fast. The engine
// then draws which one runs first, so a missing or an extra draw moves every random number after it, and a handler that is left out shows
// nothing else. Random teams rarely have two holders of the same Speed. Here all four leads have it: their Speed points are chosen for that,
// nobody has an item or an order that changes it, and each side leads with what brings the two handlers (an ability, an item, or a move that
// starts a condition). The pairs are a reviewed list (`config/differential/equal-handler-pairs.v3.json`); one that was never shown to meet is in it
// with the reason. Whether a battle reached its pair is asked of the engine itself: the battle is played again from its trace, and the
// handlers it collects for the event are read (`readEqualPair`).
//
// Some pairs need more than two holders that meet: an ability passed on first, a Pokemon that is frozen, a switch at the right time. For each of
// these a battle is written by hand (`config/differential/equal-handler-recipes.v3.json`): the leads, those that wait, and the choices of the
// first turns. After these turns the players go on as in the other battles.
//
// The same leads serve one more question: what an ability or item does after its holder's own move when that move, or the answer to it, has
// knocked the holder out (`fallenPairs`). It is off the field by then, and nobody may be asked for it.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import type { BattleTrace } from "@areneon/differential/battle";
import { type Actor, type Engine, type PokemonSet, randomBelow } from "@areneon/showdown-bridge";
import type { Roster, SourceDex, SourceMove } from "./differential-changed-source.ts";
import { fallenParts } from "./differential-fallen.ts";

export const EQUAL_RECIPES_FILE = join(import.meta.dirname, "../../../config/differential/equal-handler-recipes.v3.json");
export const EQUAL_PAIRS_FILE = join(import.meta.dirname, "../../../config/differential/equal-handler-pairs.v3.json");

/** What brings a handler: one of the three. */
export interface Bringer {
  ability?: string;
  item?: string;
  move?: string;
}
/** `a` and `b` are an effect and whose event it answers (`own`, or the prefix of the engine's callback: `Source`, `Foe`, `Ally`, `Any`). */
export interface EqualPair {
  event: string;
  a: string;
  b: string;
  from_a: Bringer;
  from_b: Bringer;
  /** The effect that runs the event; without one any way to it counts. */
  cause?: Bringer;
  /** The battle that brings the two together, where drawn leads do not. */
  recipe?: Recipe;
  /** The holder of `a` is knocked out by its own move (`own`: it learns the move itself), by that move's recoil, or by what a foe answers with. */
  fallen?: "own" | "recoil" | "foe";
}
/** A Pokemon of a recipe; what it does not say is plain. */
export type RecipeSet = Pick<PokemonSet, "species" | "ability" | "moves"> & Partial<Pick<PokemonSet, "item" | "nature" | "gender" | "evs">>;
/**
 * The four each side brings, in their order, and the choices of the first turns by the names of the moves. A third entry of a turn is what
 * the sides send in when that turn asks them to.
 */
export interface Recipe {
  p1: RecipeSet[];
  p2: RecipeSet[];
  turns: (readonly [string | null, string | null] | readonly [string | null, string | null, readonly [string | null, string | null]])[];
}
export interface EqualPairs {
  pairs: EqualPair[];
  /** The pairs that no battle showed together, by name, with what was tried. */
  apart: Record<string, string>;
}

export const equalPairName = (p: Pick<EqualPair, "event" | "a" | "b" | "cause" | "fallen">): string => p.fallen !== undefined ? `fallen user > ${p.a} > ${p.b}` : `equal ${p.event} > ${p.a} > ${p.b}${p.cause === undefined ? "" : ` by ${idOf(p.cause)}`}`;

export function loadEqualPairs(file: string = EQUAL_PAIRS_FILE, recipes: string = EQUAL_RECIPES_FILE): EqualPairs {
  const read = JSON.parse(readFileSync(file, "utf8")) as { pairs: (Partial<EqualPair> & Pick<EqualPair, "event" | "a" | "b"> & { no?: string })[] };
  const out: EqualPairs = { pairs: [], apart: {} };
  for (const { no, ...pair } of read.pairs) {
    if (no !== undefined) out.apart[equalPairName(pair)] = no;
    else if (pair.from_a === undefined || pair.from_b === undefined) throw new Error(`the equal pairs give neither what brings ${equalPairName(pair)} nor a reason against it`);
    else out.pairs.push(pair as EqualPair);
  }
  for (const { event, a, b, cause, ...recipe } of (JSON.parse(readFileSync(recipes, "utf8")) as { recipes: (Recipe & Pick<EqualPair, "event" | "a" | "b" | "cause">)[] }).recipes) {
    const name = equalPairName(cause === undefined ? { event, a, b } : { event, a, b, cause });
    const pair = out.pairs.find((p) => equalPairName(p) === name);
    if (pair === undefined) throw new Error(`a recipe is for ${name}, which is no pair of the list`);
    pair.recipe = recipe;
  }
  return out;
}

/**
 * What runs an event besides a plain hit: an effect whose own code (or whose data) makes the engine run it. An engine that writes each of
 * them by hand can leave the event out at one of them only, so for these events a pair meets once under every cause that can run it.
 */
const CAUSES: Record<string, { calls: RegExp; data?: (move: PairMove) => boolean }> = {
  Damage: { calls: /\bdamage\(/, data: (m) => Boolean(m.recoil) || Boolean(m.hasCrashDamage) },
  TryHeal: { calls: /\bheal\(/, data: (m) => Boolean(m.heal) || Boolean(m.drain) },
  ModifyBoost: { calls: /getStat\(|getBestStat\(|calculateStat\(/ },
  TryBoost: { calls: /\bboost\(/ },
  SetStatus: { calls: /\.(?:trySetStatus|setStatus)\(/ },
  TryEatItem: { calls: /eatItem\(/ },
};
/** The event that an effect may leave out on purpose: it reads the unmodified stat, and then no handler may be asked. */
const SILENT = "ModifyBoost";

/** All functions of an effect as text, those of the condition it starts included. */
function codeOf(effect: unknown, depth = 0): string {
  if (effect === null || typeof effect !== "object" || depth > 3) return "";
  return Object.values(effect).map((v) => (typeof v === "function" ? String(v) : codeOf(v, depth + 1))).join("\n");
}

/** The events a pair meets in once per cause. */
export const CAUSED_EVENTS = Object.keys(CAUSES).sort();

/** The pairs as the campaign plays them: each once however its event comes, and for the events above once more per cause. */
export const withCauses = (pairs: readonly EqualPair[], causes: Readonly<Record<string, readonly Bringer[]>>): EqualPair[] => pairs.flatMap((pair) => {
  const { recipe: _, ...drawn } = pair;
  return [pair, ...(causes[pair.event] ?? []).map((cause) => ({ ...drawn, cause }))];
});

/** The event after a move's hits that its user's own ability and item answer. */
const AFTER_OWN_MOVE = "AfterMoveSecondarySelf";

/**
 * Every ability and item that acts after its holder's own move, with everything that can have knocked the holder out by then: its own move,
 * its recoil, Destiny Bond, a shield, or an ability or item of a foe that hurts whoever hits it. One Pokemon of each side holds an item that could be taken.
 */
export function fallenPairs(dex: SourceDex, roster: readonly Roster[], items: readonly string[]): EqualPair[] {
  const known = (of: string[]): string[] => [...new Set(of)].sort();
  const [abilities, moves] = [known(roster.flatMap((r) => [...r.abilities])), known(roster.flatMap((r) => [...r.moves]))];
  const acts = (effect: unknown): boolean => typeof (effect as Record<string, unknown>)[`on${AFTER_OWN_MOVE}`] === "function";
  const hurts = (effect: unknown): boolean => /\bdamage\(/.test(String((effect as Record<string, unknown>)["onDamagingHit"]));
  const holders: Bringer[] = [...abilities.filter((id) => acts(dex.abilities.get(id))).map((ability) => ({ ability })), ...items.filter((id) => acts(dex.items.get(id))).map((item) => ({ item }))];
  const shields = (id: string): boolean => (dex.moves.get(id) as PairMove).stallingMove === true && /\bdamage\(/.test(codeOf((dex.moves.get(id) as unknown as { condition?: unknown }).condition));
  const ways: [Bringer, "own" | "recoil" | "foe"][] = [
    ...moves.filter((id) => (dex.moves.get(id) as PairMove).selfdestruct !== undefined && dex.moves.get(id).category !== "Status").map((move): [Bringer, "own"] => [{ move }, "own"]),
    ...moves.filter((id) => (dex.moves.get(id) as PairMove).recoil !== undefined).map((move): [Bringer, "recoil"] => [{ move }, "recoil"]),
    ...moves.filter((id) => id === "destinybond" || shields(id)).map((move): [Bringer, "foe"] => [{ move }, "foe"]),
    ...abilities.filter((id) => hurts(dex.abilities.get(id))).map((ability): [Bringer, "foe"] => [{ ability }, "foe"]),
    ...items.filter((id) => hurts(dex.items.get(id))).map((item): [Bringer, "foe"] => [{ item }, "foe"]),
  ];
  return holders.flatMap((from_a) => ways.map(([from_b, fallen]) => ({ event: AFTER_OWN_MOVE, a: `${idOf(from_a)}:own`, b: idOf(from_b), from_a, from_b, cause: { item: TAKEN }, fallen })));
}
/** An item that anybody can hold and lose, and that changes no Speed. */
const TAKEN = "sitrusberry";

/** Every cause of the event that the vocabulary can bring. */
export function causesOf(dex: SourceDex, roster: readonly Roster[], items: readonly string[], event: string): Bringer[] {
  const by = CAUSES[event];
  if (by === undefined) return [];
  const known = (of: string[]): string[] => [...new Set(of)].sort();
  return [
    ...known(roster.flatMap((r) => [...r.abilities])).filter((id) => by.calls.test(codeOf(dex.abilities.get(id)))).map((ability) => ({ ability })),
    ...known([...items]).filter((id) => by.calls.test(codeOf(dex.items.get(id)))).map((item) => ({ item })),
    ...known(roster.flatMap((r) => [...r.moves])).filter((id) => by.calls.test(codeOf(dex.moves.get(id))) || by.data?.(dex.moves.get(id) as PairMove) === true).map((move) => ({ move })),
  ];
}

const idOf = (cause: Bringer): string => cause.ability ?? cause.item ?? cause.move ?? "";

interface PairMove extends SourceMove {
  recoil?: unknown;
  hasCrashDamage?: boolean;
  heal?: unknown;
  drain?: unknown;
  selfdestruct?: unknown;
  forceSwitch?: unknown;
  sideCondition?: string;
  status?: string;
  self?: { boosts?: Record<string, number> };
  secondaries?: { boosts?: Record<string, number>; status?: string; self?: { boosts?: Record<string, number> } }[] | null;
}
interface PairSpecies {
  num: number;
  name: string;
  baseSpecies: string;
  isMega?: boolean;
  battleOnly?: unknown;
  baseStats: { spe: number };
}

/** A species as it can be sent in: for a Mega forme its base species and the stone. */
interface Entry {
  roster: Roster;
  send: PairSpecies;
  stone: string;
  /** The base Speed it plays with. */
  spe: number;
}

/** How the four leads get one Speed: with points alone, with natures too, or with a move besides that halves the Speed of the faster holder. */
type Means = "points" | "natures" | "slowed";

export interface EqualParts {
  a: Entry[];
  b: Entry[];
  /** The species that bring both handlers themselves. */
  both: Entry[];
  /** Who takes the places beside them. */
  others: Entry[];
  means: Means;
}

const speciesOf = (dex: SourceDex, id: string): PairSpecies => dex.species.get(id) as unknown as PairSpecies;

/** The species of the vocabulary as leads; a Mega forme by the base species that holds its stone. */
export function entriesOf(dex: SourceDex, roster: readonly Roster[], items: readonly string[]): Entry[] {
  const stones = new Map<string, { base: string; item: string }>();
  for (const item of items) for (const [base, forme] of Object.entries(dex.items.get(item).megaStone ?? {})) stones.set(forme, { base, item });
  return roster.flatMap((r): Entry[] => {
    const own = speciesOf(dex, r.id);
    const stone = stones.get(own.name);
    if (own.isMega === true) return stone === undefined ? [] : [{ roster: r, send: speciesOf(dex, stone.base), stone: stone.item, spe: own.baseStats.spe }];
    return own.battleOnly !== undefined ? [] : [{ roster: r, send: own, stone: "", spe: own.baseStats.spe }];
  });
}

/** Points of Speed go from none to this many, one each. */
const POINTS = 32;
const NATURES = [["Hardy", 100], ["Timid", 110], ["Brave", 90]] as const;

type Speeds = ReadonlyMap<number, { nature: string; points: number }>;
const KNOWN = new Map<number, Speeds>();

/** Every Speed the species can play with, and how (halved when something halves it). */
function speeds(e: Entry, means: Means, halved: boolean): Speeds {
  const key = e.spe * 4 + (means === "points" ? 2 : 0) + (halved ? 1 : 0);
  const known = KNOWN.get(key);
  if (known !== undefined) return known;
  const out = new Map<number, { nature: string; points: number }>();
  for (const [nature, percent] of means === "points" ? NATURES.slice(0, 1) : NATURES) {
    for (let points = 0; points <= POINTS; points++) {
      // The engine's stat at level 50 with full individual values.
      const stat = Math.floor(((e.spe + 20 + points) * percent) / 100);
      const speed = halved ? Math.floor(stat / 2) : stat;
      if (!out.has(speed)) out.set(speed, { nature, points });
    }
  }
  KNOWN.set(key, out);
  return out;
}

/** Whether all have a Speed in common; asked far more often than which. */
function share(of: readonly Speeds[]): boolean {
  for (const speed of (of[0] as Speeds).keys()) if (of.every((m) => m.has(speed))) return true;
  return false;
}

const common = (of: readonly Speeds[]): number[] => [...(of[0] as Speeds).keys()].filter((v) => of.every((m) => m.has(v))).sort((x, y) => x - y);

/** Whether the holder's own ability halves its Speed as it comes in. */
const halves = (from: Bringer): boolean => from.ability === "slowstart";

/** The Speeds of the two holders: the faster species is the one a move slows. */
function holderSpeeds(pair: EqualPair, a: Entry, b: Entry, means: Means): [Speeds, Speeds] {
  const slowed = means === "slowed";
  return [speeds(a, means, halves(pair.from_a) || (slowed && a.spe >= b.spe)), speeds(b, means, halves(pair.from_b) || (slowed && b.spe > a.spe))];
}

/** The draws after which no four leads are taken to exist. */
const LEAD_TRIES = 300;

/** The species that can bring each handler of a pair; undefined when the format has none for one of them, or none two of one Speed. */
export function equalParts(dex: SourceDex, entries: readonly Entry[], pair: EqualPair): EqualParts | undefined {
  if (pair.fallen === "foe" || pair.fallen === "recoil") return fallenParts(dex, entries, pair);
  const able = ({ ability, item, move }: Bringer): Entry[] =>
    entries.filter((e) => (ability === undefined || e.roster.abilities.includes(ability)) && (move === undefined || e.roster.moves.includes(move)) && (item === undefined || e.stone === ""));
  const [a, b] = [able(pair.from_a), able(pair.from_b)];
  const clash = (["ability", "item"] as const).some((k) => pair.from_a[k] !== undefined && pair.from_b[k] !== undefined);
  const parts = { a, b, both: clash || pair.a === pair.b ? [] : a.filter((e) => b.includes(e)), others: entries.filter((e) => e.stone === "") };
  // The one that brings a cause has to be as fast too, so natures are allowed from the start there.
  const means = (["points", "natures", "slowed"] as const).filter((m) => m !== "points" || pair.cause === undefined).find((m) => a.some((x) => b.some((y) => share(holderSpeeds(pair, x, y, m)))));
  if (means === undefined || (pair.fallen === "own" && parts.both.length === 0)) return undefined;
  const found = { ...parts, means };
  if (pair.cause === undefined) return found;
  // Whether any four leads bring the cause as well: asked by drawing them, each way to stand often enough.
  let state = 1;
  const draw = (n: number): number => {
    const drawn = randomBelow(n, state);
    state = drawn.state;
    return drawn.value;
  };
  for (let k = 0; k < LEAD_TRIES; k++) if (equalLeads(dex, found, pair, STANDINGS[k % STANDINGS.length] as Standing, draw) !== undefined) return found;
  return undefined;
}

/** Whether a move leaves the leads where they are and as fast as they are. */
function keepsSpeed(m: PairMove): boolean {
  const spe = (b?: unknown): boolean => (b as Record<string, number> | undefined)?.["spe"] !== undefined;
  const more = m.secondaries ?? [];
  return (
    m.selfSwitch === undefined && m.selfdestruct === undefined && m.forceSwitch === undefined && m.sideCondition !== "tailwind" && m.status !== "par" &&
    !spe(m.boosts) && !spe(m.self?.boosts) && !more.some((s) => s.status === "par" || spe(s.boosts) || spe(s.self?.boosts))
  );
}

/** Where the two bringers stand: on two sides, beside each other, or one Pokemon is both. */
export type Standing = "opposite" | "beside" | "one";
export const STANDINGS: readonly Standing[] = ["opposite", "beside", "one"];

/** The four leads of a battle; the first of the moving side brings `a`. */
export interface EqualLeads {
  mine: [PokemonSet, PokemonSet];
  theirs: [PokemonSet, PokemonSet];
  /** What has to happen in the first turn: a move that slows the faster holder, or a Skill Swap by which a holder takes its ability from another lead. */
  first?: { move: string; by: "mine" | "theirs"; slot: number; at: "mine" | "theirs"; at_slot: number };
}

/** The four leads of a battle, all with one Speed. Undefined when a draw makes no such four. */
export function equalLeads(dex: SourceDex, parts: EqualParts, pair: EqualPair, wanted: Standing, draw: (n: number) => number): EqualLeads | undefined {
  const one = <T>(of: readonly T[]): T => of[draw(of.length)] as T;
  const apart = (e: Entry, of: readonly Entry[]): boolean => of.every((x) => x.send.num !== e.send.num);
  const { means } = parts;
  const single = (pair.fallen === undefined ? wanted === "one" : pair.fallen === "own") && parts.both.length > 0;
  // A cause that is a move goes to whoever learns it, half of the time to a holder; an ability to one of the others; an item to all with free hands.
  const { ability: byAbility, item: byItem, move: byMove } = pair.cause ?? {};
  const learns = (e: Entry): boolean => byMove === undefined || e.roster.moves.includes(byMove);
  const rather = (of: readonly Entry[]): readonly Entry[] => (byMove !== undefined && draw(2) === 0 && of.some(learns) ? of.filter(learns) : of);
  // An ability whose own species do not learn the move that is the cause: another Pokemon that does takes it by Skill Swap.
  const takes = (["from_a", "from_b"] as const).filter((k) => byMove !== undefined && means !== "slowed" && !single && pair[k].ability !== undefined && !parts[k === "from_a" ? "a" : "b"].some(learns));
  const taken = takes.length > 0 && draw(3) > 0 ? one(takes) : undefined;
  const takers = parts.others.filter((e) => learns(e) && e.roster.moves.includes("skillswap"));
  if (taken !== undefined && takers.length === 0) return undefined;
  const a = one(taken === "from_a" ? takers : rather(single ? parts.both : parts.a));
  // One species or one item alone may bring both: then they can only stand on two sides.
  const beside = wanted === "beside" && pair.fallen === undefined && !(pair.from_a.item !== undefined && pair.from_a.item === pair.from_b.item) && parts.b.some((e) => apart(e, [a]));
  const slowers = (e: Entry): string[] => e.roster.moves.filter((m) => { const { category, target, boosts } = dex.moves.get(m); return category === "Status" && target === "normal" && (boosts as Record<string, number> | undefined)?.["spe"] === -2; });
  const bs = single ? parts.others : taken === "from_b" ? takers : parts.b;
  const fit = bs.filter((e) => (!beside || apart(e, [a])) && share(holderSpeeds(pair, a, e, means)));
  if (fit.length === 0) return undefined;
  const b = one(rather(fit));
  const [ofA, ofB] = single ? [speeds(a, means, halves(pair.from_a) || halves(pair.from_b)), speeds(b, means, false)] : holderSpeeds(pair, a, b, means);
  const slowed = means === "slowed" && !single;
  const cs = (taken === undefined ? parts.others : taken === "from_a" ? parts.a : parts.b).filter((e) => apart(e, [a, b]) && share([ofA, ofB, speeds(e, means, false)]) && (!slowed || slowers(e).length > 0) && (byAbility === undefined || e.roster.abilities.includes(byAbility)) && (learns(a) || learns(b) || learns(e)));
  if (cs.length === 0) return undefined;
  const c = one(cs);
  const ofC = speeds(c, means, false);
  const ds = parts.others.filter((e) => apart(e, [a, b, c]) && share([ofA, ofB, ofC, speeds(e, means, false)]));
  if (ds.length === 0) return undefined;
  const d = one(ds);
  const ofD = speeds(d, means, false);
  const all = common([ofA, ofB, ofC, ofD]);
  if (all.length === 0) return undefined;
  const speed = one(all);
  // One Pokemon of each team may hold the item that is the cause.
  const hands = [draw(2), draw(2)];
  const setOf = (e: Entry, of: typeof ofA, from: Bringer, needs: string[], free: boolean): PokemonSet => {
    const moves = new Set(byMove !== undefined && learns(e) ? [...needs, byMove] : needs);
    for (let left = e.roster.moves.filter((m) => !moves.has(m) && keepsSpeed(dex.moves.get(m) as PairMove)); moves.size < 4 && left.length > 0; ) {
      const hits = draw(2) === 0;
      const some = left.filter((m) => (dex.moves.get(m).category !== "Status") === hits);
      moves.add(one(some.length > 0 ? some : left));
      left = left.filter((m) => !moves.has(m));
    }
    const flat = (value: number): PokemonSet["evs"] => ({ hp: value, atk: value, def: value, spa: value, spd: value, spe: value });
    const { nature, points } = of.get(speed) as { nature: string; points: number };
    const own = e.stone === "" ? e.roster.abilities : (Object.values((e.send as unknown as { abilities: Record<string, string> }).abilities) as string[]);
    return { name: e.send.baseSpecies, species: e.send.name, item: from.item ?? (e.stone === "" && free ? (byItem ?? "") : e.stone), ability: e.stone === "" ? (from.ability ?? one(own)) : one(own), moves: [...moves], nature, gender: "", evs: { ...flat(0), hp: 32, spe: points }, ivs: flat(31), level: 50 };
  };
  const moveOf = (from: Bringer): string[] => (from.move === undefined ? [] : [from.move]);
  const slower = slowed ? one(slowers(c)) : undefined;
  const [mineFirst, theirsFirst] = [hands[0] === 0, hands[1] === 0];
  const fromTaker = (k: "from_a" | "from_b"): [Bringer, string[]] => (taken === k ? [{}, ["skillswap"]] : [pair[k], moveOf(pair[k])]);
  const sa = single ? setOf(a, ofA, { ...pair.from_a, ...pair.from_b }, [...moveOf(pair.from_a), ...moveOf(pair.from_b)], mineFirst) : setOf(a, ofA, ...fromTaker("from_a"), mineFirst);
  const sb = single ? setOf(b, ofB, {}, [], theirsFirst) : setOf(b, ofB, ...fromTaker("from_b"), beside ? !mineFirst : theirsFirst);
  const byC: Bringer = taken !== undefined ? pair[taken] : byAbility === undefined ? {} : { ability: byAbility };
  const sc = setOf(c, ofC, byC, slower === undefined ? [] : [slower], beside ? theirsFirst : !mineFirst);
  const sd = setOf(d, ofD, {}, [], !theirsFirst);
  const fast = a.spe >= b.spe;
  const placeOf: Record<"a" | "b" | "c", { side: "mine" | "theirs"; slot: number }> = { a: { side: "mine", slot: 0 }, b: beside ? { side: "mine", slot: 1 } : { side: "theirs", slot: 0 }, c: beside ? { side: "theirs", slot: 0 } : { side: "mine", slot: 1 } };
  const does = (move: string, by: "a" | "b" | "c", at: "a" | "b" | "c"): Pick<EqualLeads, "first"> => ({ first: { move, by: placeOf[by].side, slot: placeOf[by].slot, at: placeOf[at].side, at_slot: placeOf[at].slot } });
  const first = taken !== undefined ? does("skillswap", taken === "from_a" ? "a" : "b", "c") : slower === undefined ? {} : does(slower, "c", fast ? "a" : "b");
  return beside ? { mine: [sa, sb], theirs: [sc, sd], ...first } : { mine: [sa, sc], theirs: [sb, sd], ...first };
}

/** The four a side of a recipe brings, as whole sets. */
export function recipeSets(dex: SourceDex, sets: readonly RecipeSet[]): PokemonSet[] {
  const flat = (value: number): PokemonSet["evs"] => ({ hp: value, atk: value, def: value, spa: value, spd: value, spe: value });
  return sets.map((s) => ({ item: "", nature: "Hardy", gender: "", ...s, name: speciesOf(dex, s.species).baseSpecies, moves: [...s.moves], evs: { ...flat(0), ...s.evs }, ivs: flat(31), level: 50 }));
}

/** Plays the choices of a recipe as long as the engine offers them, then as `after` does. One that chance has made impossible is left out. */
export function recipeActor(recipe: Recipe, own: "p1" | "p2", after: Actor): Actor {
  const side = own === "p1" ? 0 : 1;
  const wanted = recipe.turns.flatMap((turn) => [turn[side], turn[2]?.[side]]).filter((c) => typeof c === "string");
  return (request) => {
    const legal = request.legal as { choices: readonly string[]; pending: readonly string[] };
    const all = legal.choices.length > 0 ? legal.choices : legal.pending;
    const body = request.request as unknown as { teamPreview?: boolean; active?: ({ moves: { id: string }[] } | null)[] };
    if (body.teamPreview === true) return all.find((c) => c.startsWith("team 1234")) as string;
    const said = wanted.shift();
    if (said === undefined) return after(request);
    const choice = said.split(", ").map((action, slot) => action.replace(/^move (\D\w*)/, (_, id: string) => `move ${(body.active?.[slot]?.moves.findIndex((m) => m.id === id) ?? -1) + 1}`)).join(", ");
    return all.includes(choice) ? choice : after(request);
  };
}

/** One turn in this many is free for a change of the Pokemon, from the third on; without one no entry hazard would ever meet anybody. */
const SWITCH = 5;

/**
 * The player of one side: Mega Evolution at once, then half of the time the move that brings a handler, half of the time any move, at any
 * target. The bringing moves of both sides aim at one place (`focus`: the side it belongs to, and the slot), so that two conditions can meet on one Pokemon.
 */
export function equalActor(pair: EqualPair, own: "p1" | "p2", focus: { side: "p1" | "p2"; slot: number }, draw: (n: number) => number, first?: { move: string; slot: number; target: string }): Actor {
  const bringing = [pair.from_a.move, pair.from_b.move, pair.cause?.move].filter((m) => m !== undefined);
  const at = focus.side === own ? `-${focus.slot + 1}` : String(focus.slot + 1);
  let turn = 0;
  return (request) => {
    const legal = request.legal as { choices: readonly string[]; pending: readonly string[] };
    const all = legal.choices.length > 0 ? legal.choices : legal.pending;
    const pick = (of: readonly string[]): string => of[draw(of.length)] as string;
    const body = request.request as unknown as { teamPreview?: boolean; active?: ({ moves: { id: string }[] } | null)[] };
    if (body.teamPreview === true) return pick(all.filter((c) => c.startsWith("team 12")));
    if (body.active === undefined) return pick(all);
    turn += 1;
    const leaves = turn > 2 && draw(SWITCH) === 0;
    const bring = [draw(2) === 0, draw(2) === 0];
    // Any move first, then any target of it: a move with many targets is not used more for it.
    const wanted = [0, 1].map((slot) => 1 + draw(body.active?.[slot]?.moves.length ?? 1));
    const points = (action: string, slot: number): number => {
      const [verb, nth, target = ""] = action.split(" ");
      if (verb !== "move") return leaves ? 1 : 0;
      const id = body.active?.[slot]?.moves[Number(nth) - 1]?.id ?? "";
      if (turn === 1 && first?.slot === slot && first.move === id && first.target === target) return 30;
      const brings = bringing.includes(id) ? (/^-?\d$/.test(target) ? (target === at ? 9 : 2) : 9) : 0;
      return 1 + (action.endsWith(" mega") ? 20 : 0) + (bring[slot] === true && brings > 0 ? brings : Number(nth) === wanted[slot] ? 5 : 0);
    };
    const scored = all.map((choice) => ({ choice, sum: choice.split(", ").reduce((sum, action, slot) => sum + points(action, slot), 0) }));
    const best = Math.max(...scored.map((s) => s.sum));
    return pick(scored.filter((s) => s.sum === best).map((s) => s.choice));
  };
}

/** A handler as the engine collects it, read as far as the comparison of two needs it. */
interface Listener {
  effect: { id: string } & Record<string, unknown>;
  callback: unknown;
  effectHolder: { speed?: number };
  order: number | false;
  priority: number;
  subOrder: number;
  /** The place of the target in a move's list, in the events that go by it. */
  index?: number;
}
interface Fallen {
  hp?: number;
  fainted?: boolean;
  ability?: string;
  item?: string;
}
interface WatchedBattle {
  findEventHandlers(target: unknown, event: string, source?: unknown): Listener[];
  fieldEvent(event: string, targets?: unknown): unknown;
  speedSort(list: unknown[], comparator?: unknown): void;
  faintQueue: { target: unknown; effect?: { id?: string } | null }[];
  runEvent(event: string, target?: unknown, source?: unknown, by?: { id?: string } | string | null, ...rest: unknown[]): unknown;
  effect?: { id?: string };
  activeMove?: { id?: string } | null;
  sides: { active: ({ isActive: boolean } | null)[] }[];
  choose(seat: string, choice: string): boolean;
}
/** The events whose handlers go by the target's place and never by Speed: there two handlers are equal without a tie, and run in the order they were collected. */
const BY_PLACE = ["Invulnerability", "TryHit", "DamagingHit", "EntryHazard"];
const PREFIXES = ["", "Source", "Foe", "Ally", "Any"];

/** Whether the engine collects both handlers of the pair at once, equal in all it compares: where Speed counts, their holders equally fast (or one Pokemon, or no Pokemon). */
export function bothCollected(list: readonly Listener[], pair: EqualPair): boolean {
  const named = (h: Listener, name: string): boolean => {
    const [id, whose] = name.split(":") as [string, string];
    if (h.effect.id !== id) return false;
    const own = `on${whose === "own" ? "" : whose}${pair.event}`;
    // An ability or an item starts in the event of a switch without a handler of that name.
    return h.effect[own] === h.callback || (whose === "own" && !PREFIXES.slice(1).some((p) => h.effect[`on${p}${pair.event}`] === h.callback));
  };
  const same = (x: Listener, y: Listener): boolean =>
    (x.order || 0) === (y.order || 0) && x.priority === y.priority &&
    (BY_PLACE.includes(pair.event) ? (x.index ?? 0) === (y.index ?? 0) : x.subOrder === y.subOrder && (x.effectHolder.speed ?? 0) === (y.effectHolder.speed ?? 0));
  return list.some((x) => named(x, pair.a) && list.some((y) => y !== x && named(y, pair.b) && same(x, y)));
}

/** Destiny Bond and Final Gambit take a Pokemon without a name for it. */
const UNNAMED = "";
const idOfEffect = (effect: { id?: string } | string | null | undefined): string => (typeof effect === "string" ? effect : (effect?.id ?? UNNAMED));
/** Whether the user fell in the way of the pair: by the name that the engine has for it. */
const felledBy = (pair: EqualPair, name: string): boolean => name === (pair.fallen === "recoil" ? "recoil" : ["destinybond", "finalgambit"].includes(idOf(pair.from_b)) ? UNNAMED : idOf(pair.from_b));

/** Plays the battle of a trace again and tells whether its pair was ever collected. Only this one battle object is watched; the engine's classes stay as they are. */
export function readEqualPair(engine: Engine, trace: BattleTrace, pair: EqualPair): boolean {
  const Battle = (engine.sim as unknown as { Battle: new (options: Record<string, unknown>) => WatchedBattle }).Battle;
  let met = false;
  const battle = new Battle({ formatid: trace.format_id, seed: trace.seed, p1: { name: "p1", team: structuredClone(trace.teams.p1) } });
  const { findEventHandlers, fieldEvent, speedSort, runEvent } = battle;
  let field: string | undefined;
  /** What took each Pokemon that fell. */
  const felled = new Map<unknown, string>();
  const cause = pair.cause === undefined ? undefined : idOf(pair.cause);
  let by: string | undefined;
  /** Whether the event that is run now comes from the cause: it is named as its source, it is what runs, or it is the move in use. */
  const caused = (self: WatchedBattle): boolean => cause === undefined || [by, self.effect?.id, self.activeMove?.id].includes(cause);
  battle.runEvent = function (this: WatchedBattle, event, target, source, from, ...rest) {
    if (pair.fallen !== undefined && event === pair.event) {
      const { hp, ability, item } = target as Fallen;
      // A fall that the engine has not gone through yet comes first: one that was revived has an older one on record.
      const open = battle.faintQueue.find((f) => f.target === target);
      const fell = hp !== 0 ? undefined : open === undefined ? felled.get(target) : idOfEffect(open.effect);
      met ||= fell !== undefined && [ability, item].includes(idOf(pair.from_a)) && felledBy(pair, fell);
    }
    if (event === "Faint") felled.set(target, idOfEffect(from));
    const before = by;
    by = typeof from === "string" ? from : from?.id;
    try {
      return runEvent.call(this, event, target, source, from, ...rest);
    } finally {
      by = before;
    }
  };
  if (cause !== undefined && pair.event === SILENT) {
    // Here the engine may ask nobody. Then the battle counts when the cause runs while the two handlers would have met.
    let effect = battle.effect;
    Object.defineProperty(battle, "effect", {
      get: () => effect,
      set: (now: { id?: string } | undefined) => {
        effect = now;
        if (now?.id !== cause || met) return;
        for (const p of battle.sides.flatMap((s) => s.active)) if (p?.isActive === true) met ||= bothCollected(findEventHandlers.call(battle, p, pair.event, p), pair);
      },
    });
  }
  battle.findEventHandlers = function (this: WatchedBattle, target, event, source) {
    const list = findEventHandlers.call(this, target, event, source);
    if (event === pair.event && !met && pair.fallen === undefined && caused(this)) met = bothCollected(list, pair);
    return list;
  };
  battle.fieldEvent = function (this: WatchedBattle, event, targets) {
    field = event;
    return fieldEvent.call(this, event, targets);
  };
  battle.speedSort = function (this: WatchedBattle, list, comparator) {
    if (field === pair.event && cause === undefined) met ||= bothCollected(list as Listener[], pair);
    field = undefined;
    speedSort.call(this, list, comparator);
  };
  (battle as unknown as { setPlayer(seat: string, options: unknown): void }).setPlayer("p2", { name: "p2", team: structuredClone(trace.teams.p2) });
  for (const step of trace.steps) {
    if (met) return true;
    // The harness's own end of a long battle is no choice. One the engine refuses (a move that turns out to be disabled) is followed by another.
    for (const action of step.actions) if (action.kind === "choice") battle.choose(action.seat, action.choice);
  }
  return met;
}
