// The targeted battles in which a user is off the field when its own ability or item is asked after its move: a foe answered the hit, or the
// move's recoil was too much. In drawn play that needs a user with few HP that then hits the right foe, and it seldom comes about. Here it is
// brought about by the engine's own means. In every first turn of two the user holds on with Endure while two attackers hit it as hard as they
// can, so it is left with 1 HP or near it; in the second it strikes, but only once it is low enough. A foe whose answer needs its own fall (an
// ability that hurts who knocks it out, Destiny Bond) is brought low by the user's ally in the same way. Nothing is set by hand, and each player
// reads only its own side's request.
import type { Actor, PokemonSet } from "@areneon/showdown-bridge";
import type { SourceDex, SourceMove } from "./differential-changed-source.ts";
import type { EqualPair, EqualParts } from "./differential-equal-pairs.ts";

interface FallenMove extends SourceMove {
  accuracy: number | true;
  basePower: number;
  multihit?: unknown;
  selfdestruct?: unknown;
  forceSwitch?: unknown;
  recoil?: unknown;
  drain?: unknown;
  secondaries?: { status?: string; volatileStatus?: string }[] | null;
  self?: unknown;
}
interface FallenSpecies {
  num: number;
  name: string;
  baseSpecies: string;
  types: string[];
  baseStats: Record<"hp" | "atk" | "def" | "spa" | "spd" | "spe", number>;
  abilities: Record<string, string>;
}
interface FallenDex extends SourceDex {
  getEffectiveness(type: string, types: readonly string[]): number;
  getImmunity(type: string, types: readonly string[]): boolean;
}
type Entry = EqualParts["a"][number];
type Place = "user" | "ally" | "foe" | "partner";

/** What the four leads do: the move of the turn in which the user is brought low, and that of the turn in which it strikes. */
export interface FallenPlan {
  leads: Record<Place, PokemonSet>;
  low: Record<Place, string>;
  strike: Record<Place, string>;
  /** Whether the user waits until it is low: Destiny Bond takes it at any HP. */
  waits: boolean;
  mega: boolean;
}

const HOLDS = "endure";
const BOND = "destinybond";
/** An item that gives nothing in these battles, for a user that takes one. */
const PLAIN_ITEM = "silkscarf";
/** The smallest answer takes an eighth of the user's HP. */
const LOW = 8;
/** The attackers one is chosen from. */
const SAMPLE = 12;
const MOST = 32;

const handlers = (move: SourceMove): string[] => Object.entries(move).filter(([key, v]) => /^(on[A-Z]|.*Callback$)/.test(key) && typeof v === "function").map(([key]) => key);

/** An attack that does what its numbers say, in one turn and always. */
const isPlain = (m: FallenMove): boolean =>
  m.category !== "Status" && m.basePower > 0 && m.priority === 0 && (m.accuracy === true || m.accuracy >= 90) && m.selfdestruct === undefined && m.forceSwitch === undefined && m.selfSwitch === undefined &&
  !["charge", "recharge", "futuremove"].some((flag) => m.flags[flag] !== undefined) && handlers(m).length === 0;

/** Raises its user's own stats and does nothing else, so whoever uses it can be hit and hurts nobody. */
const isIdle = (m: FallenMove): boolean =>
  m.category === "Status" && m.target === "self" && m.boosts !== undefined && (m.boosts as Record<string, number>)["evasion"] === undefined && m.heal === undefined && m.volatileStatus === undefined && handlers(m).length === 0;

/** Whether the ability keeps its holder from damage of some kind. */
const spares = (dex: SourceDex, ability: string): boolean => typeof dex.abilities.get(ability)["onDamage"] === "function";

interface Ways {
  dex: FallenDex;
  moves(e: Entry): FallenMove[];
  species(e: Entry): FallenSpecies;
}
const waysOf = (dex: SourceDex): Ways => ({
  dex: dex as FallenDex,
  moves: (e) => e.roster.moves.map((m) => dex.moves.get(m) as FallenMove),
  species: (e) => dex.species.get(e.roster.id) as unknown as FallenSpecies,
});

/** Whether the ability takes the item of a Pokemon that its holder has hit. */
const isThief = (dex: SourceDex, { ability }: EqualPair["from_a"]): boolean => ability !== undefined && /\.takeItem\(/.test(String(dex.abilities.get(ability)["onAfterMoveSecondarySelf"]));
const guardsItem = (dex: SourceDex, ability: string): boolean => typeof dex.abilities.get(ability)["onTakeItem"] === "function";

/** What the foe does, or has, that takes the user: whether it has to fall itself for that. */
const falls = (dex: SourceDex, pair: EqualPair): boolean => {
  const { ability, move } = pair.from_b;
  return move === BOND || (ability !== undefined && /\.hp\b/.test(String(dex.abilities.get(ability)["onDamagingHit"])));
};

/** The moves by which the user can strike in this way. */
function strikes({ dex, moves, species }: Ways, pair: EqualPair, user: Entry, foe?: Entry): FallenMove[] {
  const { move, ability } = pair.from_b;
  const reaches = (m: FallenMove): boolean => foe === undefined || dex.getImmunity(m.type, species(foe).types);
  if (pair.fallen === "recoil") return moves(user).filter((m) => m.id === move && reaches(m));
  // A shield answers contact, and the move goes on only against the shield's partner.
  if (move !== undefined && move !== BOND) return moves(user).filter((m) => m.target === "allAdjacentFoes" && m.flags["contact"] !== undefined);
  return moves(user).filter((m) => m.target === "normal" && isPlain(m) && reaches(m) && (ability === undefined && move !== undefined ? true : m.flags["contact"] !== undefined));
}

/** The species for the two holders; undefined when the format has none for one of them. */
export function fallenParts(dex: SourceDex, entries: readonly Entry[], pair: EqualPair): EqualParts | undefined {
  const ways = waysOf(dex);
  const holds = (e: Entry): boolean => e.roster.moves.includes(HOLDS) && ways.moves(e).some(isIdle);
  const { from_a, from_b } = pair;
  const a = entries.filter((e) => e.stone === "" && holds(e) && (from_a.ability === undefined ? e.roster.abilities.some((x) => !spares(dex, x)) : e.roster.abilities.includes(from_a.ability)) && strikes(ways, pair, e).length > 0);
  const b = entries.filter((e) => holds(e) && (pair.fallen === "recoil" || from_b.move === undefined || e.roster.moves.includes(from_b.move)) && (from_b.ability === undefined || e.roster.abilities.includes(from_b.ability)) && (from_b.item === undefined || e.stone === ""));
  return a.length === 0 || b.length === 0 ? undefined : { a, b, both: [], others: entries.filter((e) => e.stone === "" && e.roster.moves.includes("protect")), means: "points" };
}

/** Four leads and what they do. Undefined when a draw makes no such four. */
export function fallenPlan(dex: SourceDex, parts: EqualParts, pair: EqualPair, draw: (n: number) => number): FallenPlan | undefined {
  const ways = waysOf(dex);
  const one = <T>(of: readonly T[]): T => of[draw(of.length)] as T;
  const spe = (e: Entry): number => ways.species(e).baseStats.spe;
  const weak = falls(dex, pair);
  // What a thief that has fallen still does shows only where its victim guards the item, or where two victims of one Speed are put in order.
  const thief = isThief(dex, pair.from_a);
  const guards = thief && pair.from_b.ability === undefined ? [...new Set(parts.b.flatMap((e) => e.roster.abilities.filter((x) => guardsItem(dex, x))))] : [];
  const guard = guards.length > 0 && draw(2) === 0 ? one(guards) : undefined;
  const [user, foe] = [one(parts.a), one(guard === undefined ? parts.b : parts.b.filter((e) => e.roster.abilities.includes(guard)))];
  const wide = thief && weak && draw(2) === 0 ? ways.moves(user).filter((m) => m.target === "allAdjacentFoes" && isPlain(m) && ways.dex.getImmunity(m.type, ways.species(foe).types)) : [];
  const blows = wide.length > 0 ? wide : strikes(ways, pair, user, foe);
  // Destiny Bond has to be there before the strike.
  if (user.send.num === foe.send.num || blows.length === 0 || (pair.from_b.move === BOND && spe(foe) + MOST <= spe(user))) return undefined;
  const taken = [user, foe];
  /** The hardest hitter of a few, with its hit, against one of the two. */
  const attacker = (at: Entry, fits: (e: Entry) => boolean = () => true): { by: Entry; move: string } | undefined => {
    const target = ways.species(at);
    let best: { by: Entry; move: string; hurts: number } | undefined;
    for (let k = 0; k < SAMPLE; k++) {
      const by = one(parts.others);
      if (taken.some((e) => e.send.num === by.send.num) || !fits(by)) continue;
      const hit = hardest(ways, by, target);
      if (hit !== undefined && (best === undefined || hit.hurts > best.hurts)) best = { by, ...hit };
    }
    if (best !== undefined) taken.push(best.by);
    return best;
  };
  const equal = (e: Entry): number => spe(foe) + MOST - spe(e);
  const partner = attacker(user, wide.length > 0 ? (e) => equal(e) >= 0 && equal(e) <= MOST && ways.moves(e).some(isIdle) : undefined);
  const ally = attacker(foe);
  const second = hardest(ways, foe, ways.species(user));
  if (partner === undefined || ally === undefined || (!weak && second === undefined)) return undefined;
  const idle = (e: Entry): string => one(ways.moves(e).filter(isIdle)).id;
  const strike = one(blows).id;
  const shield = pair.from_b.move !== undefined && pair.fallen !== "recoil" ? pair.from_b.move : undefined;
  const plan = {
    low: { user: HOLDS, ally: weak ? ally.move : "protect", foe: weak ? HOLDS : (second as { move: string }).move, partner: partner.move },
    strike: { user: strike, ally: "protect", foe: shield ?? idle(foe), partner: "protect" },
  };
  // A move that a shield stops goes on against the partner, and a wide one has to hit both.
  if (wide.length > 0 || (shield !== undefined && shield !== BOND)) {
    if (!ways.moves(partner.by).some(isIdle)) return undefined;
    plan.strike.partner = idle(partner.by);
  }
  // The ally keeps out of a battle in which the foe must not fall.
  if (!weak) plan.low.ally = "protect";
  const setOf = (e: Entry, needs: readonly string[], evs: Partial<PokemonSet["evs"]>, from: { ability?: string; item?: string }): PokemonSet => {
    const own = e.stone === "" ? e.roster.abilities : Object.values((e.send as unknown as FallenSpecies).abilities);
    const free = own.filter((x) => !spares(dex, x));
    const flat = (value: number): PokemonSet["evs"] => ({ hp: value, atk: value, def: value, spa: value, spd: value, spe: value });
    return { name: e.send.baseSpecies, species: e.send.name, item: e.stone === "" ? (from.item ?? "") : e.stone, ability: e.stone === "" ? (from.ability ?? one(free.length > 0 ? free : own)) : one(own), moves: [...new Set(needs)], nature: "Hardy", gender: "", evs: { ...flat(0), ...evs }, ivs: flat(31), level: 50 };
  };
  const strong = { atk: MOST, spa: MOST };
  // Points go to two stats in full at the most.
  const asFast = { [ways.dex.moves.get(partner.move).category === "Physical" ? "atk" : "spa"]: MOST, spe: equal(partner.by) };
  const { from_a, from_b } = pair;
  return {
    ...plan,
    leads: {
      user: setOf(user, [HOLDS, strike, idle(user)], {}, from_a),
      ally: setOf(ally.by, ["protect", ally.move], strong, {}),
      foe: setOf(foe, [plan.low.foe, plan.strike.foe], { spe: MOST }, pair.fallen === "recoil" ? {} : { ...(from_a.ability === undefined ? {} : { item: PLAIN_ITEM }), ...(guard === undefined ? {} : { ability: guard }), ...from_b }),
      partner: setOf(partner.by, [partner.move, plan.strike.partner], wide.length > 0 ? asFast : strong, {}),
    },
    waits: from_b.move !== BOND,
    mega: foe.stone !== "",
  };
}

/** The attack of a Pokemon that hurts the target most, by its power, the types and the two stats. */
function hardest({ dex, moves, species }: Ways, by: Entry, target: FallenSpecies): { move: string; hurts: number } | undefined {
  const { types, baseStats } = species(by);
  let best: { move: string; hurts: number } | undefined;
  for (const m of moves(by)) {
    if (m.target !== "normal" || !isPlain(m) || m.recoil !== undefined || m.drain !== undefined || m.self !== undefined || (m.secondaries ?? []).some((x) => x.status !== undefined || x.volatileStatus !== undefined) || !dex.getImmunity(m.type, target.types)) continue;
    const [attack, defence] = m.category === "Physical" ? [baseStats.atk, target.baseStats.def] : [baseStats.spa, target.baseStats.spd];
    const hurts = (m.basePower * (types.includes(m.type) ? 1.5 : 1) * 2 ** dex.getEffectiveness(m.type, target.types) * attack) / defence;
    if (best === undefined || hurts > best.hurts) best = { move: m.id, hurts };
  }
  return best;
}

interface PlanRequest {
  teamPreview?: boolean;
  active?: ({ moves: { id: string; target?: string }[] } | null)[];
  side: { pokemon: { ident: string; condition: string }[] };
}

/** The player of one side of a plan, as long as its two leads stand; then `after`. */
export function fallenActor(plan: FallenPlan, side: "mine" | "theirs", after: Actor): Actor {
  const places = side === "mine" ? (["user", "ally"] as const) : (["foe", "partner"] as const);
  let leads: string | undefined;
  let turn = 0;
  return (request) => {
    const legal = request.legal as { choices: readonly string[]; pending: readonly string[] };
    const all = legal.choices.length > 0 ? legal.choices : legal.pending;
    const { teamPreview, active, side: own } = request.request as unknown as PlanRequest;
    if (teamPreview === true) return all.find((c) => c.startsWith("team 12")) as string;
    const [first, second] = own.pokemon as [PlanRequest["side"]["pokemon"][number], PlanRequest["side"]["pokemon"][number]];
    const standing = `${first.ident} ${second.ident}`;
    if (active === undefined || (leads ??= standing) !== standing) return after(request);
    turn += 1;
    const striking = turn % 2 === 0;
    const [hp, max] = (first.condition.split(" ")[0] as string).split("/").map(Number) as [number, number | undefined];
    const holdsBack = striking && side === "mine" && plan.waits && hp * LOW > (max ?? 0);
    const actions = places.map((place, slot) => {
      const known = active[slot]?.moves ?? [];
      // The user's third move does nothing: it waits with it.
      const id = holdsBack && place === "user" ? plan.leads.user.moves[2] : (striking ? plan.strike : plan.low)[place];
      const nth = known.findIndex((m) => m.id === id);
      return `move ${nth + 1}${known[nth]?.target === "normal" ? " 1" : ""}${plan.mega && place === "foe" && turn === 1 ? " mega" : ""}`;
    });
    const choice = actions.join(", ");
    return all.includes(choice) ? choice : after(request);
  };
}
