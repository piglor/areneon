// The targeted battles of the native campaign: each is built to reach one combination of a move that hits more than once and something a
// hit can change (`config/differential/targeted-interactions.v5.json`). Battle `i` takes combination `i mod N`, and a combination is played until
// `MIN_REACHED` of its battles have reached it: one that is reached rarely gets more battles, and the others no more than they need. Both teams are put together
// from whole sets of the campaign's own pool, so no set is edited and the engine's validator judges every team; only the battles for a changed
// source, and for two handlers that Speed alone would order, lead with sets built for them (`differential-changed-source.ts`,
// `differential-equal-pairs.ts`). Both players are scripted by
// an actor that knows both teams and what the battle is for: it exists for this comparison of two engines and is no opponent, no baseline and
// no training partner (`differential-targeted.test.ts` scans the sources for its name).
import type { BattleTrace, Seat } from "@areneon/differential/battle";
import { type Actor, ACTIVE_FORMAT, type Engine, type GenerationTeamPool, leagueGameStreams, type PokemonSet, randomBelow, type TraceSpec } from "@areneon/showdown-bridge";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { type Json, sha256Jcs } from "@areneon/differential";
import { buildable, readSourceReached, type Roster, sourceActor, type SourceChange, sourceChangeName, sourceChanges, sourceParts, type SourceParts, sourceSet } from "./differential-changed-source.ts";
import { fallenActor, fallenPlan } from "./differential-fallen.ts";
import { type EqualPair, type EqualParts, entriesOf, equalActor, equalLeads, equalPairName, equalParts, readEqualPair, recipeActor, recipeSets, type Standing, STANDINGS, withCauses } from "./differential-equal-pairs.ts";
import { loadItems, loadRoster, type TargetedList } from "./differential-targeted-list.ts";

/** Bump when the draw or the actor changes: another version's battles are of another corpus. */
export const TARGETED_FORMAT = "targeted-battles/5";

export type Reactor = { ability: string } | { item: string };
/**
 * One interaction. The mover is a move, an ability that gives any move its second hit, or both; `swap` is the move by which the mover gets
 * that ability from its ally. `barrier` is a move the reactor's side plays first. `held` is an item the reactor's holder has as well, and
 * `beside` an ability or item of its ally: what answers a new weather or terrain.
 */
export interface Combination {
  mover: { move?: string; ability?: string; swap?: string };
  hits: "one" | "many";
  reactor?: Reactor;
  barrier?: string;
  held?: string;
  beside?: Reactor;
  /** How the source of the mover's effect changes before the effect is used; the rest of the combination then only names the move and the ability. */
  source?: SourceChange;
  /** Two handlers of one event whose holders are equally fast; nothing else of the combination is used then. */
  equal?: EqualPair;
}

const reactorName = (r: Reactor): string => ("ability" in r ? `ability:${r.ability}` : `item:${r.item}`);

export const combinationName = (c: Combination): string =>
  c.equal !== undefined ? equalPairName(c.equal) : c.source !== undefined ? sourceChangeName(c.source) : [[c.mover.move, c.mover.ability, c.mover.swap].filter((x) => x !== undefined).join("+"), c.reactor && reactorName(c.reactor), c.held && `held item:${c.held}`, c.beside && `beside ${reactorName(c.beside)}`, c.barrier].filter((x) => x !== undefined).join(" > ");

/** Every combination of the list, in a fixed order. */
export function combinations(list: TargetedList): Combination[] {
  const out: Combination[] = [];
  const reactors: Reactor[] = [...list.reactors.abilities.map((ability) => ({ ability })), ...list.reactors.items.map((item) => ({ item }))];
  const field = list.field_changers.map((ability) => ({ ability }));
  const changers = list.ability_changers.map((ability) => ({ ability }));
  for (const ability of list.second_hit_abilities) {
    for (const reactor of reactors) out.push({ mover: { ability }, hits: "one", reactor });
    for (const barrier of list.barriers) out.push({ mover: { ability }, hits: "one", barrier });
    for (const move of list.own_code_twice) {
      for (const reactor of field) {
        out.push({ mover: { move, ability }, hits: "one", reactor });
        for (const swap of list.ability_swaps) out.push({ mover: { move, ability, swap }, hits: "one", reactor });
      }
    }
  }
  for (const move of list.multi_hit) {
    for (const reactor of reactors) out.push({ mover: { move }, hits: "one", reactor });
    for (const barrier of list.barriers) out.push({ mover: { move }, hits: "one", barrier });
  }
  for (const ability of list.user_abilities) {
    for (const move of list.multi_hit) for (const reactor of changers) out.push({ mover: { move, ability }, hits: "one", reactor });
  }
  for (const ability of list.once_per_move_abilities) {
    for (const move of list.multi_hit) for (const reactor of changers) for (const barrier of list.barriers) out.push({ mover: { move, ability }, hits: "one", reactor, barrier });
  }
  // What a new weather or terrain does to who answers it: the Pokemon that was hit, by its item, and its ally.
  const answers: Reactor[] = [...list.field_reactors.abilities.map((ability) => ({ ability })), ...list.field_reactors.items.map((item) => ({ item }))];
  for (const mover of [...list.second_hit_abilities.map((ability) => ({ ability })), ...list.multi_hit.map((move) => ({ move }))]) {
    for (const reactor of field) {
      for (const held of list.field_reactors.items) out.push({ mover, hits: "one", reactor, held });
      for (const beside of answers) out.push({ mover, hits: "one", reactor, beside });
    }
  }
  // An ability that acts when it begins or ends, given away or lost between two hits.
  for (const ability of list.begin_end_abilities.filter((a) => !list.user_abilities.includes(a))) {
    for (const move of list.multi_hit) for (const reactor of changers) out.push({ mover: { move, ability }, hits: "one", reactor });
  }
  for (const move of list.spread) for (const reactor of reactors) out.push({ mover: { move }, hits: "many", reactor });
  for (const source of sourceChanges(list.changed_sources)) out.push({ mover: { ...("move" in source ? { move: source.move } : {}), ...("ability" in source ? { ability: source.ability } : {}) }, hits: "one", source });
  for (const equal of [...withCauses(list.equal_handlers.pairs, list.equal_handlers.causes), ...list.equal_handlers.fallen]) out.push({ mover: {}, hits: "one", equal });
  return out;
}

interface RawMove {
  id: string;
  type: string;
  category: string;
  target: string;
  priority: number;
  flags: Record<string, unknown>;
  ignoreImmunity?: boolean | Record<string, boolean>;
  ignoreAbility?: boolean;
  stallingMove?: boolean;
  sideCondition?: string;
  volatileStatus?: string;
}
type Handler = (this: unknown, ...args: unknown[]) => unknown;

interface RawDex {
  mod(name: string): RawDex;
  formats: { get(id: string): { mod: string } };
  getImmunity(type: string, target: { types: string[] }): boolean;
  species: { get(name: string): { num: number; name: string; baseSpecies: string; types: string[]; abilities: Record<string, string>; isMega?: boolean; battleOnly?: unknown } };
  items: { get(name: string): { id: string; megaStone?: Record<string, string> } };
  abilities: { get(name: string): { id: string } & Record<string, unknown> };
  moves: { get(name: string): RawMove };
}

const dexOf = (engine: Engine): RawDex => {
  const root = (engine.sim as unknown as { Dex: RawDex }).Dex;
  return root.mod(root.formats.get(ACTIVE_FORMAT).mod);
};

/** A battle and its Pokemon for a handler that is asked outside a battle: nothing is up, nobody has anything, and what it does has no effect. */
const nobody = (): Record<string, unknown> =>
  new Proxy({} as Record<string, unknown>, {
    get: (_, key) => (/^(volatiles|species|side|field)$/.test(String(key)) ? {} : /^(is|has|get|add|remove|effective|random|chain|debug|boost|heal|set|try)/.test(String(key)) ? () => undefined : undefined),
  });

/**
 * The move as a user with the ability makes it: its type, and what it ignores, by the ability's own handlers. They write into the move's
 * `ignoreImmunity`, so it is copied: the engine's own move stays as it is.
 */
export function moveOf(dex: Pick<RawDex, "abilities">, move: RawMove, ability: string): RawMove {
  const used = { ...move, ...(typeof move.ignoreImmunity === "object" ? { ignoreImmunity: { ...move.ignoreImmunity } } : {}) };
  const own = dex.abilities.get(ability);
  for (const event of ["onModifyType", "onModifyMove"]) {
    const handler = own[event] as Handler | undefined;
    if (handler !== undefined && /\.(type\s*=[^=]|ignoreImmunity|ignoreAbility)/.test(handler.toString())) handler.call(nobody(), used, nobody(), nobody());
  }
  return used;
}

/** Whether the holder's own ability keeps the move off: its handler gives null, the engine's word for that. */
const wardedOff = (dex: RawDex, move: RawMove, ability: string): boolean => move.ignoreAbility !== true && (dex.abilities.get(ability).onTryHit as Handler | undefined)?.call(nobody(), nobody(), nobody(), move) === null;

/** Whether the move can strike the set: neither its types nor its ability keep it off. What is played before it can change that. */
function canStrike(dex: RawDex, move: RawMove, target: Member): boolean {
  const ignores = move.ignoreImmunity === true || (typeof move.ignoreImmunity === "object" && move.ignoreImmunity[move.type] === true);
  return (ignores || dex.getImmunity(move.type, { types: target.types })) && !wardedOff(dex, move, target.ability);
}

/** A set of the pool as the draw reads it. */
interface Member {
  set: PokemonSet;
  num: number;
  item: string;
  moves: string[];
  /** The ability it plays with: its Mega forme's when it holds the stone. */
  ability: string;
  mega: boolean;
  /** The types it plays with. */
  types: string[];
  /** Its ability and types in one: what decides whether a move can strike it. */
  meets: string;
  /** Whether it has a move that protects it, and one that only waits: no damage, no protection, no substitute. */
  guards: boolean;
  waits: boolean;
}

/** One side of a targeted battle: who leads in the first and the second place. */
interface Side {
  first: Member;
  second: Member;
}

/** What one combination can be played with: every set of the pool that can take each part. */
interface Parts {
  mover: Member[];
  ally?: Member[];
  reactor: Member[];
  setter?: Member[];
  beside?: Member[];
}

/** What the campaign's targeted battles are drawn from: the combinations the pool can form, and by name the ones it cannot. */
export interface TargetedPool {
  possible: ({ combination: Combination; immune?: string } & ({ parts: Parts } | { source: SourceParts } | { equal: EqualParts }))[];
  impossible: string[];
  /** The pairs of handlers no battle showed together (`EqualPairs.apart`); that is no proof that they cannot meet. */
  not_shown: string[];
  members: Member[][];
  /** The sets that take a second place no combination asks for: they can wait beside the battle's own two. */
  partners: Member[];
  dex: RawDex;
  list: TargetedList;
}

const prefer = (list: Member[], test: (m: Member) => boolean): Member[] => {
  const some = list.filter(test);
  return some.length === 0 ? list : some;
};

/** A set as the draw reads it. */
function memberOf(dex: RawDex, set: PokemonSet): Member {
  const species = dex.species.get(set.species);
  const item = dex.items.get(set.item);
  const forme = item.megaStone?.[species.name];
  const ability = dex.abilities.get(forme === undefined ? set.ability : (Object.values(dex.species.get(forme).abilities)[0] as string)).id;
  const moves = set.moves.map((m) => dex.moves.get(m));
  return {
    set,
    num: species.num,
    item: item.id,
    moves: moves.map((m) => m.id),
    ability,
    mega: forme !== undefined,
    types: dex.species.get(forme ?? set.species).types,
    meets: [ability, ...dex.species.get(forme ?? set.species).types].join(),
    guards: moves.some((m) => m.stallingMove === true),
    waits: moves.some((m) => m.category === "Status" && m.stallingMove !== true && m.volatileStatus !== "substitute"),
  };
}

/** What `equalParts` found for a pair, by engine: it reads the engine and the committed roster only, and takes most of the time a pool takes. */
const EQUAL = new WeakMap<object, Map<string, EqualParts | undefined>>();

export function targetedPool(engine: Engine, list: TargetedList, pool: GenerationTeamPool): TargetedPool {
  const dex = dexOf(engine);
  const roster: Roster[] = buildable(dex, loadRoster(engine));
  const members = pool.teams.map((team) => (team as PokemonSet[]).map((set) => memberOf(dex, set)));
  const all = members.flat();
  const memo = new Map<string, Member[]>();
  const having = (key: string, test: (m: Member) => boolean): Member[] => {
    let found = memo.get(key);
    if (found === undefined) memo.set(key, (found = all.filter(test)));
    return found;
  };
  const withMove = (move: string): Member[] => having(`move:${move}`, (m) => m.moves.includes(move));
  const withAbility = (ability: string): Member[] => having(`ability:${ability}`, (m) => m.ability === ability);
  const holding = (reactor: Reactor): Member[] => ("ability" in reactor ? withAbility(reactor.ability) : having(`item:${reactor.item}`, (m) => m.item === reactor.item));
  const known = new Map<string, boolean>();
  const possible: TargetedPool["possible"] = [];
  const impossible: string[] = [];
  const not_shown = Object.keys(list.equal_handlers.apart);
  const entries = entriesOf(dex, loadRoster(engine), loadItems(engine));
  const found = EQUAL.get(engine.sim) ?? new Map<string, EqualParts | undefined>();
  EQUAL.set(engine.sim, found);
  for (const combination of combinations(list)) {
    if (combination.equal !== undefined) {
      const key = JSON.stringify(combination.equal);
      const equal = found.has(key) ? found.get(key) : equalParts(dex, entries, combination.equal);
      found.set(key, equal);
      if (equal === undefined) impossible.push(combinationName(combination));
      else possible.push({ combination, equal });
      continue;
    }
    if (combination.source !== undefined) {
      const source = sourceParts(dex, list.changed_sources, roster, combination.source);
      if (source === undefined) impossible.push(combinationName(combination));
      else possible.push({ combination, source });
      continue;
    }
    const { mover, reactor, barrier, held, beside } = combination;
    const parts: Parts = {
      mover:
        mover.swap !== undefined
          ? withMove(mover.swap).filter((m) => m.moves.includes(mover.move as string))
          : mover.move === undefined
            ? withAbility(mover.ability as string)
            : mover.ability === undefined
              ? withMove(mover.move)
              : withAbility(mover.ability).filter((m) => m.moves.includes(mover.move as string)),
      reactor: reactor === undefined ? all : holding(reactor),
    };
    if (held !== undefined) parts.reactor = parts.reactor.filter((m) => m.item === held);
    if (beside !== undefined) parts.beside = holding(beside);
    if (mover.swap !== undefined) parts.ally = withAbility(mover.ability as string);
    if (barrier !== undefined) {
      // A substitute is its maker's own; a condition of a side can be put up by the partner.
      if (dex.moves.get(barrier).sideCondition === undefined) parts.reactor = parts.reactor.filter((m) => m.moves.includes(barrier));
      else parts.setter = withMove(barrier);
    }
    // Of the sets that fit, the ones the interaction can really be played with: not immune to the move, and with something to do while they wait.
    const move = mover.move === undefined ? undefined : dex.moves.get(mover.move);
    let immune: string | undefined;
    if (move !== undefined) {
      // Only the ability the move is made with matters of a user (the combination's own, or the user's), and only the types and the ability of a target.
      const madeWith = (m: Member): string => mover.ability ?? m.ability;
      const kinds = new Map(parts.reactor.map((t) => [t.meets, t]));
      const strikes = (ability: string, meets: string): boolean => {
        const key = `${move.id},${ability},${meets}`;
        let can = known.get(key);
        if (can === undefined) known.set(key, (can = canStrike(dex, moveOf(dex, move, ability), kinds.get(meets) as Member)));
        return can;
      };
      const users = [...new Set(parts.mover.map(madeWith))].map((ability) => ({ ability, struck: new Set([...kinds.keys()].filter((meets) => strikes(ability, meets))) }));
      // The targets that every user strikes; without one, the targets of the user that strikes most, and the users that strike them all.
      const all = [...kinds.keys()].filter((meets) => users.every((u) => u.struck.has(meets)));
      const targets = all.length > 0 ? new Set(all) : (users.reduce((a, b) => (b.struck.size > a.struck.size ? b : a), { ability: "", struck: new Set<string>() }).struck);
      if (targets.size === 0) immune = `no user of ${move.id} in the pool can strike a target the pool has for it: type or ability keeps the move off, unless a move played before it changes that`;
      else {
        const able = new Set(users.filter((u) => [...targets].every((meets) => u.struck.has(meets))).map((u) => u.ability));
        parts.reactor = parts.reactor.filter((t) => targets.has(t.meets));
        parts.mover = parts.mover.filter((m) => able.has(madeWith(m)));
      }
    }
    if (reactor !== undefined && "ability" in reactor && list.eat_abilities.includes(reactor.ability)) parts.reactor = prefer(parts.reactor, (m) => list.berries.includes(m.item));
    parts.reactor = prefer(parts.reactor, (m) => m.waits);
    if (parts.ally !== undefined) parts.ally = prefer(parts.ally, (m) => m.guards);
    if (Object.values(parts).some((list) => (list as Member[]).length === 0)) impossible.push(combinationName(combination));
    else possible.push({ combination, parts, ...(immune === undefined ? {} : { immune }) });
  }
  return { possible, impossible, not_shown, members, partners: having("partner", (m) => m.guards && m.waits), dex, list };
}

/** A stream of draws from one seed. */
const drawer = (seed: number): ((n: number) => number) => {
  let state = seed;
  return (n) => {
    const { value, state: next } = randomBelow(n, state);
    state = next;
    return value;
  };
};

const fits = (team: readonly Member[], m: Member): boolean => team.every((t) => t.num !== m.num && (t.item !== m.item || m.item === ""));

/** The draws a team is tried with before the battle is given up: a combination of the pool that never makes a valid team is a fault of the draw. */
const TRIES = 200;

/** A whole team led by these sets, filled up from teams of the pool; undefined when it is not valid by the engine's own rules. */
function filled(engine: Engine, pool: TargetedPool, led: readonly Member[], draw: (n: number) => number): Member[] | undefined {
  const team: Member[] = [];
  for (const m of led) {
    if (!fits(team, m)) return undefined;
    team.push(m);
  }
  for (let more = 0; team.length < 6 && more < TRIES; more++) {
    for (const m of pool.members[draw(pool.members.length)] as Member[]) if (team.length < 6 && fits(team, m)) team.push(m);
  }
  return team.length === 6 && engine.sim.TeamValidator.get(ACTIVE_FORMAT).validateTeam(team.map((m) => structuredClone(m.set))) === null ? team : undefined;
}

/** A whole team led by one of the wanted sets for each place. */
function teamOf(engine: Engine, pool: TargetedPool, first: readonly Member[], second: readonly Member[], draw: (n: number) => number): { team: Member[]; side: Side } {
  for (let k = 0; k < TRIES; k++) {
    const a = first[draw(first.length)] as Member;
    const b = second[draw(second.length)] as Member;
    const team = filled(engine, pool, [a, b], draw);
    if (team !== undefined) return { team, side: { first: a, second: b } };
  }
  throw new Error("no valid team holds the sets of a combination");
}

interface ActiveMove {
  id: string;
}
interface BattleRequest {
  teamPreview?: boolean;
  forceSwitch?: boolean[];
  active?: ({ moves: ActiveMove[] } | null)[];
  side: { pokemon: { moves: string[] }[] };
}

/** One of four turns is played at random, so that the battles are not all the same. */
const FREE = 4;

/**
 * The player of one side. It leads with the wanted sets, puts up what must be up, then uses the mover's move on the reactor (which leads
 * opposite) again and again; the reactor's side stays in and does not protect itself. Among equally good choices it draws.
 */
function targetedActor(dex: RawDex, combination: Combination, side: Side, moving: boolean, seed: number): Actor {
  const draw = drawer(seed);
  const { mover, barrier } = combination;
  const setup = mover.swap !== undefined ? 2 : barrier !== undefined ? 1 : 0;
  let turn = 0;
  const idle = (member: Member | undefined, move: string): number => {
    const m = dex.moves.get(move);
    // Who waits must not knock anybody out. The reactor, and for a spread move its partner too, must be hit: no protection and no substitute.
    const struck = !moving && (member === side.first || combination.hits === "many" || combination.beside !== undefined);
    if (m.category !== "Status") return 1;
    if (m.stallingMove === true || m.volatileStatus === "substitute") return struck ? 0 : 4;
    return 3;
  };
  const wish = (member: Member | undefined, slot: number, move: string, action: string): number => {
    const target = action.split(" ")[2];
    const ally = target === (slot === 0 ? "-2" : "-1");
    if (moving && member === side.first) {
      if (mover.swap !== undefined && turn === 2) return move === mover.swap && ally ? 9 : 0;
      if (turn > setup) {
        const m = dex.moves.get(move);
        const wanted = mover.move === undefined ? m.category !== "Status" && m.target === "normal" : move === mover.move;
        return wanted ? (target === "1" ? 9 : target === undefined ? 8 : 0) : 0;
      }
    }
    if (!moving && barrier !== undefined && turn % 4 === 1 && move === barrier) return 9;
    return ally ? 0 : idle(member, move);
  };
  const score = (request: BattleRequest, choice: string): number => {
    let sum = 0;
    choice.split(", ").forEach((action, slot) => {
      if (!action.startsWith("move ")) return;
      const own = [...(request.side.pokemon[slot]?.moves ?? [])].sort().join();
      const member = [side.first, side.second].find((m) => [...m.moves].sort().join() === own);
      const move = request.active?.[slot]?.moves[Number(action.split(" ")[1]) - 1]?.id;
      if (move === undefined) return;
      // Staying in counts for the wanted sets; a Mega forme's ability counts from the first turn.
      sum += (member === undefined ? 1 : 10) + wish(member, slot, move, action) + (action.endsWith(" mega") ? (member?.mega === true ? 20 : -20) : 0);
    });
    return sum;
  };
  return (request) => {
    const legal = request.legal as { choices: readonly string[]; pending: readonly string[] };
    const all = legal.choices.length > 0 ? legal.choices : legal.pending;
    const pick = (of: readonly string[]): string => of[draw(of.length)] as string;
    const body = request.request as unknown as BattleRequest;
    if (body.teamPreview === true) return pick(all.filter((c) => c.startsWith("team 12")));
    if (body.active === undefined) return pick(all);
    turn += 1;
    if (turn > setup + 1 && draw(FREE) === 0) return pick(all);
    const scored = all.map((choice) => ({ choice, points: score(body, choice) }));
    const best = Math.max(...scored.map((s) => s.points));
    return pick(scored.filter((s) => s.points === best).map((s) => s.choice));
  };
}

/**
 * The battle for two equal handlers. All four leads are drawn together, for they must have one Speed. The holders change places from one
 * battle of the pair to the next: on two sides, beside each other, one Pokemon that is both; after these three the sides change.
 */
function equalSpec(engine: Engine, pool: TargetedPool, drawn: { combination: Combination; equal: EqualParts }, pair: EqualPair, index: number, seed: string, maxTurns: number): { spec: TraceSpec; combination: Combination; seat: Seat } {
  const streams = leagueGameStreams(`${seed}/${TARGETED_FORMAT}`, 1, index);
  const [draw, place] = [drawer(streams.team_draws.p1), drawer(streams.team_draws.p2)];
  const nth = Math.floor(index / pool.possible.length);
  const seat: Seat = Math.floor(nth / STANDINGS.length) % 2 === 0 ? "p1" : "p2";
  const other: Seat = seat === "p1" ? "p2" : "p1";
  const focus = { side: place(2) === 0 ? ("p1" as const) : ("p2" as const), slot: place(2) };
  const free = (of: Seat, first?: Parameters<typeof equalActor>[4]): Actor => equalActor(pair, of, focus, drawer((streams.baseline_seed ^ (of === "p1" ? 0 : 0x9e3779b9)) >>> 0), first);
  const specOf = (teams: Record<Seat, Member[]>, actors: Record<Seat, Actor>): { spec: TraceSpec; combination: Combination; seat: Seat } => {
    const sets = (team: Member[]): PokemonSet[] => team.map((m) => structuredClone(m.set));
    return { spec: { battle_id: `targeted/${index}`, format_id: ACTIVE_FORMAT, seed: streams.seed, teams: { p1: sets(teams.p1), p2: sets(teams.p2) }, actors, max_turns: Math.min(maxTurns, EQUAL_TURNS) }, combination: drawn.combination, seat };
  };
  const { recipe } = pair;
  if (recipe !== undefined) {
    const teams = (["p1", "p2"] as const).map((of) => {
      const four = recipeSets(pool.dex, recipe[of]).map((set) => memberOf(pool.dex, set));
      for (let k = 0; k < TRIES; k++) {
        const team = filled(engine, pool, four, draw);
        if (team !== undefined) return team;
      }
      throw new Error(`no valid team holds the sets of a recipe: ${combinationName(drawn.combination)}`);
    });
    return specOf({ p1: teams[0] as Member[], p2: teams[1] as Member[] }, { p1: recipeActor(recipe, "p1", free("p1")), p2: recipeActor(recipe, "p2", free("p2")) });
  }
  for (let k = 0; k < TRIES; k++) {
    if (pair.fallen !== "foe" && pair.fallen !== "recoil") break;
    const plan = fallenPlan(pool.dex, drawn.equal, pair, draw);
    if (plan === undefined) continue;
    const { user, ally, foe, partner } = plan.leads;
    const [mine, theirs] = [[user, ally], [foe, partner]].map((two) => filled(engine, pool, two.map((set) => memberOf(pool.dex, set)), draw));
    if (mine === undefined || theirs === undefined) continue;
    return specOf({ [seat]: mine, [other]: theirs } as Record<Seat, Member[]>, { [seat]: fallenActor(plan, "mine", free(seat)), [other]: fallenActor(plan, "theirs", free(other)) } as Record<Seat, Actor>);
  }
  for (let k = 0; k < TRIES; k++) {
    const leads = equalLeads(pool.dex, drawn.equal, pair, standing(nth + Math.floor(k / STANDING_TRIES)), draw);
    if (leads === undefined) continue;
    const [mine, theirs] = [leads.mine, leads.theirs].map(([a, b]) => filled(engine, pool, [memberOf(pool.dex, a), memberOf(pool.dex, b)], draw));
    if (mine === undefined || theirs === undefined) continue;
    const { first } = leads;
    const actor = (of: Seat, side: "mine" | "theirs"): Actor => free(of, first?.by === side ? { move: first.move, slot: first.slot, target: `${first.at === side ? "-" : ""}${first.at_slot + 1}` } : undefined);
    return specOf({ [seat]: mine, [other]: theirs } as Record<Seat, Member[]>, { [seat]: actor(seat, "mine"), [other]: actor(other, "theirs") } as Record<Seat, Actor>);
  }
  throw new Error("no valid team holds the sets of a combination");
}

/** The draws after which the holders stand another way: some two cannot stand beside each other. */
const STANDING_TRIES = 60;
const standing = (nth: number): Standing => STANDINGS[nth % STANDINGS.length] as Standing;

/** Later turns seldom hold the leads any more, on whose Speed these battles are built. */
const EQUAL_TURNS = 14;

/** The built sets a place is drawn from. */
const BUILT = 40;

/** Battle `index` of the targeted corpus: its combination and the spec to record it with. A function of the fork's seed, the list, the pool and the index alone. */
export function targetedSpec(engine: Engine, seed: string, pool: TargetedPool, index: number, maxTurns: number): { spec: TraceSpec; combination: Combination; seat: Seat } {
  const drawn = pool.possible[index % pool.possible.length] as TargetedPool["possible"][number];
  const { combination } = drawn;
  if ("equal" in drawn) return equalSpec(engine, pool, drawn, combination.equal as EqualPair, index, seed, maxTurns);
  const streams = leagueGameStreams(`${seed}/${TARGETED_FORMAT}`, 1, index);
  const [mine, theirs] = [drawer(streams.team_draws.p1), drawer(streams.team_draws.p2)];
  // A built set the validator refuses is one of several to draw from, so a team is still found.
  const built = (source: SourceParts, role: Parameters<typeof sourceSet>[2], draw: (n: number) => number): Member[] => Array.from({ length: BUILT }, () => memberOf(pool.dex, sourceSet(pool.dex, source, role, draw)));
  const moving = "source" in drawn ? teamOf(engine, pool, built(drawn.source, "user", mine), built(drawn.source, "ally", mine), mine) : teamOf(engine, pool, drawn.parts.mover, drawn.parts.ally ?? pool.partners, mine);
  const reacting = "source" in drawn ? teamOf(engine, pool, built(drawn.source, "swapper", theirs), built(drawn.source, "partner", theirs), theirs) : teamOf(engine, pool, drawn.parts.reactor, drawn.parts.setter ?? drawn.parts.beside ?? pool.partners, theirs);
  const seat: Seat = Math.floor(index / pool.possible.length) % 2 === 0 ? "p1" : "p2";
  const other: Seat = seat === "p1" ? "p2" : "p1";
  const by = <T>(mine: T, theirs: T): Record<Seat, T> => (seat === "p1" ? { p1: mine, p2: theirs } : { p1: theirs, p2: mine });
  const actor = (side: Side, move: boolean, of: Seat): Actor => {
    const own = (streams.baseline_seed ^ (of === "p1" ? 0 : 0x9e3779b9)) >>> 0;
    return combination.source === undefined ? targetedActor(pool.dex, combination, side, move, own) : sourceActor(pool.dex, pool.list.changed_sources, combination.source, move, [side.first.set.name, side.second.set.name], drawer(own));
  };
  return {
    combination,
    seat,
    spec: {
      battle_id: `targeted/${index}`,
      format_id: ACTIVE_FORMAT,
      seed: streams.seed,
      teams: by(moving.team.map((m) => structuredClone(m.set)), reacting.team.map((m) => structuredClone(m.set))),
      actors: by(actor(moving.side, true, seat), actor(reacting.side, false, other)),
      max_turns: maxTurns,
    },
  };
}

/** Whether a battle reached its combination, and whether the reactor (or what answers it) showed itself between two hits of the move. */
export interface Reached {
  reached: boolean;
  fired: boolean;
}

/** Which of a battle's wanted sets need their Mega Evolution for the ability the combination names. */
export interface MegaNeeds {
  mover: boolean;
  ally: boolean;
  reactor: boolean;
  beside: boolean;
}

const toId = (text: string): string => text.toLowerCase().replace(/[^a-z0-9]/g, "");
/** Whether a field of a public line is this ability or item. A Pokemon's own name (its ident, or an `[of]`) never counts. */
const names = (field: string, id: string): boolean => toId(field.replace(/^\[from\] ?/, "").replace(/^(ability|item): ?/, "")) === id;

/**
 * Read from the public lines. Reached: the mover's move struck the reactor's holder twice in one use (a spread move: the holder and
 * another), with every Mega Evolution done that the abilities need and the barrier up. Fired: between the first and the last strike of that
 * use a line says that the reactor, or what answers its weather or terrain, acted; a combination without a reactor has nothing that could.
 */
export function readReached(trace: BattleTrace, combination: Combination, seat: Seat, mega: MegaNeeds): Reached {
  const other: Seat = seat === "p1" ? "p2" : "p1";
  const leads = new Map<string, string>();
  const evolved = new Set<string>();
  const up = new Set<string>();
  const { mover, reactor, barrier, held, beside } = combination;
  const shows = beside ?? (held === undefined ? reactor : { item: held });
  const named = shows === undefined ? undefined : "ability" in shows ? shows.ability : shows.item;
  const out: Reached = { reached: false, fired: false };
  let use: { strikes: string[]; between: boolean; named: boolean } | undefined;
  let swapped = false;
  const name = (ident: string): string => ident.slice(ident.indexOf(": ") + 2);
  for (const line of trace.steps.flatMap((s) => s.channels.p1)) {
    const [, kind = "", ident = "", what = "", ...rest] = line.split("|");
    if (kind === "switch" && !leads.has(ident.slice(0, 3))) leads.set(ident.slice(0, 3), ident);
    const holder = leads.get(`${other}a`);
    const user = leads.get(`${seat}a`);
    if (kind === "-mega") evolved.add(name(ident) + ident.slice(0, 2));
    const isUp = (m: string | undefined): boolean => m !== undefined && evolved.has(name(m) + m.slice(0, 2));
    if (barrier !== undefined && toId(what.replace(/^move: /, "")) === barrier && ident.startsWith(other)) {
      if (kind === "-start" || kind === "-sidestart") up.add(barrier);
      if (kind === "-end" || kind === "-sideend") up.delete(barrier);
    }
    if (kind === "move") {
      const move = toId(what);
      if (user !== undefined && ident === user && move === mover.swap) swapped = true;
      const right = user !== undefined && ident === user && (mover.move === undefined || move === mover.move) && (mover.swap === undefined || swapped);
      const ready = (!mega.mover || isUp(user)) && (!mega.ally || isUp(leads.get(`${seat}b`))) && (!mega.reactor || isUp(holder)) && (!mega.beside || isUp(leads.get(`${other}b`))) && (barrier === undefined || up.has(barrier));
      use = right && ready ? { strikes: [], between: false, named: false } : undefined;
      continue;
    }
    if (use === undefined) continue;
    const strike = (kind === "-damage" && !rest.some((r) => r.startsWith("[from]"))) || (kind === "-activate" && what === "move: Substitute" && rest[0] === "[damage]") || (kind === "-end" && what === "Substitute");
    if (strike) {
      use.strikes.push(ident);
      const own = use.strikes.filter((s) => s === holder).length;
      // A move whose two hits fall on two Pokemon still shows the ally what the first one started.
      if (combination.hits === "one" ? own >= 2 || (beside !== undefined && own >= 1 && use.strikes.length >= 2) : own >= 1 && new Set(use.strikes).size >= 2) {
        out.reached = true;
        if (use.between) out.fired = true;
      }
      if (use.named) use.between = true;
    } else if (named !== undefined && use.strikes.length > 0 && [what, ...rest].some((field) => names(field, named))) {
      use.named = true;
      use.between = true;
    }
  }
  return out;
}

/** What a battle of the corpus reached, by the reader of its kind; the way of a changed source has no reactor that could act between two hits. */
export function reachedOf(engine: Engine, pool: TargetedPool, spec: TraceSpec, trace: BattleTrace, combination: Combination, seat: Seat): Reached {
  if (combination.equal !== undefined) return { reached: readEqualPair(engine, trace, combination.equal), fired: false };
  if (combination.source === undefined) return readReached(trace, combination, seat, megaNeeds(pool, spec, combination, seat));
  return { reached: readSourceReached(pool.dex, pool.list.changed_sources, trace, combination.source, seat), fired: false };
}

/** The battles that must reach a combination before it counts as covered; it is played no further then. */
export const MIN_REACHED = 5;

/** Why a combination may be reached fewer than `MIN_REACHED` times, found by looking at its battles: a reviewed file, hashed into the corpus's identity in a ledger. */
export const TARGETED_REASONS_FILE = join(import.meta.dirname, "../../../config/differential/targeted-reasons.v2.json");

/** The reviewed reasons by combination name; one for a combination the list does not have, or without a text, is an error. */
export function loadTargetedReasons(list: TargetedList, file: string = TARGETED_REASONS_FILE): { reasons: Record<string, string>; sha256: string } {
  const read = JSON.parse(readFileSync(file, "utf8")) as { schema_version: 1; reasons: Record<string, string> };
  const known = new Set(combinations(list).map(combinationName));
  for (const [name, reason] of Object.entries(read.reasons)) {
    if (!known.has(name)) throw new Error(`the targeted reasons name a combination the list does not have: ${name}`);
    if (typeof reason !== "string" || reason.trim() === "") throw new Error(`the targeted reasons give no reason for ${name}`);
  }
  return { reasons: read.reasons, sha256: sha256Jcs(read as unknown as Json) };
}

/** Refuses a set of targeted battles that is too small to back a ledger: too few battles for every combination. One reached too rarely is in the ledger with its count, and with its reason if it has one. */
export function assertTargetedEnough(coverage: TargetedCoverage, battles: number): void {
  const least = coverage.combinations * coverage.min_reached;
  if (battles < least) throw new Error(`${battles} targeted battles cannot reach ${coverage.combinations} combinations ${coverage.min_reached} times: at least ${least} are needed`);
}

/** One battle of a combination, as the count reads it: an unplayable one has no `targeted`, reached nothing and still takes its place. */
export interface Tried {
  index: number;
  targeted?: Reached;
}

/** The most battles each combination gets: no limit but the corpus's own, and no more than the wanted ones where every target is immune, which no draw of teams can change. */
export const triesOf = (pool: TargetedPool & { need?: number[] }): number[] => pool.need !== undefined ? Object.assign(pool.need.map(() => 40), { need: pool.need }) : pool.possible.map((p) => (p.immune === undefined ? Infinity : MIN_REACHED));

/** The next battle of combination `at` of the ones `tries` lists, after the ones played (in their order), in a corpus that ends at `battles`: none when it is reached often enough or has no battle left. */
export function nextTry(tries: readonly number[], at: number, played: readonly Tried[], battles: number): number | undefined {
  const need = (tries as readonly number[] & { need?: readonly number[] }).need?.[at] ?? MIN_REACHED;
  if (played.filter((b) => b.targeted?.reached === true).length >= need || played.length >= (tries[at] as number)) return undefined;
  const index = at + played.length * tries.length;
  return index < battles ? index : undefined;
}

/** What a run of targeted battles covered: a row per combination (name, battles played for it, reached, and fired, null without a reactor), and the names that fell short. */
export interface TargetedCoverage {
  combinations: number;
  covered: number;
  min_reached: number;
  /** The combinations reached too rarely, each with the reviewed reason if there is one. */
  short: { name: string; reached: number; reason?: string }[];
  /** Combinations no two teams of the pool's sets can form. */
  impossible: string[];
  /** The pairs of handlers no battle showed together (`EqualPairs.apart`); that is no proof that they cannot meet. */
  not_shown: string[];
  rows: [string, number, number, number | null][];
}

/** Holds the battles to the corpus: every combination was played in order, exactly until it was reached often enough or its battles ran out. A missing shard file shows here. */
export function targetedCoverage(pool: TargetedPool, tried: readonly Tried[], battles: number, reasons: Readonly<Record<string, string>> = {}): TargetedCoverage {
  const tries = triesOf(pool);
  const n = tries.length;
  const per = pool.possible.map((): Tried[] => []);
  for (const b of [...tried].sort((x, y) => x.index - y.index)) {
    const at = b.index % n;
    if (nextTry(tries, at, per[at] as Tried[], battles) !== b.index) throw new Error(`targeted battle ${b.index} is not the next one of its combination`);
    (per[at] as Tried[]).push(b);
  }
  const missing = per.flatMap((of, at) => nextTry(tries, at, of, battles) ?? []);
  if (missing.length > 0) throw new Error(`the targeted shards lack battles: ${missing.length} of ${n} combinations are not played to their end (first: battle ${missing[0]})`);
  const rows = per.map((of, at): TargetedCoverage["rows"][number] => {
    const { combination } = pool.possible[at] as TargetedPool["possible"][number];
    const of_kind = (kind: keyof Reached): number => of.filter((b) => b.targeted?.[kind] === true).length;
    return [combinationName(combination), of.length, of_kind("reached"), combination.reactor === undefined ? null : of_kind("fired")];
  });
  const short = rows.flatMap(([name, , reached], at) => {
    const reason = pool.possible[at]?.immune ?? reasons[name];
    return reached >= MIN_REACHED ? [] : [{ name, reached, ...(reason === undefined ? {} : { reason }) }];
  });
  return { combinations: n, covered: n - short.length, min_reached: MIN_REACHED, short, impossible: pool.impossible, not_shown: pool.not_shown, rows };
}

/** Whether each wanted set of a combination needs its Mega Evolution for the ability the combination names. */
export function megaNeeds(pool: TargetedPool, spec: TraceSpec, combination: Combination, seat: Seat): MegaNeeds {
  const other: Seat = seat === "p1" ? "p2" : "p1";
  const stone = (set: PokemonSet | undefined): boolean => set !== undefined && pool.dex.items.get(set.item).megaStone?.[pool.dex.species.get(set.species).name] !== undefined;
  const { mover, reactor, beside } = combination;
  return {
    mover: mover.ability !== undefined && mover.swap === undefined && stone(spec.teams[seat][0]),
    ally: mover.swap !== undefined && stone(spec.teams[seat][1]),
    reactor: reactor !== undefined && "ability" in reactor && stone(spec.teams[other][0]),
    beside: beside !== undefined && "ability" in beside && stone(spec.teams[other][1]),
  };
}
