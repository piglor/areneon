// The targeted battles of the native campaign: each is built to reach one combination of a move that hits more than once and something a
// hit can change (`config/differential/targeted-interactions.v1.json`). Battle `i` takes combination `i mod N`. Both teams are put together
// from whole sets of the campaign's own pool, so no set is edited and the engine's validator judges every team. Both players are scripted by
// an actor that knows both teams and what the battle is for: it exists for this comparison of two engines and is no opponent, no baseline and
// no training partner (`differential-targeted.test.ts` scans the sources for its name).
import type { BattleTrace, Seat } from "@areneon/differential/battle";
import { type Actor, ACTIVE_FORMAT, type Engine, type GenerationTeamPool, leagueGameStreams, type PokemonSet, randomBelow, type TraceSpec } from "@areneon/showdown-bridge";
import type { TargetedList } from "./differential-targeted-list.ts";

/** Bump when the draw or the actor changes: another version's battles are of another corpus. */
export const TARGETED_FORMAT = "targeted-battles/1";

export type Reactor = { ability: string } | { item: string };
/**
 * One interaction. The mover is a move, an ability that gives any move its second hit, or both; `swap` is the move by which the mover gets
 * that ability from its ally. `barrier` is a move the reactor's side plays first.
 */
export interface Combination {
  mover: { move?: string; ability?: string; swap?: string };
  hits: "one" | "many";
  reactor?: Reactor;
  barrier?: string;
}

export const combinationName = (c: Combination): string =>
  [[c.mover.move, c.mover.ability, c.mover.swap].filter((x) => x !== undefined).join("+"), c.reactor === undefined ? undefined : "ability" in c.reactor ? `ability:${c.reactor.ability}` : `item:${c.reactor.item}`, c.barrier].filter((x) => x !== undefined).join(" > ");

/** Every combination of the list, in a fixed order. */
export function combinations(list: TargetedList): Combination[] {
  const out: Combination[] = [];
  const reactors: Reactor[] = [...list.reactors.abilities.map((ability) => ({ ability })), ...list.reactors.items.map((item) => ({ item }))];
  const field = list.field_changers.map((ability) => ({ ability }));
  const changers = list.ability_changers.map((ability) => ({ ability }));
  for (const ability of list.second_hit_abilities) {
    for (const reactor of reactors) out.push({ mover: { ability }, hits: "one", reactor });
    for (const barrier of list.barriers) out.push({ mover: { ability }, hits: "one", barrier });
    for (const move of list.own_code) {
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
  for (const move of list.spread) for (const reactor of reactors) out.push({ mover: { move }, hits: "many", reactor });
  return out;
}

interface RawDex {
  mod(name: string): RawDex;
  formats: { get(id: string): { mod: string } };
  getImmunity(type: string, target: { types: string[] }): boolean;
  species: { get(name: string): { num: number; name: string; types: string[]; abilities: Record<string, string> } };
  items: { get(name: string): { id: string; megaStone?: Record<string, string> } };
  abilities: { get(name: string): { id: string } };
  moves: { get(name: string): { id: string; type: string; category: string; target: string; stallingMove?: boolean; sideCondition?: string; volatileStatus?: string } };
}

const dexOf = (engine: Engine): RawDex => {
  const root = (engine.sim as unknown as { Dex: RawDex }).Dex;
  return root.mod(root.formats.get(ACTIVE_FORMAT).mod);
};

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
}

/** What the campaign's targeted battles are drawn from: the combinations the pool can form, and by name the ones it cannot. */
export interface TargetedPool {
  possible: { combination: Combination; parts: Parts }[];
  impossible: string[];
  members: Member[][];
  /** The sets that take a second place no combination asks for: they can wait beside the battle's own two. */
  partners: Member[];
  dex: RawDex;
}

const prefer = (list: Member[], test: (m: Member) => boolean): Member[] => {
  const some = list.filter(test);
  return some.length === 0 ? list : some;
};

export function targetedPool(engine: Engine, list: TargetedList, pool: GenerationTeamPool): TargetedPool {
  const dex = dexOf(engine);
  const members = pool.teams.map((team) =>
    (team as PokemonSet[]).map((set): Member => {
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
        guards: moves.some((m) => m.stallingMove === true),
        waits: moves.some((m) => m.category === "Status" && m.stallingMove !== true && m.volatileStatus !== "substitute"),
      };
    }),
  );
  const all = members.flat();
  const memo = new Map<string, Member[]>();
  const having = (key: string, test: (m: Member) => boolean): Member[] => {
    let found = memo.get(key);
    if (found === undefined) memo.set(key, (found = all.filter(test)));
    return found;
  };
  const withMove = (move: string): Member[] => having(`move:${move}`, (m) => m.moves.includes(move));
  const withAbility = (ability: string): Member[] => having(`ability:${ability}`, (m) => m.ability === ability);
  const possible: TargetedPool["possible"] = [];
  const impossible: string[] = [];
  for (const combination of combinations(list)) {
    const { mover, reactor, barrier } = combination;
    const parts: Parts = {
      mover:
        mover.swap !== undefined
          ? withMove(mover.swap).filter((m) => m.moves.includes(mover.move as string))
          : mover.move === undefined
            ? withAbility(mover.ability as string)
            : mover.ability === undefined
              ? withMove(mover.move)
              : withAbility(mover.ability).filter((m) => m.moves.includes(mover.move as string)),
      reactor: reactor === undefined ? all : "ability" in reactor ? withAbility(reactor.ability) : having(`item:${reactor.item}`, (m) => m.item === reactor.item),
    };
    if (mover.swap !== undefined) parts.ally = withAbility(mover.ability as string);
    if (barrier !== undefined) {
      // A substitute is its maker's own; a condition of a side can be put up by the partner.
      if (dex.moves.get(barrier).sideCondition === undefined) parts.reactor = parts.reactor.filter((m) => m.moves.includes(barrier));
      else parts.setter = withMove(barrier);
    }
    // Of the sets that fit, the ones the interaction can really be played with: not immune to the move, and with something to do while they wait.
    const move = mover.move === undefined ? undefined : dex.moves.get(mover.move);
    if (move !== undefined) parts.reactor = prefer(parts.reactor, (m) => dex.getImmunity(move.type, { types: m.types }));
    parts.reactor = prefer(parts.reactor, (m) => m.waits);
    if (parts.ally !== undefined) parts.ally = prefer(parts.ally, (m) => m.guards);
    if (Object.values(parts).some((list) => (list as Member[]).length === 0)) impossible.push(combinationName(combination));
    else possible.push({ combination, parts });
  }
  return { possible, impossible, members, partners: having("partner", (m) => m.guards && m.waits), dex };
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

/** A whole team led by the wanted sets, filled up from teams of the pool, valid by the engine's own rules. */
function teamOf(engine: Engine, pool: TargetedPool, first: readonly Member[], second: readonly Member[], draw: (n: number) => number): { team: Member[]; side: Side } {
  const validator = engine.sim.TeamValidator.get(ACTIVE_FORMAT);
  for (let k = 0; k < TRIES; k++) {
    const a = first[draw(first.length)] as Member;
    const b = second[draw(second.length)] as Member;
    if (!fits([a], b)) continue;
    const team = [a, b];
    for (let more = 0; team.length < 6 && more < TRIES; more++) {
      for (const m of pool.members[draw(pool.members.length)] as Member[]) if (team.length < 6 && fits(team, m)) team.push(m);
    }
    if (team.length === 6 && validator.validateTeam(team.map((m) => structuredClone(m.set))) === null) return { team, side: { first: a, second: b } };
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
    const struck = !moving && (member === side.first || combination.hits === "many");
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

/** Battle `index` of the targeted corpus: its combination and the spec to record it with. A function of the fork's seed, the list, the pool and the index alone. */
export function targetedSpec(engine: Engine, seed: string, pool: TargetedPool, index: number, maxTurns: number): { spec: TraceSpec; combination: Combination; seat: Seat } {
  const { combination, parts } = pool.possible[index % pool.possible.length] as TargetedPool["possible"][number];
  const streams = leagueGameStreams(`${seed}/${TARGETED_FORMAT}`, 1, index);
  const moving = teamOf(engine, pool, parts.mover, parts.ally ?? pool.partners, drawer(streams.team_draws.p1));
  const reacting = teamOf(engine, pool, parts.reactor, parts.setter ?? pool.partners, drawer(streams.team_draws.p2));
  const seat: Seat = Math.floor(index / pool.possible.length) % 2 === 0 ? "p1" : "p2";
  const other: Seat = seat === "p1" ? "p2" : "p1";
  const by = <T>(mine: T, theirs: T): Record<Seat, T> => (seat === "p1" ? { p1: mine, p2: theirs } : { p1: theirs, p2: mine });
  const actor = (side: Side, move: boolean, of: Seat): Actor => targetedActor(pool.dex, combination, side, move, (streams.baseline_seed ^ (of === "p1" ? 0 : 0x9e3779b9)) >>> 0);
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

/** Whether a battle reached its combination, and whether the reactor showed itself between two hits of the move. */
export interface Reached {
  reached: boolean;
  fired: boolean;
}

const toId = (text: string): string => text.toLowerCase().replace(/[^a-z0-9]/g, "");

/**
 * Read from the public lines. Reached: the mover's move struck the reactor's holder twice in one use (a spread move: the holder and
 * another), with every Mega Evolution done that the abilities need and the barrier up. Fired: between the first and the last strike of that
 * use there is a line that names the reactor.
 */
export function readReached(trace: BattleTrace, combination: Combination, seat: Seat, mega: { mover: boolean; ally: boolean; reactor: boolean }): Reached {
  const other: Seat = seat === "p1" ? "p2" : "p1";
  const leads = new Map<string, string>();
  const evolved = new Set<string>();
  const up = new Set<string>();
  const { mover, reactor, barrier } = combination;
  const named = reactor === undefined ? barrier : "ability" in reactor ? reactor.ability : reactor.item;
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
      const ready = (!mega.mover || isUp(user)) && (!mega.ally || isUp(leads.get(`${seat}b`))) && (!mega.reactor || isUp(holder)) && (barrier === undefined || up.has(barrier));
      use = right && ready ? { strikes: [], between: false, named: false } : undefined;
      continue;
    }
    if (use === undefined) continue;
    const strike = (kind === "-damage" && !rest.some((r) => r.startsWith("[from]"))) || (kind === "-activate" && what === "move: Substitute" && rest[0] === "[damage]") || (kind === "-end" && what === "Substitute");
    if (strike) {
      use.strikes.push(ident);
      const own = use.strikes.filter((s) => s === holder).length;
      if (combination.hits === "one" ? own >= 2 : own >= 1 && new Set(use.strikes).size >= 2) {
        out.reached = true;
        if (use.between) out.fired = true;
      }
      if (use.named) use.between = true;
    } else if (named !== undefined && use.strikes.length > 0 && toId(line).includes(named)) {
      use.named = true;
      use.between = true;
    }
  }
  return out;
}

/** The battles that must reach a combination before it counts as covered. */
export const MIN_REACHED = 5;

/** What a run of targeted battles covered: a row per combination (name, battles drawn for it, reached, fired), and the names that fell short. */
export interface TargetedCoverage {
  combinations: number;
  covered: number;
  min_reached: number;
  short: { name: string; reached: number }[];
  /** Combinations no two teams of the pool's sets can form. */
  impossible: string[];
  rows: [string, number, number, number][];
}

export function targetedCoverage(pool: TargetedPool, battles: readonly { index: number; targeted?: Reached }[]): TargetedCoverage {
  const rows = pool.possible.map(({ combination }): [string, number, number, number] => [combinationName(combination), 0, 0, 0]);
  for (const b of battles) {
    const row = rows[b.index % rows.length] as [string, number, number, number];
    row[1] += 1;
    if (b.targeted?.reached === true) row[2] += 1;
    if (b.targeted?.fired === true) row[3] += 1;
  }
  const short = rows.filter((r) => r[2] < MIN_REACHED).map(([name, , reached]) => ({ name, reached }));
  return { combinations: rows.length, covered: rows.length - short.length, min_reached: MIN_REACHED, short, impossible: pool.impossible, rows };
}

/** Whether each wanted set of a combination needs its Mega Evolution for the ability the combination names. */
export function megaNeeds(pool: TargetedPool, spec: TraceSpec, combination: Combination, seat: Seat): { mover: boolean; ally: boolean; reactor: boolean } {
  const other: Seat = seat === "p1" ? "p2" : "p1";
  const stone = (set: PokemonSet | undefined): boolean => set !== undefined && pool.dex.items.get(set.item).megaStone?.[pool.dex.species.get(set.species).name] !== undefined;
  const { mover, reactor } = combination;
  return {
    mover: mover.ability !== undefined && mover.swap === undefined && stone(spec.teams[seat][0]),
    ally: mover.swap !== undefined && stone(spec.teams[seat][1]),
    reactor: reactor !== undefined && "ability" in reactor && stone(spec.teams[other][0]),
  };
}
