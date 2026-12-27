// The class sweep of the native probe: queries that cross moves with every item and ability on either side and with the states that wake them.
// The fresh corpus reaches a pair of effects only as often as games do; two errors of the native probe (a random effect on the user after a
// move that fails, a second hit judged before the block) were rarer than one query in 80,000. The roster, the moves, the items, the
// abilities and the conditions come from the pinned vocabulary and engine; no move, item or ability is named here.
import { type Engine, exportPaste, goldenTeamVocabulary, jcs, type Json, NO_ABILITY, type ParsedMechanicsQuery, type PokemonSet, type ProbeBackend, readMechanicsQuery, type Settled } from "@areneon/showdown-bridge";
import { answerWords, type KnownErrors } from "./native-probe-known-errors.ts";
import { nameDex, type NameDex, type Roster } from "./differential-native.ts";

export const CLASS_FAMILIES = [
  // Every damaging move with one effect.
  "user-item", "user-ability", "user-mega", "target-item", "target-ability", "target-mega",
  // The target's effects again at 1 hit point and at half.
  "target-item-low", "target-ability-low", "target-mega-low",
  // One effect in each weather, terrain, status and stage, with the moves that between them have every property a move can have.
  "user-condition", "target-condition",
  // Ability against ability.
  "ability-pair",
  // An ability in force that the set does not give: every ability received, each in every condition; every set's ability suppressed; and
  // both on a Mega Evolution.
  "user-declared", "target-declared", "suppressed", "mega-declared",
  // The turn order: one effect with each kind of move in each condition.
  "speed-order",
] as const;
export type ClassFamily = (typeof CLASS_FAMILIES)[number];

export interface ClassQuery {
  family: ClassFamily;
  /** The effect asked about: an item, an ability or a Mega Stone id (two abilities for a pair). */
  effect: string;
  query: ParsedMechanicsQuery;
}

/** A set's maximum hit points, asked of the pinned engine; null for a set the format refuses. */
export type MaxHp = (paste: string) => number | null;

/** The maximum hit points `probe` gives a set in `format`, each set asked once. */
export function maxHpOf(probe: ProbeBackend, format: string): MaxHp {
  const known = new Map<string, number | null>();
  return (set) => {
    if (!known.has(set)) {
      const settled = probe.run([readMechanicsQuery({ schema_version: 1, data_class: "synthetic", format_id: format, query: { kind: "stats", set } })])[0] as Settled;
      const result = settled.ok ? (settled.result as { kind: string; answer?: { stats: { hp: number } } }) : undefined;
      known.set(set, result?.kind === "computed" ? (result.answer?.stats.hp as number) : null);
    }
    return known.get(set) as number | null;
  };
}

interface Member {
  species: string;
  ability: string;
  item?: string;
  move: string;
  mega?: boolean;
  /** The ability in force, where the set does not give it. */
  declared?: string;
}

interface EngineMove {
  id: string;
  name: string;
  category: string;
  type: string;
  priority: number;
  basePower: number;
  flags: Record<string, unknown>;
  hasCrashDamage?: boolean;
  recoil?: unknown;
  drain?: unknown;
  secondaries?: unknown;
  target: string;
  overrideOffensiveStat?: unknown;
  ignoreDefensive?: boolean;
  multihit?: unknown;
}
interface EngineDex {
  moves: { get(id: string): EngineMove };
  items: { get(id: string): { id: string; name: string; megaStone?: Record<string, string> } };
  species: { get(id: string): { id: string; name: string; types: string[] } };
  getImmunity(source: string, target: string[]): boolean;
}

type Stages = Record<"atk" | "def" | "spa" | "spd" | "spe", number>;
interface State {
  weather?: string;
  terrain?: string;
  trick_room?: boolean;
  tailwind?: boolean;
  /** Of the Pokemon with the effect, and of the other one. */
  own?: { status?: string; boosts?: Partial<Stages> };
  other?: { status?: string; boosts?: Partial<Stages> };
}

const ZERO: Stages = { atk: 0, def: 0, spa: 0, spd: 0, spe: 0 };
const POINTS = { hp: 11, atk: 11, def: 11, spa: 11, spd: 11, spe: 11 };
const WEATHERS = ["sunnyday", "raindance", "sandstorm", "snowscape"];
const TERRAINS = ["electricterrain", "grassyterrain", "mistyterrain", "psychicterrain"];
const STATUSES = ["brn", "par", "psn", "tox", "slp", "frz"];
const UP: Partial<Stages> = { atk: 2, def: 2, spa: 2, spd: 2, spe: 1 };
const DOWN: Partial<Stages> = { atk: -1, def: -1, spa: -1, spd: -1, spe: -1 };

const paste = (engine: Engine, dex: NameDex, full: EngineDex, m: Member): string =>
  exportPaste(engine, [
    { name: "", species: dex.species.get(m.species).name, item: m.item === undefined ? "" : full.items.get(m.item).name, ability: dex.abilities.get(m.ability).name, moves: [dex.moves.get(m.move).name], nature: "Hardy", gender: "", evs: POINTS, ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 }, level: 50 } as PokemonSet,
  ]);

/** What an effect can read of a move, as words: its category, its flags and the parts of its data that a step of the engine asks for. */
const properties = (m: EngineMove): string[] => [
  m.category,
  ...Object.keys(m.flags).map((flag) => `flag ${flag}`),
  ...(["hasCrashDamage", "recoil", "drain", "secondaries", "overrideOffensiveStat", "ignoreDefensive", "multihit"] as const).filter((key) => Boolean(m[key])),
  `priority ${Math.sign(m.priority)}`,
  `target ${m.target}`,
];

/** The fewest moves, taken greedily in the order given, that have every property any of them has. */
function representatives(moves: readonly EngineMove[]): string[] {
  const left = new Set(moves.flatMap(properties));
  const chosen: string[] = [];
  while (left.size > 0) {
    const gain = (m: EngineMove): number => properties(m).filter((p) => left.has(p)).length;
    const best = moves.reduce((a, b) => (gain(b) > gain(a) ? b : a));
    chosen.push(best.id);
    for (const property of properties(best)) left.delete(property);
  }
  return chosen;
}

/**
 * The queries of `families`, in a fixed order. A set the format refuses is refused by both probes alike, so none is filtered here. An
 * ability's holder is one the move's type reaches when there is one, so that an immunity does not hide the ability.
 */
export function* classSweep(engine: Engine, format: string, maxHp: MaxHp, families: readonly ClassFamily[] = CLASS_FAMILIES): Generator<ClassQuery> {
  const dex = nameDex(engine, format);
  const full = dex as unknown as EngineDex;
  const vocabulary = goldenTeamVocabulary() as unknown as { roster: Roster[]; items: string[] };
  const roster = vocabulary.roster.filter((r) => r.required_item === undefined);
  const every = [...new Set(roster.flatMap((r) => r.moves))].sort();
  const moves = every.filter((m) => full.moves.get(m).category !== "Status");
  const items = vocabulary.items.filter((item) => full.items.get(item).megaStone === undefined);
  const stones = vocabulary.items.flatMap((item) => {
    const bases = Object.keys(full.items.get(item).megaStone ?? {}).map((name) => full.species.get(name).id);
    return roster.filter((r) => bases.includes(r.id)).map((r) => ({ item, member: r }));
  });
  const abilities = [...new Set(roster.flatMap((r) => r.abilities))].sort();
  const usersOf = new Map(every.map((move) => [move, roster.filter((r) => r.moves.includes(move))]));
  const reaches = (type: string, r: Roster): boolean => full.getImmunity(type, full.species.get(r.id).types);
  // A target the type has no effect on, when the roster has one, and one it reaches.
  const targets = (type: string): Roster[] => [roster.find((r) => !reaches(type, r)), roster.find((r) => reaches(type, r))].filter((r): r is Roster => r !== undefined);
  const holderOf = (ability: string, type: string): Roster => {
    const holders = roster.filter((r) => r.abilities.includes(ability));
    return holders.find((r) => reaches(type, r)) ?? (holders[0] as Roster);
  };
  const typeOf = (move: string): string => full.moves.get(move).type;

  const plain = (r: Roster, move = r.moves[0] as string): Member => ({ species: r.id, ability: r.abilities[0] as string, move });
  const mon = (m: Member, own: State["own"] = {}, hp: number | null = null, set = paste(engine, dex, full, m)) => ({ set, boosts: { ...ZERO, ...own.boosts }, status: own.status ?? null, hp, mega: m.mega ?? false, ...(m.declared === undefined ? {} : { ability: m.declared }) });
  const field = (s: State) => {
    const side = { aurora_veil: false, light_screen: false, reflect: false, tailwind: false };
    return { weather: s.weather ?? null, terrain: s.terrain ?? null, trick_room: s.trick_room ?? false, sides: [{ ...side, tailwind: s.tailwind ?? false }, side] };
  };
  const read = (query: object): ParsedMechanicsQuery => readMechanicsQuery({ schema_version: 1, data_class: "synthetic", format_id: format, query });
  const damage = (move: string, attacker: object, defender: object, s: State = {}): ParsedMechanicsQuery => read({ kind: "damage", attacker, defender, move, state: field(s) });

  /** One effect as a member of the roster that has it, for a move it must know or a type it must be reached by. */
  const effects: { effect: string; user(move: string): Member | null; target(type: string): Member }[] = [
    ...items.map((item) => ({ effect: item, user: (move: string) => ({ ...plain((usersOf.get(move) as Roster[])[0] as Roster, move), item }), target: (type: string) => ({ ...plain(targets(type).at(-1) as Roster), item }) })),
    ...abilities.map((ability) => ({
      effect: ability,
      user: (move: string) => {
        const holder = (usersOf.get(move) as Roster[]).find((r) => r.abilities.includes(ability));
        return holder === undefined ? null : { ...plain(holder, move), ability };
      },
      target: (type: string) => ({ ...plain(holderOf(ability, type)), ability }),
    })),
    ...stones.map(({ item, member }) => ({ effect: item, user: (move: string) => (member.moves.includes(move) ? { ...plain(member, move), item, mega: true } : null), target: () => ({ ...plain(member), item, mega: true }) })),
  ];
  const kinds = { item: effects.slice(0, items.length), ability: effects.slice(items.length, items.length + abilities.length), mega: effects.slice(items.length + abilities.length) };

  const shapes = representatives(moves.map((m) => full.moves.get(m)));
  const conditions: State[] = [
    ...WEATHERS.map((weather) => ({ weather })),
    ...TERRAINS.map((terrain) => ({ terrain })),
    ...STATUSES.flatMap((status) => [{ own: { status } }, { other: { status } }]),
    ...[UP, DOWN].flatMap((boosts) => [{ own: { boosts } }, { other: { boosts } }]),
  ];

  for (const family of families) {
    const [side, kind, low] = family.split("-") as [string, string, string?];
    if (side === "user" && kind in kinds) {
      for (const move of moves) {
        const { type, priority } = full.moves.get(move);
        for (const { effect, user } of kinds[kind as keyof typeof kinds]) {
          const member = user(move);
          if (member === null) continue;
          for (const target of targets(type)) yield { family, effect, query: damage(move, mon(member), mon(plain(target))) };
          if (priority > 0) yield { family, effect, query: damage(move, mon(member), mon(plain(targets(type).at(-1) as Roster)), { terrain: "psychicterrain" }) };
        }
      }
    } else if (side === "target" && kind in kinds) {
      for (const move of moves) {
        const user = mon(plain((usersOf.get(move) as Roster[])[0] as Roster, move));
        for (const { effect, target } of kinds[kind as keyof typeof kinds]) {
          const member = target(typeOf(move));
          const set = paste(engine, dex, full, member);
          const most = low === undefined ? null : maxHp(set);
          if (low !== undefined && most === null) continue;
          for (const hp of most === null ? [null] : [...new Set([1, Math.max(1, Math.floor(most / 2))])]) yield { family, effect, query: damage(move, user, mon(member, {}, hp, set)) };
        }
      }
    } else if (kind === "condition") {
      for (const move of shapes) {
        for (const { effect, user, target } of effects) {
          const other = side === "user" ? plain(targets(typeOf(move)).at(-1) as Roster) : plain((usersOf.get(move) as Roster[])[0] as Roster, move);
          const member = side === "user" ? user(move) : target(typeOf(move));
          if (member === null) continue;
          for (const s of conditions) {
            const [own, foe] = [mon(member, s.own), mon(other, s.other)];
            yield { family, effect, query: side === "user" ? damage(move, own, foe, s) : damage(move, foe, own, s) };
          }
        }
      }
    } else if (family === "user-declared" || family === "target-declared") {
      for (const move of shapes) {
        const [user, target] = [plain((usersOf.get(move) as Roster[])[0] as Roster, move), plain(targets(typeOf(move)).at(-1) as Roster)];
        for (const declared of [...abilities, NO_ABILITY]) {
          for (const s of [{}, ...conditions] as State[]) {
            const query = family === "user-declared" ? damage(move, mon({ ...user, declared }, s.own), mon(target, s.other), s) : damage(move, mon(user, s.other), mon({ ...target, declared }, s.own), s);
            yield { family, effect: declared, query };
          }
        }
      }
    } else if (family === "suppressed") {
      for (const { effect, user, target } of [...kinds.ability, ...kinds.mega]) {
        for (const move of moves) {
          const holder = user(move);
          if (holder !== null) yield { family, effect, query: damage(move, mon({ ...holder, declared: NO_ABILITY }), mon(plain(targets(typeOf(move)).at(-1) as Roster))) };
          yield { family, effect, query: damage(move, mon(plain((usersOf.get(move) as Roster[])[0] as Roster, move)), mon({ ...target(typeOf(move)), declared: NO_ABILITY })) };
        }
      }
    } else if (family === "mega-declared") {
      for (const { effect, user, target } of kinds.mega) {
        const move = moves.find((m) => user(m) !== null && full.moves.get(m).multihit === undefined && full.moves.get(m).basePower > 0) as string;
        for (const declared of abilities) {
          yield { family, effect: `${effect} ${declared}`, query: damage(move, mon({ ...(user(move) as Member), declared }), mon(plain(targets(typeOf(move)).at(-1) as Roster))) };
          yield { family, effect: `${effect} ${declared}`, query: damage(move, mon(plain((usersOf.get(move) as Roster[])[0] as Roster, move)), mon({ ...target(typeOf(move)), declared })) };
        }
      }
    } else if (family === "ability-pair") {
      for (const own of abilities) {
        // Four moves the holder knows, of different properties where it can.
        const holder = roster.find((r) => r.abilities.includes(own)) as Roster;
        const known = holder.moves.filter((m) => moves.includes(m)).map((m) => full.moves.get(m));
        for (const move of known.length === 0 ? [] : representatives(known).slice(0, 4)) {
          const user = mon({ ...plain(holder, move), ability: own });
          for (const foe of abilities) yield { family, effect: `${own} ${foe}`, query: damage(move, user, mon({ ...plain(holderOf(foe, typeOf(move))), ability: foe })) };
        }
      }
    } else {
      const orders: State[] = [{}, ...conditions, { trick_room: true }, { tailwind: true }];
      const other = plain(roster[0] as Roster);
      for (const move of representatives(every.map((m) => full.moves.get(m)))) {
        for (const { effect, user } of effects) {
          const member = user(move);
          if (member === null) continue;
          for (const s of orders) {
            const actions = [{ side: 0, position: 0, move, mega: false }, { side: 1, position: 0, move: other.move, mega: false }];
            yield { family, effect, query: read({ kind: "speed_order", sides: [[mon(member, s.own)], [mon(other, s.other)]], actions, state: field(s) }) };
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------- the shards of the sweep

export interface ClassShard {
  format: "native-probe-classes/1";
  backend_commit: string;
  /** The record of known errors the shard was judged by. */
  record_hash: string;
  shard: number;
  shards: number;
  /** The queries of the whole sweep by family, those of the other shards included. */
  asked: Record<string, number>;
  compared: Record<string, number>;
  abstained: Record<string, number>;
  /** Differences that a known error explains, by its entity. */
  explained: Record<string, number>;
  /** Every other difference, with both answers. */
  unexplained: { family: string; effect: string; showdown: string; native: string; query: ParsedMechanicsQuery }[];
}

const add = (counts: Record<string, number>, name: string, n = 1): void => {
  counts[name] = (counts[name] ?? 0) + n;
};

export const newClassShard = (of: Pick<ClassShard, "backend_commit" | "record_hash" | "shard" | "shards">): ClassShard => ({ format: "native-probe-classes/1", ...of, asked: {}, compared: {}, abstained: {}, explained: {}, unexplained: [] });

/** Count one query of a shard; `answers` is null when the native probe left it to the pinned one. */
export function addToShard(into: ClassShard, asked: ClassQuery, answers: { showdown: Settled; native: Settled } | null, known: KnownErrors): void {
  if (answers === null) return add(into.abstained, asked.family);
  add(into.compared, asked.family);
  const { showdown, native } = answers;
  const said = (settled: Settled): string => (settled.ok ? jcs(settled.result as unknown as Json) : `${(settled.error as Error).name}: ${(settled.error as Error).message}`);
  if (said(showdown) === said(native)) return;
  const cause = known.explains(asked.query, showdown, native);
  if (cause !== null) return add(into.explained, cause);
  into.unexplained.push({ family: asked.family, effect: asked.effect, showdown: answerWords(showdown), native: answerWords(native), query: asked.query });
}

/** All shards of one sweep as one, or a refusal: no ledger is built without the whole sweep of its own probe version, free of new errors. */
export function readClassShards(values: readonly unknown[], backendCommit: string, recordHash: string): Omit<ClassShard, "shard"> {
  const shards = values as ClassShard[];
  if (shards.some((s) => s.format !== "native-probe-classes/1")) throw new Error("not a shard of the native probe's class sweep");
  if (shards.some((s) => s.backend_commit !== backendCommit || s.record_hash !== recordHash)) throw new Error("a class shard is of another probe version, or was judged by other known errors");
  const numbers = shards.map((s) => s.shard).sort((a, b) => a - b);
  if (shards.length === 0 || shards.some((s) => s.shards !== shards.length) || numbers.some((n, i) => n !== i)) throw new Error("the class sweep is not whole: a shard is missing or given twice");
  const { shard: _one, ...sum } = newClassShard({ backend_commit: backendCommit, record_hash: recordHash, shard: 0, shards: shards.length });
  for (const s of shards) {
    for (const part of ["compared", "abstained", "explained"] as const) for (const [name, n] of Object.entries(s[part])) add(sum[part], name, n);
    sum.unexplained.push(...s.unexplained);
  }
  sum.asked = (shards[0] as ClassShard).asked;
  if (shards.some((s) => jcs(s.asked) !== jcs(sum.asked))) throw new Error("the class shards are of different sweeps");
  // Every query of a family was compared or left to the pinned probe, and some were compared.
  const missing = CLASS_FAMILIES.filter((family) => (sum.compared[family] ?? 0) === 0 || (sum.compared[family] as number) + (sum.abstained[family] ?? 0) !== sum.asked[family]);
  if (missing.length > 0) throw new Error(`the class sweep is not complete for ${missing.join(", ")}`);
  if (sum.unexplained.length > 0) throw new Error(`the class sweep found ${sum.unexplained.length} differences that no known error explains: ${JSON.stringify(sum.unexplained[0]).slice(0, 2000)}`);
  return sum;
}
