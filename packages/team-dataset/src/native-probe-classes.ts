// The class sweep of the native probe: `damage` queries that cross every move with every item and ability on either side, against a defender
// the move reaches and one it does not. The fresh corpus reaches a pair of effects only as often as games do; two errors of the native probe
// (a random effect on the user after a move that fails, a second hit judged before the block) were rarer than one query in 80,000. The
// roster, the moves, the items and the abilities come from the pinned vocabulary and engine; no move, item or ability is named here.
import { type Engine, exportPaste, goldenTeamVocabulary, type ParsedMechanicsQuery, type PokemonSet, readMechanicsQuery } from "@areneon/showdown-bridge";
import { nameDex, type NameDex, type Roster } from "./differential-native.ts";

/** What a family of the sweep crosses with every damaging move. */
export const CLASS_FAMILIES = ["user-item", "user-ability", "user-mega", "target-item", "target-ability", "target-mega"] as const;
export type ClassFamily = (typeof CLASS_FAMILIES)[number];

export interface ClassQuery {
  family: ClassFamily;
  /** The effect crossed with the move: an item, an ability or a Mega Stone id. */
  effect: string;
  query: ParsedMechanicsQuery;
}

interface Member {
  species: string;
  ability: string;
  item?: string;
  move: string;
  mega?: boolean;
}

interface EngineDex {
  moves: { get(id: string): { name: string; category: string; type: string; priority: number } };
  items: { get(id: string): { id: string; name: string; megaStone?: Record<string, string>; megaEvolves?: string } };
  species: { get(id: string): { id: string; name: string; types: string[]; baseSpecies: string } };
  getImmunity(source: string, target: string[]): boolean;
}

const SIDE = { aurora_veil: false, light_screen: false, reflect: false, tailwind: false };
const ZERO = { atk: 0, def: 0, spa: 0, spd: 0, spe: 0 };
const POINTS = { hp: 11, atk: 11, def: 11, spa: 11, spd: 11, spe: 11 };

const paste = (engine: Engine, dex: NameDex, full: EngineDex, m: Member): string =>
  exportPaste(engine, [
    { name: "", species: dex.species.get(m.species).name, item: m.item === undefined ? "" : full.items.get(m.item).name, ability: dex.abilities.get(m.ability).name, moves: [dex.moves.get(m.move).name], nature: "Hardy", gender: "", evs: POINTS, ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 }, level: 50 } as PokemonSet,
  ]);

/**
 * The queries of `families`, in a fixed order. Each effect meets each damaging move once per target: one of a type the move's own type has no
 * effect on (when there is one) and one it reaches, and for a move with priority also the reached one in Psychic Terrain. A set the format
 * refuses is refused by both probes alike, so none is filtered here.
 */
export function* classSweep(engine: Engine, format: string, families: readonly ClassFamily[] = CLASS_FAMILIES): Generator<ClassQuery> {
  const dex = nameDex(engine, format);
  const full = dex as unknown as EngineDex;
  const vocabulary = goldenTeamVocabulary() as unknown as { roster: Roster[]; items: string[] };
  const roster = vocabulary.roster.filter((r) => r.required_item === undefined);
  const moves = [...new Set(roster.flatMap((r) => r.moves))].filter((m) => full.moves.get(m).category !== "Status").sort();
  const items = vocabulary.items.filter((item) => full.items.get(item).megaStone === undefined);
  const stones = vocabulary.items.flatMap((item) => {
    const bases = Object.keys(full.items.get(item).megaStone ?? {}).map((name) => full.species.get(name).id);
    return roster.filter((r) => bases.includes(r.id)).map((r) => ({ item, member: r }));
  });
  const abilities = [...new Set(roster.flatMap((r) => r.abilities))].sort();
  const usersOf = new Map(moves.map((move) => [move, roster.filter((r) => r.moves.includes(move))]));
  // A target by the type it is hit with: the first of the roster the type has no effect on, and the first it reaches.
  const typesOf = (r: Roster): string[] => full.species.get(r.id).types;
  const targets = (type: string): Roster[] => [roster.find((r) => !full.getImmunity(type, typesOf(r))), roster.find((r) => full.getImmunity(type, typesOf(r)))].filter((r): r is Roster => r !== undefined);

  const query = (move: string, user: Member, target: Member, terrain: string | null): ParsedMechanicsQuery => {
    const mon = (m: Member) => ({ set: paste(engine, dex, full, m), boosts: ZERO, status: null, hp: null, mega: m.mega ?? false });
    return readMechanicsQuery({ schema_version: 1, data_class: "synthetic", format_id: format, query: { kind: "damage", attacker: mon(user), defender: mon(target), move, state: { weather: null, terrain, trick_room: false, sides: [SIDE, SIDE] } } });
  };
  const plain = (r: Roster, move = r.moves[0] as string): Member => ({ species: r.id, ability: r.abilities[0] as string, move });
  function* against(family: ClassFamily, effect: string, move: string, user: Member): Generator<ClassQuery> {
    const { type, priority } = full.moves.get(move);
    for (const target of targets(type)) yield { family, effect, query: query(move, user, plain(target), null) };
    if (priority > 0) yield { family, effect, query: query(move, user, plain(targets(type).at(-1) as Roster), "psychicterrain") };
  }

  for (const family of families) {
    for (const move of moves) {
      const users = usersOf.get(move) as Roster[];
      const user = users[0] as Roster;
      if (family === "user-item") for (const item of items) yield* against(family, item, move, { ...plain(user, move), item });
      if (family === "user-ability") {
        for (const ability of abilities) {
          const holder = users.find((r) => r.abilities.includes(ability));
          if (holder !== undefined) yield* against(family, ability, move, { ...plain(holder, move), ability });
        }
      }
      if (family === "user-mega") for (const { item, member } of stones) if (member.moves.includes(move)) yield* against(family, item, move, { ...plain(member, move), item, mega: true });
      const hit = targets(full.moves.get(move).type).at(-1) as Roster;
      if (family === "target-item") for (const item of items) yield { family, effect: item, query: query(move, plain(user, move), { ...plain(hit), item }, null) };
      if (family === "target-ability") {
        for (const ability of abilities) {
          const holder = roster.find((r) => r.abilities.includes(ability)) as Roster;
          yield { family, effect: ability, query: query(move, plain(user, move), { ...plain(holder), ability }, null) };
        }
      }
      if (family === "target-mega") for (const { item, member } of stones) yield { family, effect: item, query: query(move, plain(user, move), { ...plain(member), item, mega: true }, null) };
    }
  }
}
