// The lists behind the targeted battles of the native campaign: which moves, abilities and items of the format can make one hit of a
// move differ from the next. Everything is read from the pinned engine's own data and handlers, for what the format's team vocabulary
// holds; nothing is named here. An ability or item with a handler that a hit brings is kept unless every such handler is
// seen to give the same answer at every hit (`sameAtEveryHit`): what cannot be decided is kept, and everything left out is listed with its reason.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { type Json, jcs, sha256Jcs } from "@areneon/differential";
import type { Engine } from "@areneon/showdown-bridge";
import { ACTIVE_FORMAT } from "@areneon/showdown-bridge";

export const TARGETED_LIST_FILE = join(import.meta.dirname, "../../../config/differential/targeted-interactions.v1.json");
const VOCABULARY_FILE = join(import.meta.dirname, "../../../fixtures/showdown", ACTIVE_FORMAT, "team-vocabulary.json");

export interface TargetedList {
  schema_version: 1;
  showdown_commit: string;
  format_id: string;
  /** Damaging moves that hit one target more than once. */
  multi_hit: string[];
  /** Damaging moves that hit more than one target. */
  spread: string[];
  /** Abilities that give a move a second hit. */
  second_hit_abilities: string[];
  /** Damaging moves with code of their own that sets or reads the move's values: what is fixed for the whole move, and what each hit asks. */
  own_code: string[];
  /** Of those, the moves to which each ability of `second_hit_abilities` gives its second hit. */
  own_code_twice: string[];
  /** Moves by which two Pokemon exchange their abilities. */
  ability_swaps: string[];
  /** Abilities that change something for the attacker's own move. */
  user_abilities: string[];
  /** Of those, the ones that act once per move, before its hits. */
  once_per_move_abilities: string[];
  /** Abilities and items that change the state when their holder is hit or touched. */
  reactors: { abilities: string[]; items: string[] };
  /** Of the reactors, the abilities that change the attacker's ability, and those that change the weather or the terrain. */
  ability_changers: string[];
  field_changers: string[];
  /** Of the reactors, the ones that answer a change of the weather or the terrain, or read them when they are hit. */
  field_reactors: { abilities: string[]; items: string[] };
  /** Abilities that do something when they begin or end: a hit brings that by giving one to another Pokemon or taking it away. */
  begin_end_abilities: string[];
  /** Of the reactors, the abilities that act on what their holder eats, and the items that are eaten. */
  eat_abilities: string[];
  berries: string[];
  /** Moves that put something up which a hit meets: a condition of a side, a substitute, a weather or a terrain. */
  barriers: string[];
  field_moves: string[];
  /** Every ability and item of the format that is no reactor, and every move that fits one of the lists above but can show nothing there, and why. */
  left_out: { id: string; kind: "ability" | "item" | "move"; reason: string }[];
}

type Handler = (...args: unknown[]) => unknown;
interface RawEntity {
  id: string;
  condition?: Record<string, unknown>;
  [key: string]: unknown;
}
interface RawMove extends RawEntity {
  category: string;
  target: string;
  flags: Record<string, unknown>;
  multihit?: number | number[];
  weather?: string;
  terrain?: string;
  sideCondition?: string;
  volatileStatus?: string;
  selfSwitch?: unknown;
}
interface RawDex {
  mod(name: string): RawDex;
  formats: { get(id: string): { exists: boolean; mod: string } };
  moves: { get(id: string): RawMove };
  abilities: { get(id: string): RawEntity };
  items: { get(id: string): RawEntity & { isBerry?: boolean; megaStone?: Record<string, string> } };
  species: { get(name: string): { abilities: Record<string, string> } };
}

/**
 * The engine's events that a hit, or what a hit starts (a berry eaten, a boost, a new weather or terrain), brings to the Pokemon that is hit
 * and to the ones beside it; and the values each hit asks of them.
 */
const HIT_EVENT = /^on(Any|Foe|Ally|Side)?(DamagingHit|Hit|TryHit|TryHitSide|TryPrimaryHit|Damage|AfterMoveSecondary|AfterSubDamage|EmergencyExit|Update|Eat|EatItem|TryEatItem|AfterBoost|AfterEachBoost|TryBoost|ChangeBoost|CriticalHit|Effectiveness|SourceModifyDamage|SetStatus|AfterSetStatus|TryAddVolatile|UseItem|AfterUseItem|TakeItem|TryHeal|TerrainChange|WeatherChange|PseudoWeatherChange)$|^on(SourceTryHeal|SourceBasePower|SourceModifyAtk|SourceModifySpA|ModifyDef|ModifySpD|ModifyWeight|ModifySecondaries|ModifyAccuracy|WeatherModifyDamage|Immunity|Any(Accuracy|BasePower|ModifyBoost|ModifyDamage))$/;
/** The events of a change of the weather or the terrain, which a hit can start. */
const FIELD_EVENT = /^on(Any)?(TerrainChange|WeatherChange|PseudoWeatherChange)$/;
/** The events around an attacker's own move. */
const USER_EVENT = /^on(ModifyMove|ModifyType|PrepareHit|BasePower|ModifyAtk|ModifySpA|ModifyDamage|ModifySTAB|ModifyCritRatio|SourceModifySecondaries|SourceModifyAccuracy|SourceDamagingHit|AfterMoveSecondarySelf)$/;
/** More of the attacker's side: asked for the holder's (or its ally's) own move, and no ability a hit takes away has one of them alone. */
const OWN_MOVE_EVENT = /^on(AllyBasePower|HitProtect|SourceTryPrimaryHit|ModifyPriority|FractionalPriority|SourceAfterFaint)$/;
/** An ability's own beginning and end: a hit brings them when it gives the ability to another Pokemon or takes it away. */
const BEGIN_END_EVENT = /^on(Start|SwitchIn|End)$/;
/** Before a move's first hit, after its last, or away from any move. */
const OTHER_EVENT = /^on(Any|Ally|Foe)?(AfterMega|AfterMove|AfterTerastallization|SwitchIn|BeforeSwitchIn|SwitchOut|DragOut|Faint|Residual|Weather|DeductPP|DisableMove|Flinch|TryMove|Invulnerability|RedirectTarget|MaybeTrapPokemon|TrapPokemon|ModifySpe|Use)$/;

const functions = (entity: Record<string, unknown>, event: RegExp): [string, Handler][] =>
  Object.keys(entity)
    .filter((k) => event.test(k) && typeof entity[k] === "function")
    .sort()
    .map((k) => [k, entity[k] as Handler]);

/** Every handler of an entity, its condition's included, by event. One of an event this file does not know is an error: nothing is left out unseen. */
function handlersOf(entity: RawEntity): [string, Handler][] {
  const all = [...functions(entity, /^on/), ...functions(entity.condition ?? {}, /^on/)];
  for (const [event] of all) {
    if (![HIT_EVENT, USER_EVENT, OWN_MOVE_EVENT, BEGIN_END_EVENT, OTHER_EVENT].some((known) => known.test(event))) throw new Error(`${entity.id} has a handler of an event that is not sorted yet: ${event}`);
  }
  return all;
}

/** The calls a handler that gives the same answer at every hit may make: they compute, or read what no hit changes. */
const READING_CALLS = new Set(["chainModify", "debug", "includes", "isAlly", "startsWith", "endsWith", "clampIntRange", "floor", "trunc", "max", "min", "hasFlag"]);
const KEYWORDS = new Set(["if", "for", "while", "switch", "return", "function", "typeof"]);

/** What a hit itself changes: an answer read from one of these can differ at the next hit (Multiscale's at full HP). */
const CHANGED_BY_A_HIT = /\.(hp|maxhp|status|boosts|item|volatiles|terrain|weather|\w*State)\b/;

/**
 * Whether the handler gives the same answer (a number, or yes or no) at every hit, as far as its text shows: every call in it is one of
 * `READING_CALLS`, it assigns to nothing but its own variables, and it reads nothing a hit changes. A reading of the text, not a proof; in doubt it says no.
 */
export function sameAtEveryHit(handler: Handler): boolean {
  const code = handler.toString();
  const body = code.slice(code.indexOf("{") + 1).replace(/"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|`[^`]*`/g, '""');
  const calls = [...body.matchAll(/([A-Za-z_$][\w$]*)\s*\(/g)].map((m) => m[1] as string).filter((name) => !KEYWORDS.has(name));
  if (calls.some((name) => !READING_CALLS.has(name))) return false;
  if (CHANGED_BY_A_HIT.test(body)) return false;
  return !/(\.[\w$]+|\])\s*([-+*/|&]|\|\||&&|\?\?)?=(?![=>])|\+\+|--|\bdelete\b/.test(body);
}

const calls = (entity: RawEntity, event: RegExp, names: RegExp): boolean => functions(entity, event).some(([, f]) => names.test(f.toString()));

/** Whether a new weather or terrain changes what the entity does to a hit. */
const readsField = (entity: RawEntity): boolean => functions(entity, FIELD_EVENT).length > 0 || calls(entity, HIT_EVENT, /isWeather\(|isTerrain\(|effectiveWeather\(|\.(weather|terrain)\b/);

/** The lists, derived from the engine. */
export function deriveTargetedList(engine: Engine): TargetedList {
  const vocabulary = JSON.parse(readFileSync(VOCABULARY_FILE, "utf8")) as { showdown_commit: string; items: string[]; roster: { abilities: string[]; moves: string[] }[] };
  if (vocabulary.showdown_commit !== engine.commit) throw new Error("the team vocabulary is of another engine commit");
  const root = (engine.sim as unknown as { Dex: RawDex }).Dex;
  const dex = root.mod(root.formats.get(ACTIVE_FORMAT).mod);
  const sorted = (ids: Iterable<string>): string[] => [...new Set(ids)].sort();
  const id = (name: string): string => dex.abilities.get(name).id;
  const items = sorted(vocabulary.items);
  // A Mega Stone brings its forme's ability into the format.
  const megas = items.flatMap((i) => Object.values(dex.items.get(i).megaStone ?? {})).flatMap((forme) => Object.values(dex.species.get(forme).abilities).map(id));
  const abilities = sorted([...vocabulary.roster.flatMap((s) => s.abilities), ...megas]);
  const moves = sorted(vocabulary.roster.flatMap((s) => s.moves));
  const move = (m: string): RawMove => dex.moves.get(m);
  const damaging = moves.filter((m) => move(m).category !== "Status");
  const left_out: TargetedList["left_out"] = [];
  const keep = (kind: "ability" | "item", ids: string[], get: (i: string) => RawEntity): string[] =>
    ids.filter((i) => {
      const all = handlersOf(get(i));
      const handlers = all.filter(([k]) => HIT_EVENT.test(k));
      if (all.length === 0) left_out.push({ id: i, kind, reason: "no handler at all" });
      else if (handlers.length === 0) left_out.push({ id: i, kind, reason: `no handler that a hit on its holder brings (it has ${[...new Set(all.map(([k]) => k))].join(", ")})` });
      else if (handlers.every(([, f]) => sameAtEveryHit(f))) left_out.push({ id: i, kind, reason: `gives the same answer at every hit (${handlers.map(([k]) => k).join(", ")})` });
      else return true;
      return false;
    });
  const ability = (a: string): RawEntity => dex.abilities.get(a);
  const reactors = { abilities: keep("ability", abilities, ability), items: keep("item", items, (i) => dex.items.get(i)) };
  const spread = damaging.filter((m) => ["allAdjacent", "allAdjacentFoes"].includes(move(m).target));
  const second_hit_abilities = abilities.filter((a) => calls(ability(a), /^onPrepareHit$/, /\.multihit\s*=/));
  const own_code = damaging.filter((m) => ["onModifyMove", "onModifyType", "basePowerCallback", "onBasePower"].some((k) => typeof move(m)[k] === "function"));
  /**
   * Why the ability gives the move no second hit, or undefined when it gives one. The ability's own handler is asked, with the move as a double
   * battle has it (a spread move strikes two): it returns at the first property that keeps it off, so that is the last one it read.
   */
  const noSecondHit = (a: string, m: string): string | undefined => {
    let last = "";
    const noting = <T extends object>(of: T, prefix: string): T => new Proxy(of, { get: (o, k) => ((last = `${prefix}${String(k)}`), Reflect.get(o, k) as unknown) });
    const used = { ...move(m), flags: noting(move(m).flags, "flags."), spreadHit: spread.includes(m) };
    (ability(a).onPrepareHit as Handler)({}, {}, noting(used, ""));
    return used.multihit !== undefined ? undefined : last;
  };
  const own_code_twice = own_code.filter((m) => {
    if (move(m).multihit !== undefined) return true;
    const kept = second_hit_abilities.flatMap((a) => {
      const by = noSecondHit(a, m);
      return by === undefined ? [] : [`${a} (${by})`];
    });
    if (kept.length === 0) return true;
    left_out.push({ id: m, kind: "move", reason: `gets no second hit in a double battle; the ability and what in the move its handler stops at: ${kept.join(", ")}` });
    return false;
  });
  const barriers = moves
    .filter((m) => move(m).category === "Status" && (move(m).volatileStatus === "substitute" || (move(m).sideCondition !== undefined && functions(move(m).condition ?? {}, /^on(Any|Side)?(ModifyDamage|SetStatus|TryAddVolatile|TryBoost)$/).length > 0)))
    .filter((m) => {
      if (move(m).selfSwitch === undefined) return true;
      left_out.push({ id: m, kind: "move", reason: "puts something up and takes its user off the field, so the one to be hit never stands behind it" });
      return false;
    });
  return {
    schema_version: 1,
    showdown_commit: engine.commit,
    format_id: ACTIVE_FORMAT,
    multi_hit: damaging.filter((m) => move(m).multihit !== undefined),
    spread,
    second_hit_abilities,
    own_code,
    own_code_twice,
    ability_swaps: moves.filter((m) => move(m).category === "Status" && calls(move(m), /^onHit$/, /skillSwap\(/)),
    user_abilities: abilities.filter((a) => functions(ability(a), USER_EVENT).length > 0),
    once_per_move_abilities: abilities.filter((a) => functions(ability(a), /^on(ModifyMove|ModifyType|PrepareHit)$/).length > 0),
    reactors,
    ability_changers: reactors.abilities.filter((a) => calls(ability(a), HIT_EVENT, /setAbility\(|skillSwap\(/)),
    field_changers: reactors.abilities.filter((a) => calls(ability(a), HIT_EVENT, /setWeather\(|setTerrain\(/)),
    field_reactors: { abilities: reactors.abilities.filter((a) => readsField(ability(a))), items: reactors.items.filter((i) => readsField(dex.items.get(i))) },
    begin_end_abilities: abilities.filter((a) => functions(ability(a), BEGIN_END_EVENT).length > 0),
    eat_abilities: reactors.abilities.filter((a) => functions(ability(a), /^on(TryEatItem|EatItem)$/).length > 0),
    berries: reactors.items.filter((i) => dex.items.get(i).isBerry === true),
    barriers,
    field_moves: moves.filter((m) => move(m).weather !== undefined || move(m).terrain !== undefined),
    left_out,
  };
}

/** The committed list; it must be of this engine. */
export function loadTargetedList(engine: Engine, file: string = TARGETED_LIST_FILE): TargetedList {
  const list = JSON.parse(readFileSync(file, "utf8")) as TargetedList;
  if (list.showdown_commit !== engine.commit || list.format_id !== ACTIVE_FORMAT) throw new Error("the targeted list is of another engine or format: derive it again (scripts/export-targeted-list.ts)");
  return list;
}

export const targetedListHash = (list: TargetedList): string => sha256Jcs(list as unknown as Json);
export const targetedListText = (list: TargetedList): string => `${JSON.stringify(JSON.parse(jcs(list as unknown as Json)), null, 2)}\n`;
