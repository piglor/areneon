// The lists behind the targeted battles of the native campaign: which moves, abilities and items of the format can make one hit of a
// move differ from the next. Everything is read from the pinned engine's own data and handlers, for what the format's team vocabulary
// holds; nothing is named here. An ability or item with a handler around a hit is kept unless every such handler is shown to compute
// a number only (`numberOnly`): what cannot be decided is kept, and everything left out is listed with its reason.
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
  /** Moves that put something up which a hit meets: a condition of a side, a substitute, a weather or a terrain. */
  barriers: string[];
  field_moves: string[];
  /** Every ability and item of the format that is no reactor, and why. */
  left_out: { id: string; kind: "ability" | "item"; reason: string }[];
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
  multihit?: number | number[];
  weather?: string;
  terrain?: string;
  sideCondition?: string;
  volatileStatus?: string;
}
interface RawDex {
  mod(name: string): RawDex;
  formats: { get(id: string): { exists: boolean; mod: string } };
  moves: { get(id: string): RawMove };
  abilities: { get(id: string): RawEntity };
  items: { get(id: string): RawEntity & { megaStone?: Record<string, string> } };
  species: { get(name: string): { abilities: Record<string, string> } };
}

/** The engine's events around a hit, as they reach the Pokemon that is hit (also through its side's and the field's prefixes). */
const HIT_EVENT = /^on(Any|Foe|Ally|Side)?(DamagingHit|Hit|TryHit|TryPrimaryHit|Damage|AfterMoveSecondary|AfterSubDamage|EmergencyExit|Update|Eat|TryEatItem|AfterBoost|AfterEachBoost|TryBoost|ChangeBoost|CriticalHit|Effectiveness|SourceModifyDamage|SetStatus|AfterSetStatus|UseItem|AfterUseItem|TakeItem)$/;
/** The events around an attacker's own move. */
const USER_EVENT = /^on(ModifyMove|ModifyType|PrepareHit|BasePower|ModifyAtk|ModifySpA|ModifyDamage|ModifySTAB|ModifyCritRatio|SourceModifySecondaries|SourceModifyAccuracy|SourceDamagingHit|AfterMoveSecondarySelf)$/;

const functions = (entity: Record<string, unknown>, event: RegExp): [string, Handler][] =>
  Object.keys(entity)
    .filter((k) => event.test(k) && typeof entity[k] === "function")
    .sort()
    .map((k) => [k, entity[k] as Handler]);

/** The calls a handler that only computes a number may make: they read, or they multiply the event's own value. */
const READING_CALLS = new Set(["chainModify", "debug", "hasType", "hasAbility", "hasItem", "getMoveHitData", "includes", "isGrounded", "effectiveWeather", "isWeather", "isTerrain", "isAlly", "isSemiInvulnerable", "getTypes", "getWeight", "ignoringAbility", "ignoringItem", "startsWith", "endsWith", "clampIntRange", "floor", "trunc", "max", "min", "runEffectiveness", "runImmunity", "getEffectiveness", "hasFlag"]);
const KEYWORDS = new Set(["if", "for", "while", "switch", "return", "function", "typeof"]);

/** What a hit itself changes: a number read from one of these can differ at the next hit (Multiscale's at full HP). */
const CHANGED_BY_A_HIT = /\.(hp|maxhp|status|boosts|item|volatiles|terrain|weather|\w*State)\b/;

/** Whether the handler's code can only give back a number that is the same at every hit: every call in it reads or multiplies, it assigns to nothing but its own variables, and it reads nothing a hit changes. */
export function numberOnly(handler: Handler): boolean {
  const code = handler.toString();
  const body = code.slice(code.indexOf("{") + 1).replace(/"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|`[^`]*`/g, '""');
  const calls = [...body.matchAll(/([A-Za-z_$][\w$]*)\s*\(/g)].map((m) => m[1] as string).filter((name) => !KEYWORDS.has(name));
  if (calls.some((name) => !READING_CALLS.has(name))) return false;
  if (CHANGED_BY_A_HIT.test(body)) return false;
  return !/(\.[\w$]+|\])\s*([-+*/|&]|\|\||&&|\?\?)?=(?![=>])|\+\+|--|\bdelete\b/.test(body);
}

const calls = (entity: RawEntity, event: RegExp, names: RegExp): boolean => functions(entity, event).some(([, f]) => names.test(f.toString()));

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
      const handlers = functions(get(i), HIT_EVENT);
      if (handlers.length === 0) left_out.push({ id: i, kind, reason: "no handler around a hit" });
      else if (handlers.every(([, f]) => numberOnly(f))) left_out.push({ id: i, kind, reason: `computes the same number at every hit (${handlers.map(([k]) => k).join(", ")})` });
      else return true;
      return false;
    });
  const ability = (a: string): RawEntity => dex.abilities.get(a);
  const reactors = { abilities: keep("ability", abilities, ability), items: keep("item", items, (i) => dex.items.get(i)) };
  return {
    schema_version: 1,
    showdown_commit: engine.commit,
    format_id: ACTIVE_FORMAT,
    multi_hit: damaging.filter((m) => move(m).multihit !== undefined),
    spread: damaging.filter((m) => ["allAdjacent", "allAdjacentFoes"].includes(move(m).target)),
    second_hit_abilities: abilities.filter((a) => calls(ability(a), /^onPrepareHit$/, /\.multihit\s*=/)),
    own_code: damaging.filter((m) => ["onModifyMove", "onModifyType", "basePowerCallback", "onBasePower"].some((k) => typeof move(m)[k] === "function")),
    ability_swaps: moves.filter((m) => move(m).category === "Status" && calls(move(m), /^onHit$/, /skillSwap\(/)),
    user_abilities: abilities.filter((a) => functions(ability(a), USER_EVENT).length > 0),
    once_per_move_abilities: abilities.filter((a) => functions(ability(a), /^on(ModifyMove|ModifyType|PrepareHit)$/).length > 0),
    reactors,
    ability_changers: reactors.abilities.filter((a) => calls(ability(a), HIT_EVENT, /setAbility\(|skillSwap\(/)),
    field_changers: reactors.abilities.filter((a) => calls(ability(a), HIT_EVENT, /setWeather\(|setTerrain\(/)),
    barriers: moves.filter((m) => move(m).category === "Status" && (move(m).volatileStatus === "substitute" || (move(m).sideCondition !== undefined && functions(move(m).condition ?? {}, /^on(Any|Side)?(ModifyDamage|SetStatus|TryAddVolatile|TryBoost)$/).length > 0))),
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
