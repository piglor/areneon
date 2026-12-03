// Which ids the pinned engine starts as a side condition or a pseudo-weather in a format's mod (ADR-033 section 1,
// #1592). The native observation core holds fixed capacities; where the engine bounds a field the capacity IS that
// bound, so it reads the counts of this hashed export at table load and cannot overflow. The export walks the
// engine's own tables and source, with no id written by hand:
//   - ids named by a `sideCondition` / `pseudoWeather` data field of the mod's moves, abilities, items and conditions;
//   - ids the engine's code starts rather than a data field (`side.addSideCondition('x')`, `move.sideCondition = 'x'`,
//     `field.addPseudoWeather('x')`: the pledge combinations, G-Max residuals, Echoed Voice), read from the source
//     text of the base data files and of the mod's own;
//   - the format's rules that the engine adds as pseudo-weathers (rules with an event handler, as `Battle` does).
// It then cross-checks the condition table: every condition with an `onSide*` handler must be a side condition and
// every `Condition` with an `onField*` handler a pseudo-weather, and every id found must resolve in the table;
// anything else refuses the export, so a pin bump that adds a way to start one fails loudly rather than overflow.

import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { jcs, type Json } from "./canonical-json.ts";
import { DEFAULT_SHOWDOWN_DIR, type Engine, EngineError } from "./engine.ts";
import { conditionIds, VOLATILE_COPY_DIR } from "./volatile-copy.ts";

export class FieldConditionsError extends Error {
  override name = "FieldConditionsError";
}

export { VOLATILE_COPY_DIR as FIELD_CONDITIONS_DIR };
export const fieldConditionsFile = (formatId: string): string => `field-conditions.${formatId}.json`;

export interface FieldConditions {
  schema_version: 1;
  showdown_commit: string;
  format_id: string;
  /** The engine source the ids were read from, with SHA-256, sorted by path. */
  sources: { path: string; sha256: string }[];
  /** Ids the engine starts as a side condition in the format's mod, sorted. */
  side_conditions: string[];
  /** Ids the engine starts as a pseudo-weather (field condition) in the format's mod, sorted. */
  pseudo_weathers: string[];
  /** SHA-256 of the JCS bytes of the other fields. */
  field_conditions_hash: string;
}

interface RawDex {
  parentMod: string;
  conditions: { get(id: string): { effectType: string } & Record<string, unknown> };
  formats: { get(id: string): Record<string, unknown> & { exists: boolean } };
  data: {
    Conditions: Record<string, unknown>;
    Moves: Record<string, { condition?: unknown }>;
    Abilities: Record<string, { condition?: unknown }>;
    Items: Record<string, { condition?: unknown }>;
  };
}
interface RawSim {
  Dex: {
    formats: { get(id: string): { exists: boolean; mod: string }; getRuleTable(format: unknown): Map<string, unknown> };
    mod(name: string): RawDex;
  };
}

const cmp = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0);
const sha256 = (text: string): string => createHash("sha256").update(text).digest("hex");
const toId = (text: string): string => text.toLowerCase().replace(/[^a-z0-9]+/g, "");

/** The engine's start functions and the rule loop, as text: the export reads what these do, so it refuses a source that no longer says it. */
const START_TEXT: Record<string, string[]> = {
  "sim/side.ts": ["addSideCondition(", "this.sideConditions[status.id] = this.battle.initEffectState({"],
  "sim/field.ts": ["addPseudoWeather(", "this.pseudoWeather[status.id] = this.battle.initEffectState({"],
  "sim/battle.ts": ["if (hasEventHandler) this.field.addPseudoWeather(rule);"],
  "sim/battle-actions.ts": [
    "target.side.addSideCondition(moveData.sideCondition, source, move)",
    "this.battle.field.addPseudoWeather(moveData.pseudoWeather, source, move)",
  ],
};
const RULE_HANDLERS_HANDLED_ELSEWHERE = ["onBegin", "onTeamPreview", "onBattleStart", "onValidateRule", "onValidateTeam", "onChangeSet", "onValidateSet"];
const DATA_FILES = ["moves.ts", "abilities.ts", "items.ts", "conditions.ts"];
const SIDE_LITERAL = /(?:\bsideCondition\s*[:=]\s*|addSideCondition\(\s*)'([^']+)'/g;
const PSEUDO_LITERAL = /(?:\bpseudoWeather\s*[:=]\s*|addPseudoWeather\(\s*)'([^']+)'/g;

function walk(value: unknown, key: string, out: Set<string>): void {
  if (typeof value !== "object" || value === null) return;
  for (const [k, v] of Object.entries(value)) {
    if (k === key && typeof v === "string") out.add(toId(v));
    else if (typeof v !== "function") walk(v, key, out);
  }
}

export function fieldConditionsHash(body: Omit<FieldConditions, "field_conditions_hash">): string {
  return sha256(jcs(body as unknown as Json));
}

/** Read the side-condition and pseudo-weather ids of `formatId`'s mod from the pinned engine (`dir` defaults to the pinned checkout). */
export function exportFieldConditions(engine: Engine, formatId: string, dir: string = DEFAULT_SHOWDOWN_DIR): FieldConditions {
  const sim = engine.sim as unknown as RawSim;
  const format = sim.Dex.formats.get(formatId);
  if (!format.exists) throw new EngineError(`unknown format ${formatId}`);
  const dex = sim.Dex.mod(format.mod);

  const sources = new Map<string, string>();
  const read = (path: string): string | null => {
    const file = join(dir, path);
    if (!existsSync(file)) return null;
    const text = readFileSync(file, "utf8");
    sources.set(path, sha256(text));
    return text;
  };
  for (const [path, needles] of Object.entries(START_TEXT)) {
    const text = read(path);
    if (text === null || needles.some((n) => !text.includes(n))) {
      throw new FieldConditionsError(`the engine's ${path} no longer reads as the start rule this export records`);
    }
  }

  const side = new Set<string>();
  const pseudo = new Set<string>();
  for (const table of [dex.data.Moves, dex.data.Abilities, dex.data.Items, dex.data.Conditions]) {
    for (const entry of Object.values(table)) {
      walk(entry, "sideCondition", side);
      walk(entry, "pseudoWeather", pseudo);
    }
  }
  for (const base of ["data", `data/mods/${format.mod}`]) {
    for (const name of DATA_FILES) {
      const text = read(`${base}/${name}`);
      if (text === null) continue;
      for (const m of text.matchAll(SIDE_LITERAL)) side.add(toId(m[1] as string));
      for (const m of text.matchAll(PSEUDO_LITERAL)) pseudo.add(toId(m[1] as string));
    }
  }

  const known = new Set(conditionIds(dex));
  const unresolved = [...side, ...pseudo].filter((id) => !known.has(id));
  if (unresolved.length > 0) throw new FieldConditionsError(`started ids with no condition in the format's mod: ${unresolved.sort(cmp).join(", ")}`);

  // The format's rules the engine adds as pseudo-weathers (`Battle`'s own test).
  for (const rule of sim.Dex.formats.getRuleTable(format).keys()) {
    if ("+*-!".includes(rule.charAt(0))) continue;
    const sub = dex.formats.get(rule);
    if (sub.exists && Object.keys(sub).some((k) => k.startsWith("on") && !RULE_HANDLERS_HANDLED_ELSEWHERE.includes(k))) pseudo.add(toId(rule));
  }

  const has = (id: string, prefix: string): boolean => Object.keys(dex.conditions.get(id)).some((k) => k.startsWith(prefix));
  const missed = [...known].filter(
    (id) => (has(id, "onSide") && !side.has(id)) || (dex.conditions.get(id).effectType === "Condition" && has(id, "onField") && !pseudo.has(id)),
  );
  if (missed.length > 0) throw new FieldConditionsError(`conditions with a side or field start handler that no start was found for: ${missed.sort(cmp).join(", ")}`);

  const body = {
    schema_version: 1 as const,
    showdown_commit: engine.commit,
    format_id: formatId,
    sources: [...sources].map(([path, hash]) => ({ path, sha256: hash })).sort((a, b) => cmp(a.path, b.path)),
    side_conditions: [...side].sort(cmp),
    pseudo_weathers: [...pseudo].sort(cmp),
  };
  if (body.side_conditions.length === 0 || body.pseudo_weathers.length === 0) throw new FieldConditionsError("the engine names no side condition or no pseudo-weather");
  return { ...body, field_conditions_hash: fieldConditionsHash(body) };
}

const KEYS = ["field_conditions_hash", "format_id", "pseudo_weathers", "schema_version", "showdown_commit", "side_conditions", "sources"];
const bad = (message: string): never => {
  throw new FieldConditionsError(message);
};
function ids(value: unknown, what: string): string[] {
  if (!Array.isArray(value) || value.some((v) => typeof v !== "string" || !/^[a-z0-9]+$/.test(v))) bad(`${what}: not a list of ids`);
  const list = value as string[];
  if (list.length === 0) bad(`${what}: empty`);
  if (list.some((v, i) => i > 0 && cmp(list[i - 1] as string, v) >= 0)) bad(`${what}: not sorted and unique`);
  return list;
}

/** Read a data file: the exact key set, sorted unique ids, and a hash that matches the rest. */
export function readFieldConditions(value: unknown): FieldConditions {
  if (typeof value !== "object" || value === null || Array.isArray(value)) bad("not an object");
  const raw = value as Record<string, unknown>;
  if (Object.keys(raw).sort().join() !== KEYS.join()) bad("unexpected key set");
  if (raw.schema_version !== 1) bad("unsupported schema_version");
  for (const key of ["format_id", "showdown_commit", "field_conditions_hash"] as const) {
    if (typeof raw[key] !== "string" || raw[key] === "") bad(`${key}: not a string`);
  }
  const sources = raw.sources;
  const shaped = Array.isArray(sources) && sources.every((s) => typeof s === "object" && s !== null && Object.keys(s).sort().join() === "path,sha256" && typeof s.path === "string" && typeof s.sha256 === "string");
  if (!shaped || (sources as { path: string }[]).length === 0) bad("sources: not a list of {path, sha256}");
  const list = sources as { path: string; sha256: string }[];
  if (list.some((s, i) => i > 0 && cmp((list[i - 1] as { path: string }).path, s.path) >= 0)) bad("sources: not sorted and unique");
  const table: FieldConditions = {
    schema_version: 1,
    showdown_commit: raw.showdown_commit as string,
    format_id: raw.format_id as string,
    sources: list,
    side_conditions: ids(raw.side_conditions, "side_conditions"),
    pseudo_weathers: ids(raw.pseudo_weathers, "pseudo_weathers"),
    field_conditions_hash: raw.field_conditions_hash as string,
  };
  const { field_conditions_hash: hash, ...body } = table;
  if (fieldConditionsHash(body) !== hash) bad("hash does not match the content");
  return table;
}
