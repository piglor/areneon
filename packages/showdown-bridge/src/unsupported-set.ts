// The ids the native engine does not support, per format, as a reviewed record, and the pure restriction of a
// team vocabulary by it. The generator draws only from the vocabulary, so a vocabulary without these ids yields
// teams the native engine can play, and every table derived against that vocabulary (usage weights, role sets,
// the generator-matched prior) leaves them out too. The record holds no game rule: it lists what is not yet
// ported, and it shrinks as the native engine learns the ids. A format without a record is not restricted (the
// vocabulary keeps every byte and hash).
//
//   config/teams/<format>/native-unsupported.json
//   { "schema_version": 1, "format_id": ..., "species": [...], "items": [...], "moves": [...], "abilities": [...] }

import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import type { TeamVocabulary } from "@areneon/schema/types/v1/team-vocabulary.ts";

export class UnsupportedSetError extends Error {
  override name = "UnsupportedSetError";
}

export interface UnsupportedSet {
  schema_version: 1;
  format_id: string;
  species: string[];
  items: string[];
  moves: string[];
  abilities: string[];
}

export const UNSUPPORTED_SET_FILE = "native-unsupported.json";
export const TEAMS_CONFIG_ROOT = fileURLToPath(new URL("../../../config/teams", import.meta.url));

const KEYS = ["abilities", "format_id", "items", "moves", "schema_version", "species"];
const ID = /^[a-z0-9]{1,64}$/;

const bad = (message: string): never => {
  throw new UnsupportedSetError(`${UNSUPPORTED_SET_FILE}: ${message}`);
};

function idList(value: unknown, what: string): string[] {
  if (!Array.isArray(value)) return bad(`${what}: not a list`);
  const ids = value.map((v) => (typeof v === "string" && ID.test(v) ? v : bad(`${what}: an entry is not an id`)));
  for (let i = 1; i < ids.length; i++) if ((ids[i - 1] as string) >= (ids[i] as string)) bad(`${what}: not sorted and unique`);
  return ids;
}

/** Read a record, refusing any shape it does not know. */
export function readUnsupportedSet(value: unknown, formatId: string): UnsupportedSet {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return bad("not an object");
  const raw = value as Record<string, unknown>;
  if (Object.keys(raw).sort().join(",") !== KEYS.join(",")) bad("keys are not the closed set");
  if (raw.schema_version !== 1) bad("schema_version is not 1");
  if (raw.format_id !== formatId) bad("the record is for another format");
  return {
    schema_version: 1,
    format_id: formatId,
    species: idList(raw.species, "species"),
    items: idList(raw.items, "items"),
    moves: idList(raw.moves, "moves"),
    abilities: idList(raw.abilities, "abilities"),
  };
}

/** The format's record, or undefined when it has none. */
export function loadUnsupportedSet(formatId: string, root: string = TEAMS_CONFIG_ROOT): UnsupportedSet | undefined {
  const path = join(root, formatId, UNSUPPORTED_SET_FILE);
  if (!existsSync(path)) return undefined;
  return readUnsupportedSet(JSON.parse(readFileSync(path, "utf8")), formatId);
}

/**
 * The vocabulary without the listed ids: the items, the species (and a Mega whose required item is listed), the
 * moves and abilities of each entry. An entry left with no ability or no move is dropped. A listed id the
 * vocabulary does not hold is refused: a stale record would hide a typo.
 */
export function restrictVocabulary(vocabulary: TeamVocabulary, unsupported: UnsupportedSet): TeamVocabulary {
  const species = new Set(unsupported.species);
  const items = new Set(unsupported.items);
  const moves = new Set(unsupported.moves);
  const abilities = new Set(unsupported.abilities);
  const seen = {
    species: new Set<string>(),
    items: new Set<string>(),
    moves: new Set<string>(),
    abilities: new Set<string>(),
  };
  const roster: TeamVocabulary["roster"] = [];
  for (const entry of vocabulary.roster) {
    for (const m of entry.moves) if (moves.has(m)) seen.moves.add(m);
    for (const a of entry.abilities) if (abilities.has(a)) seen.abilities.add(a);
    if (species.has(entry.id)) {
      seen.species.add(entry.id);
      continue;
    }
    const kept = { ...entry, abilities: entry.abilities.filter((a) => !abilities.has(a)), moves: entry.moves.filter((m) => !moves.has(m)) };
    if (kept.abilities.length === 0 || kept.moves.length === 0) continue;
    if (entry.required_item !== undefined && items.has(entry.required_item)) continue;
    roster.push(kept as TeamVocabulary["roster"][number]);
  }
  for (const i of vocabulary.items) if (items.has(i)) seen.items.add(i);
  for (const kind of ["species", "items", "moves", "abilities"] as const) {
    if (seen[kind].size !== unsupported[kind].length) bad(`${kind}: an id is not in the vocabulary`);
  }
  return { ...vocabulary, items: vocabulary.items.filter((i) => !items.has(i)), roster };
}
