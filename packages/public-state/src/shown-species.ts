// The species the pinned engine announces a Pokemon as (#1757). The engine prints a few formes as another species in Team
// Preview and in every switch line until a reveal (its `Pokemon.getUpdatedDetails`): a Greninja-Bond is shown as Greninja until
// Battle Bond activates. The table is the engine's own answer for every species of the format's mod, exported by
// `packages/showdown-bridge/scripts/export-shown-species.ts` to `fixtures/showdown/<format>/shown-species.json` and checked
// against a fresh export in the bridge's tests; no species is named here. Readers use it where the team as built meets what
// the channel shows: the sheet layer (a sheet lists the team as built) and the belief (a previewed species may be a hidden forme).
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

export class ShownSpeciesError extends Error {
  override name = "ShownSpeciesError";
}

export const SHOWN_SPECIES_FILE = "shown-species.json";

/** The fixtures directory of the engine exports, one subdirectory per format. */
export const SHOWN_SPECIES_ROOT = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "..", "fixtures", "showdown");

export interface ShownSpecies {
  schema_version: 1;
  showdown_commit: string;
  format_id: string;
  /** Species id -> the species id the engine shows it as, for every species shown as another one (keys sorted). */
  shown_as: Record<string, string>;
}

const ID = /^[a-z0-9]+$/;
const KEYS = ["format_id", "schema_version", "showdown_commit", "shown_as"];
const cmp = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0);
const bad = (message: string): never => {
  throw new ShownSpeciesError(message);
};
const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

/** Read a shown-species record: the exact key set, ids only, keys sorted and unique, no species shown as itself. */
export function readShownSpecies(value: unknown): ShownSpecies {
  if (!isObject(value)) return bad("a shown-species record is an object");
  if (Object.keys(value).sort(cmp).join() !== KEYS.join()) bad("a shown-species record has the keys format_id, schema_version, showdown_commit, shown_as");
  if (value.schema_version !== 1) bad("a shown-species record has schema_version 1");
  if (typeof value.format_id !== "string" || !ID.test(value.format_id)) bad("a shown-species record's format_id is an id");
  if (typeof value.showdown_commit !== "string" || !/^[0-9a-f]{40}$/.test(value.showdown_commit)) bad("a shown-species record's showdown_commit is a commit hash");
  const map = value.shown_as;
  if (!isObject(map)) return bad("shown_as is an object");
  const keys = Object.keys(map);
  if (keys.some((k, i) => i > 0 && cmp(keys[i - 1] as string, k) >= 0)) bad("shown_as: keys sorted and unique");
  for (const key of keys) {
    const shown = map[key];
    if (!ID.test(key) || typeof shown !== "string" || !ID.test(shown)) bad("shown_as maps an id to an id");
    if (shown === key) bad("shown_as lists only species shown as another species");
  }
  return { schema_version: 1, showdown_commit: value.showdown_commit as string, format_id: value.format_id as string, shown_as: { ...(map as Record<string, string>) } };
}

/** The committed path of a format's table. */
export const shownSpeciesPath = (formatId: string, root: string = SHOWN_SPECIES_ROOT): string => join(root, formatId, SHOWN_SPECIES_FILE);

/**
 * The committed table of `formatId` (species id -> the species id the engine shows it as). Fails closed: a format with no
 * committed table, or a table of another format, is a `ShownSpeciesError`, never an empty table.
 */
export function shownSpecies(formatId: string, root: string = SHOWN_SPECIES_ROOT): Readonly<Record<string, string>> {
  let text: string;
  try {
    text = readFileSync(shownSpeciesPath(formatId, root), "utf8");
  } catch {
    return bad("the format has no committed shown-species table");
  }
  const record = readShownSpecies(JSON.parse(text));
  if (record.format_id !== formatId) bad("the shown-species table is another format's");
  return Object.freeze(record.shown_as);
}
