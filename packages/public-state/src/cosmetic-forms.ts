// The cosmetic formes of the format's species that the engine-data table has no row for. The engine lists a species' cosmetic
// formes (Florges-Blue, Furfrou-Dandy, ...) apart from its species table, prints them under their own name in Team Preview and in
// every switch line, and gives them the base stats, types and abilities of their base species. The table is the engine's own
// answer, exported by `packages/showdown-bridge/scripts/export-cosmetic-forms.ts` to `fixtures/showdown/<format>/cosmetic-forms.json`
// and checked against a fresh export in the bridge's tests; no species is named here. A reader looks a species up in this table
// first and takes the base species' row, so no engine-data row (the encoder's index) is added or moved. The shown name is kept
// everywhere a name is printed or hashed; only an index, a prior or a roster entry is looked up by the base.
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

export class CosmeticFormsError extends Error {
  override name = "CosmeticFormsError";
}

export const COSMETIC_FORMS_FILE = "cosmetic-forms.json";

/** The fixtures directory of the engine exports, one subdirectory per format. */
export const COSMETIC_FORMS_ROOT = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "..", "fixtures", "showdown");

export interface CosmeticForms {
  schema_version: 1;
  showdown_commit: string;
  format_id: string;
  /** The engine-data hash of the table whose species the bases are in. */
  engine_data_hash: string;
  /** Form id -> base species id (keys sorted; no form is a species of the engine-data table). */
  forms: Record<string, string>;
}

const ID = /^[a-z0-9]+$/;
const HASH = /^[0-9a-f]{64}$/;
const KEYS = ["engine_data_hash", "format_id", "forms", "schema_version", "showdown_commit"];
const cmp = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0);
const bad = (message: string): never => {
  throw new CosmeticFormsError(message);
};
const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

/** Read a cosmetic-forms record: the exact key set, ids only, keys sorted and unique, no form that is its own base. */
export function readCosmeticForms(value: unknown): CosmeticForms {
  if (!isObject(value)) return bad("a cosmetic-forms record is an object");
  if (Object.keys(value).sort(cmp).join() !== KEYS.join()) bad("a cosmetic-forms record has the keys engine_data_hash, format_id, forms, schema_version, showdown_commit");
  if (value.schema_version !== 1) bad("a cosmetic-forms record has schema_version 1");
  if (typeof value.format_id !== "string" || !ID.test(value.format_id)) bad("a cosmetic-forms record's format_id is an id");
  if (typeof value.showdown_commit !== "string" || !/^[0-9a-f]{40}$/.test(value.showdown_commit)) bad("a cosmetic-forms record's showdown_commit is a commit hash");
  if (typeof value.engine_data_hash !== "string" || !HASH.test(value.engine_data_hash)) bad("a cosmetic-forms record's engine_data_hash is a SHA-256");
  const map = value.forms;
  if (!isObject(map)) return bad("forms is an object");
  const keys = Object.keys(map);
  if (keys.some((k, i) => i > 0 && cmp(keys[i - 1] as string, k) >= 0)) bad("forms: keys sorted and unique");
  for (const key of keys) {
    const base = map[key];
    if (!ID.test(key) || typeof base !== "string" || !ID.test(base)) bad("forms maps an id to an id");
    if (base === key) bad("forms lists only formes of another species");
    if (Object.hasOwn(map, base as string)) bad("forms: a base species is not itself a form");
  }
  return {
    schema_version: 1,
    showdown_commit: value.showdown_commit as string,
    format_id: value.format_id as string,
    engine_data_hash: value.engine_data_hash as string,
    forms: { ...(map as Record<string, string>) },
  };
}

/** The committed path of a format's table. */
export const cosmeticFormsPath = (formatId: string, root: string = COSMETIC_FORMS_ROOT): string => join(root, formatId, COSMETIC_FORMS_FILE);

/** The committed record of `formatId`. Fails closed: no committed table, or a table of another format, is a `CosmeticFormsError`. */
export function cosmeticFormsRecord(formatId: string, root: string = COSMETIC_FORMS_ROOT): CosmeticForms {
  let text: string;
  try {
    text = readFileSync(cosmeticFormsPath(formatId, root), "utf8");
  } catch {
    return bad("the format has no committed cosmetic-forms table");
  }
  const record = readCosmeticForms(JSON.parse(text));
  if (record.format_id !== formatId) bad("the cosmetic-forms table is another format's");
  return record;
}

/**
 * The committed table of `formatId` (form id -> base species id). With `commit` (the engine pin of the data the caller reads), a table
 * exported for another pin gives no formes, as the Python reader does: older engine data stays readable and a forme is then unknown,
 * as it was before the table existed. Without `commit` the table is the active one's, committed together with the pin.
 */
export function cosmeticForms(formatId: string, root: string = COSMETIC_FORMS_ROOT, commit?: string): Readonly<Record<string, string>> {
  const record = cosmeticFormsRecord(formatId, root);
  return Object.freeze(commit !== undefined && record.showdown_commit !== commit ? {} : record.forms);
}
