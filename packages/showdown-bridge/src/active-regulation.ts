// The active regulation (`config/regulation/active.json`): the one reviewed record that names the live format, its
// open-sheet variant and the regulation label. TypeScript, Python (`areneon_ml.regulation`) and Rust
// (the Rust loop crate, `active`) read this same file, so a regulation switch is a change to one record and no source
// file. Imports Node built-ins only. A record that is not exactly this shape is a typed failure.

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

export class ActiveRegulationError extends Error {
  override name = "ActiveRegulationError";
}

export interface ActiveRegulation {
  /** The Showdown format id the closed-sheet runs play (`rules/formats/<id>.json`). */
  format_id: string;
  /** The engine's open-sheet variant of that format. */
  open_format_id: string;
  /** The regulation label of both formats. */
  regulation: string;
}

export const ACTIVE_REGULATION_SCHEMA_VERSION = 1;
export const ACTIVE_REGULATION_FILE = fileURLToPath(new URL("../../../config/regulation/active.json", import.meta.url));

const FORMAT_ID = /^[a-z0-9]{1,64}$/;
const REGULATION = /^[A-Za-z0-9][A-Za-z0-9-]{0,15}$/;
export const ACTIVE_REGULATION_RECORD_PATH = "config/regulation/active.json";
const KEYS = ["format_id", "open_format_id", "regulation", "schema_version"];

/** Parses and checks the record text; any other shape throws `ActiveRegulationError` naming the record's repo path. */
export function parseActiveRegulation(text: string): ActiveRegulation {
  try {
    return parse(text);
  } catch (error) {
    if (error instanceof ActiveRegulationError) {
      throw new ActiveRegulationError(`${ACTIVE_REGULATION_RECORD_PATH}: ${error.message}`);
    }
    throw error;
  }
}

function parse(text: string): ActiveRegulation {
  let value: unknown;
  let versionSource: string | undefined;
  try {
    // The source text tells `1` from `1.0` and `1e0`, which parse to the same number; only an integer literal is accepted.
    value = JSON.parse(text, (key: string, v: unknown, context?: { source?: string }) => {
      if (key === "schema_version") versionSource = context?.source;
      return v;
    });
  } catch {
    throw new ActiveRegulationError("the active regulation record is not JSON");
  }
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new ActiveRegulationError("the active regulation record is not an object");
  }
  const record = value as Record<string, unknown>;
  if (Object.keys(record).sort().join() !== KEYS.join()) {
    throw new ActiveRegulationError("the active regulation record does not have exactly its fields");
  }
  const integerOne = versionSource === String(ACTIVE_REGULATION_SCHEMA_VERSION);
  if (record.schema_version !== ACTIVE_REGULATION_SCHEMA_VERSION || !integerOne) {
    throw new ActiveRegulationError("the active regulation record has an unknown schema_version");
  }
  const id = (field: string, pattern: RegExp): string => {
    const v = record[field];
    if (typeof v !== "string" || !pattern.test(v)) {
      throw new ActiveRegulationError(`the active regulation record has a malformed ${field}`);
    }
    return v;
  };
  const format_id = id("format_id", FORMAT_ID);
  const open_format_id = id("open_format_id", FORMAT_ID);
  const regulation = id("regulation", REGULATION);
  if (format_id === open_format_id) {
    throw new ActiveRegulationError("the active regulation record names one format for both sheets");
  }
  return { format_id, open_format_id, regulation };
}

export function readActiveRegulation(file: string = ACTIVE_REGULATION_FILE): ActiveRegulation {
  return parseActiveRegulation(readFileSync(file, "utf8"));
}

const ACTIVE = readActiveRegulation();

/** The format every run, fixture capture and gate plays today. */
export const ACTIVE_FORMAT: string = ACTIVE.format_id;
/** The engine's open-sheet variant of `ACTIVE_FORMAT`. */
export const ACTIVE_OPEN_FORMAT: string = ACTIVE.open_format_id;
export const ACTIVE_REGULATION: string = ACTIVE.regulation;
