// The engine the shared contract samples are captured and checked against (`fixtures/contracts/sample-engine.json`).
// It is a fixed commit with its own build (`make sample-engine`, under `.tmp/sample-engine`), never the live pin, so a
// change of the live engine pin does not change a sample. (The team pastes, the mechanics config and the format id the
// samples use still follow the active format.) Imports no other Areneon module but the
// engine loader. A record that is not exactly this shape is a typed failure.

import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { type Engine, loadEngine } from "./engine.ts";

export class SampleEngineError extends Error {
  override name = "SampleEngineError";
}

export interface SampleEngineRecord {
  schema_version: 1;
  /** The Showdown commit the samples are captured at. */
  showdown_commit: string;
  /** The hash of the engine data that commit exports for the golden format. */
  engine_data_hash: string;
  /** The hash of the team vocabulary derived from it. */
  vocabulary_hash: string;
}

export const SAMPLE_ENGINE_FILE = fileURLToPath(new URL("../../../fixtures/contracts/sample-engine.json", import.meta.url));

/** Where `make sample-engine` builds the frozen engine (an absolute directory in `ARENEON_SAMPLE_ENGINE_DIR` overrides it). */
export const SAMPLE_ENGINE_DIR =
  process.env.ARENEON_SAMPLE_ENGINE_DIR ?? fileURLToPath(new URL("../../../.tmp/sample-engine/pokemon-showdown", import.meta.url));

const KEYS = ["engine_data_hash", "schema_version", "showdown_commit", "vocabulary_hash"];

/** Parses and checks the record text; any other shape throws `SampleEngineError`. */
export function parseSampleEngine(text: string): SampleEngineRecord {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    throw new SampleEngineError("the sample engine record is not JSON");
  }
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new SampleEngineError("the sample engine record is not an object");
  }
  const record = value as Record<string, unknown>;
  if (Object.keys(record).sort().join() !== KEYS.join()) {
    throw new SampleEngineError("the sample engine record does not have exactly its fields");
  }
  if (record.schema_version !== 1) throw new SampleEngineError("the sample engine record has an unknown schema_version");
  const hex = (field: string, length: number): string => {
    const v = record[field];
    if (typeof v !== "string" || !new RegExp(`^[0-9a-f]{${length}}$`).test(v)) {
      throw new SampleEngineError(`the sample engine record has a malformed ${field}`);
    }
    return v;
  };
  return {
    schema_version: 1,
    showdown_commit: hex("showdown_commit", 40),
    engine_data_hash: hex("engine_data_hash", 64),
    vocabulary_hash: hex("vocabulary_hash", 64),
  };
}

/** The commit every contract sample names as its engine (read when asked: the record is a fixture, absent from an image that only imports the package). */
export const sampleShowdownCommit = (): string => parseSampleEngine(readFileSync(SAMPLE_ENGINE_FILE, "utf8")).showdown_commit;

/** Load the frozen engine build; refuses a missing build (`SampleEngineError`) or a checkout at any other commit (`EngineError`). */
export function loadSampleEngine(dir: string = SAMPLE_ENGINE_DIR): Engine {
  if (!existsSync(join(dir, "dist", "sim", "index.js"))) {
    throw new SampleEngineError("the frozen sample engine is not built; run `make sample-engine`");
  }
  return loadEngine(dir, sampleShowdownCommit());
}
