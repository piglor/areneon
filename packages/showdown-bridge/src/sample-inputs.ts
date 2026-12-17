// The golden data the shared contract samples read, frozen at the sample commit (`fixtures/contracts/sample-inputs/`).
// A bump of the live engine re-captures the live golden fixtures; these copies never move with it, so no sample byte does.
// Each file is checked against its recorded SHA-256 on every read. Imports no live-golden path; the only engine it
// touches is the one it is handed.

import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import type { Engine, PokemonSet } from "./engine.ts";
import { GOLDEN_FORMAT, GOLDEN_SEED, firstLegal } from "./golden.ts";
import type { MoveClassTable } from "./move-classes.ts";
import { type BattleRecord, runBattle } from "./runner.ts";

export class SampleInputsError extends Error {
  override name = "SampleInputsError";
}

/** The frozen inputs, by file name: the synthetic team, the team vocabulary and its summary, the move classes and the engine-data v2 table. */
export const SAMPLE_INPUT_NAMES = [
  "engine-data-2.json",
  "move-classes.json",
  "synthetic-team.json",
  "team-vocabulary.json",
  "team-vocabulary.summary.json",
] as const;

export type SampleInputName = (typeof SAMPLE_INPUT_NAMES)[number];

export interface SampleInputsRecord {
  schema_version: 1;
  /** The Showdown commit the inputs were taken at (the sample commit). */
  showdown_commit: string;
  /** The SHA-256 of each input file's bytes. */
  files: Record<SampleInputName, string>;
}

export const SAMPLE_INPUTS_DIR = fileURLToPath(new URL("../../../fixtures/contracts/sample-inputs", import.meta.url));
export const SAMPLE_INPUTS_MANIFEST = join(SAMPLE_INPUTS_DIR, "manifest.json");

const KEYS = ["files", "schema_version", "showdown_commit"];
const isHex = (v: unknown, length: number): v is string => typeof v === "string" && new RegExp(`^[0-9a-f]{${length}}$`).test(v);

/** Parses and checks the record text; any other shape throws `SampleInputsError`. */
export function parseSampleInputs(text: string): SampleInputsRecord {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    throw new SampleInputsError("the sample inputs record is not JSON");
  }
  if (typeof value !== "object" || value === null || Array.isArray(value)) throw new SampleInputsError("the sample inputs record is not an object");
  const record = value as Record<string, unknown>;
  if (Object.keys(record).sort().join() !== KEYS.join()) throw new SampleInputsError("the sample inputs record does not have exactly its fields");
  if (record.schema_version !== 1) throw new SampleInputsError("the sample inputs record has an unknown schema_version");
  if (!isHex(record.showdown_commit, 40)) throw new SampleInputsError("the sample inputs record has a malformed showdown_commit");
  const files = record.files;
  if (typeof files !== "object" || files === null || Array.isArray(files)) throw new SampleInputsError("the sample inputs record has no file list");
  if (Object.keys(files).sort().join() !== [...SAMPLE_INPUT_NAMES].sort().join()) throw new SampleInputsError("the sample inputs record does not list exactly the inputs");
  for (const hash of Object.values(files)) if (!isHex(hash, 64)) throw new SampleInputsError("the sample inputs record has a malformed file hash");
  return { schema_version: 1, showdown_commit: record.showdown_commit, files: files as Record<SampleInputName, string> };
}

/** The bytes of one frozen input as text; refuses a name that is not an input and a file whose hash moved. */
export function readSampleInput(name: string, dir: string = SAMPLE_INPUTS_DIR): string {
  const record = parseSampleInputs(readFileSync(join(dir, "manifest.json"), "utf8"));
  if (!(SAMPLE_INPUT_NAMES as readonly string[]).includes(name)) throw new SampleInputsError("the name is not a frozen sample input");
  const bytes = readFileSync(join(dir, name));
  if (createHash("sha256").update(bytes).digest("hex") !== record.files[name as SampleInputName]) {
    throw new SampleInputsError(`the frozen sample input ${name} does not match its recorded hash`);
  }
  return bytes.toString("utf8");
}

/** The synthetic team both sides of the sample battle bring. */
export function sampleSyntheticTeam(dir: string = SAMPLE_INPUTS_DIR): PokemonSet[] {
  return JSON.parse(readSampleInput("synthetic-team.json", dir)) as PokemonSet[];
}

/** The move classes the samples are built from. */
export function sampleMoveClasses(dir: string = SAMPLE_INPUTS_DIR): MoveClassTable {
  return JSON.parse(readSampleInput("move-classes.json", dir)) as MoveClassTable;
}

/** The complete team vocabulary the samples are built from (as parsed JSON, not yet read through its reader). */
export function sampleTeamVocabulary(dir: string = SAMPLE_INPUTS_DIR): unknown {
  return JSON.parse(readSampleInput("team-vocabulary.json", dir));
}

/** Replay the golden battle on `engine` with the frozen synthetic team. */
export function sampleGoldenBattle(engine: Engine, dir: string = SAMPLE_INPUTS_DIR): Promise<BattleRecord> {
  const team = sampleSyntheticTeam(dir);
  return runBattle({
    engine,
    formatId: GOLDEN_FORMAT,
    seed: GOLDEN_SEED,
    teams: { p1: team, p2: team },
    actors: { p1: firstLegal, p2: firstLegal },
  });
}
