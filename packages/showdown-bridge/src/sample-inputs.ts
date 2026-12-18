// The golden data, the team pastes and the format id the shared contract samples read, frozen at the sample commit
// (`fixtures/contracts/sample-inputs/`). A bump of the live engine re-captures the live golden fixtures and a switch of the
// active format changes the live team pastes; these copies never move with either, so no sample byte does.
// Each file is checked against its recorded SHA-256 on every read. Imports no live-golden path; the only engine it
// touches is the one it is handed.

import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import type { Engine, PokemonSet } from "./engine.ts";
import { GOLDEN_SEED, firstLegal } from "./golden.ts";
import type { MoveClassTable } from "./move-classes.ts";
import { type BattleRecord, runBattle } from "./runner.ts";
import { teamHash } from "./team-class.ts";
import { importPaste } from "./teams.ts";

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
  /** The format the samples are captured for: it names the frozen engine's format, whatever the active format is. */
  format_id: string;
  /** The SHA-256 of each input file's bytes. */
  files: Record<SampleInputName, string>;
  /** The SHA-256 of each frozen team paste (`teams/<name>`). */
  teams: Record<string, string>;
}

export const SAMPLE_INPUTS_DIR = fileURLToPath(new URL("../../../fixtures/contracts/sample-inputs", import.meta.url));
export const SAMPLE_INPUTS_MANIFEST = join(SAMPLE_INPUTS_DIR, "manifest.json");

const KEYS = ["files", "format_id", "schema_version", "showdown_commit", "teams"];
const FORMAT_ID = /^[a-z0-9]{1,64}$/;
const PASTE_NAME = /^[a-z0-9]+(-[a-z0-9]+)*\.txt$/;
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
  if (typeof record.format_id !== "string" || !FORMAT_ID.test(record.format_id)) throw new SampleInputsError("the sample inputs record has a malformed format_id");
  const teams = record.teams;
  if (typeof teams !== "object" || teams === null || Array.isArray(teams) || Object.keys(teams).length === 0) throw new SampleInputsError("the sample inputs record has no team list");
  for (const [name, hash] of Object.entries(teams)) {
    if (!PASTE_NAME.test(name)) throw new SampleInputsError("the sample inputs record names a team paste that is not a plain file name");
    if (!isHex(hash, 64)) throw new SampleInputsError("the sample inputs record has a malformed team hash");
  }
  return { schema_version: 1, showdown_commit: record.showdown_commit, format_id: record.format_id, files: files as Record<SampleInputName, string>, teams: teams as Record<string, string> };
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

/** The format the samples are captured for (the frozen record's `format_id`); never the active format. */
export const SAMPLE_FORMAT: string = parseSampleInputs(readFileSync(SAMPLE_INPUTS_MANIFEST, "utf8")).format_id;

/** The frozen team pastes, by file name. */
export function sampleTeamFiles(dir: string = SAMPLE_INPUTS_DIR): string[] {
  return Object.keys(parseSampleInputs(readFileSync(join(dir, "manifest.json"), "utf8")).teams).sort();
}

/** One frozen team paste as text; refuses a name that is not one and a file whose hash moved. */
export function sampleTeamPaste(name: string, dir: string = SAMPLE_INPUTS_DIR): string {
  const { teams } = parseSampleInputs(readFileSync(join(dir, "manifest.json"), "utf8"));
  if (!Object.hasOwn(teams, name)) throw new SampleInputsError("the name is not a frozen sample team");
  const bytes = readFileSync(join(dir, "teams", name));
  if (createHash("sha256").update(bytes).digest("hex") !== teams[name]) throw new SampleInputsError(`the frozen sample team ${name} does not match its recorded hash`);
  return bytes.toString("utf8");
}

/** The hashes of the synthetic teams there are for the samples: the frozen synthetic team and every frozen paste. */
export function sampleSyntheticFixtureHashes(engine: Engine, dir: string = SAMPLE_INPUTS_DIR): Set<string> {
  const sets = sampleTeamFiles(dir).map((file) => importPaste(engine, sampleTeamPaste(file, dir)));
  return new Set([sampleSyntheticTeam(dir), ...sets].map(teamHash));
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
    formatId: SAMPLE_FORMAT,
    seed: GOLDEN_SEED,
    teams: { p1: team, p2: team },
    actors: { p1: firstLegal, p2: firstLegal },
  });
}
