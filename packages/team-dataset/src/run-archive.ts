// The results archive of a public training run: each committed generation as
// write-once objects under `results/<run_key>/` of the results bucket.
//
//   parts/<sha256>              one piece of a generation, compressed with zstd, named by its stored bytes
//   generations/g000012.json    the generation's RunArchiveIndex, written last
//   watch/000003.json           a RunWatchRecord: the hours used and the stop, if any
//                               A run may be stored without its games: the index then names them (`run-archive-without-games.ts`).
//   evaluations/progress-000000.json   what an evaluation of the run left beside it, in parts as well
//   stops/000003.json           the same record a second time, when it is the first with its stop
//   stops/<sha256>.json         the file of an accepted stop that holds the output of a check made by hand
//
// This module holds what the machine that writes and the one that reads share:
// the keys, the layout given to the object store client (these keys and nothing
// else, no overwrite), the refusals and the run directory. The files of one
// generation are packed in run-archive-pack.ts, the run's changing records are
// kept in run-archive-records.ts and the watchdog's in run-archive-watch.ts.
// Every refusal is a `RunArchiveError` with a code and a fixed message:
// no path, hash, key or credential is ever in one.

import { createHash } from "node:crypto";
import { existsSync, lstatSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { MAX_OBJECT_BYTES, type ObjectLayout } from "@areneon/object-store";
import { ARCHIVED_RUN_CONFIG, generationName, readTrainingRunConfig, runConfigHash, type TrainingRunConfig } from "@areneon/showdown-bridge";

export const RUN_ARCHIVE_REFUSALS = [
  "run_key_invalid",
  "run_invalid",
  "run_private",
  "run_unsupported",
  "run_file_unknown",
  "generation_invalid",
  "generation_changed",
  "generation_gap",
  "games_needed",
  "games_file_unknown",
  "games_rule_changed",
  "run_busy",
  "run_going",
  "push_running",
  "lock_unavailable",
  "record_too_large",
  "record_personal",
  "watch_invalid",
  "claim_invalid",
  "superseded",
  "not_claimed",
  "part_mismatch",
  "index_invalid",
  "index_mismatch",
  "confirmed_lost",
  "delete_allowed",
  "output_exists",
  "evaluation_private",
  "evaluation_running",
  "evaluation_unfinished",
  "evaluation_changed",
  "evaluation_invalid",
  "nothing_stored",
  "part_missing",
  "config_mismatch",
  "sheet_config_mismatch",
  "watch_missing",
  "records_missing",
  "file_mismatch",
  "write_failed",
  "provenance_failed",
] as const;
export type RunArchiveRefusal = (typeof RUN_ARCHIVE_REFUSALS)[number];

const MESSAGES: Readonly<Record<RunArchiveRefusal, string>> = {
  run_key_invalid: "the run key is not a valid run key",
  run_invalid: "the run directory holds no valid run config",
  run_private: "a private run is never archived in the results bucket",
  run_unsupported: "a population run is not supported",
  run_file_unknown: "the run directory holds a file no archive would keep, so a rebuilt run could not go on",
  generation_invalid: "a committed generation is incomplete or holds something other than plain files",
  generation_changed: "a committed generation's files are not the ones its manifest or a checkpoint's name states",
  generation_gap: "the generations are not without a gap from 0",
  games_needed: "a run with search distillation reads the games of earlier generations again, so it cannot be stored without them",
  games_file_unknown: "a generation holds a file that is not on the list of those without games, so it may hold some; nothing of it was stored",
  games_rule_changed: "generations of this run are stored with their games already, so this run goes on being stored with them: push without --without-games, or start a new run",
  run_busy: "the run's records were changing while they were read; try again",
  run_going: "the run or its watchdog is still going: end it first",
  push_running: "another push of this run is going on on this machine",
  lock_unavailable: "the push could not lock its directory: it needs the flock command and a local Linux file system",
  record_too_large: "a JSON record in the run's native/ directory, or a line of another file, is larger than any should be",
  record_personal: "a file of the run names a home directory or this machine's user",
  watch_invalid: "the watchdog's state of this run, or a stored record of it, cannot be read or is not this run's",
  claim_invalid: "a claim on this run, in the bucket or on this machine, cannot be read, is not this run's or is missing",
  superseded: "another machine went on with this run, so this one ends it here; nothing in the bucket is harmed",
  not_claimed: "a machine has claimed this run, and this copy of it has no claim, so nothing is stored from here; only if no machine plays the run any more, give `claim` first: it would end the run there",
  part_mismatch: "a stored part is not the bytes its name states",
  index_invalid: "a stored index is not a valid RunArchiveIndex of its generation",
  index_mismatch: "the bucket holds another archive of this generation",
  confirmed_lost: "the bucket no longer holds an index that was confirmed; nothing counts as confirmed any more",
  delete_allowed: "the credential may delete objects; give the machine one that may only put, get, head and list",
  evaluation_private: "an evaluation is not proven to be of this run on synthetic teams, so it is taken for a private one; name its team dataset with --evaluation-dataset if it is synthetic",
  evaluation_running: "an evaluation is still writing its results",
  evaluation_unfinished: "an evaluation was begun and did not finish: run it again, or remove what it left (a hidden .partial directory)",
  evaluation_changed: "the results of an evaluation are not the ones its manifest or an earlier stored copy names",
  evaluation_invalid: "a stored evaluation cannot be read, is not this run's, or one of its copies is missing",
  output_exists: "the output path already exists; a run is rebuilt in a fresh directory only",
  nothing_stored: "the bucket holds no complete generation of this run",
  part_missing: "a part an index names is not in the bucket",
  config_mismatch: "the archived run config is not the one the indexes name",
  sheet_config_mismatch: "the run's sheet configuration is not the one this checkout makes from its config: is this the run's commit?",
  watch_missing: "the bucket holds no record of the watchdog, so the hours used and a stop are not known; give --read-only to look at the run",
  records_missing: "the newest generation was archived without the run's records, so the run cannot go on from it",
  file_mismatch: "an unpacked file does not have the size and hash its index states",
  write_failed: "the run could not be written to the local disk",
  provenance_failed: "the rebuilt run does not pass the provenance check",
};

export class RunArchiveError extends Error {
  override name = "RunArchiveError";
  readonly code: RunArchiveRefusal;

  /** `detail` is for a number the reader has to act on; never a hash or a value of the run, and no path but the name of an output the caller gave. */
  constructor(code: RunArchiveRefusal, detail = "") {
    super(`run archive refused: ${MESSAGES[code]}${detail}`);
    this.code = code;
  }
}

/** The size of a piece before compression: far enough under the store's ceiling that no piece can compress to more. */
export const SEGMENT_BYTES = MAX_OBJECT_BYTES / 2;
export const ZSTD_LEVEL = 3;

const RUN_KEY = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/;
const HASH = /^[0-9a-f]{64}$/;
const WATCH_NAME = /^[0-9]{6}\.json$/;
/** The roots beside a run whose evaluations are kept: `<run>.progress`, `<run>.progress-<word>`, `<run>.plateau` and `<run>.campaign`. */
export const EVALUATION_ROOT = /^(?:progress(?:-[a-z0-9]{1,32})?|plateau|campaign)$/;
/** An accepted stop's own file, beside the records of the stops. */
const ACCEPTED_NAME = /^[0-9a-f]{64}\.json$/;
const EVALUATION_NAME = /^(?:progress(?:-[a-z0-9]{1,32})?|plateau|campaign)-[0-9]{6}\.json$/;
const INDEX_NAME = /^g[0-9]{6}\.json$/;

export const resultsPrefix = (runKey: string): string => {
  if (!RUN_KEY.test(runKey)) throw new RunArchiveError("run_key_invalid");
  return `results/${runKey}/`;
};
export const partsPrefix = (runKey: string): string => `${resultsPrefix(runKey)}parts/`;
export const indexesPrefix = (runKey: string): string => `${resultsPrefix(runKey)}generations/`;
export const watchPrefix = (runKey: string): string => `${resultsPrefix(runKey)}watch/`;
export const watchKey = (runKey: string, sequence: number): string => `${watchPrefix(runKey)}${String(sequence).padStart(6, "0")}.json`;
export const evaluationsPrefix = (runKey: string): string => `${resultsPrefix(runKey)}evaluations/`;
export const evaluationKey = (runKey: string, root: string, sequence: number): string => `${evaluationsPrefix(runKey)}${root}-${String(sequence).padStart(6, "0")}.json`;
export const stopsPrefix = (runKey: string): string => `${resultsPrefix(runKey)}stops/`;
export const stopKey = (runKey: string, sequence: number): string => `${stopsPrefix(runKey)}${String(sequence).padStart(6, "0")}.json`;
export const acceptedStopKey = (runKey: string, hash: string): string => `${stopsPrefix(runKey)}${hash}.json`;
export const partKey = (runKey: string, hash: string): string => `${partsPrefix(runKey)}${hash}`;
export const indexKey = (runKey: string, generation: number): string => `${indexesPrefix(runKey)}${generationName(generation)}.json`;
export const claimsPrefix = (runKey: string): string => `${resultsPrefix(runKey)}claims/`;
export const claimKey = (runKey: string, claim: number): string => `${claimsPrefix(runKey)}${String(claim).padStart(6, "0")}.json`;
/** A key no archive ever holds: what the check of the machine's credential asks to delete. */
export const deleteProbeKey = (runKey: string): string => `${resultsPrefix(runKey)}delete-probe`;

/** What a run's archive admits through the shared client: its parts, indexes, watch records and claims, their listing prefixes, no overwrite. */
export function runArchiveLayout(runKey: string): ObjectLayout {
  const parts = partsPrefix(runKey);
  const indexes = indexesPrefix(runKey);
  const watch = watchPrefix(runKey);
  const stops = stopsPrefix(runKey);
  const claims = claimsPrefix(runKey);
  const evaluations = evaluationsPrefix(runKey);
  return {
    allowsKey: (key) =>
      [watch, stops, claims].some((prefix) => key.startsWith(prefix) && WATCH_NAME.test(key.slice(prefix.length))) ||
      (key.startsWith(stops) && ACCEPTED_NAME.test(key.slice(stops.length))) ||
      (key.startsWith(evaluations) && EVALUATION_NAME.test(key.slice(evaluations.length))) ||
      (key.startsWith(parts) && HASH.test(key.slice(parts.length))) || (key.startsWith(indexes) && INDEX_NAME.test(key.slice(indexes.length))),
    allowsListPrefix: (prefix) => [parts, indexes, watch, stops, claims, evaluations].includes(prefix),
    overwriteKey: null,
  };
}

export const sha256Of = (bytes: Uint8Array): string => createHash("sha256").update(bytes).digest("hex");

// ---------------------------------------------------------------------------
// The run directory.

export interface ArchivedRun {
  readonly dir: string;
  readonly runKey: string;
  readonly configHash: string;
}

export const parse = (path: string): unknown => JSON.parse(readFileSync(path, "utf8"));

/** The run in a directory, held to the rules of a public single-lineage run. */
export async function openRun(dir: string): Promise<ArchivedRun> {
  let raw: unknown;
  try {
    raw = parse(join(dir, ARCHIVED_RUN_CONFIG));
  } catch {
    throw new RunArchiveError("run_invalid");
  }
  // Read before the contract's reader, so that a private run is always named as one. A run with public teams is one too: they are other people's.
  if (/"(?:private_pool|public_teams)"\s*:/.test(JSON.stringify(raw)) || String((raw as { lineage_id?: unknown } | null)?.lineage_id).startsWith("private-")) throw new RunArchiveError("run_private");
  let config: TrainingRunConfig;
  try {
    config = readTrainingRunConfig(raw);
  } catch {
    throw new RunArchiveError("run_invalid");
  }
  if (config.population !== undefined) throw new RunArchiveError("run_unsupported");
  return { dir, runKey: config.seeds.run_key, configHash: await runConfigHash(config) };
}

/** The newest committed generation, or null before there is one; the directories must run from 0 without a gap. */
export function newestGeneration(dir: string): number | null {
  const root = join(dir, "generations");
  if (!existsSync(root)) return null;
  const names = readdirSync(root).filter((name) => !name.startsWith(".")).sort();
  if (names.some((name, at) => name !== generationName(at))) throw new RunArchiveError("generation_gap");
  return names.length === 0 ? null : names.length - 1;
}

/** Every plain file under a directory of the run, as paths in the run; anything else (a link, a device) is refused. */
export function walk(dir: string, prefix: string): string[] {
  return readdirSync(join(dir, prefix)).flatMap((name) => {
    const path = `${prefix}/${name}`;
    const stat = lstatSync(join(dir, path));
    if (stat.isDirectory()) return walk(dir, path);
    if (!stat.isFile()) throw new RunArchiveError("generation_invalid");
    return [path];
  });
}
