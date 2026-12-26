// The run's files outside its generations, and above all its changing records:
// the native event log and the JSON records in `native/`. They depend on each
// other (the log names the hash of a record), so they are read as one set.
//
// An archive of a generation holds them only as they were while it was the
// newest one. Taken later they could hold events of a generation two or more
// ahead, and the log's reader refuses a replay that goes back behind one: a run
// rebuilt from such an archive would be stuck. (Events of the next generation do
// no harm: its replay counts on from its last logged attempt.) So the push keeps
// a copy beside the run, in `<run-dir>.push/records/`, for as long as a
// generation is the newest. For one it missed there is the loop's own copy in
// `<run-dir>.records/`, taken before the next generation is played, when the loop
// was started with --keep-records; without either, its archive says so.

import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { generationName, isArchivedRunFile, isGrowingRunFile } from "@areneon/showdown-bridge";
import { newestGeneration, RunArchiveError, walk } from "./run-archive.ts";

/** Far above any record there is: what is larger is not one. */
export const MAX_RECORD_BYTES = 16 * 1024 * 1024;

/** Refuse a JSON record that is larger than any should be. */
export function checkRecordSize(bytes: Uint8Array): void {
  if (bytes.byteLength > MAX_RECORD_BYTES) throw new RunArchiveError("record_too_large");
}

/** The run's changing files, by path. */
export type RunRecords = ReadonlyMap<string, Buffer>;

/** The lock and files still being written. */
const HIDDEN = /(^|\/)\.[^/]+$/;
const PER_GENERATION = /^(metrics|native)\/g[0-9]{6}\.json$/;

/**
 * The run's files outside its generations and checkpoints. Refused with a file the archive has no place for (another
 * tool's, or a new one of the loop's): it would be missing after a rebuild without anybody noticing.
 */
export function runFiles(dir: string): string[] {
  const paths = readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    if (!entry.isDirectory()) return [entry.name];
    return entry.name === "generations" || entry.name === "checkpoints" ? [] : walk(dir, entry.name);
  });
  const visible = paths.filter((path) => !HIDDEN.test(path));
  if (visible.some((path) => !isArchivedRunFile(path, 0) && !PER_GENERATION.test(path))) throw new RunArchiveError("run_file_unknown");
  return visible;
}

export const EVENT_LOG = "backend-events.jsonl";
/** While this is there, the loop is in the middle of changing a record and the event log together. */
const BEING_CHANGED = "native/.own-model-check-next.json";

/** The run's changing files, by path; null when one was taken away while they were read. */
function readGrowing(dir: string): Map<string, Buffer> | null {
  if (existsSync(join(dir, BEING_CHANGED))) return null;
  const found = new Map<string, Buffer>();
  for (const path of runFiles(dir).filter(isGrowingRunFile)) {
    try {
      const bytes = readFileSync(join(dir, path));
      if (path !== EVENT_LOG) checkRecordSize(bytes);
      // A last line without its end is an append that a crash or this moment cut: the loop drops it as well.
      found.set(path, path === EVENT_LOG ? bytes.subarray(0, bytes.lastIndexOf(10) + 1) : bytes);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return null;
      throw error;
    }
  }
  return found;
}

/**
 * The run's changing files as they were at one moment. They depend on each other (the event log names the hash of a
 * record), so they are taken together, and only when two readings in a row agree.
 */
export async function growingFiles(dir: string, read = readGrowing, pause: () => Promise<unknown> = () => sleep(100)): Promise<Map<string, Buffer>> {
  let last = read(dir);
  for (let attempt = 0; attempt < 20; attempt += 1) {
    const before = last;
    const next = read(dir);
    if (before !== null && next !== null && before.size === next.size && [...next].every(([path, bytes]) => before.get(path)?.equals(bytes) === true)) return next;
    last = next;
    await pause();
  }
  throw new RunArchiveError("run_busy");
}

const recordsDir = (dir: string): string => join(`${dir}.push`, "records");
/** Where the loop keeps its own copies (`areneon_ml.loop.kept_records`): whole ones by the generation's name. */
export const loopRecordsDir = (dir: string): string => `${dir}.records`;

/** The copies of one generation's records, oldest first: `g000012-000003`. More than one is there only after a kill. */
function copies(dir: string, generation: number): string[] {
  const root = recordsDir(dir);
  return existsSync(root) ? readdirSync(root).filter((name) => name.startsWith(`${generationName(generation)}-`)).sort() : [];
}

/** The copy kept of the records while a generation was the newest, the push's own or else the loop's; null when there is none. */
export function keptRecords(dir: string, generation: number): RunRecords | null {
  const newest = copies(dir, generation).at(-1);
  const from = newest === undefined ? join(loopRecordsDir(dir), generationName(generation)) : join(recordsDir(dir), newest);
  if (!existsSync(from)) return null;
  const files = readdirSync(from, { recursive: true, withFileTypes: true }).filter((entry) => entry.isFile());
  return new Map(files.map((entry) => join(entry.parentPath, entry.name)).map((path) => [path.slice(from.length + 1), readFileSync(path)]));
}

const agree = (a: RunRecords | null, b: RunRecords): boolean => a !== null && a.size === b.size && [...b].every(([path, bytes]) => a.get(path)?.equals(bytes) === true);

/**
 * Keep the records as they are now with the newest generation, in place of an older copy of them. Called often: at every
 * look at the run and after every part. While they are being changed the older copy stays.
 */
export async function keepRecords(dir: string, read: () => Promise<RunRecords> = () => growingFiles(dir)): Promise<void> {
  const generation = newestGeneration(dir);
  if (generation === null) return;
  let records: RunRecords;
  try {
    records = await read();
  } catch (error) {
    if (error instanceof RunArchiveError && error.code === "run_busy") return;
    throw error;
  }
  // Committed meanwhile: what was read may be of the later one already.
  if (newestGeneration(dir) !== generation || agree(keptRecords(dir, generation), records)) return;
  const root = recordsDir(dir);
  mkdirSync(root, { recursive: true });
  const partial = mkdtempSync(join(root, ".partial-"));
  for (const [path, bytes] of records) {
    mkdirSync(dirname(join(partial, path)), { recursive: true });
    writeFileSync(join(partial, path), bytes, { flush: true });
  }
  // The new copy stands beside the old one before that goes: a kill at any moment leaves a whole one.
  const old = copies(dir, generation);
  const number = Number(old.at(-1)?.slice(-6) ?? -1) + 1;
  renameSync(partial, join(root, `${generationName(generation)}-${String(number).padStart(6, "0")}`));
  for (const name of old) rmSync(join(root, name), { recursive: true });
}

/** Drop the copies of the generations up to this one, the loop's too: they are in the bucket. */
export function dropRecords(dir: string, confirmed: number): void {
  const last = generationName(confirmed);
  for (const root of [recordsDir(dir), loopRecordsDir(dir)]) {
    if (!existsSync(root)) continue;
    // What the push has not finished is left from a kill; what the loop has not may be in the making.
    for (const name of readdirSync(root)) if (name.startsWith(".") ? root === recordsDir(dir) : name.slice(0, last.length) <= last) rmSync(join(root, name), { recursive: true, force: true });
  }
}
