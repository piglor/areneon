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
// generation is the newest; one that was missed has none, and its archive says so.

import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { userInfo } from "node:os";
import { dirname, join } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { generationName, isArchivedRunFile, isGrowingRunFile } from "@areneon/showdown-bridge";
import { newestGeneration, RunArchiveError, walk } from "./run-archive.ts";

/** Far above any record there is: what is larger is not one. */
export const MAX_RECORD_BYTES = 16 * 1024 * 1024;
const HOME = /[/\\](?:home|Users)[/\\]+[^/\\\s"']/;
/** Accounts that name nobody. */
const NOBODY = new Set(["root", "ubuntu", "user"]);

/** Refuse a record that is too large, or that names somebody's home directory or this machine's user. */
export function checkRecord(bytes: Uint8Array, user = userInfo().username): void {
  if (bytes.byteLength > MAX_RECORD_BYTES) throw new RunArchiveError("record_too_large");
  const text = Buffer.from(bytes).toString("utf8");
  const word = new RegExp(`(?<![A-Za-z0-9])${user.replace(/[^A-Za-z0-9]/g, "\\$&")}(?![A-Za-z0-9])`, "i");
  if (HOME.test(text) || (!NOBODY.has(user) && word.test(text))) throw new RunArchiveError("record_personal");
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

const EVENT_LOG = "backend-events.jsonl";
/** While this is there, the loop is in the middle of changing a record and the event log together. */
const BEING_CHANGED = "native/.own-model-check-next.json";

/** The run's changing files, by path; null when one was taken away while they were read. */
function readGrowing(dir: string): Map<string, Buffer> | null {
  if (existsSync(join(dir, BEING_CHANGED))) return null;
  const found = new Map<string, Buffer>();
  for (const path of runFiles(dir).filter(isGrowingRunFile)) {
    try {
      const bytes = readFileSync(join(dir, path));
      if (path !== EVENT_LOG) checkRecord(bytes);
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

const keptDir = (dir: string, generation: number): string => join(`${dir}.push`, "records", generationName(generation));

/** The copy kept of the records while a generation was the newest; null when there is none. */
export function keptRecords(dir: string, generation: number): RunRecords | null {
  const from = keptDir(dir, generation);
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
  const target = keptDir(dir, generation);
  mkdirSync(dirname(target), { recursive: true });
  const partial = mkdtempSync(join(dirname(target), ".partial-"));
  for (const [path, bytes] of records) {
    mkdirSync(dirname(join(partial, path)), { recursive: true });
    writeFileSync(join(partial, path), bytes, { flush: true });
  }
  rmSync(target, { recursive: true, force: true });
  renameSync(partial, target);
}

/** Drop the copies of the generations up to this one: they are in the bucket. */
export function dropRecords(dir: string, confirmed: number): void {
  const root = dirname(keptDir(dir, 0));
  if (!existsSync(root)) return;
  for (const name of readdirSync(root)) if (name.startsWith(".") || name <= generationName(confirmed)) rmSync(join(root, name), { recursive: true, force: true });
}
