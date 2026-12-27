// The machine's side of the results archive: put every committed generation in
// the bucket, in order, each complete before the next. The run directory is
// only read. What is confirmed is kept beside it in `<run-dir>.push/state.json`,
// which other tools read: a generation may leave the disk, and the run may go
// on, only as far as it says. It names, per generation, the index in the bucket
// and the manifest that index is of. Every call first looks whether the
// confirmed indexes are still in the bucket, and a command reads them all once;
// if one is gone or another, the state is removed: nothing is confirmed.
//
// A generation is confirmed when every part was read back from the bucket with
// the hash its name states and the index, written last, is there. A retry after
// a crash may compress to other parts (another library version), so an index that
// is already there is compared by the files it lists (`sameArchive`), never by
// its parts; parts no index names are left behind and ignored by the reader.

import { spawnSync } from "node:child_process";
import { closeSync, existsSync, mkdirSync, openSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { type ObjectStore, ObjectStoreError } from "@areneon/object-store";
import { generationName, readRunArchiveIndex, type RunArchiveIndex, runArchiveIndexBytes, runArchiveIndexHash, sameArchive } from "@areneon/showdown-bridge";
import { type ArchivedRun, indexesPrefix, indexKey, newestGeneration, partKey, RunArchiveError, SEGMENT_BYTES, sha256Of } from "./run-archive.ts";
import { type Known, packGeneration } from "./run-archive-pack.ts";
import { dropRecords, keepRecords } from "./run-archive-records.ts";

export interface ConfirmedGeneration {
  readonly index_hash: string;
  /** SHA-256 of the generation's `manifest.json`, which lists the hash of every other file of it. */
  readonly manifest_sha256: string;
}

export interface PushState {
  readonly format: "run-push/1";
  readonly run_key: string;
  /** The newest generation confirmed in the bucket, and every one before it. */
  readonly confirmed_generation: number;
  /** One entry per confirmed generation, from 0. */
  readonly generations: readonly ConfirmedGeneration[];
}

/** Written while a push follows its run, so that the watchdog can tell whether anything is taking the results away. */
export const pushHeartbeatFile = (runDir: string): string => join(`${runDir}.push`, "heartbeat.json");

/** `failing`: the last round's failure by its code, null when it went through. */
export function writePushHeartbeat(runDir: string, failing: string | null): void {
  const path = pushHeartbeatFile(runDir);
  mkdirSync(`${runDir}.push`, { recursive: true });
  writeFileSync(`${path}.partial`, JSON.stringify({ format: "run-push-heartbeat/1", heartbeat_unix: Math.floor(Date.now() / 1000), pid: process.pid, failing }));
  renameSync(`${path}.partial`, path);
}

/**
 * Hold a lock file until the returned function is called or this process ends, however it ends; null when somebody else
 * holds it. The `flock` command locks the open file it is handed, and the lock stays with the file, so it is this process
 * that holds it (the same kind of lock as the loop's own on the run and an evaluation's on its results).
 */
export function lockFile(path: string, command = "flock"): (() => void) | null {
  const fd = openSync(path, "a");
  const { status } = spawnSync(command, ["--exclusive", "--nonblock", "--conflict-exit-code", "9", "3"], { stdio: ["ignore", "ignore", "ignore", fd] });
  if (status === 0) return () => closeSync(fd);
  closeSync(fd);
  if (status !== 9) throw new RunArchiveError("lock_unavailable");
  return null;
}

/** Hold `<run-dir>.push/.lock`: two pushes would take each other's copies of the records away. */
export function lockPush(runDir: string, command?: string): () => void {
  mkdirSync(`${runDir}.push`, { recursive: true });
  const unlock = lockFile(join(`${runDir}.push`, ".lock"), command);
  if (unlock === null) throw new RunArchiveError("push_running");
  return unlock;
}

export const pushStateFile = (runDir: string): string => join(`${runDir}.push`, "state.json");

export function readPushState(run: ArchivedRun): PushState | null {
  const path = pushStateFile(run.dir);
  if (!existsSync(path)) return null;
  const state = JSON.parse(readFileSync(path, "utf8")) as PushState;
  if (state.format !== "run-push/1" || state.run_key !== run.runKey || state.generations.length !== state.confirmed_generation + 1) throw new RunArchiveError("index_mismatch");
  return state;
}

export function writePushState(runDir: string, state: PushState): void {
  const path = pushStateFile(runDir);
  mkdirSync(`${runDir}.push`, { recursive: true });
  writeFileSync(`${path}.partial`, `${JSON.stringify(state)}\n`, { flush: true });
  renameSync(`${path}.partial`, path);
}

/** What the state says of an index that is in the bucket. */
export async function confirmedBy(index: RunArchiveIndex): Promise<ConfirmedGeneration> {
  const manifest = index.files.find((file) => file.path === `generations/${generationName(index.generation)}/manifest.json`) as { sha256: string };
  return { index_hash: await runArchiveIndexHash(index), manifest_sha256: manifest.sha256 };
}

/**
 * Whether the bucket still holds what the state calls confirmed: every index is listed and, with `read`, is the one the
 * state names. If not, the state is removed before the refusal, so nothing is taken for safe any more.
 */
async function checkConfirmed(store: ObjectStore, run: ArchivedRun, state: PushState, read: boolean): Promise<void> {
  const listed = new Set(await store.list(indexesPrefix(run.runKey)));
  for (const [generation, confirmed] of state.generations.entries()) {
    let held = listed.has(indexKey(run.runKey, generation));
    if (held && read) {
      const bytes = await store.get(indexKey(run.runKey, generation));
      held = bytes !== null && sha256Of(bytes) === confirmed.index_hash;
    }
    if (!held) {
      rmSync(pushStateFile(run.dir), { force: true });
      throw new RunArchiveError("confirmed_lost");
    }
  }
}

const isExists = (error: unknown): boolean => error instanceof ObjectStoreError && error.code === "exists";

/** Put a part unless it is there, then read it back: what the bucket holds must have the hash its name states. */
export async function putPart(store: ObjectStore, key: string, bytes: Uint8Array, hash: string): Promise<void> {
  try {
    await store.putIfAbsent(key, bytes);
  } catch (error) {
    if (!isExists(error)) throw error;
  }
  const stored = await store.get(key);
  if (stored === null || sha256Of(stored) !== hash) throw new RunArchiveError("part_mismatch");
}

/** A stored index, read and held to the generation it is stored for; null when there is none. */
export async function storedIndex(store: ObjectStore, runKey: string, generation: number): Promise<RunArchiveIndex | null> {
  const bytes = await store.get(indexKey(runKey, generation));
  if (bytes === null) return null;
  let index: RunArchiveIndex;
  try {
    index = readRunArchiveIndex(JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes)));
  } catch {
    throw new RunArchiveError("index_invalid");
  }
  const canonical = Buffer.from(runArchiveIndexBytes(index)).equals(Buffer.from(bytes));
  if (!canonical || index.run_key !== runKey || index.generation !== generation) throw new RunArchiveError("index_invalid");
  return index;
}

/** Put one generation, or confirm the archive that is already there. Returns the index read back from the bucket. */
export async function pushGeneration(store: ObjectStore, run: ArchivedRun, generation: number, known: Known, segmentBytes = SEGMENT_BYTES, beat: () => void = () => undefined, beforeIndex: () => Promise<void> = () => Promise.resolve()): Promise<RunArchiveIndex> {
  let there = await storedIndex(store, run.runKey, generation);
  const sink = async (bytes: Uint8Array): Promise<void> => {
    const hash = sha256Of(bytes);
    await putPart(store, partKey(run.runKey, hash), bytes, hash);
    beat();
    await keepRecords(run.dir); // an upload can outlast a generation: do not miss the next one's records
  };
  const index = await packGeneration(run, generation, known, there === null ? sink : undefined, segmentBytes);
  if (there === null) {
    await beforeIndex();
    try {
      await store.putIfAbsent(indexKey(run.runKey, generation), runArchiveIndexBytes(readRunArchiveIndex(index)));
    } catch (error) {
      if (!isExists(error)) throw error;
    }
    there = await storedIndex(store, run.runKey, generation);
  }
  if (there === null || !sameArchive(there, index)) throw new RunArchiveError("index_mismatch");
  return there;
}

export interface PushOptions {
  readonly segmentBytes?: number;
  readonly say?: (line: string) => void;
  /** Read every confirmed index again, not only look for it: a command does so once, when it starts. */
  readonly recheck?: boolean;
  /** The number of the newest watch record in the bucket. */
  readonly watch?: number | null;
  /** The run has ended: its newest generation does not wait for metrics that will not come. */
  readonly final?: boolean;
  /** Called after every part: an upload can be long. */
  readonly beat?: () => void;
  /** Asked before an index is written; it throws when this machine may not write it. */
  readonly beforeIndex?: () => Promise<void>;
}

/**
 * Push every committed generation that is not confirmed yet, oldest first; returns the newest confirmed one (null for
 * none). The newest generation waits until the driver has written its metrics, which it does just after the commit.
 */
export async function pushCommitted(store: ObjectStore, run: ArchivedRun, options: PushOptions = {}): Promise<number | null> {
  await keepRecords(run.dir);
  let state = readPushState(run);
  if (state !== null) await checkConfirmed(store, run, state, options.recheck === true);
  for (;;) {
    const newest = newestGeneration(run.dir);
    const next = state === null ? 0 : state.confirmed_generation + 1;
    if (newest === null || next > newest) break;
    if (next === newest && options.final !== true && !existsSync(join(run.dir, "metrics", `${generationName(next)}.json`))) break;
    const before = state?.generations ?? [];
    const index = await pushGeneration(store, run, next, { previous: before.at(-1)?.index_hash ?? null, watch: options.watch ?? null }, options.segmentBytes, options.beat, options.beforeIndex);
    state = { format: "run-push/1", run_key: run.runKey, confirmed_generation: next, generations: [...before, await confirmedBy(index)] };
    writePushState(run.dir, state);
    dropRecords(run.dir, next);
    options.say?.(`generation ${next} is in the bucket`);
  }
  return state?.confirmed_generation ?? null;
}
