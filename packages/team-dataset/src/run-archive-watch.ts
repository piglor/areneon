// What the watchdog knows of a run, carried from one machine to the next: the
// hours used, what was judged, the plateau results and the stop, as numbered
// RunWatchRecords beside the generations. The newest one holds.
//
// The watchdog (`areneon_ml.loop.watchdog`) keeps its state in
// `<run-dir>.watch/watch.json` and a stop in `stop.json` there. This module only
// reads them; `writeWatch` makes them again on another machine, without
// anything of the old one (its processes, its clock).

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { type ObjectStore, ObjectStoreError } from "@areneon/object-store";
import { readRunWatchRecord, type RunWatchRecord, runWatchRecordBytes } from "@areneon/showdown-bridge";
import { type ArchivedRun, RunArchiveError, watchKey, watchPrefix } from "./run-archive.ts";

/** A record is stored again after this many seconds of the run, also when nothing else has changed: the hours are money. */
export const WATCH_SECONDS = 900;

export const watchDir = (runDir: string): string => `${runDir}.watch`;

interface WatchState {
  readonly limits_hash: string;
  readonly used_seconds: number;
  readonly judged_generation: number;
  readonly calibrated: boolean;
  readonly metrics_missed: number;
  readonly plateau: { readonly done: number; readonly missed: number; readonly results: readonly (readonly [number, number])[] };
}
type Stop = NonNullable<RunWatchRecord["stop"]>;

const read = (path: string): unknown => JSON.parse(readFileSync(path, "utf8"));

/** The watchdog's state as a record, or null while there is none. */
export function currentWatch(run: ArchivedRun, sequence: number): RunWatchRecord | null {
  const state = join(watchDir(run.dir), "watch.json");
  const stop = join(watchDir(run.dir), "stop.json");
  if (!existsSync(state)) return null;
  try {
    // The stop first: the watchdog writes it before the state that goes with it.
    const stopped = existsSync(stop) ? (read(stop) as Stop) : undefined;
    const now = read(state) as WatchState;
    return readRunWatchRecord({
      schema_version: 1,
      data_class: "synthetic",
      run_key: run.runKey,
      run_config_hash: run.configHash,
      sequence,
      limits_hash: now.limits_hash,
      used_seconds: Math.max(now.used_seconds, stopped?.used_seconds ?? 0),
      judged_generation: now.judged_generation,
      calibrated: now.calibrated,
      metrics_missed: now.metrics_missed,
      plateau: { done: now.plateau.done, missed: now.plateau.missed, results: now.plateau.results.map(([generation, score_ppm]) => ({ generation, score_ppm })) },
      ...(stopped === undefined ? {} : { stop: { cause: stopped.cause, generation: stopped.generation, committed_generations: stopped.committed_generations, used_seconds: stopped.used_seconds } }),
    });
  } catch {
    throw new RunArchiveError("watch_invalid");
  }
}

/** The newest stored record, or null when there is none. One that cannot be read is refused: an older one would forget hours or a stop. */
export async function newestWatch(store: ObjectStore, runKey: string, configHash: string): Promise<RunWatchRecord | null> {
  const keys = await store.list(watchPrefix(runKey));
  const newest = keys.length - 1;
  if (newest < 0) return null;
  if (keys.some((key, sequence) => key !== watchKey(runKey, sequence))) throw new RunArchiveError("watch_invalid");
  const bytes = await store.get(watchKey(runKey, newest));
  let record: RunWatchRecord;
  try {
    record = readRunWatchRecord(JSON.parse(Buffer.from(bytes as Uint8Array).toString("utf8")));
  } catch {
    throw new RunArchiveError("watch_invalid");
  }
  if (record.run_key !== runKey || record.run_config_hash !== configHash || record.sequence !== newest) throw new RunArchiveError("watch_invalid");
  return record;
}

/** Whether a record says something the last one does not: anything but a few more seconds. */
function isNews(now: RunWatchRecord, last: RunWatchRecord): boolean {
  const rest = ({ sequence: _sequence, used_seconds: _seconds, ...known }: RunWatchRecord): string => Buffer.from(runWatchRecordBytes(known as RunWatchRecord)).toString();
  return now.used_seconds >= last.used_seconds + WATCH_SECONDS || rest(now) !== rest(last);
}

/** Store what the watchdog knows by now, if it is news; returns the newest record in the bucket. */
export async function pushWatch(store: ObjectStore, run: ArchivedRun): Promise<RunWatchRecord | null> {
  const last = await newestWatch(store, run.runKey, run.configHash);
  const now = currentWatch(run, (last?.sequence ?? -1) + 1);
  if (now === null) return last;
  // Another limits file, or fewer hours than were used, is not a state this run can have come to.
  if (last !== null && (now.limits_hash !== last.limits_hash || now.used_seconds < last.used_seconds)) throw new RunArchiveError("watch_invalid");
  if (last !== null && !isNews(now, last)) return last;
  try {
    await store.putIfAbsent(watchKey(run.runKey, now.sequence), runWatchRecordBytes(now));
  } catch (error) {
    // Another machine has written this number: the run is on two machines at once.
    if (error instanceof ObjectStoreError && error.code === "exists") throw new RunArchiveError("watch_invalid");
    throw error;
  }
  return now;
}

/**
 * Make the watchdog's files from a record, in a fresh directory. Without one, the state is a file the watchdog refuses to
 * start from (`watch_state_invalid`): the run can be looked at, and never goes on with its hours or its stop forgotten.
 */
export function writeWatch(directory: string, record: RunWatchRecord | null): void {
  mkdirSync(directory);
  const put = (name: string, value: object): void => writeFileSync(join(directory, name), JSON.stringify(value), { flush: true });
  if (record === null) {
    put("watch.json", { read_only: true });
    return;
  }
  const { stop, plateau } = record;
  put("watch.json", {
    calibrated: record.calibrated,
    judged_generation: record.judged_generation,
    limits_hash: record.limits_hash,
    metrics_missed: record.metrics_missed,
    plateau: { done: plateau.done, missed: plateau.missed, results: plateau.results.map((result) => [result.generation, result.score_ppm]) },
    used_seconds: record.used_seconds,
  });
  if (stop !== undefined) put("stop.json", { ...stop, format: "run-stop/1", limits_hash: record.limits_hash });
}
