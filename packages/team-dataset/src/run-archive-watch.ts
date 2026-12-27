// What the watchdog knows of a run, carried from one machine to the next: the
// hours used, what was judged, the plateau results and the stop, as numbered
// RunWatchRecords beside the generations. Which one holds is decided on the
// whole set (`readRunWatchRecords`).
//
// The first record with a stop is stored twice, under `stops/` and under
// `watch/`, the copy first: the newest record is the one whose loss the chain
// cannot show, and a stop must not be lost with it.
//
// The watchdog (`areneon_ml.loop.watchdog`) keeps its state in
// `<run-dir>.watch/watch.json` and a stop in `stop.json` there; whoever lets the
// run go on after a stop renames that file to `accepted-stop-<n>.json`. This
// module only reads them, and says in `<run-dir>.push/stop-stored.json` when a
// stop is safe in the bucket. The watchdog never waits for that: it ends the run
// at once, and only giving up the machine has to wait. `writeWatch` makes the files again on another
// machine, without anything of the old one (its processes, its clock). The
// accepted stops come back with their causes, and with the output of a check
// made by hand where one was kept: that file is stored under `stops/<sha256>.json`.

import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { type ObjectStore, ObjectStoreError } from "@areneon/object-store";
import { checkFollows, jcs, type Json, readRunWatchRecord, readRunWatchRecords, type RunWatchRecord, runWatchRecordBytes, runWatchRecordHash } from "@areneon/showdown-bridge";
import { acceptedStopKey, type ArchivedRun, RunArchiveError, sha256Of, stopKey, stopsPrefix, watchKey, watchPrefix } from "./run-archive.ts";

/** A record is stored again after this many seconds of the run, also when nothing else has changed: the hours are money. */
export const WATCH_SECONDS = 900;

/** The watchdog writes its state and a stop a moment apart: so far may the state be behind the last record. */
const SLACK_SECONDS = 60;

export const watchDir = (runDir: string): string => `${runDir}.watch`;
/** Names the stop that is safe in the bucket, by the SHA-256 of the watchdog's `stop.json`. */
export const stopStoredFile = (runDir: string): string => join(`${runDir}.push`, "stop-stored.json");

/** Says that the run was watched, how long, and how often it was stopped: the watchdog does not start it with less than that. */
export const watchedFile = (runDir: string): string => join(`${runDir}.push`, "watched.json");
const stopsOf = (record: RunWatchRecord): number => record.stops_accepted + (record.stop === undefined ? 0 : 1);

/** Note a stored record for the watchdog, beside the run. */
export function noteWatched(runDir: string, record: RunWatchRecord): void {
  const path = watchedFile(runDir);
  mkdirSync(`${runDir}.push`, { recursive: true });
  writeFileSync(`${path}.partial`, JSON.stringify({ format: "run-watched/1", stops: stopsOf(record), used_seconds: record.used_seconds }), { flush: true });
  renameSync(`${path}.partial`, path);
}

interface WatchState {
  readonly limits_hash: string;
  readonly used_seconds: number;
  readonly judged_generation: number;
  readonly calibrated: boolean;
  readonly metrics_missed: number;
  readonly plateau: { readonly done: number; readonly missed: number; readonly results: readonly (readonly [number, number])[] };
}
type Stop = NonNullable<RunWatchRecord["stop"]>;

/** What the watchdog's files say, without what only the bucket gives a record: its number and its place in the chain. */
type Watched = Omit<RunWatchRecord, "schema_version" | "data_class" | "run_key" | "run_config_hash" | "sequence" | "previous_record_hash" | "stop"> & { readonly stop?: Stop | undefined };

const read = (path: string): unknown => JSON.parse(readFileSync(path, "utf8"));
const equal = (a: Uint8Array, b: Uint8Array): boolean => Buffer.from(a).equals(Buffer.from(b));

/** Turn whatever is wrong with a file or a record into the one fixed refusal. */
async function sound<T>(action: () => T | Promise<T>): Promise<T> {
  try {
    return await action();
  } catch (error) {
    throw error instanceof ObjectStoreError ? error : new RunArchiveError("watch_invalid");
  }
}

function stopIn(file: unknown): Stop {
  const { cause, generation, committed_generations, used_seconds } = file as Stop;
  return { cause, generation, committed_generations, used_seconds };
}
const readStop = (path: string): Stop => stopIn(read(path));

/** The watchdog's state, or null while there is none. */
function currentWatch(run: ArchivedRun): Watched | null {
  const state = join(watchDir(run.dir), "watch.json");
  const stop = join(watchDir(run.dir), "stop.json");
  if (!existsSync(state)) return null;
  // The stop first: the watchdog writes it before the state that goes with it.
  const stopped = existsSync(stop) ? readStop(stop) : undefined;
  const { limits_hash, used_seconds, judged_generation, calibrated, metrics_missed, plateau } = read(state) as WatchState;
  if (!Number.isSafeInteger(used_seconds)) throw new RunArchiveError("watch_invalid");
  const results = plateau.results.map(([generation, score_ppm]) => ({ generation, score_ppm }));
  return { limits_hash, used_seconds, judged_generation, calibrated, metrics_missed, plateau: { done: plateau.done, missed: plateau.missed, results }, stops_accepted: 0, stop: stopped };
}

/** The accepted stops of a run, in order: each is the stop's record, renamed to `accepted-stop-<n>.json`. */
function acceptedStops(run: ArchivedRun): string[] {
  const directory = watchDir(run.dir);
  const names = existsSync(directory) ? readdirSync(directory).filter((name) => name.startsWith("accepted-stop-")) : [];
  const expected = names.map((_, at) => `accepted-stop-${at + 1}.json`);
  if (expected.some((name) => !names.includes(name))) throw new RunArchiveError("watch_invalid");
  return expected.map((name) => join(directory, name));
}

const isNewStop = (record: RunWatchRecord, last: RunWatchRecord | null): boolean => record.stop !== undefined && (last?.stop === undefined || last.stops_accepted !== record.stops_accepted);

/**
 * The stored watch records of a run read as one set, and the copies of its stops compared with them: the newest record, or
 * null when there is none. A copy one ahead of the set is that record: only its second write is missing.
 */
export async function storedWatch(store: ObjectStore, runKey: string, configHash: string, known: number | null): Promise<RunWatchRecord | null> {
  return (await storedChain(store, runKey, configHash, known)).at(-1) ?? null;
}

/** That set itself, in order. */
export async function storedChain(store: ObjectStore, runKey: string, configHash: string, known: number | null): Promise<RunWatchRecord[]> {
  const fetch = async (keys: readonly string[]): Promise<Uint8Array[]> => {
    const found: Uint8Array[] = [];
    for (const key of keys) found.push((await store.get(key)) as Uint8Array);
    return found;
  };
  const parsed = (bytes: Uint8Array): unknown => JSON.parse(Buffer.from(bytes).toString("utf8"));
  const keys = await store.list(watchPrefix(runKey));
  const copyKeys = (await store.list(stopsPrefix(runKey))).filter((key) => COPY_NAME.test(key));
  const [records, copies] = [await fetch(keys), await fetch(copyKeys)];
  return sound(async () => {
    const ahead = copyKeys.at(-1) === stopKey(runKey, keys.length) ? copies.pop() : undefined;
    const all = ahead === undefined ? records : [...records, ahead];
    if (keys.some((key, sequence) => key !== watchKey(runKey, sequence))) throw new RunArchiveError("watch_invalid");
    const newest = await readRunWatchRecords(all.map(parsed), known);
    const chain = all.map((bytes) => readRunWatchRecord(parsed(bytes)));
    const stops = chain.filter((record, at) => isNewStop(record, chain[at - 1] ?? null) && !(ahead !== undefined && at === records.length));
    // Every stop has its copy, every copy its stop, and the two say the same.
    if (stops.length !== copies.length || stops.some((record, at) => copyKeys[at] !== stopKey(runKey, record.sequence) || !equal(copies[at] as Uint8Array, records[record.sequence] as Uint8Array))) throw new RunArchiveError("watch_invalid");
    if (newest !== null && (newest.run_key !== runKey || newest.run_config_hash !== configHash)) throw new RunArchiveError("watch_invalid");
    return chain;
  });
}

const COPY_NAME = /\/[0-9]{6}\.json$/;
const stopFile = (stop: Stop, limitsHash: string): object => ({ ...stop, format: "run-stop/1", limits_hash: limitsHash });

/**
 * The files of the accepted stops, by their number, as the records of `chain` have them: the cause of each, and where a check made by
 * hand was kept with it, the whole file. That one is held to its hash and to the stop; when it is missing or is another one, the stop comes back without it.
 */
export async function storedAcceptedStops(store: ObjectStore, chain: readonly RunWatchRecord[]): Promise<Map<number, string>> {
  const files = new Map<number, string>();
  for (const [at, record] of chain.entries()) {
    const before = chain[at - 1];
    if (before?.stop === undefined || record.stops_accepted === before.stops_accepted) continue;
    const kept = record.accepted_stop_sha256 === undefined ? null : await keptFile(store, record.run_key, record.accepted_stop_sha256, before.stop);
    files.set(record.stops_accepted, kept ?? JSON.stringify(stopFile(before.stop, record.limits_hash)));
  }
  return files;
}

async function keptFile(store: ObjectStore, runKey: string, hash: string, stop: Stop): Promise<string | null> {
  const bytes = await store.get(acceptedStopKey(runKey, hash));
  if (bytes === null || sha256Of(bytes) !== hash) return null;
  const text = Buffer.from(bytes).toString("utf8");
  return jcs(stopIn(JSON.parse(text)) as unknown as Json) === jcs(stop as unknown as Json) ? text : null;
}

/** Whether a record says something the last one does not: anything but a few more seconds. */
function isNews(now: Watched, last: RunWatchRecord): boolean {
  const { schema_version: _v, data_class: _c, run_key: _k, run_config_hash: _h, sequence: _s, previous_record_hash: _p, used_seconds, accepted_stop_sha256: _a, ...known } = last;
  const { used_seconds: seconds, stop, ...rest } = now;
  const text = (value: object): string => jcs(value as Json);
  return seconds >= used_seconds + WATCH_SECONDS || text({ ...rest, ...(stop === undefined ? {} : { stop }) }) !== text(known);
}

/** Whether the watchdog's files beside a run say just what a stored record says: the hours, the stop, everything judged. */
export function watchAgrees(run: ArchivedRun, record: RunWatchRecord): boolean {
  try {
    const now = currentWatch(run);
    return now !== null && now.used_seconds === record.used_seconds && !isNews({ ...now, stops_accepted: acceptedStops(run).length }, record);
  } catch {
    return false; // not a state at all, as a pull with --read-only leaves
  }
}

/** The watch records of one run in the bucket: read once as a whole set, then only added to. */
export class WatchLog {
  readonly #store: ObjectStore;
  readonly #run: ArchivedRun;
  #newest: RunWatchRecord | null;

  private constructor(store: ObjectStore, run: ArchivedRun, newest: RunWatchRecord | null) {
    this.#store = store;
    this.#run = run;
    this.#newest = newest;
  }

  static async open(store: ObjectStore, run: ArchivedRun): Promise<WatchLog> {
    const newest = await storedWatch(store, run.runKey, run.configHash, null);
    const log = new WatchLog(store, run, newest);
    // A stop whose second write is missing: make it.
    if (newest !== null) {
      await log.#put(watchKey(run.runKey, newest.sequence), runWatchRecordBytes(newest));
      noteWatched(run.dir, newest);
    }
    return log;
  }

  get newest(): RunWatchRecord | null {
    return this.#newest;
  }

  /** Store what the watchdog knows by now, if it is news; with `final`, also when it is only a few seconds more. */
  async push(final = false): Promise<void> {
    const accepted = await sound(() => acceptedStops(this.#run));
    const found = await sound(() => currentWatch(this.#run));
    if (found === null) return;
    const used = this.#newest?.used_seconds ?? 0;
    // Fewer hours than were used is not a state this run can have come to.
    if (found.used_seconds < used - SLACK_SECONDS) throw new RunArchiveError("watch_invalid");
    const now = { ...found, used_seconds: Math.max(found.used_seconds, used) };
    // A stop accepted before it was ever stored is stored first: the set shows every stop there was.
    for (let count = this.#newest?.stops_accepted ?? 0; count < accepted.length; count += 1) {
      if (this.#newest?.stop === undefined) await this.#add({ ...now, stops_accepted: count, stop: await sound(() => readStop(accepted[count] as string)) });
      const file = await this.#keepChecked(accepted[count] as string);
      await this.#add({ ...now, ...file, stops_accepted: count + 1, stop: count + 1 === accepted.length ? now.stop : undefined });
    }
    const next = { ...now, stops_accepted: accepted.length };
    if (this.#newest === null || isNews(next, this.#newest) || (final && next.used_seconds > this.#newest.used_seconds)) await this.#add(next);
    if (this.#newest?.stop !== undefined) this.#say();
  }

  /** Store the file of an accepted stop when it holds the output of a check made by hand, which no record has. */
  async #keepChecked(path: string): Promise<{ accepted_stop_sha256?: string }> {
    const bytes = await sound(() => readFileSync(path));
    const checked = await sound(() => "collapse_check" in (JSON.parse(bytes.toString("utf8")) as object));
    if (!checked) return {};
    const hash = sha256Of(bytes);
    await this.#put(acceptedStopKey(this.#run.runKey, hash), bytes);
    return { accepted_stop_sha256: hash };
  }

  /** The stop in the watchdog's file is in the bucket. A note for whoever gives up the machine; the watchdog ends the run without waiting for it. */
  #say(): void {
    const stop = join(watchDir(this.#run.dir), "stop.json");
    if (!existsSync(stop)) return;
    mkdirSync(`${this.#run.dir}.push`, { recursive: true });
    writeFileSync(stopStoredFile(this.#run.dir), JSON.stringify({ format: "run-stop-stored/1", stop_sha256: sha256Of(readFileSync(stop)) }), { flush: true });
  }

  /** Put an object and read it back: it is there when it is there with these bytes. */
  async #put(key: string, bytes: Uint8Array): Promise<void> {
    try {
      await this.#store.putIfAbsent(key, bytes);
    } catch (error) {
      if (!(error instanceof ObjectStoreError) || error.code !== "exists") throw error;
      // An upload whose answer was lost, or another machine: then the run is on two machines at once.
    }
    const there = await this.#store.get(key);
    if (there === null || !equal(there, bytes)) throw new RunArchiveError("watch_invalid");
  }

  async #add({ stop, ...watched }: Watched): Promise<void> {
    const last = this.#newest;
    const { runKey, configHash } = this.#run;
    const sequence = (last?.sequence ?? -1) + 1;
    const record = await sound(async () => {
      const previous = last === null ? null : await runWatchRecordHash(last);
      const made = readRunWatchRecord({
        schema_version: 1,
        data_class: "synthetic",
        run_key: runKey,
        run_config_hash: configHash,
        sequence,
        ...(previous === null ? {} : { previous_record_hash: previous }),
        ...watched,
        used_seconds: Math.max(watched.used_seconds, stop?.used_seconds ?? 0, last?.used_seconds ?? 0),
        ...(stop === undefined ? {} : { stop }),
      });
      if (last !== null) checkFollows(last, made, previous as string);
      return made;
    });
    const bytes = runWatchRecordBytes(record);
    if (isNewStop(record, last)) await this.#put(stopKey(runKey, sequence), bytes);
    await this.#put(watchKey(runKey, sequence), bytes);
    this.#newest = record;
    noteWatched(this.#run.dir, record);
  }
}

/**
 * Make the watchdog's files from a record, in a fresh directory. Without one, the state is a file the watchdog refuses to
 * start from (`watch_state_invalid`): the run can be looked at, and never goes on with its hours or its stop forgotten.
 */
export function writeWatch(directory: string, record: RunWatchRecord | null, accepted: ReadonlyMap<number, string> = new Map()): void {
  mkdirSync(directory);
  const write = (name: string, text: string): void => writeFileSync(join(directory, name), text, { flush: true });
  const put = (name: string, value: object): void => write(name, JSON.stringify(value));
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
    stops: stopsOf(record),
    used_seconds: record.used_seconds,
  });
  for (let count = 1; count <= record.stops_accepted; count += 1) write(`accepted-stop-${count}.json`, accepted.get(count) ?? JSON.stringify({ accepted: true }));
  if (stop !== undefined) put("stop.json", stopFile(stop, record.limits_hash));
}
