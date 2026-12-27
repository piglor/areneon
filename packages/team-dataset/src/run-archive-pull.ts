// The reading side of the results archive: rebuild a whole run directory from
// the bucket, for the owner at home or for a new machine that goes on with the
// run. It only reads the bucket.
//
// Order: list the bucket; the indexes must run from generation 0 without a gap,
// each naming the one before it, all of one run config; every part is held to
// its name and unpacked into at most the size its index states; every file is
// held to its size and hash. Files are written to a temporary sibling of the
// output, which then has to pass the loop's own `provenance` export (every
// generation's manifest, every checkpoint record) before it gets its name. On
// any failure the sibling is removed. A part no index names is ignored.
//
// The archived config must be the one the indexes name, and a sheet configuration
// the one this checkout makes from it. The watchdog's records are read as one set:
// without them, or with a set that does not hold together, the run is not given
// to anybody who could start it.
//
// Beside the run it leaves the watchdog's state in `<out>.watch/`, so its hours
// and a stop hold here too, and `<out>.pull/` with the provenance export and
// `receipt.json`, which names every object it saw: the only thing that lets the
// owner delete them. It also leaves the push state, so a run that goes on from
// here pushes from the next generation.

import { createHash } from "node:crypto";
import { closeSync, copyFileSync, fsyncSync, lstatSync, mkdirSync, mkdtempSync, openSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync, writeSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { zstdDecompressSync } from "node:zlib";
import type { ObjectStore } from "@areneon/object-store";
import { ARCHIVED_RUN_CONFIG, generationName, isGrowingRunFile, type RunArchiveIndex, runArchiveIndexHash, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { claimsPrefix, evaluationsPrefix, indexesPrefix, indexKey, openRun, parse, partKey, partsPrefix, RunArchiveError, sha256Of, stopsPrefix, watchPrefix } from "./run-archive.ts";
import { evaluationPath, storedEvaluations } from "./run-archive-evaluation.ts";
import { confirmedBy, storedIndex, writePushState } from "./run-archive-push.ts";
import { EVENT_LOG, runFiles } from "./run-archive-records.ts";
import { leftOutFile, noteWithoutGames, writeLeftOut } from "./run-archive-without-games.ts";
import { noteWatched, storedAcceptedStops, storedChain, writeWatch } from "./run-archive-watch.ts";

export interface PullReceipt {
  readonly format: "run-pull/1";
  readonly run_key: string;
  readonly run_config_hash: string;
  /** Pulled only to look at: what the watchdog knew is not beside the run. */
  readonly read_only: boolean;
  /** Pulled with --slim: the bulk files were left out, so this is not a run to go on with, to adopt from or to delete by. */
  readonly slim: boolean;
  /** Pulled with --to-go-on: older generations lack their bulk files. The run can go on from it, but nothing may be adopted or deleted by it. */
  readonly to_go_on?: true;
  /** The files a slim pull, or one to go on, left out, over all its generations, and the games that were never stored. */
  readonly left_out?: { readonly files: number; readonly bytes: number };
  /** The hash of every generation's index, from 0. */
  readonly index_hashes: readonly string[];
  /** Every object of the run the bucket held when the pull began, sorted. */
  readonly objects: readonly string[];
}

export const receiptFile = (runDir: string): string => join(`${runDir}.pull`, "receipt.json");

/** Where a pull leaves the native records as an older generation had them: the run itself has only the newest ones. */
export const olderRecordsDir = (runDir: string, generation: number): string => join(`${runDir}.pull`, "records", generationName(generation));

/** What a slim pull leaves out of every generation: the files the loop's own storage rule calls bulk (`layout.prunable`). */
const BULK = /^generations\/g[0-9]{6}\/(?:members\/[^/]+\/)?(?:stream\.jsonl|learner-[0-9]+\.safetensors|episodes\/.+)$/;
export const isBulkFile = (path: string): boolean => BULK.test(path);

/** Every object of a run, sorted. */
export async function runObjects(store: ObjectStore, runKey: string): Promise<string[]> {
  const found: string[] = [];
  for (const prefix of [claimsPrefix, evaluationsPrefix, indexesPrefix, partsPrefix, stopsPrefix, watchPrefix]) found.push(...(await store.list(prefix(runKey))));
  return found.sort();
}

export interface PullInput {
  readonly store: ObjectStore;
  readonly runKey: string;
  /** A fresh path: the run appears there complete or not at all. */
  readonly out: string;
  /** The loop's `provenance` export of a run directory into another; it throws when the run does not verify. */
  readonly provenance: (runDir: string, outDir: string) => void;
  /** The sheet configuration this checkout makes from a run config: the file's text. */
  readonly sheetConfig: (config: TrainingRunConfig) => string;
  /** To look at the run, not to go on with it: neither a watch record nor the run's records are needed, and the watchdog refuses to start it. */
  readonly readOnly?: boolean;
  /** Only what is worth keeping at home: no bulk files, and the checkpoints of the last generation alone. Also only to look at. */
  readonly slim?: boolean;
  /** To go on with the run: no bulk files of the generations the run will not read again. Everything else is as in a whole pull. */
  readonly toGoOn?: boolean;
  /** Rebuild only up to this generation: how a run goes on from an older one, named by hand. */
  readonly toGeneration?: number;
  readonly say?: (line: string) => void;
}

function occupied(path: string): boolean {
  try {
    lstatSync(path);
    return true;
  } catch {
    return false;
  }
}

/** Turn what the file system says into the one fixed refusal. */
function onDisk<T>(action: () => T): T {
  try {
    return action();
  } catch {
    throw new RunArchiveError("write_failed");
  }
}

/** A part's bytes before compression: held to its name, and never more than its index states. */
async function unpack(store: ObjectStore, runKey: string, part: RunArchiveIndex["parts"][number]): Promise<Uint8Array> {
  const stored = await store.get(partKey(runKey, part.sha256));
  if (stored === null) throw new RunArchiveError("part_missing");
  if (stored.byteLength !== part.size || sha256Of(stored) !== part.sha256) throw new RunArchiveError("part_mismatch");
  let raw: Uint8Array;
  try {
    raw = zstdDecompressSync(stored, { maxOutputLength: part.raw_size });
  } catch {
    throw new RunArchiveError("part_mismatch");
  }
  if (raw.byteLength !== part.raw_size) throw new RunArchiveError("part_mismatch");
  return raw;
}

/** Write one generation's files under `dir`. */
async function unpackGeneration(store: ObjectStore, index: RunArchiveIndex, dir: string, isWanted: (path: string) => boolean): Promise<void> {
  // The run's changing files are as the newest generation has them.
  if (occupied(dir)) for (const path of runFiles(dir).filter(isGrowingRunFile)) onDisk(() => rmSync(join(dir, path)));
  await unpackFiles(store, index, dir, isWanted);
}

/** Write the files an index lists under `dir`, one part in memory at a time; a part that holds only unwanted files is not read. */
async function unpackFiles(store: ObjectStore, index: Pick<RunArchiveIndex, "files" | "parts" | "run_key" | "segment_size">, dir: string, isWanted: (path: string) => boolean): Promise<void> {
  let piece: Uint8Array = new Uint8Array();
  let loaded = -1;
  let position = 0; // in the generation's files, joined: every part but the last is a whole segment of that
  for (const file of index.files) {
    if (!isWanted(file.path)) {
      position += file.size;
      continue;
    }
    const target = join(dir, file.path);
    const hash = createHash("sha256");
    onDisk(() => mkdirSync(dirname(target), { recursive: true }));
    // A checkpoint or the run config may be there from an earlier generation: written beside it, then compared by hash.
    const partial = `${target}.partial`;
    const fd = onDisk(() => openSync(partial, "wx", 0o644));
    try {
      for (let left = file.size; left > 0; ) {
        const part = Math.floor(position / index.segment_size);
        if (part !== loaded) {
          piece = await unpack(store, index.run_key, index.parts[part] as RunArchiveIndex["parts"][number]);
          loaded = part;
        }
        const at = position - part * index.segment_size;
        const bytes = piece.subarray(at, at + left);
        hash.update(bytes);
        onDisk(() => {
          for (let done = 0; done < bytes.byteLength; ) done += writeSync(fd, bytes, done);
        });
        position += bytes.byteLength;
        left -= bytes.byteLength;
      }
      onDisk(() => fsyncSync(fd));
    } finally {
      closeSync(fd);
    }
    if (hash.digest("hex") !== file.sha256) throw new RunArchiveError("file_mismatch");
    onDisk(() => renameSync(partial, target));
  }
}

/** Read and check every index of the run, oldest first. */
async function readChain(store: ObjectStore, runKey: string, objects: readonly string[]): Promise<{ indexes: RunArchiveIndex[]; hashes: string[] }> {
  const keys = objects.filter((key) => key.startsWith(indexesPrefix(runKey)));
  if (keys.length === 0) throw new RunArchiveError("nothing_stored");
  if (keys.some((key, generation) => key !== indexKey(runKey, generation))) throw new RunArchiveError("generation_gap");
  const indexes: RunArchiveIndex[] = [];
  const hashes: string[] = [];
  for (const generation of keys.keys()) {
    const index = await storedIndex(store, runKey, generation);
    if (index === null) throw new RunArchiveError("generation_gap");
    const config = index.files.find((file) => file.path === ARCHIVED_RUN_CONFIG)?.sha256;
    const first = indexes[0] ?? index;
    if (index.previous_index_hash !== hashes.at(-1) || index.run_config_hash !== first.run_config_hash || config !== first.files.find((file) => file.path === ARCHIVED_RUN_CONFIG)?.sha256) {
      throw new RunArchiveError("index_mismatch");
    }
    indexes.push(index);
    hashes.push(await runArchiveIndexHash(index));
  }
  return { indexes, hashes };
}

const SHEET_CONFIG = "native/sheet-config.json";

/** The archived config is the one the indexes name, by its run and its hash. */
async function checkConfig(dir: string, index: RunArchiveIndex): Promise<void> {
  const run = await openRun(dir);
  if (run.runKey !== index.run_key || run.configHash !== index.run_config_hash) throw new RunArchiveError("config_mismatch");
}

/** The generations to rebuild: refused when the run could not go on from the last of them, naming the newest one it could. */
function wanted(indexes: readonly RunArchiveIndex[], input: PullInput): number {
  const newest = input.toGeneration ?? indexes.length - 1;
  if (indexes[newest] === undefined) throw new RunArchiveError("nothing_stored");
  if (input.readOnly !== true && !indexes[newest].run_records_kept) {
    const older = indexes.slice(0, newest).findLast((index) => index.run_records_kept);
    throw new RunArchiveError("records_missing", older === undefined ? "; no older generation has them" : `; the newest older one that has them is generation ${older.generation}: give --to-generation ${older.generation} to go back to it`);
  }
  return newest + 1;
}

/**
 * The oldest generation the run still reads whole when it goes on after `count` generations: a resume reads the newest one, and search
 * distillation the labels of the ones before it. The loop's own pruning keeps the same ones (`areneon_ml.loop.prune`).
 */
export function oldestWhole(count: number, config: TrainingRunConfig): number {
  return Math.min(count - 1, count + 1 - (config.ppo.search_distill?.aggregate_generations ?? 1));
}

/** The run's own config, from the archive of its first generation. */
async function archivedConfig(store: ObjectStore, first: RunArchiveIndex, scratch: string): Promise<TrainingRunConfig> {
  const dir = join(scratch, "config");
  await unpackFiles(store, first, dir, (path) => path === ARCHIVED_RUN_CONFIG);
  await checkConfig(dir, first);
  return parse(join(dir, ARCHIVED_RUN_CONFIG)) as TrainingRunConfig;
}

/** Copy the changing records of a generation but the event log, which only grows: the next generation's take their place. */
function saveRecords(index: RunArchiveIndex, dir: string, to: string): void {
  for (const { path } of index.files.filter((file) => isGrowingRunFile(file.path) && file.path !== EVENT_LOG)) {
    onDisk(() => {
      mkdirSync(dirname(join(to, path)), { recursive: true });
      copyFileSync(join(dir, path), join(to, path));
    });
  }
}

/** Every watch record as the bucket has it (they were read as one sound set before): a slim copy has no other state of them. */
async function saveWatchRecords(store: ObjectStore, objects: readonly string[], prefix: string, to: string): Promise<void> {
  onDisk(() => mkdirSync(to));
  for (const key of objects.filter((object) => object.startsWith(prefix))) {
    const bytes = (await store.get(key)) as Uint8Array;
    onDisk(() => writeFileSync(join(to, key.slice(prefix.length)), bytes, { flush: true }));
  }
}

/** Rebuild a run at `out`; returns the receipt it left beside it. */
export async function pullRun(asked: PullInput): Promise<PullReceipt> {
  const slim = asked.slim === true;
  const input: PullInput = slim ? { ...asked, readOnly: true } : asked;
  const { store, runKey } = input;
  const out = resolve(input.out);
  const taken = ["", ".pull", ".push", ".watch", ".left-out.json"].filter((suffix) => occupied(out + suffix));
  if (taken.length > 0) throw new RunArchiveError("output_exists", `; in the way: ${taken.map((suffix) => basename(out) + suffix).join(", ")}`);
  const objects = await runObjects(store, runKey);
  const chain = await readChain(store, runKey, objects);
  const evaluations = await storedEvaluations(store, runKey);
  const there = evaluations.flatMap(({ root }) => [root, `${root}.looks.jsonl`]).filter((name) => occupied(evaluationPath(out, name)));
  if (there.length > 0) throw new RunArchiveError("output_exists", `; in the way: ${there.map((name) => `${basename(out)}.${name}`).join(", ")}`);
  const configHash = (chain.indexes[0] as RunArchiveIndex).run_config_hash;
  if (evaluations.some((index) => index.run_config_hash !== configHash)) throw new RunArchiveError("evaluation_invalid");
  // Every index is of this run and config by now, so what they knew of the watch records can be held against those.
  const known = Math.max(-1, ...chain.indexes.map((index) => index.newest_watch_sequence ?? -1));
  const watched = await storedChain(store, runKey, configHash, known < 0 ? null : known);
  const watch = watched.at(-1) ?? null;
  if (watch === null && input.readOnly !== true) throw new RunArchiveError("watch_missing");
  const count = wanted(chain.indexes, input);
  const [indexes, hashes] = [chain.indexes.slice(0, count), chain.hashes.slice(0, count)];
  // A rule of the run, so also when the generations asked for do not say it.
  const withoutGames = chain.indexes.some((index) => index.left_out !== undefined);
  const scratch = onDisk(() => {
    mkdirSync(dirname(out), { recursive: true });
    return mkdtempSync(join(dirname(out), `.${basename(out)}.partial-`));
  });
  const partial = join(scratch, "run");
  const beside = join(scratch, "pull");
  try {
    onDisk(() => mkdirSync(beside));
    const games = indexes.flatMap((index) => index.left_out?.files ?? []);
    const leftOut = { files: games.length, bytes: games.reduce((sum, file) => sum + file.size, 0) };
    const whole = input.toGoOn === true ? oldestWhole(count, await archivedConfig(store, indexes[0] as RunArchiveIndex, scratch)) : 0;
    for (const index of indexes) {
      const isWanted = (path: string): boolean => (slim ? !(isBulkFile(path) || (path.startsWith("checkpoints/") && index.generation < count - 1)) : index.generation >= whole || !isBulkFile(path));
      for (const file of index.files.filter(({ path }) => !isWanted(path))) {
        leftOut.files += 1;
        leftOut.bytes += file.size;
      }
      await unpackGeneration(store, index, partial, isWanted);
      if (index.generation === 0) await checkConfig(partial, index); // every later one has the same config file
      if (index.generation < count - 1) saveRecords(index, partial, join(beside, "records", generationName(index.generation)));
      input.say?.(`generation ${index.generation} is rebuilt`);
    }
    // The list of what the run lacks on purpose, which the loop's export reads beside it.
    if (withoutGames) onDisk(() => writeLeftOut(leftOutFile(partial), indexes));
    if (occupied(join(partial, SHEET_CONFIG))) {
      const made = input.sheetConfig(parse(join(partial, ARCHIVED_RUN_CONFIG)) as TrainingRunConfig);
      if (made !== readFileSync(join(partial, SHEET_CONFIG), "utf8")) throw new RunArchiveError("sheet_config_mismatch");
    }
    if (slim) await saveWatchRecords(store, objects, watchPrefix(runKey), join(beside, "watch"));
    else if (input.toGoOn !== true) {
      // The export reads every generation whole. A run that goes on is checked by the loop itself when it starts.
      try {
        input.provenance(partial, join(beside, "provenance"));
      } catch {
        throw new RunArchiveError("provenance_failed");
      }
    }
    const receipt: PullReceipt = { format: "run-pull/1", run_key: runKey, run_config_hash: configHash, read_only: input.readOnly === true, slim, ...(input.toGoOn === true ? { to_go_on: true as const } : {}), ...(slim || input.toGoOn === true || withoutGames ? { left_out: leftOut } : {}), index_hashes: hashes, objects };
    const results = join(scratch, "evaluations");
    onDisk(() => mkdirSync(results));
    for (const index of evaluations) await unpackFiles(store, index, results, () => true);
    const generations = await Promise.all(indexes.map(confirmedBy));
    const accepted = await storedAcceptedStops(store, watched);
    onDisk(() => {
      writeFileSync(join(beside, "receipt.json"), `${JSON.stringify(receipt)}\n`, { flush: true });
      writeWatch(join(scratch, "watch"), input.readOnly === true ? null : watch, accepted);
      // That list, and that the run goes on being stored without its games, before the run is there.
      if (withoutGames) {
        renameSync(leftOutFile(partial), leftOutFile(out));
        noteWithoutGames(out);
      }
      // The watchdog's state first: the run never stands there without its hours and its stop.
      renameSync(join(scratch, "watch"), `${out}.watch`);
      if (watch !== null) noteWatched(out, watch);
      // A slim copy confirms nothing: no push or pruning goes on from it.
      if (!slim) writePushState(out, { format: "run-push/1", run_key: runKey, confirmed_generation: indexes.length - 1, generations });
      for (const name of readdirSync(results)) renameSync(join(results, name), evaluationPath(out, name));
      renameSync(beside, `${out}.pull`);
      renameSync(partial, out);
    });
    return receipt;
  } finally {
    rmSync(scratch, { recursive: true, force: true });
  }
}
