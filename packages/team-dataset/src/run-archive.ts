// The results archive of a public training run: each committed generation as
// write-once objects under `results/<run_key>/` of the results bucket.
//
//   parts/<sha256>              one piece of a generation, compressed with zstd, named by its stored bytes
//   generations/g000012.json    the generation's RunArchiveIndex, written last
//   watch/000003.json           a RunWatchRecord: the hours used and the stop, if any; the newest one holds
//
// This module holds what the machine that writes and the one that reads share:
// the keys, the layout given to the object store client (these keys and nothing
// else, no overwrite), the refusals, and the files of one generation with their
// bytes. Every refusal is a `RunArchiveError` with a code and a fixed message:
// no path, hash, key or credential is ever in one.

import { createHash } from "node:crypto";
import { closeSync, existsSync, lstatSync, openSync, readdirSync, readFileSync, readSync } from "node:fs";
import { join } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { constants, zstdCompressSync } from "node:zlib";
import { MAX_OBJECT_BYTES, type ObjectLayout } from "@areneon/object-store";
import { ARCHIVED_RUN_CONFIG, generationName, isArchivedRunFile, isGrowingRunFile, readTrainingRunConfig, type RunArchiveIndex, runConfigHash, type TrainingRunConfig } from "@areneon/showdown-bridge";

export const RUN_ARCHIVE_REFUSALS = [
  "run_key_invalid",
  "run_invalid",
  "run_private",
  "run_unsupported",
  "run_file_unknown",
  "generation_invalid",
  "generation_changed",
  "generation_gap",
  "run_busy",
  "watch_invalid",
  "part_mismatch",
  "index_invalid",
  "index_mismatch",
  "confirmed_lost",
  "delete_allowed",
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
  run_busy: "the run's records were changing while they were read; try again",
  watch_invalid: "the watchdog's state of this run, or a stored record of it, cannot be read or is not this run's",
  part_mismatch: "a stored part is not the bytes its name states",
  index_invalid: "a stored index is not a valid RunArchiveIndex of its generation",
  index_mismatch: "the bucket holds another archive of this generation",
  confirmed_lost: "the bucket no longer holds an index that was confirmed; nothing counts as confirmed any more",
  delete_allowed: "the credential may delete objects; give the machine one that may only put, get, head and list",
};

export class RunArchiveError extends Error {
  override name = "RunArchiveError";
  readonly code: RunArchiveRefusal;

  constructor(code: RunArchiveRefusal) {
    super(`run archive refused: ${MESSAGES[code]}`);
    this.code = code;
  }
}

/** The size of a piece before compression: far enough under the store's ceiling that no piece can compress to more. */
export const SEGMENT_BYTES = MAX_OBJECT_BYTES / 2;
export const ZSTD_LEVEL = 3;

const RUN_KEY = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/;
const HASH = /^[0-9a-f]{64}$/;
const WATCH_NAME = /^[0-9]{6}\.json$/;
const INDEX_NAME = /^g([0-9]{6})\.json$/;

export const resultsPrefix = (runKey: string): string => {
  if (!RUN_KEY.test(runKey)) throw new RunArchiveError("run_key_invalid");
  return `results/${runKey}/`;
};
export const partsPrefix = (runKey: string): string => `${resultsPrefix(runKey)}parts/`;
export const indexesPrefix = (runKey: string): string => `${resultsPrefix(runKey)}generations/`;
export const watchPrefix = (runKey: string): string => `${resultsPrefix(runKey)}watch/`;
export const watchKey = (runKey: string, sequence: number): string => `${watchPrefix(runKey)}${String(sequence).padStart(6, "0")}.json`;
export const partKey = (runKey: string, hash: string): string => `${partsPrefix(runKey)}${hash}`;
export const indexKey = (runKey: string, generation: number): string => `${indexesPrefix(runKey)}${generationName(generation)}.json`;
/** A key no archive ever holds: what the check of the machine's credential asks to delete. */
export const deleteProbeKey = (runKey: string): string => `${resultsPrefix(runKey)}delete-probe`;

/** What a run's archive admits through the shared client: its parts, indexes and watch records, their listing prefixes, no overwrite. */
export function runArchiveLayout(runKey: string): ObjectLayout {
  const parts = partsPrefix(runKey);
  const indexes = indexesPrefix(runKey);
  const watch = watchPrefix(runKey);
  return {
    allowsKey: (key) => (key.startsWith(watch) && WATCH_NAME.test(key.slice(watch.length))) || (key.startsWith(parts) && HASH.test(key.slice(parts.length))) || (key.startsWith(indexes) && INDEX_NAME.test(key.slice(indexes.length))),
    allowsListPrefix: (prefix) => prefix === parts || prefix === indexes || prefix === watch,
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

const parse = (path: string): unknown => JSON.parse(readFileSync(path, "utf8"));

/** The run in a directory, held to the rules of a public single-lineage run. */
export async function openRun(dir: string): Promise<ArchivedRun> {
  let raw: unknown;
  try {
    raw = parse(join(dir, ARCHIVED_RUN_CONFIG));
  } catch {
    throw new RunArchiveError("run_invalid");
  }
  // Read before the contract's reader, so that a private run is always named as one.
  if (/"private_pool"\s*:/.test(JSON.stringify(raw)) || String((raw as { lineage_id?: unknown } | null)?.lineage_id).startsWith("private-")) throw new RunArchiveError("run_private");
  let config: TrainingRunConfig;
  try {
    config = readTrainingRunConfig(raw);
  } catch {
    throw new RunArchiveError("run_invalid");
  }
  if (config.population !== undefined) throw new RunArchiveError("run_unsupported");
  return { dir, runKey: config.seeds.run_key, configHash: await runConfigHash(config) };
}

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

/** The newest committed generation, or null before there is one; the directories must run from 0 without a gap. */
export function newestGeneration(dir: string): number | null {
  const root = join(dir, "generations");
  if (!existsSync(root)) return null;
  const names = readdirSync(root).filter((name) => !name.startsWith(".")).sort();
  if (names.some((name, at) => name !== generationName(at))) throw new RunArchiveError("generation_gap");
  return names.length === 0 ? null : names.length - 1;
}

/** One file of an archive: its path in the run directory, and its bytes when they are not simply the file's. */
interface Source {
  readonly path: string;
  readonly bytes?: Uint8Array;
}

function walk(dir: string, prefix: string): string[] {
  return readdirSync(join(dir, prefix)).flatMap((name) => {
    const path = `${prefix}/${name}`;
    const stat = lstatSync(join(dir, path));
    if (stat.isDirectory()) return walk(dir, path);
    if (!stat.isFile()) throw new RunArchiveError("generation_invalid");
    return [path];
  });
}

interface GenerationManifest {
  readonly files: Readonly<Record<string, string>>;
  readonly checkpoints: Readonly<Record<string, string>>;
}

async function generationFiles(run: ArchivedRun, generation: number): Promise<{ sources: Source[]; manifest: GenerationManifest }> {
  const own = `generations/${generationName(generation)}`;
  const manifest = parse(join(run.dir, own, "manifest.json")) as GenerationManifest & { run_config_hash: string };
  if (manifest.run_config_hash !== run.configHash) throw new RunArchiveError("generation_changed");
  const sources: Source[] = walk(run.dir, own).map((path) => ({ path }));
  for (const id of new Set(Object.values(manifest.checkpoints))) sources.push({ path: `checkpoints/${id}.safetensors` });
  for (const path of runFiles(run.dir)) if (isArchivedRunFile(path, generation) && !isGrowingRunFile(path)) sources.push({ path });
  for (const [path, bytes] of await growingFiles(run.dir)) sources.push({ path, bytes });
  return { sources: sources.sort((a, b) => (a.path < b.path ? -1 : 1)), manifest };
}

/** Where a packed piece goes; without one the files are only hashed. */
export type PartSink = (bytes: Uint8Array) => Promise<void>;

/**
 * Read a committed generation: its files' sizes and hashes, checked against its manifest and the checkpoints' names, and,
 * with a sink, the compressed pieces handed over one at a time (at most one piece is held).
 */
export async function packGeneration(run: ArchivedRun, generation: number, previous: string | null, sink?: PartSink, segmentBytes = SEGMENT_BYTES): Promise<RunArchiveIndex> {
  let sources: Source[];
  let manifest: GenerationManifest;
  try {
    ({ sources, manifest } = await generationFiles(run, generation));
  } catch (error) {
    throw error instanceof RunArchiveError ? error : new RunArchiveError("generation_invalid");
  }
  const segment = Buffer.allocUnsafe(segmentBytes);
  let filled = 0;
  const files: RunArchiveIndex["files"][number][] = [];
  const parts: RunArchiveIndex["parts"][number][] = [];
  const flush = async (): Promise<void> => {
    if (sink !== undefined) {
      const stored = zstdCompressSync(segment.subarray(0, filled), { params: { [constants.ZSTD_c_compressionLevel]: ZSTD_LEVEL } });
      parts.push({ sha256: sha256Of(stored), size: stored.byteLength, raw_size: filled });
      await sink(stored);
    }
    filled = 0;
  };
  for (const { path, bytes } of sources) {
    const hash = createHash("sha256");
    let size = 0;
    let fd: number | undefined;
    try {
      if (bytes === undefined) fd = openSync(join(run.dir, path), "r");
      for (;;) {
        const read = fd === undefined ? Buffer.from(bytes as Uint8Array).copy(segment, filled, size) : readSync(fd, segment, filled, segmentBytes - filled, size);
        if (read === 0) break;
        hash.update(segment.subarray(filled, filled + read));
        size += read;
        filled += read;
        if (filled === segmentBytes) await flush();
      }
    } catch (error) {
      if (error instanceof Error && "syscall" in error) throw new RunArchiveError("generation_invalid");
      throw error;
    } finally {
      if (fd !== undefined) closeSync(fd);
    }
    files.push({ path, size, sha256: hash.digest("hex") });
  }
  if (filled > 0) await flush();
  checkFiles(generation, files, manifest);
  return {
    schema_version: 1,
    data_class: "synthetic",
    run_key: run.runKey,
    run_config_hash: run.configHash,
    generation,
    ...(previous === null ? {} : { previous_index_hash: previous }),
    segment_size: segmentBytes,
    codec: { name: "zstd", level: ZSTD_LEVEL, library: process.versions.zstd as string },
    files: files as RunArchiveIndex["files"],
    parts: parts as RunArchiveIndex["parts"],
  };
}

/** The files are what the generation's manifest lists, each with its hash, and every checkpoint is named by its own. */
function checkFiles(generation: number, files: readonly RunArchiveIndex["files"][number][], manifest: GenerationManifest): void {
  const own = `generations/${generationName(generation)}/`;
  const found = new Map(files.filter((file) => file.path.startsWith(own)).map((file) => [file.path.slice(own.length), file.sha256]));
  found.delete("manifest.json");
  const stated = Object.entries(manifest.files);
  const checkpoints = files.filter((file) => file.path.startsWith("checkpoints/"));
  if (stated.length !== found.size || stated.some(([path, hash]) => found.get(path) !== hash) || checkpoints.some((file) => file.path !== `checkpoints/${file.sha256}.safetensors`)) {
    throw new RunArchiveError("generation_changed");
  }
}
