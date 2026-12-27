// One committed generation as the parts and the index of its archive: which
// files belong to it, their hashes held to the generation's own manifest and the
// checkpoints' names, joined and compressed one bounded piece at a time.

import { createHash } from "node:crypto";
import { closeSync, openSync, readFileSync, readSync } from "node:fs";
import { join } from "node:path";
import { constants, zstdCompressSync } from "node:zlib";
import { generationName, isArchivedRunFile, isGrowingRunFile, type RunArchiveIndex } from "@areneon/showdown-bridge";
import { type ArchivedRun, newestGeneration, parse, RunArchiveError, SEGMENT_BYTES, sha256Of, walk, ZSTD_LEVEL } from "./run-archive.ts";
import { checkRecordSize, keepRecords, keptRecords, runFiles } from "./run-archive-records.ts";
import { checkFile, checkText } from "./run-archive-scan.ts";
import { countRefused, isWithoutGames, splitGames } from "./run-archive-without-games.ts";

/** One file of an archive: its path in the run directory, and its bytes when they are not simply the file's. */
export interface Source {
  readonly path: string;
  readonly bytes?: Uint8Array;
  /** Where the file is, when that is not its path in the directory. */
  readonly file?: string;
  /** What a list says of the file: held to what was really read when it is packed. */
  readonly stated?: { readonly size: number; readonly sha256: string };
}

interface GenerationManifest {
  readonly files: Readonly<Record<string, string>>;
  readonly checkpoints: Readonly<Record<string, string>>;
}

const byPath = (a: Source, b: Source): number => (a.path < b.path ? -1 : 1);

async function generationFiles(run: ArchivedRun, generation: number, reading: boolean): Promise<{ sources: Source[]; games: Source[]; manifest: GenerationManifest; kept: boolean }> {
  const own = `generations/${generationName(generation)}`;
  const manifest = parse(join(run.dir, own, "manifest.json")) as GenerationManifest & { run_config_hash: string };
  if (manifest.run_config_hash !== run.configHash) throw new RunArchiveError("generation_changed");
  const names = walk(run.dir, own).map((path) => path.slice(own.length + 1));
  const split = isWithoutGames(run.dir) ? splitGames(names) : { stored: names, games: [] };
  const place = (name: string): Source => ({ path: `${own}/${name}` });
  const sources = split.stored.map(place);
  const games = split.games.map(place).sort(byPath);
  for (const id of new Set(Object.values(manifest.checkpoints))) sources.push({ path: `checkpoints/${id}.safetensors` });
  for (const path of runFiles(run.dir)) {
    if (!isArchivedRunFile(path, generation) || isGrowingRunFile(path)) continue;
    if (path.startsWith("native/")) checkRecordSize(readFileSync(join(run.dir, path)));
    sources.push({ path });
  }
  if (reading) return { sources: sources.sort(byPath), games, manifest, kept: false };
  await keepRecords(run.dir);
  const records = keptRecords(run.dir, generation);
  // The newest generation's time is not over: wait for its records rather than go without.
  if (records === null && newestGeneration(run.dir) === generation) throw new RunArchiveError("run_busy");
  for (const [path, bytes] of records ?? []) sources.push({ path, bytes });
  return { sources: sources.sort(byPath), games, manifest, kept: records !== null };
}

/** What an index says of the rest of the archive when it is made. */
export interface Known {
  /** The hash of the index of the generation before; null for generation 0. */
  readonly previous: string | null;
  /** The number of the newest watch record in the bucket; null for none. */
  readonly watch: number | null;
}

/** Nothing is stored before all of it was searched for names, its files' names included. */
export function checkSources(dir: string, sources: readonly Source[]): void {
  for (const { path, bytes, file } of sources) {
    checkText(path);
    if (bytes === undefined) checkFile(file ?? join(dir, path));
    else checkText(Buffer.from(bytes).toString("utf8"));
  }
}

/** Where a packed piece goes; without one the files are only hashed. */
export type PartSink = (bytes: Uint8Array) => Promise<void>;

/**
 * Read a committed generation: its files' sizes and hashes, checked against its manifest and the checkpoints' names, and,
 * with a sink, the compressed pieces handed over one at a time (at most one piece is held).
 */
export const packGeneration = (run: ArchivedRun, generation: number, known: Known, sink?: PartSink, segmentBytes = SEGMENT_BYTES): Promise<RunArchiveIndex> => pack(run, generation, known, false, sink, segmentBytes);

/** Join files in their order, hash each, and hand over the joined bytes in compressed pieces. */
export async function packFiles(dir: string, sources: readonly Source[], sink: PartSink | undefined, segmentBytes: number): Promise<Pick<RunArchiveIndex, "files" | "parts">> {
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
  for (const { path, bytes, file } of sources) {
    const hash = createHash("sha256");
    let size = 0;
    let fd: number | undefined;
    try {
      if (bytes === undefined) fd = openSync(file ?? join(dir, path), "r");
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
  return { files: files as RunArchiveIndex["files"], parts: parts as RunArchiveIndex["parts"] };
}

/** The same of a run at home, only read: nothing is kept beside it, and its changing records are left out. */
export const readGeneration = (run: ArchivedRun, generation: number, known: Known): Promise<RunArchiveIndex> => pack(run, generation, known, true, undefined, SEGMENT_BYTES);

async function pack(run: ArchivedRun, generation: number, known: Known, reading: boolean, sink: PartSink | undefined, segmentBytes: number): Promise<RunArchiveIndex> {
  let sources: Source[];
  let games: Source[];
  let manifest: GenerationManifest;
  let kept: boolean;
  try {
    ({ sources, games, manifest, kept } = await generationFiles(run, generation, reading));
    if (sink !== undefined) {
      checkSources(run.dir, sources);
      for (const { path } of games) checkText(path); // the index names them
    }
  } catch (error) {
    throw error instanceof RunArchiveError ? error : new RunArchiveError("generation_invalid");
  }
  const { files, parts } = await packFiles(run.dir, sources, sink, segmentBytes);
  const left = games.length === 0 ? [] : (await packFiles(run.dir, games, undefined, segmentBytes)).files;
  checkFiles(generation, [...files, ...left], manifest);
  return {
    schema_version: 1,
    data_class: "synthetic",
    run_key: run.runKey,
    run_config_hash: run.configHash,
    generation,
    ...(known.previous === null ? {} : { previous_index_hash: known.previous }),
    ...(known.watch === null ? {} : { newest_watch_sequence: known.watch }),
    run_records_kept: kept,
    segment_size: segmentBytes,
    codec: { name: "zstd", level: ZSTD_LEVEL, library: process.versions.zstd as string },
    files,
    parts,
    // Also when it had none: whoever goes on from this generation alone must learn the rule.
    ...(!isWithoutGames(run.dir) ? {} : { left_out: { files: left as NonNullable<RunArchiveIndex["left_out"]>["files"], refused_games: countRefused(join(run.dir, "generations", generationName(generation))) } }),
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
