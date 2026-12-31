// The RunArchiveIndex (ADR-008): one committed generation of a public training
// run as its machine stored it in the results bucket. The schema checks the
// shape; the rules the contract profile cannot say are checked here:
//   - every path is a safe relative path (`isSafeRelativePath`), the paths are
//     sorted and unique, and none is also a directory, both also ignoring case;
//   - every file belongs to this generation: its own directory, a checkpoint,
//     or a file of the run (`isArchivedRunFile`); its manifest and the run config are there;
//   - the pieces are `segment_size` long but the last, and add up to the files;
//   - the index of generation 0 names no previous index and every other does;
//   - the files left out are the generation's own ones that hold games (`holdsGames`), and none is archived as well.
// Reader messages are fixed words that quote no path or value.
//
// Stored as JCS bytes (`runArchiveIndexBytes`), named by the SHA-256 of them.

import { ajvFor } from "@areneon/schema/ajv";
import runArchiveIndexSchema from "@areneon/schema/contracts/v1/run-archive-index.schema.json" with { type: "json" };
import type { RunArchiveIndex } from "@areneon/schema/types/v1/run-archive-index.ts";
import { type Json, jcs } from "./canonical-json.ts";
import { nodeSha256 } from "./player-channel.ts";
import { isSafeRelativePath } from "./run-input-manifest.ts";

export type { RunArchiveIndex };
export type RunArchiveFile = RunArchiveIndex["files"][number];
export type RunArchivePart = RunArchiveIndex["parts"][number];

export class RunArchiveIndexError extends Error {
  override name = "RunArchiveIndexError";
}

const validIndex = ajvFor("contract").compile(runArchiveIndexSchema);

const fail = (message: string): never => {
  throw new RunArchiveIndexError(message);
};

/** The directory name of a generation in a run directory. */
export const generationName = (generation: number): string => `g${String(generation).padStart(6, "0")}`;

/** The run's config, always archived, so that any one generation says which run it is of. */
export const ARCHIVED_RUN_CONFIG = "run-config.json";

const EVENT_LOG = "backend-events.jsonl";
/** A record of the run in its `native/` directory, by a plain name: which one it is does not matter, so a new one is kept too. */
const RUN_RECORD = /^native\/[A-Za-z0-9_-][A-Za-z0-9._-]*\.json$/;
const OF_A_GENERATION = /^(?:metrics|native)\/g[0-9]{6}\.json$/;
const WARM_START = /^warm-start\/records\/(?:battle|preview)\.json$/;
/** What `import-start-point` copies into a run (`areneon_ml.loop.start_point`): the start it needs again to go on, and its ancestry. */
const START_POINT = /^start-point\/(?:(?:adoption|learner|provenance|run-config|sources|team-set|records\/[0-9a-f]{64})\.json|learner\.safetensors)$/;

/** The files of a run that change as it goes on: what an archive holds of them is what they were when it was made. */
export const isGrowingRunFile = (path: string): boolean => path === EVENT_LOG || (RUN_RECORD.test(path) && !OF_A_GENERATION.test(path));

/** Whether an archive of a generation may hold this file, beside the generation's directory and its checkpoints. */
export function isArchivedRunFile(path: string, generation: number): boolean {
  const name = generationName(generation);
  return path === ARCHIVED_RUN_CONFIG || path === `metrics/${name}.json` || path === `native/${name}.json` || WARM_START.test(path) || START_POINT.test(path) || isGrowingRunFile(path);
}

/**
 * Whether a file of a generation, its path in the generation's directory, holds games: the decisions, the Episodes, the records of refused
 * games. An archive made without the games leaves out these and no other. The same rule as `holds_games` in `areneon_ml.loop.left_out`.
 */
export const holdsGames = (name: string): boolean => /^(?:stream\.jsonl|episodes\/.+|refused-games\/.+)$/.test(name);

const CHECKPOINT = /^checkpoints\/[0-9a-f]{64}\.safetensors$/;

/** Read a RunArchiveIndex: the schema, then the rules above. Returns a copy. */
export function readRunArchiveIndex(value: unknown): RunArchiveIndex {
  if (!validIndex(value)) throw new RunArchiveIndexError(`invalid RunArchiveIndex: ${JSON.stringify(validIndex.errors)}`);
  const index = structuredClone(value) as unknown as RunArchiveIndex;
  const paths = index.files.map((file) => file.path);
  if (!paths.every(isSafeRelativePath)) fail("paths must be safe relative paths: no absolute path, no empty, dot or dot-dot segment and no backslash");
  if (paths.some((path, at) => at > 0 && path <= (paths[at - 1] as string))) fail("files must be sorted by path, each once");
  if (new Set(paths.map((path) => path.toLowerCase())).size !== paths.length) fail("paths must differ ignoring case: a case-insensitive disk would merge them");
  const directories = new Set(paths.flatMap((path) => path.split("/").slice(0, -1).map((_, at, parts) => parts.slice(0, at + 1).join("/").toLowerCase())));
  if (paths.some((path) => directories.has(path.toLowerCase()))) fail("a path cannot be both a file and a directory");
  const own = `generations/${generationName(index.generation)}/`;
  if (!paths.every((path) => path.startsWith(own) || CHECKPOINT.test(path) || isArchivedRunFile(path, index.generation))) fail("a file does not belong to this generation");
  if (!paths.includes(`${own}manifest.json`) || !paths.includes(ARCHIVED_RUN_CONFIG)) fail("the generation's manifest and the run config must be among the files");
  if (index.parts.some((part, at) => (at < index.parts.length - 1 ? part.raw_size !== index.segment_size : part.raw_size > index.segment_size))) fail("every part but the last must hold one whole segment");
  const total = (sizes: readonly number[]): number => sizes.reduce((sum, size) => sum + size, 0);
  if (total(index.files.map((file) => file.size)) !== total(index.parts.map((part) => part.raw_size))) fail("the parts must hold exactly the files' bytes");
  const missing = index.left_out?.files.map((file) => file.path) ?? [];
  if (missing.some((path, at) => !isSafeRelativePath(path) || !path.startsWith(own) || !holdsGames(path.slice(own.length)) || path <= (missing[at - 1] ?? "") || paths.includes(path))) fail("only files that hold games may be left out, sorted by path, each once and none of them archived");
  if ((index.generation === 0) !== (index.previous_index_hash === undefined)) fail("generation 0 names no previous index and every other generation names one");
  if (!index.run_records_kept && paths.some(isGrowingRunFile)) fail("an archive that kept no run records cannot hold one");
  return index;
}

/** The bytes the index is stored as: its JCS form. */
export const runArchiveIndexBytes = (index: RunArchiveIndex): Uint8Array => new TextEncoder().encode(jcs(index as unknown as Json));

/** The index's hash: SHA-256 of its JCS bytes. */
export const runArchiveIndexHash = (index: RunArchiveIndex): Promise<string> => nodeSha256(runArchiveIndexBytes(index));

/**
 * Whether two indexes describe the same generation, by its files' hashes: all but the parts and the compressor that wrote
 * them, and but what depends on the moment (the run's growing files and the newest watch record).
 */
export function sameArchive(a: RunArchiveIndex, b: RunArchiveIndex): boolean {
  const content = ({ parts: _parts, codec: _codec, segment_size: _segment, run_records_kept: _kept, newest_watch_sequence: _watch, files, ...rest }: RunArchiveIndex): string =>
    jcs({ ...rest, files: files.filter((file) => !isGrowingRunFile(file.path)) } as unknown as Json);
  return content(a) === content(b);
}
