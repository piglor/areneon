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
// Beside the run it leaves `<out>.pull/` with the provenance export and
// `receipt.json`, which names every object it saw: the only thing that lets the
// owner delete them. It also leaves the push state, so a run that goes on from
// here pushes from the next generation.

import { createHash } from "node:crypto";
import { closeSync, fsyncSync, lstatSync, mkdirSync, mkdtempSync, openSync, renameSync, rmSync, writeFileSync, writeSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { zstdDecompressSync } from "node:zlib";
import type { ObjectStore } from "@areneon/object-store";
import { ARCHIVED_RUN_CONFIG, GROWING_RUN_FILES, type RunArchiveIndex, runArchiveIndexHash } from "@areneon/showdown-bridge";
import { indexesPrefix, indexKey, partKey, partsPrefix, RunArchiveError, sha256Of } from "./run-archive.ts";
import { confirmedBy, storedIndex, writePushState } from "./run-archive-push.ts";

export interface PullReceipt {
  readonly format: "run-pull/1";
  readonly run_key: string;
  readonly run_config_hash: string;
  /** The hash of every generation's index, from 0. */
  readonly index_hashes: readonly string[];
  /** Every object of the run the bucket held when the pull began, sorted. */
  readonly objects: readonly string[];
}

export const receiptFile = (runDir: string): string => join(`${runDir}.pull`, "receipt.json");

/** Every object of a run, sorted. */
export const runObjects = async (store: ObjectStore, runKey: string): Promise<string[]> => [...(await store.list(indexesPrefix(runKey))), ...(await store.list(partsPrefix(runKey)))].sort();

export interface PullInput {
  readonly store: ObjectStore;
  readonly runKey: string;
  /** A fresh path: the run appears there complete or not at all. */
  readonly out: string;
  /** The loop's `provenance` export of a run directory into another; it throws when the run does not verify. */
  readonly provenance: (runDir: string, outDir: string) => void;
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

/** Write one generation's files under `dir`, one part in memory at a time. */
async function unpackGeneration(store: ObjectStore, index: RunArchiveIndex, dir: string): Promise<void> {
  // The run's growing files are as the newest generation has them.
  for (const path of GROWING_RUN_FILES) onDisk(() => rmSync(join(dir, path), { force: true }));
  let piece: Uint8Array = new Uint8Array();
  let at = 0;
  let next = 0;
  for (const file of index.files) {
    const target = join(dir, file.path);
    const hash = createHash("sha256");
    onDisk(() => mkdirSync(dirname(target), { recursive: true }));
    // A checkpoint or the run config may be there from an earlier generation: written beside it, then compared by hash.
    const partial = `${target}.partial`;
    const fd = onDisk(() => openSync(partial, "wx", 0o644));
    try {
      for (let left = file.size; left > 0; ) {
        if (at === piece.byteLength) {
          piece = await unpack(store, index.run_key, index.parts[next] as RunArchiveIndex["parts"][number]);
          at = 0;
          next += 1;
        }
        const bytes = piece.subarray(at, at + left);
        hash.update(bytes);
        onDisk(() => {
          for (let done = 0; done < bytes.byteLength; ) done += writeSync(fd, bytes, done);
        });
        at += bytes.byteLength;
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

/** Rebuild a run at `out`; returns the receipt it left beside it. */
export async function pullRun(input: PullInput): Promise<PullReceipt> {
  const { store, runKey } = input;
  const out = resolve(input.out);
  if (occupied(out) || occupied(`${out}.pull`) || occupied(`${out}.push`)) throw new RunArchiveError("output_exists");
  const objects = await runObjects(store, runKey);
  const { indexes, hashes } = await readChain(store, runKey, objects);
  const scratch = onDisk(() => {
    mkdirSync(dirname(out), { recursive: true });
    return mkdtempSync(join(dirname(out), `.${basename(out)}.partial-`));
  });
  const partial = join(scratch, "run");
  try {
    for (const index of indexes) {
      await unpackGeneration(store, index, partial);
      input.say?.(`generation ${index.generation} is rebuilt`);
    }
    const beside = join(scratch, "pull");
    onDisk(() => mkdirSync(beside));
    try {
      input.provenance(partial, join(beside, "provenance"));
    } catch {
      throw new RunArchiveError("provenance_failed");
    }
    const newest = indexes.at(-1) as RunArchiveIndex;
    const receipt: PullReceipt = { format: "run-pull/1", run_key: runKey, run_config_hash: newest.run_config_hash, index_hashes: hashes, objects };
    const generations = await Promise.all(indexes.map(confirmedBy));
    onDisk(() => {
      writeFileSync(join(beside, "receipt.json"), `${JSON.stringify(receipt)}\n`, { flush: true });
      renameSync(partial, out);
      renameSync(beside, `${out}.pull`);
      writePushState(out, { format: "run-push/1", run_key: runKey, confirmed_generation: newest.generation, generations });
    });
    return receipt;
  } finally {
    rmSync(scratch, { recursive: true, force: true });
  }
}
