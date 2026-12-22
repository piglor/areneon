// The owner's delete of a run's results, once they are safe at home:
//
//   run-archive-delete.ts --run-dir DIR --bucket NAME [--delete]
//
// DIR is a run `run-archive.ts pull` rebuilt. Without `--delete` it only says
// what it would do. It refuses unless
//   - the receipt the pull left beside DIR is there and is this run's;
//   - the bucket holds no object the receipt does not name (the machine may
//     still be pushing), and the indexes it holds are the receipt's;
//   - every generation of DIR still has the files its index lists.
// The parts go first, then the indexes and the watchdog's records, so an
// interrupted delete is run again as it is. What the bucket keeps (a bucket lock) is counted, not forced.
//
// A script of its own with a credential of its own: the machine's commands
// cannot reach it (`@areneon/object-store/remover`). Exit codes as run-archive.ts.

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { parseArgs } from "node:util";
import { CredentialError, type ObjectLayout, type ObjectStore, ObjectStoreError, R2Settings } from "@areneon/object-store";
import type { ObjectRemover } from "@areneon/object-store/remover";
import { runArchiveIndexHash, sameArchive } from "@areneon/showdown-bridge";
import { type ArchivedRun, indexesPrefix, openRun, partsPrefix, runArchiveLayout } from "./run-archive.ts";
import { packGeneration } from "./run-archive-pack.ts";
import { type PullReceipt, receiptFile, runObjects } from "./run-archive-pull.ts";
import { storedIndex } from "./run-archive-push.ts";

const REFUSALS = {
  receipt_missing: "there is no receipt of a pull of this run beside the run directory",
  listing_changed: "the bucket holds an object the receipt does not name; pull the run again",
  index_changed: "an index in the bucket is not the one the receipt names; pull the run again",
  copy_partial: "the pull was of a part of the run only; pull the whole run before deleting it",
  copy_changed: "the local copy no longer has every file its indexes list",
} as const;
export type RunDeleteRefusal = keyof typeof REFUSALS;

export class RunDeleteError extends Error {
  override name = "RunDeleteError";
  readonly code: RunDeleteRefusal;

  constructor(code: RunDeleteRefusal) {
    super(`run delete refused: ${REFUSALS[code]}`);
    this.code = code;
  }
}

function receiptOf(run: ArchivedRun): PullReceipt {
  let receipt: PullReceipt;
  try {
    receipt = JSON.parse(readFileSync(receiptFile(run.dir), "utf8")) as PullReceipt;
  } catch {
    throw new RunDeleteError("receipt_missing");
  }
  if (receipt.format !== "run-pull/1" || receipt.run_key !== run.runKey || receipt.run_config_hash !== run.configHash) throw new RunDeleteError("receipt_missing");
  return receipt;
}

/** The objects that may go, parts before indexes: refused unless the bucket and the local copy are what the receipt says. */
export async function deletable(store: ObjectStore, run: ArchivedRun): Promise<string[]> {
  const receipt = receiptOf(run);
  const objects = await runObjects(store, run.runKey);
  const named = new Set(receipt.objects);
  if (objects.some((key) => !named.has(key))) throw new RunDeleteError("listing_changed");
  const isIndex = (key: string): boolean => key.startsWith(indexesPrefix(run.runKey));
  if (receipt.objects.filter(isIndex).length !== receipt.index_hashes.length) throw new RunDeleteError("copy_partial");
  const isPart = (key: string): boolean => key.startsWith(partsPrefix(run.runKey));
  const parts = objects.filter(isPart);
  const rest = objects.filter((key) => !isPart(key));
  // The parts went first, after everything was checked: with none left, an earlier delete was interrupted at the rest.
  if (parts.length === 0) return rest;
  for (const [generation, hash] of receipt.index_hashes.entries()) {
    const index = await storedIndex(store, run.runKey, generation);
    if (index === null || (await runArchiveIndexHash(index)) !== hash) throw new RunDeleteError("index_changed");
    let local;
    try {
      local = await packGeneration(run, generation, { previous: index.previous_index_hash ?? null, watch: index.newest_watch_sequence ?? null });
    } catch {
      throw new RunDeleteError("copy_changed");
    }
    if (!sameArchive(index, local)) throw new RunDeleteError("copy_changed");
  }
  return [...parts, ...rest];
}

export interface RunDeleteDeps {
  readonly env: Readonly<Record<string, string | undefined>>;
  readonly openStore: (settings: R2Settings, layout: ObjectLayout) => ObjectStore;
  readonly openRemover: (settings: R2Settings, layout: ObjectLayout) => ObjectRemover;
  readonly out: (line: string) => void;
  readonly err: (line: string) => void;
}

class UsageError extends Error {}

/** Run the command; returns the exit code. */
export async function runArchiveDeleteCli(argv: readonly string[], deps: RunDeleteDeps): Promise<number> {
  try {
    const settings = R2Settings.fromEnvironment(deps.env, argv, argv[argv.indexOf("--bucket") + 1] ?? "");
    let values;
    try {
      values = parseArgs({ args: [...argv], options: { "run-dir": { type: "string" }, bucket: { type: "string" }, delete: { type: "boolean" } }, strict: true, allowPositionals: false }).values;
    } catch {
      throw new UsageError("unknown or malformed option");
    }
    if (values["run-dir"] === undefined || values.bucket === undefined) throw new UsageError("--run-dir and --bucket are required");
    const run = await openRun(resolve(values["run-dir"]));
    const layout = runArchiveLayout(run.runKey);
    const keys = await deletable(deps.openStore(settings, layout), run);
    if (values.delete !== true) {
      deps.out(JSON.stringify({ run_key: run.runKey, would_delete: keys.length }));
      deps.err("run-archive-delete: nothing was deleted; give --delete to delete");
      return 0;
    }
    const remover = deps.openRemover(settings, layout);
    let deleted = 0;
    let kept = 0;
    for (const key of keys) {
      // The rest outlives the parts: with a part kept, the indexes and the watchdog's records stay too.
      if (kept > 0 && !key.startsWith(partsPrefix(run.runKey))) kept += 1;
      else if (await remover.remove(key)) deleted += 1;
      else kept += 1;
    }
    deps.out(JSON.stringify({ run_key: run.runKey, deleted, kept }));
    return 0;
  } catch (error) {
    if (error instanceof CredentialError || error instanceof UsageError) {
      deps.err(`run-archive-delete: ${error.message}`);
      return 2;
    }
    const known = error instanceof RunDeleteError || error instanceof ObjectStoreError || (error instanceof Error && error.name === "RunArchiveError");
    deps.err(`run-archive-delete: ${known ? error.message : "failed"}`);
    return 1;
  }
}
