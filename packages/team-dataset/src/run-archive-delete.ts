// The owner's delete of a run's results, once they are safe at home:
//
//   run-archive-delete.ts --run-dir DIR --bucket NAME [--delete]
//
// DIR is a run `run-archive.ts pull` rebuilt. Without `--delete` it checks
// everything and says what would go and what stands against it. The bucket may
// hold the last copy of a run, so everything it holds must be here as well:
//   - the receipt of a whole pull that was not `--read-only`, and in the bucket
//     no object that receipt does not name (the machine may still be pushing);
//   - every generation's files, and the indexes are the receipt's;
//   - the event log, of which every archived one is the beginning, and the native
//     records of every generation, in the run or among the pull's copies;
//   - the results of its evaluations;
//   - the hours used and the stop, as the newest watch record has them.
//
// The parts go first, then the indexes and the watchdog's records. Before the
// first one goes, `<DIR>.pull/deleting.json` says that everything was here: only
// with it may a delete go on when no part is left to check against. What the
// bucket keeps (a bucket lock) is counted, not forced.
//
// A script of its own with a credential of its own: the machine's commands
// cannot reach it (`@areneon/object-store/remover`). Exit codes as
// run-archive.ts; a dry run ends with 1 when the delete would be refused.

import { createHash } from "node:crypto";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { CredentialError, type ObjectLayout, type ObjectStore, ObjectStoreError, R2Settings } from "@areneon/object-store";
import type { ObjectRemover } from "@areneon/object-store/remover";
import { isGrowingRunFile, readRunWatchRecord, type RunArchiveIndex, runArchiveIndexHash, type RunWatchRecord, sameArchive } from "@areneon/showdown-bridge";
import { type ArchivedRun, claimsPrefix, evaluationsPrefix, indexesPrefix, openRun, partsPrefix, RunArchiveError, runArchiveLayout, sha256Of, stopsPrefix } from "./run-archive.ts";
import { evaluationIsHere, storedEvaluations } from "./run-archive-evaluation.ts";
import { readGeneration } from "./run-archive-pack.ts";
import { olderRecordsDir, type PullReceipt, receiptFile, runObjects } from "./run-archive-pull.ts";
import { storedIndex } from "./run-archive-push.ts";
import { EVENT_LOG } from "./run-archive-records.ts";
import { storedWatch, watchAgrees } from "./run-archive-watch.ts";

const REFUSALS = {
  receipt_missing: "there is no receipt of a pull of this run beside the run directory",
  listing_changed: "the bucket holds an object the receipt does not name; pull the run again",
  copy_read_only: "the pull was made with --read-only, so the hours used and a stop are only in the bucket; pull the run without it",
  copy_slim: "the pull was made with --slim, so the learner states, streams and Episodes are only in the bucket; pull the run without it",
  copy_to_go_on: "the pull was made with --to-go-on, so the bulk files of the older generations are only in the bucket; pull the run without it",
  copy_partial: "the pull was of a part of the run only; pull the whole run before deleting it",
  index_changed: "an index in the bucket is not the one the receipt names; pull the run again",
  copy_changed: "the local copy no longer has every file its index lists",
  records_changed: "the local event log or a native record is not what the archive holds",
  watch_changed: "the local hours and stop are not the ones of the newest watch record in the bucket",
  evaluation_changed: "the results of an evaluation beside the run are not all that the bucket holds",
  parts_gone: "the bucket holds no part of the run, and no delete from here took them; nothing can be checked against it",
} as const;
export type RunDeleteRefusal = keyof typeof REFUSALS;

/** A reason not to delete, with the generation it is about, if it is about one. */
export interface Objection {
  readonly code: RunDeleteRefusal;
  readonly generation?: number;
}

export interface Deletion {
  /** What would go, in this order. */
  readonly keys: readonly string[];
  readonly counts: { readonly parts: number; readonly indexes: number; readonly evaluations: number; readonly stops: number; readonly watch: number };
  readonly objections: readonly Objection[];
  /** Write down that everything was found here; called before the first object goes. */
  readonly begin: () => void;
}

function receiptOf(run: ArchivedRun): PullReceipt | null {
  try {
    const receipt = JSON.parse(readFileSync(receiptFile(run.dir), "utf8")) as PullReceipt;
    return receipt.format === "run-pull/1" && receipt.run_key === run.runKey && receipt.run_config_hash === run.configHash ? receipt : null;
  } catch {
    return null;
  }
}

/** What a delete that has begun left: its receipt's hash and the newest watch record as it was in the bucket. */
interface Begun {
  readonly format: "run-delete/1";
  readonly receipt_sha256: string;
  readonly watch: RunWatchRecord;
}
const begunFile = (run: ArchivedRun): string => join(`${run.dir}.pull`, "deleting.json");
const receiptHash = (run: ArchivedRun): string => sha256Of(readFileSync(receiptFile(run.dir)));

/** The watch record of a delete that began from this very pull; null when none did. */
function begunWatch(run: ArchivedRun): RunWatchRecord | null {
  try {
    const begun = JSON.parse(readFileSync(begunFile(run), "utf8")) as Begun;
    return begun.format === "run-delete/1" && begun.receipt_sha256 === receiptHash(run) ? readRunWatchRecord(begun.watch) : null;
  } catch {
    return null;
  }
}

/** Whether the local copy has the changing records an archive holds: every one of the newest generation in the run itself. */
function recordsAreHere(run: ArchivedRun, index: RunArchiveIndex, newest: boolean): boolean {
  return index.files.filter((file) => isGrowingRunFile(file.path)).every(({ path, size, sha256 }) => {
    const places = newest || path === EVENT_LOG ? [run.dir] : [run.dir, olderRecordsDir(run.dir, index.generation)];
    return places.some((dir) => {
      if (!existsSync(join(dir, path))) return false;
      const bytes = readFileSync(join(dir, path));
      // The event log only grows: what was archived must be its beginning.
      return createHash("sha256").update(path === EVENT_LOG ? bytes.subarray(0, size) : bytes).digest("hex") === sha256;
    });
  });
}

/** What stands against one generation's archive going. */
async function objectionTo(store: ObjectStore, run: ArchivedRun, receipt: PullReceipt, generation: number): Promise<RunDeleteRefusal | null> {
  const index = await storedIndex(store, run.runKey, generation);
  if (index === null || (await runArchiveIndexHash(index)) !== receipt.index_hashes[generation]) return "index_changed";
  try {
    const local = await readGeneration(run, generation, { previous: index.previous_index_hash ?? null, watch: index.newest_watch_sequence ?? null });
    if (!sameArchive(index, local)) return "copy_changed";
  } catch {
    return "copy_changed";
  }
  return recordsAreHere(run, index, generation === receipt.index_hashes.length - 1) ? null : "records_changed";
}

/** The newest watch record of the bucket when its whole set can be read and is the run's; otherwise null. */
async function newestWatch(store: ObjectStore, run: ArchivedRun): Promise<RunWatchRecord | null> {
  try {
    return await storedWatch(store, run.runKey, run.configHash, null);
  } catch (error) {
    if (error instanceof RunArchiveError) return null;
    throw error;
  }
}

/** Whether every evaluation of the bucket is beside the run: the newest copy of a root holds all that the older ones do. */
async function evaluationsAreHere(store: ObjectStore, run: ArchivedRun): Promise<boolean> {
  try {
    return (await storedEvaluations(store, run.runKey)).every((index) => evaluationIsHere(run.dir, index));
  } catch (error) {
    if (error instanceof RunArchiveError) return false;
    throw error;
  }
}

/** What a delete would take, and everything that stands against it. */
export async function inspectDeletion(store: ObjectStore, run: ArchivedRun): Promise<Deletion> {
  const objects = await runObjects(store, run.runKey);
  const of = (prefix: string): string[] => objects.filter((key) => key.startsWith(prefix));
  const [parts, indexes, evaluations, stops] = [partsPrefix, indexesPrefix, evaluationsPrefix, stopsPrefix].map((prefix) => of(prefix(run.runKey))) as [string[], string[], string[], string[]];
  const claims = of(claimsPrefix(run.runKey));
  const rest = objects.filter((key) => !parts.includes(key));
  const counts = { parts: parts.length, indexes: indexes.length, evaluations: evaluations.length, stops: stops.length, claims: claims.length, watch: rest.length - indexes.length - evaluations.length - stops.length - claims.length };
  const objections: Objection[] = [];
  let watch: RunWatchRecord | null = null;
  const receipt = receiptOf(run);
  if (receipt === null) objections.push({ code: "receipt_missing" });
  else if (objects.length > 0) {
    const named = new Set(receipt.objects);
    if (objects.some((key) => !named.has(key))) objections.push({ code: "listing_changed" });
    if (receipt.slim !== false) objections.push({ code: "copy_slim" });
    if (receipt.to_go_on !== undefined) objections.push({ code: "copy_to_go_on" });
    if (receipt.read_only !== false) objections.push({ code: "copy_read_only" });
    if (receipt.objects.filter((key) => key.startsWith(indexesPrefix(run.runKey))).length !== receipt.index_hashes.length) objections.push({ code: "copy_partial" });
    if (parts.length > 0) {
      for (const generation of receipt.index_hashes.keys()) {
        const code = await objectionTo(store, run, receipt, generation);
        if (code !== null) objections.push({ code, generation });
      }
      if (!(await evaluationsAreHere(store, run))) objections.push({ code: "evaluation_changed" });
      watch = await newestWatch(store, run);
    } else {
      // The parts went first, after everything was found here. The watch records may be going already: the note has the newest.
      watch = begunWatch(run);
      if (watch === null) objections.push({ code: "parts_gone" });
    }
    if (watch === null ? parts.length > 0 : !watchAgrees(run, watch)) objections.push({ code: "watch_changed" });
  }
  const begin = (): void => {
    if (parts.length === 0) return; // only a delete that has begun comes here without one
    const begun: Begun = { format: "run-delete/1", receipt_sha256: receiptHash(run), watch: watch as RunWatchRecord };
    writeFileSync(begunFile(run), JSON.stringify(begun), { flush: true });
  };
  return { keys: [...parts, ...rest], counts, objections, begin };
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
    const { keys, counts, objections, begin } = await inspectDeletion(deps.openStore(settings, layout), run);
    if (values.delete !== true) {
      const generations = receiptOf(run)?.index_hashes.length ?? 0;
      deps.out(JSON.stringify({ run_key: run.runKey, would_delete: counts, generations: generations === 0 ? null : { first: 0, last: generations - 1 }, refusals: objections }));
    }
    for (const { code, generation } of objections) deps.err(`run-archive-delete: refused: ${code}: ${generation === undefined ? "" : `generation ${generation}: `}${REFUSALS[code]}`);
    if (values.delete !== true) deps.err(`run-archive-delete: nothing was deleted; ${objections.length > 0 ? "a delete would be refused" : "give --delete to delete"}`);
    if (objections.length > 0) return 1;
    if (values.delete !== true) return 0;
    begin();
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
    const known = error instanceof ObjectStoreError || error instanceof RunArchiveError;
    deps.err(`run-archive-delete: ${known ? error.message : "failed"}`);
    return 1;
  }
}
