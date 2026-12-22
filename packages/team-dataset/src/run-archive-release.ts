// May the rented machine be given up? A last push of everything the run has,
// then a look at what is in the bucket: the machine may go when every committed
// generation is confirmed there and the newest watch record, with a stop if
// there is one, says what the watchdog's files say. What is missing is named as
// a loss. Nothing here can end or keep a machine: that is its owner's, at the
// provider.

import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { type ObjectStore, ObjectStoreError } from "@areneon/object-store";
import { type ArchivedRun, newestGeneration, RunArchiveError } from "./run-archive.ts";
import { pushCommitted, readPushState } from "./run-archive-push.ts";
import { watchDir, WatchLog } from "./run-archive-watch.ts";

export interface ReleaseInput {
  readonly store: ObjectStore;
  readonly run: ArchivedRun;
  /** Whether a process of this number lives. */
  readonly alive: (pid: number) => boolean;
  readonly say: (line: string) => void;
}

/** The processes the watchdog's state names: itself and the leader of the run. */
function processes(run: ArchivedRun): number[] {
  const path = join(watchDir(run.dir), "watch.json");
  if (!existsSync(path)) return [];
  try {
    const { pid, started } = JSON.parse(readFileSync(path, "utf8")) as { pid?: number; started?: { pid?: number } };
    return [pid, started?.pid].filter((found) => found !== undefined);
  } catch {
    throw new RunArchiveError("watch_invalid");
  }
}

/** Why something could not be stored, in the fixed words of its refusal. */
const reason = (error: unknown): string => (error instanceof RunArchiveError || error instanceof ObjectStoreError ? error.message : "it could not be stored");

/** What would be lost with the machine, in words for its owner; empty when it may go. Refused while the run is going. */
export async function releaseLosses(input: ReleaseInput): Promise<string[]> {
  const { store, run, alive, say } = input;
  if (processes(run).some(alive)) throw new RunArchiveError("run_going");
  const losses: string[] = [];
  let watch: number | null = null;
  try {
    const log = await WatchLog.open(store, run);
    await log.push(true);
    // Read again as a whole set, as a pull will.
    watch = (await WatchLog.open(store, run)).newest?.sequence ?? null;
    if (watch === null) losses.push("the hours used and any stop: the watchdog has left no state");
  } catch (error) {
    const stop = existsSync(join(watchDir(run.dir), "stop.json")) ? "that the run was stopped, and the hours used" : "the hours used since the last stored record";
    losses.push(`${stop} (${reason(error)})`);
  }
  const newest = newestGeneration(run.dir);
  let why = "";
  try {
    await pushCommitted(store, run, { say, recheck: true, watch, final: true });
  } catch (error) {
    why = ` (${reason(error)})`;
  }
  const confirmed = readPushState(run)?.confirmed_generation ?? -1;
  if (newest !== null && confirmed < newest) losses.push(`${confirmed + 1 === newest ? `generation ${newest}` : `generations ${confirmed + 1} to ${newest}`}${why}`);
  else if (why !== "") losses.push(`the generations up to ${confirmed}: they were stored, but it cannot be seen that they still are${why}`);
  return losses;
}
