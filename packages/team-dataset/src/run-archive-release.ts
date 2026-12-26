// May the rented machine be given up? A last push of everything the run has,
// then a look at what is in the bucket: the machine may go when every committed
// generation is confirmed there, the results of every evaluation beside the run
// are, and the newest watch record, with a stop if
// there is one, says what the watchdog's files say. What is missing is named as
// a loss. Nothing here can end or keep a machine: that is its owner's, at the
// provider.

import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { type ObjectStore, ObjectStoreError } from "@areneon/object-store";
import { campaignCanGoOn } from "@areneon/showdown-bridge";
import { type ArchivedRun, newestGeneration, RunArchiveError } from "./run-archive.ts";
import { CAMPAIGN, type CampaignPorts, campaignState } from "./run-archive-campaign.ts";
import { takeClaim } from "./run-archive-claim.ts";
import { evaluationPath, evaluationRoots, pushEvaluation, unknownBeside } from "./run-archive-evaluation.ts";
import { lockFile, pushCommitted, readPushState } from "./run-archive-push.ts";
import { watchDir, WatchLog } from "./run-archive-watch.ts";

export interface ReleaseInput {
  readonly store: ObjectStore;
  readonly run: ArchivedRun;
  /** Why the bucket could not be asked whether the credential may delete: nothing is stored with it then. */
  readonly unusable: ObjectStoreError | null;
  /** Whether a process of this number lives. */
  readonly alive: (pid: number) => boolean;
  /** The hashes of the evaluation datasets that were verified as synthetic. */
  readonly verified: readonly string[];
  readonly campaign: CampaignPorts;
  readonly say: (line: string) => void;
}

/** What the watchdog's state says of its own run: how it ended, and the processes; null while there is none. */
function watchdogState(run: ArchivedRun): { exit_code?: number | null; pid?: number; started?: { pid?: number } } | null {
  const path = join(watchDir(run.dir), "watch.json");
  if (!existsSync(path)) return null;
  try {
    return JSON.parse(readFileSync(path, "utf8")) as object;
  } catch {
    throw new RunArchiveError("watch_invalid");
  }
}

/** The processes the watchdog's state names: itself and the leader of the run. */
export function processes(run: ArchivedRun): number[] {
  const state = watchdogState(run);
  return [state?.pid, state?.started?.pid].filter((found) => found !== undefined);
}

/** Whether the watchdog has said how the run ended. While it watches, and after a crash of it, it has not. */
export const watchEnded = (run: ArchivedRun): boolean => typeof watchdogState(run)?.exit_code === "number";

/** Why something could not be stored, in the fixed words of its refusal. */
const reason = (error: unknown): string => (error instanceof RunArchiveError || error instanceof ObjectStoreError ? error.message : "it could not be stored");

/** A bucket that refuses everything for one reason. */
function unusable(error: ObjectStoreError): ObjectStore {
  const refuse = (): Promise<never> => Promise.reject(error);
  return { putIfAbsent: refuse, get: refuse, head: refuse, list: refuse, overwriteCurrent: refuse };
}

/** Why the bucket would not take this machine's claim; null when the machine has the run. */
async function claimRefused(store: ObjectStore, run: ArchivedRun): Promise<ObjectStoreError | null> {
  try {
    await takeClaim(store, run);
    return null;
  } catch (error) {
    if (error instanceof ObjectStoreError) return error;
    throw error;
  }
}

export interface ReleaseVerdict {
  /** What would be lost with the machine, in words for its owner. */
  readonly losses: readonly string[];
  /** A battle campaign that could still go on: as far as it is in the bucket, or lost because it was cut off without its list. Null: none. */
  readonly unfinishedCampaign: "stored" | "lost" | null;
}

/** What would be lost with the machine, in words for its owner; empty when it may go. Refused while the run is going. */
export async function releaseLosses(input: ReleaseInput): Promise<ReleaseVerdict> {
  const { run, alive } = input;
  if (processes(run).some(alive)) throw new RunArchiveError("run_going");
  const campaign = evaluationRoots(run.dir).includes(CAMPAIGN) ? evaluationPath(run.dir, CAMPAIGN) : null;
  if (campaign !== null) {
    const unlock = lockFile(join(campaign, ".lock"));
    if (unlock === null) throw new RunArchiveError("evaluation_running");
    unlock();
  }
  const state = campaign === null ? "passed" : campaignState(campaign);
  // A machine that was replaced stores nothing more: its hours are not the run's any longer. The refusal ends the command.
  const refused = input.unusable ?? (await claimRefused(input.store, run));
  const store = refused === null ? input.store : unusable(refused);
  const { say } = input;
  const stopFile = join(watchDir(run.dir), "stop.json");
  const losses: string[] = [];
  let watch: number | null = null;
  try {
    const log = await WatchLog.open(store, run);
    await log.push(true);
    // Read again as a whole set, as a pull will.
    watch = (await WatchLog.open(store, run)).newest?.sequence ?? null;
    // Without its state the watchdog's stop could not be stored, whatever the bucket has from before.
    if (!existsSync(join(watchDir(run.dir), "watch.json"))) losses.push(existsSync(stopFile) ? "that the run was stopped: there is a stop record, but the watchdog's state it belongs to is gone" : "the hours used and any stop: the watchdog has left no state");
  } catch (error) {
    const stop = existsSync(stopFile) ? "that the run was stopped, and the hours used" : "the hours used since the last stored record";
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
  for (const root of evaluationRoots(run.dir)) {
    if (root === CAMPAIGN && state === null) continue; // said below, and given up apart
    try {
      await pushEvaluation(store, run, root, input.verified, undefined, input.campaign);
      say(`the evaluation results in ${root} are in the bucket`);
    } catch (error) {
      losses.push(`the evaluation results in ${root} (${reason(error)})`);
    }
  }
  for (const name of unknownBeside(run.dir)) say(`not stored: the directory ${name} beside the run; nothing here knows it, and it goes with the machine`);
  return { losses, unfinishedCampaign: state === null ? "lost" : campaignCanGoOn({ state }) ? "stored" : null };
}
