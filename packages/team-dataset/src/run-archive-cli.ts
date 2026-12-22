// The command line of the results archive, logic kept here so a test can drive
// it with a fake store; `scripts/run-archive.ts` only wires the process.
//
//   run-archive.ts push --run-dir DIR --bucket NAME [--follow --until-generation N]
//       the machine: put every committed generation that is not in the bucket yet; with --follow, keep going as the
//       run commits more, until generation N is there or the watchdog has stopped the run
//   run-archive.ts check --run-dir DIR --bucket NAME
//       the machine: the credential can list this run's results and may not delete
//
// `push` makes the same check first. The credentials come from this command's
// environment only (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_ENDPOINT_URL,
// AWS_DEFAULT_REGION, AWS_SESSION_TOKEN); a command line that carries one is
// refused. The run itself is another process, started without them.
//
// Exit codes: 0 done (one JSON line on stdout), 1 a refusal or a store failure
// (`run-archive: <code>: <fixed message>` on stderr), 2 a usage or credential
// error. With --follow a store failure is reported and tried again.

import { existsSync } from "node:fs";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { CredentialError, type ObjectLayout, type ObjectStore, ObjectStoreError, R2Settings } from "@areneon/object-store";
import { ARCHIVED_RUN_CONFIG } from "@areneon/showdown-bridge";
import { type ArchivedRun, deleteProbeKey, indexesPrefix, newestGeneration, openRun, RunArchiveError, runArchiveLayout } from "./run-archive.ts";
import { lockPush, pushCommitted } from "./run-archive-push.ts";
import { checkFile } from "./run-archive-scan.ts";
import { WatchLog } from "./run-archive-watch.ts";

export interface RunArchiveDeps {
  readonly env: Readonly<Record<string, string | undefined>>;
  readonly openStore: (settings: R2Settings, layout: ObjectLayout) => ObjectStore;
  /** Whether the store refuses the credential a delete of a key that never exists. */
  readonly deleteIsDenied: (settings: R2Settings, key: string) => Promise<boolean>;
  readonly sleep: (ms: number) => Promise<void>;
  readonly out: (line: string) => void;
  readonly err: (line: string) => void;
}

const POLL_MS = 15_000;

class UsageError extends Error {}

const OPTIONS = {
  "run-dir": { type: "string" },
  bucket: { type: "string" },
  follow: { type: "boolean" },
  "until-generation": { type: "string" },
} as const;

function options(argv: readonly string[]): { dir: string; bucket: string; until: number | null } {
  let values;
  try {
    values = parseArgs({ args: [...argv], options: OPTIONS, strict: true, allowPositionals: false }).values;
  } catch {
    throw new UsageError("unknown or malformed option");
  }
  const { "run-dir": dir, bucket, follow, "until-generation": until } = values;
  if (dir === undefined || bucket === undefined) throw new UsageError("--run-dir and --bucket are required");
  if ((follow === true) !== (until !== undefined)) throw new UsageError("--follow and --until-generation go together");
  if (until !== undefined && !/^(0|[1-9][0-9]{0,5})$/.test(until)) throw new UsageError("--until-generation is a generation number");
  return { dir: resolve(dir), bucket, until: until === undefined ? null : Number(until) };
}

const report = (error: unknown, deps: RunArchiveDeps): void => {
  if (error instanceof RunArchiveError || error instanceof CredentialError) deps.err(`run-archive: ${error.code}: ${error.message}`);
  else if (error instanceof ObjectStoreError) deps.err(`run-archive: store: ${error.code}: ${error.message}`);
  else if (error instanceof UsageError) deps.err(`run-archive: ${error.message}`);
  else deps.err("run-archive: failed");
};

/** Push what there is now. */
async function pushOnce(store: ObjectStore, run: ArchivedRun, say: (line: string) => void): Promise<number | null> {
  const watch = await WatchLog.open(store, run);
  await watch.push();
  return pushCommitted(store, run, { say, recheck: true, watch: watch.newest?.sequence ?? null });
}

/** Push as the run goes on; a store failure waits for the next round, a refusal ends the command. */
async function follow(store: ObjectStore, run: ArchivedRun, until: number, deps: RunArchiveDeps): Promise<number | null> {
  const say = (line: string): void => deps.err(`run-archive: ${line}`);
  let watch: WatchLog | null = null;
  for (let recheck = true; ; ) {
    // Read before the push: a run that stops meanwhile gets one more round.
    const stopped = existsSync(join(`${run.dir}.watch`, "stop.json"));
    try {
      watch ??= await WatchLog.open(store, run);
      await watch.push(); // small, and a stop or the hours used must not wait for a generation
      const confirmed = await pushCommitted(store, run, { say, recheck, watch: watch.newest?.sequence ?? null });
      recheck = false;
      if ((confirmed ?? -1) >= until || (stopped && confirmed === newestGeneration(run.dir))) {
        await watch.push();
        return confirmed;
      }
    } catch (error) {
      if (!(error instanceof ObjectStoreError || (error instanceof RunArchiveError && error.code === "run_busy"))) throw error;
      report(error, deps);
    }
    await deps.sleep(POLL_MS);
  }
}

/** Run the command; returns the exit code. */
export async function runArchiveCli(argv: readonly string[], deps: RunArchiveDeps): Promise<number> {
  try {
    const [command, ...rest] = argv;
    if (command !== "push" && command !== "check") throw new UsageError("usage: run-archive push|check ...");
    const bucketAt = rest.indexOf("--bucket");
    // The credential rule comes first: an option that names one is reported as that, not as an unknown option.
    const settings = R2Settings.fromEnvironment(deps.env, argv, rest[bucketAt + 1] ?? "");
    const { dir, until } = options(rest);
    const run = await openRun(dir);
    checkFile(join(dir, ARCHIVED_RUN_CONFIG)); // the run key is in every object's name, and goes there first
    const store = deps.openStore(settings, runArchiveLayout(run.runKey));
    // The listing proves the credential works, so a refused delete is about the delete.
    const generations = (await store.list(indexesPrefix(run.runKey))).length;
    if (!(await deps.deleteIsDenied(settings, deleteProbeKey(run.runKey)))) throw new RunArchiveError("delete_allowed");
    if (command === "check") {
      deps.out(JSON.stringify({ run_key: run.runKey, generations, delete_denied: true }));
      return 0;
    }
    const say = (line: string): void => deps.err(`run-archive: ${line}`);
    const unlock = lockPush(dir);
    try {
      const confirmed = until === null ? await pushOnce(store, run, say) : await follow(store, run, until, deps);
      deps.out(JSON.stringify({ run_key: run.runKey, confirmed_generation: confirmed }));
    } finally {
      unlock();
    }
    return 0;
  } catch (error) {
    report(error, deps);
    return error instanceof UsageError || error instanceof CredentialError ? 2 : 1;
  }
}
