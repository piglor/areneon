// The command line of the results archive, logic kept here so a test can drive
// it with a fake store; `scripts/run-archive.ts` only wires the process.
//
//   run-archive.ts push --run-dir DIR --bucket NAME [--follow --until-generation N]
//       the machine: put every committed generation that is not in the bucket yet; with --follow, keep going as the
//       run commits more, until generation N is there or the watchdog has stopped the run
//   run-archive.ts push-evaluations --run-dir DIR --bucket NAME [--follow] [--evaluation-dataset DIR]...
//       the machine: put the finished evaluations and the battle campaign, however it ended, beside the run in the bucket (release does it too, with the
//       same option); a team dataset other than the run's own must be given, and is read to see that it is synthetic
//   With --without-games, given at the first push, a run's games stay on the machine; every later push of the run goes by it
//   run-archive.ts check --run-dir DIR --bucket NAME
//       the machine: the credential can list this run's results and may not delete
//   run-archive.ts claim --run-dir DIR --for RUN --bucket NAME
//       a machine that goes on with a run, before it pulls it: DIR holds the run config, RUN is where the run will be. The machine that had
//       the run ends its own part when it sees the claim. Given again on the same machine it changes nothing
//   run-archive.ts release --run-dir DIR --bucket NAME [--anyway] [--give-up-campaign]
//       the machine, after the run: push what is left and say whether the machine may be given up; refused, with what
//       would be lost, until everything is stored and read back, or until --anyway;
//       a battle campaign that could still go on is given up only with --give-up-campaign. A machine that was replaced gets
//       the answer superseded: another one has the run, and nothing more is stored from here
//   run-archive.ts pull --run-key KEY --out DIR --bucket NAME [--python FILE] [--read-only | --slim | --to-go-on] [--to-generation N]
//       the owner, or a new machine: rebuild the whole run in a fresh directory, verify it and leave a receipt; with
//       --read-only only to look at it (the watchdog refuses to start it), with --slim also without the bulk files; with --to-go-on for a new
//       machine: without the bulk files of generations the run will not read again, and without the export that needs them; with --to-generation to go back to an older generation
//
// `push` makes the same check first; `pull` needs a credential that may only read. The credentials come from this command's
// environment only (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_ENDPOINT_URL,
// AWS_DEFAULT_REGION, AWS_SESSION_TOKEN); a command line that carries one is
// refused. The run itself is another process, started without them.
//
// Exit codes: 0 done (one JSON line on stdout), 1 a refusal or a store failure
// (`run-archive: <code>: <fixed message>` on stderr), 2 a usage or credential
// error, 3 for `superseded`: another machine went on with the run. With --follow a store failure is reported and tried again.

import { spawnSync } from "node:child_process";
import { existsSync, statSync } from "node:fs";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { CredentialError, type ObjectLayout, type ObjectStore, ObjectStoreError, R2Settings } from "@areneon/object-store";
import { ARCHIVED_RUN_CONFIG, type RunClaim, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { assertPairHealthReport, readPairCampaignState } from "./pair-campaign-files.ts";
import { type ArchivedRun, deleteProbeKey, indexesPrefix, newestGeneration, openRun, parse, RunArchiveError, runArchiveLayout, walk } from "./run-archive.ts";
import { claimFile, holdClaim, takeClaim } from "./run-archive-claim.ts";
import { CAMPAIGN, type CampaignPorts } from "./run-archive-campaign.ts";
import { checkPlain, evaluationPath, evaluationRoots, pushEvaluation } from "./run-archive-evaluation.ts";
import { storeUntil, uploadUntil } from "./run-archive-pause.ts";
import { pullRun } from "./run-archive-pull.ts";
import { lockPush, pushCommitted, readPushState, writePushHeartbeat } from "./run-archive-push.ts";
import { chooseWithoutGames } from "./run-archive-without-games.ts";
import { processes, releaseLosses, watchEnded } from "./run-archive-release.ts";
import { checkFile } from "./run-archive-scan.ts";
import { WatchLog } from "./run-archive-watch.ts";

export interface RunArchiveDeps {
  readonly env: Readonly<Record<string, string | undefined>>;
  readonly openStore: (settings: R2Settings, layout: ObjectLayout) => ObjectStore;
  /** Whether the store refuses the credential a delete of a key that never exists. */
  readonly deleteIsDenied: (settings: R2Settings, key: string) => Promise<boolean>;
  /** The loop's `provenance` export of a run directory, by this Python; it throws when the run does not verify. */
  readonly provenance: (python: string, runDir: string, outDir: string) => void;
  /** Read a team dataset for a format and give its hash; it throws unless every team of it is proven synthetic. */
  readonly syntheticDataset: (dir: string, formatId: string) => string;
  /** The hashes of the teams the run config's dataset gives the run; it throws unless the dataset is the one named and proven synthetic. */
  readonly syntheticTeams: (config: TrainingRunConfig) => ReadonlySet<string>;
  /** Whether a process of this number lives on this machine. */
  readonly alive: (pid: number) => boolean;
  readonly sheetConfig: (config: TrainingRunConfig) => string;
  readonly sleep: (ms: number) => Promise<void>;
  readonly out: (line: string) => void;
  readonly err: (line: string) => void;
}

const POLL_MS = 15_000;
const EVALUATION_POLL_MS = 60_000;

class UsageError extends Error {}

const GENERATION = /^(0|[1-9][0-9]{0,5})$/;

const OPTIONS = {
  "run-dir": { type: "string" },
  bucket: { type: "string" },
  follow: { type: "boolean" },
  "until-generation": { type: "string" },
  anyway: { type: "boolean" },
  "without-games": { type: "boolean" },
  "give-up-campaign": { type: "boolean" },
  "evaluation-dataset": { type: "string", multiple: true },
} as const;
const CLAIM_OPTIONS = { "run-dir": { type: "string" }, for: { type: "string" }, bucket: { type: "string" } } as const;
const PULL_OPTIONS = { "run-key": { type: "string" }, out: { type: "string" }, bucket: { type: "string" }, python: { type: "string", default: ".venv/bin/python" }, "read-only": { type: "boolean" }, slim: { type: "boolean" }, "to-go-on": { type: "boolean" }, "to-generation": { type: "string" } } as const;

function parsed<T>(parse: () => T): T {
  try {
    return parse();
  } catch {
    throw new UsageError("unknown or malformed option");
  }
}

function pullOptions(argv: readonly string[]): { runKey: string; out: string; python: string; readOnly: boolean; slim: boolean; toGoOn: boolean; toGeneration?: number } {
  const { "run-key": runKey, out, bucket, python, "read-only": readOnly, slim, "to-go-on": toGoOn, "to-generation": to } = parsed(() => parseArgs({ args: [...argv], options: PULL_OPTIONS, strict: true, allowPositionals: false }).values);
  if (runKey === undefined || out === undefined || bucket === undefined) throw new UsageError("--run-key, --out and --bucket are required");
  if (toGoOn === true && (readOnly === true || slim === true)) throw new UsageError("--to-go-on is for a run that goes on, --read-only and --slim are only to look at one");
  if (to !== undefined && !GENERATION.test(to)) throw new UsageError("--to-generation is a generation number");
  return { runKey, out, python, readOnly: readOnly === true, slim: slim === true, toGoOn: toGoOn === true, ...(to === undefined ? {} : { toGeneration: Number(to) }) };
}

function options(argv: readonly string[], releasing: boolean, evaluations: boolean): { dir: string; bucket: string; follows: boolean; until: number | null; anyway: boolean; giveUp: boolean; withoutGames: boolean; datasets: string[] } {
  const values = parsed(() => parseArgs({ args: [...argv], options: OPTIONS, strict: true, allowPositionals: false }).values);
  const { "run-dir": dir, bucket, follow, "until-generation": until, anyway, "give-up-campaign": giveUp, "without-games": withoutGames, "evaluation-dataset": datasets } = values;
  if (releasing ? follow === true || until !== undefined : anyway === true || giveUp === true) throw new UsageError("--anyway and --give-up-campaign are for release, --follow and --until-generation are for push");
  if (dir === undefined || bucket === undefined) throw new UsageError("--run-dir and --bucket are required");
  if (!evaluations && (follow === true) !== (until !== undefined)) throw new UsageError("--follow and --until-generation go together");
  if (until !== undefined && !GENERATION.test(until)) throw new UsageError("--until-generation is a generation number");
  return { dir: resolve(dir), bucket, follows: follow === true, until: until === undefined ? null : Number(until), anyway: anyway === true, giveUp: giveUp === true, withoutGames: withoutGames === true, datasets: datasets ?? [] };
}

const report = (error: unknown, deps: RunArchiveDeps): void => {
  if (error instanceof RunArchiveError || error instanceof CredentialError) deps.err(`run-archive: ${error.code}: ${error.message}`);
  else if (error instanceof ObjectStoreError) deps.err(`run-archive: store: ${error.code}: ${error.message}`);
  else if (error instanceof UsageError) deps.err(`run-archive: ${error.message}`);
  else deps.err("run-archive: failed");
};

/** Push what there is now. */
async function pushOnce(store: ObjectStore, run: ArchivedRun, deps: RunArchiveDeps): Promise<number | null> {
  // A run that was ended just after a commit writes no metrics for it any more.
  const watched = processes(run);
  const claim = await takeClaim(store, run);
  const watch = await WatchLog.open(store, run);
  await watch.push();
  return pushCommitted(store, run, { say: (line) => deps.err(`run-archive: ${line}`), recheck: true, final: watched.length > 0 && !watched.some(deps.alive), watch: watch.newest?.sequence ?? null, beforeIndex: () => holdClaim(store, run, claim) });
}

/**
 * Push as the run goes on; a store failure waits for the next round, a refusal ends the command. The last generation's judgement
 * comes some seconds after its files and may be a stop: the push waits for it and for the run's end, for a machine may vanish without a `release`.
 */
async function follow(store: ObjectStore, run: ArchivedRun, until: number, deps: RunArchiveDeps): Promise<number | null> {
  const say = (line: string): void => deps.err(`run-archive: ${line}`);
  let claim: RunClaim | null = null;
  let watch: WatchLog | null = null;
  let failing: string | null = "not_checked_yet"; // until this push has seen that the bucket holds what the last one stored
  const beat = (): void => writePushHeartbeat(run.dir, failing);
  for (let recheck = true; ; ) {
    // Read before the push: a run that stops meanwhile gets one more round.
    const stopped = existsSync(join(`${run.dir}.watch`, "stop.json"));
    beat();
    try {
      if (claim === null) claim = await takeClaim(store, run);
      else await holdClaim(store, run, claim);
      const held = claim;
      const ended = watchEnded(run);
      watch ??= await WatchLog.open(store, run);
      await watch.push(); // small, and a stop or the hours used must not wait for a generation
      // A run that was ended just after a commit writes no metrics for it any more.
      const final = stopped && !processes(run).some(deps.alive);
      const confirmed = await pushCommitted(store, run, { say, recheck, watch: watch.newest?.sequence ?? null, beat, final, beforeIndex: () => holdClaim(store, run, held) });
      recheck = false;
      failing = null;
      // Judged is not ended: the time used grows until the watchdog has seen the loop end.
      const judged = ended || watch.newest === null || (watch.newest.judged_generation >= until && !processes(run).some(deps.alive));
      if (((confirmed ?? -1) >= until && judged) || (stopped && confirmed === newestGeneration(run.dir))) {
        await watch.push(true); // a stop is written before the state that calls its generation judged, so it is there now
        return confirmed;
      }
    } catch (error) {
      if (!(error instanceof ObjectStoreError || (error instanceof RunArchiveError && error.code === "run_busy"))) {
        // The push ends: its last heartbeat says why, and the watchdog stops the run of a machine that was replaced.
        failing = error instanceof RunArchiveError ? error.code : "failed";
        beat();
        throw error;
      }
      report(error, deps);
      failing = error.code;
    }
    beat();
    await deps.sleep(POLL_MS);
  }
}

/** Far more than the loop says about a run: a long warning must not end the export. */
const MOST_SAID = 1 << 26;

/**
 * The loop's `provenance` export of a pulled run, by `python`. The checked run is data and the program is ours: it needs no credential, so it gets none. A run whose
 * pair may not be adopted passes all the same: the loop marks its export as no evidence and says so, and what it says goes to `warn`.
 */
export const provenanceExport =
  (env: NodeJS.ProcessEnv, warn: (text: string) => void): RunArchiveDeps["provenance"] =>
  (python, runDir, outDir) => {
    const ran = spawnSync(python, ["-m", "areneon_ml.loop", "provenance", "--run-dir", runDir, "--out", outDir, "--mark-refused"], {
      env: Object.fromEntries(Object.entries(env).filter(([name]) => !name.startsWith("AWS_"))),
      stdio: ["ignore", "ignore", "pipe"],
      maxBuffer: MOST_SAID,
      encoding: "utf8",
    });
    if (ran.stderr) warn(ran.stderr);
    if (ran.status !== 0) throw new Error("the provenance export failed");
  };

/** The hashes of the datasets an evaluation was told to use; one that does not verify is taken for private teams. */
function verifiedDatasets(dir: string, datasets: readonly string[], deps: RunArchiveDeps): string[] {
  if (datasets.length === 0) return [];
  const { format_id: format } = parse(join(dir, ARCHIVED_RUN_CONFIG)) as TrainingRunConfig;
  try {
    return datasets.map((dataset) => deps.syntheticDataset(resolve(dataset), format));
  } catch {
    throw new RunArchiveError("evaluation_private");
  }
}

/** What a battle campaign beside the run is checked with; the dataset is read only when there is one. */
const campaignPorts = (dir: string, deps: RunArchiveDeps): CampaignPorts => ({ teams: () => deps.syntheticTeams(parse(join(dir, ARCHIVED_RUN_CONFIG)) as TrainingRunConfig), readers: { "campaign.json": readPairCampaignState, "pair-tests.health.json": assertPairHealthReport } });

/** What a directory holds now, by name, size and time: enough to see that it changed, without reading it. */
const lookAt = (dir: string, more: readonly string[] = []): string =>
  [...walk(dir, ".").filter((path) => path !== "./.lock").map((path) => join(dir, path)), ...more]
    .map((path) => [path, statSync(path)] as const)
    .map(([path, { size, mtimeMs }]) => `${path} ${size} ${mtimeMs}`)
    .join("\n");

/** What a root and the datasets it may need hold now. */
function lookOf(dir: string, root: string, datasets: readonly string[]): string {
  const at = evaluationPath(dir, root);
  checkPlain(at);
  const looks = `${at}.looks.jsonl`;
  return [...datasets, ...datasets.map((dataset) => lookAt(dataset)), lookAt(at, existsSync(looks) ? [looks] : [])].join("\n");
}

/** How often the same files are looked at again before they count as private: their dataset may still be being made. */
const PRIVATE_TRIES = 10;

/**
 * Store every evaluation once it has finished, until this machine is replaced or the command is ended. A root is taken when it is as
 * it was a round before, so one that is being written is left alone. A plateau match needs its lock when it starts, and one that
 * does not get it counts against the run: they wait until the run has ended. A campaign that is ended every hour is stored in its pauses.
 * What is refused is said once, and tried again when it changes.
 */
async function followEvaluations(store: ObjectStore, run: ArchivedRun, datasets: readonly string[], deps: RunArchiveDeps): Promise<never> {
  const seen = new Map<string, string>();
  const done = new Map<string, string>();
  const tries = new Map<string, number>();
  const stored = new Map<string, number>();
  const refused = (root: string, error: unknown): void => {
    deps.err(`run-archive: the evaluation results in ${root} are not stored:`);
    report(error, deps);
  };
  for (;;) {
    for (const root of evaluationRoots(run.dir)) {
      if (!existsSync(claimFile(run.dir)) || (root === "plateau" && processes(run).some(deps.alive))) continue;
      const there = datasets.filter((dataset) => existsSync(dataset));
      let look: string;
      try {
        look = lookOf(run.dir, root, there);
      } catch (error) {
        // A file that went while it was looked at is no refusal: whoever writes there goes on.
        if (error instanceof RunArchiveError && done.get(root) !== error.code) {
          refused(root, error);
          done.set(root, error.code);
        }
        continue;
      }
      if (done.get(root) === look) continue;
      if (seen.get(root) !== look) {
        seen.set(root, look);
        tries.delete(root);
        continue;
      }
      const until = root === CAMPAIGN ? uploadUntil(evaluationPath(run.dir, root)) : Infinity;
      if (until === null) continue;
      try {
        await takeClaim(store, run); // it has one: only whether it still holds
        const sequence = await pushEvaluation(storeUntil(store, until), run, root, verifiedDatasets(run.dir, there, deps), undefined, campaignPorts(run.dir, deps));
        if (stored.get(root) !== sequence) deps.err(`run-archive: the evaluation results in ${root} are in the bucket`);
        stored.set(root, sequence);
        done.set(root, look);
      } catch (error) {
        const code = error instanceof RunArchiveError ? error.code : null;
        if (code === "superseded" || code === "claim_invalid") throw error;
        if (code === "evaluation_running") continue; // its lock is held: it goes on
        if (error instanceof ObjectStoreError) {
          if (Date.now() < until) report(error, deps);
          else deps.err(`run-archive: the upload of the results in ${root} was cut off, so that the campaign can go on; it is tried again at its next pause`);
          continue;
        }
        const count = (tries.get(root) ?? 0) + 1;
        tries.set(root, count);
        if (code === "evaluation_private" && count < PRIVATE_TRIES) continue;
        refused(root, error);
        done.set(root, look);
      }
    }
    await deps.sleep(EVALUATION_POLL_MS);
  }
}

/**
 * Whether the machine may be given up; with `anyway`, what goes with it. An expired credential is a likely reason to ask, so
 * a store failure is no refusal: it is tried once more, and then nothing is stored with a credential that was not checked.
 */
async function release(store: ObjectStore, run: ArchivedRun, { anyway, giveUp }: { anyway: boolean; giveUp: boolean }, verified: readonly string[], check: () => Promise<number>, deps: RunArchiveDeps): Promise<number> {
  const say = (line: string): void => deps.err(`run-archive: ${line}`);
  const failed = async (): Promise<ObjectStoreError | null> => {
    try {
      await check();
      return null;
    } catch (error) {
      if (!(error instanceof ObjectStoreError)) throw error;
      report(error, deps);
      return error;
    }
  };
  const unlock = lockPush(run.dir);
  try {
    let unusable = await failed();
    if (unusable !== null) {
      await deps.sleep(POLL_MS);
      unusable = await failed();
    }
    const { losses, unfinishedCampaign } = await releaseLosses({ store, run, unusable, verified, campaign: campaignPorts(run.dir, deps), alive: deps.alive, say });
    for (const loss of losses) say(`not known to be in the bucket, so lost with this machine: ${loss}`);
    if (unfinishedCampaign !== null && !giveUp) {
      say(`campaign_unfinished: the battle campaign beside the run can still go on; ${unfinishedCampaign === "stored" ? "what there is was to be stored (a loss named above says if not)" : "it was cut off without its list, so nothing of it is stored: start its command once more"}. Go on with it, or give it up with --give-up-campaign`);
      return 1;
    }
    if (losses.length > 0 && !anyway) {
      say("release_refused: keep the machine, start the push again and ask once more; --anyway gives it up with these losses");
      return 1;
    }
    deps.out(JSON.stringify({ run_key: run.runKey, release: true, losses, ...(unfinishedCampaign === null ? {} : { campaign_given_up: true }) }));
    return 0;
  } finally {
    unlock();
  }
}

/** Run the command; returns the exit code. */
export async function runArchiveCli(argv: readonly string[], deps: RunArchiveDeps): Promise<number> {
  try {
    const [command, ...rest] = argv;
    if (command !== "push" && command !== "check" && command !== "pull" && command !== "release" && command !== "push-evaluations" && command !== "claim") throw new UsageError("usage: run-archive push|push-evaluations|check|claim|release|pull ...");
    const bucketAt = rest.indexOf("--bucket");
    // The credential rule comes first: an option that names one is reported as that, not as an unknown option.
    const settings = R2Settings.fromEnvironment(deps.env, argv, rest[bucketAt + 1] ?? "");
    const say = (line: string): void => deps.err(`run-archive: ${line}`);
    if (command === "pull") {
      const { python, ...asked } = pullOptions(rest);
      const { runKey } = asked;
      const store = deps.openStore(settings, runArchiveLayout(runKey));
      const receipt = await pullRun({ store, ...asked, provenance: (runDir, outDir) => deps.provenance(python, runDir, outDir), sheetConfig: deps.sheetConfig, say });
      deps.out(JSON.stringify({ run_key: runKey, generations: receipt.index_hashes.length, objects: receipt.objects.length, slim: receipt.slim }));
      return 0;
    }
    if (command === "claim") {
      const { "run-dir": from, for: to, bucket } = parsed(() => parseArgs({ args: rest, options: CLAIM_OPTIONS, strict: true, allowPositionals: false }).values);
      if (from === undefined || to === undefined || bucket === undefined) throw new UsageError("--run-dir, --for and --bucket are required");
      const run = await openRun(resolve(from));
      const { claim } = await takeClaim(deps.openStore(settings, runArchiveLayout(run.runKey)), run, resolve(to));
      deps.out(JSON.stringify({ run_key: run.runKey, claim }));
      return 0;
    }
    const { dir, follows, until, anyway, giveUp, withoutGames, datasets } = options(rest, command === "release", command === "push-evaluations");
    if (datasets.length > 0 && command !== "release" && command !== "push-evaluations") throw new UsageError("--evaluation-dataset is for release and push-evaluations");
    if (command !== "push" && (until !== null || (follows && command !== "push-evaluations"))) throw new UsageError("--until-generation is for push, --follow for push and push-evaluations");
    if (withoutGames && command !== "push") throw new UsageError("--without-games is for push; the other commands go by what the push was told");
    const run = await openRun(dir);
    checkFile(join(dir, ARCHIVED_RUN_CONFIG)); // the run key is in every object's name, and goes there first
    const store = deps.openStore(settings, runArchiveLayout(run.runKey));
    const check = async (): Promise<number> => {
      // The listing proves the credential works, so a refused delete is about the delete.
      const generations = (await store.list(indexesPrefix(run.runKey))).length;
      if (!(await deps.deleteIsDenied(settings, deleteProbeKey(run.runKey)))) throw new RunArchiveError("delete_allowed");
      return generations;
    };
    if (command === "release") return await release(store, run, { anyway, giveUp }, verifiedDatasets(dir, datasets, deps), check, deps);
    const generations = await check();
    if (command === "check") {
      deps.out(JSON.stringify({ run_key: run.runKey, generations, delete_denied: true }));
      return 0;
    }
    // No push lock: the push of the run goes on beside it, and every root has a lock of its own.
    if (command === "push-evaluations" && follows) return await followEvaluations(store, run, datasets.map((dataset) => resolve(dataset)), deps);
    const unlock = lockPush(dir);
    try {
      if (command === "push-evaluations") {
        const verified = verifiedDatasets(dir, datasets, deps); // first: with a private dataset not even a claim is stored
        await takeClaim(store, run); // a machine that was replaced stores nothing more
        const stored: Record<string, number> = {};
        for (const root of evaluationRoots(dir)) stored[root] = await pushEvaluation(store, run, root, verified, undefined, campaignPorts(dir, deps));
        deps.out(JSON.stringify({ run_key: run.runKey, evaluations: stored }));
        return 0;
      }
      if (withoutGames) chooseWithoutGames(dir, readPushState(run) !== null);
      const confirmed = until === null ? await pushOnce(store, run, deps) : await follow(store, run, until, deps);
      deps.out(JSON.stringify({ run_key: run.runKey, confirmed_generation: confirmed }));
    } finally {
      unlock();
    }
    return 0;
  } catch (error) {
    report(error, deps);
    if (error instanceof RunArchiveError && error.code === "superseded") return 3;
    return error instanceof UsageError || error instanceof CredentialError ? 2 : 1;
  }
}
