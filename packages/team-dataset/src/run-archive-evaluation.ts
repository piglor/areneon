// What the evaluations of a run leave beside it, kept in the results bucket as
// well: the match results are what an experiment is for, and nothing else has
// them once the machine is gone.
//
// `python -m areneon_ml.loop progress` writes to `<run-dir>.progress/` (or a
// `--progress-dir` named `<run-dir>.progress-<word>`), the watchdog's plateau
// matches to `<run-dir>.plateau/`: one directory per evaluated generation, each
// committed whole and never changed, and beside the root a log of looks that
// only grows. The battle campaign of the run's pair (`<run-dir>.campaign/`,
// run-archive-campaign.ts) is kept in the same way. A copy is the whole root and its log, in the parts of the archive,
// with an `evaluations/<root>-<n>.json` that lists the files, written last. More
// results make another copy, which must hold all that the one before it held.
//
// Results anywhere else are not found here (`unknownBeside` names what is).
//
// Real teams never leave the machine they are on: before anything is stored,
// every record, game and look must say that it is of this run and synthetic, and
// the teams' dataset must be the run config's own or one that was verified as
// synthetic just before. Whatever cannot be read or is not known is private, and
// so is a record of the first version, which has no place to name other teams.
// The hash is the record's word: the teams of each game are not looked up in the
// dataset, so a record changed by hand to name a synthetic one would pass.
//
// The list has no versioned contract, because only this module reads it. It
// needs one (a schema in `packages/schema`, with samples) as soon as anything
// else does.

import { existsSync, lstatSync, readdirSync, readFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { type ObjectStore, ObjectStoreError } from "@areneon/object-store";
import { ARCHIVED_RUN_CONFIG, campaignCanGoOn, isSafeRelativePath, jcs, type Json, readProgressEvaluationRecordV2, readProgressGameRecord, readTrainingRunConfig, type RunArchiveIndex, type RunCampaignFiles } from "@areneon/showdown-bridge";
import { type ArchivedRun, EVALUATION_ROOT, evaluationKey, evaluationsPrefix, parse, partKey, RunArchiveError, SEGMENT_BYTES, sha256Of, walk } from "./run-archive.ts";
import { CAMPAIGN, campaignCheck, campaignFiles, campaignGrewFrom, campaignList, type CampaignPorts } from "./run-archive-campaign.ts";
import { checkSources, packFiles, type Source } from "./run-archive-pack.ts";
import { lockFile, putPart } from "./run-archive-push.ts";

/** One stored copy of an evaluation root. Its paths go on from `<run-dir>.`: `progress/g000040/progress.json`. */
export interface EvaluationIndex extends Pick<RunArchiveIndex, "files" | "parts" | "run_key" | "run_config_hash" | "segment_size"> {
  readonly format: "run-evaluation/1";
  readonly root: string;
  readonly sequence: number;
  /** SHA-256 of the copy before this one; null for the first. */
  readonly previous: string | null;
  /** How the battle campaign ended; there only for one. */
  readonly state?: RunCampaignFiles["state"];
}

const CAMPAIGN_STATES: ReadonlySet<string> = new Set<RunCampaignFiles["state"]>(["passed", "difference", "unplayable", "tests_failed", "rule_not_met", "hours_used", "stopped"]);
const LOOKS = ".looks.jsonl";
const GENERATION = /^g[0-9]{6}$/;
const HASH = /^[0-9a-f]{64}$/;
const bytesOf = (index: EvaluationIndex): Uint8Array => Buffer.from(jcs(index as unknown as Json));
const isCount = (value: unknown): boolean => Number.isSafeInteger(value) && (value as number) >= 0;
const hasKeys = (value: object, keys: string): boolean => Object.keys(value).sort().join() === keys;

/** Where the paths of a copy begin: they are made of the run's name, a dot and the path. */
export const evaluationPath = (runDir: string, path: string): string => join(dirname(runDir), `${basename(runDir)}.${path}`);

/** The evaluation roots beside a run, by name; also one that is only a link, so that it is refused and not passed over. */
export function evaluationRoots(runDir: string): string[] {
  const start = `${basename(runDir)}.`;
  const entries = readdirSync(dirname(runDir), { withFileTypes: true }).filter((entry) => (entry.isDirectory() || entry.isSymbolicLink()) && entry.name.startsWith(start));
  return entries.map((entry) => entry.name.slice(start.length)).filter((name) => EVALUATION_ROOT.test(name)).sort();
}

/** Refuse a root that is a link: what is behind it is no part of the run. */
export function checkPlain(at: string): void {
  if (lstatSync(at).isSymbolicLink()) throw new RunArchiveError("evaluation_changed", "; its directory is a link, and only a real one is stored");
}

/** The files of a root whose evaluations have all finished, each held to its generation's own manifest. */
function rootFiles(runDir: string, root: string): Source[] {
  const at = evaluationPath(runDir, root);
  if (root === CAMPAIGN) return campaignFiles(at).sort((a, b) => (a.path < b.path ? -1 : 1));
  const all = readdirSync(at).filter((name) => name !== ".lock");
  // A plateau match ends with its run; what it left half done is of no use to anybody. (It does not run: its lock is held here.)
  const names = root === "plateau" ? all.filter((name) => !name.startsWith(".")) : all;
  if (names.some((name) => name.startsWith("."))) throw new RunArchiveError("evaluation_unfinished");
  if (!names.every((name) => GENERATION.test(name))) throw new RunArchiveError("evaluation_changed");
  const sources: Source[] = [];
  for (const name of names) {
    const files = walk(at, name);
    const stated = (parse(join(at, name, "manifest.json")) as { files: Record<string, string> }).files;
    const own = files.filter((path) => path !== `${name}/manifest.json`);
    if (own.length !== Object.keys(stated).length || own.some((path) => stated[path.slice(name.length + 1)] !== sha256Of(readFileSync(join(at, path))))) throw new RunArchiveError("evaluation_changed");
    for (const path of files) sources.push({ path: `${root}/${path}` });
  }
  const looks = evaluationPath(runDir, root + LOOKS);
  if (existsSync(looks)) sources.push({ path: root + LOOKS, bytes: readFileSync(looks) });
  return sources.map((source) => ({ ...source, bytes: source.bytes ?? readFileSync(evaluationPath(runDir, source.path)) })).sort((a, b) => (a.path < b.path ? -1 : 1));
}

/** The other directories beside a run that begin with its name: nobody stores them. */
export function unknownBeside(runDir: string): string[] {
  const start = `${basename(runDir)}.`;
  const names = readdirSync(dirname(runDir), { withFileTypes: true }).filter((entry) => entry.isDirectory() && entry.name.startsWith(start));
  return names.map((entry) => entry.name).filter((name) => !/^(?:push|pull|watch)$/.test(name.slice(start.length)) && !EVALUATION_ROOT.test(name.slice(start.length))).sort();
}

/** What one evaluated generation may hold. */
const PUBLIC_FILE = /^g[0-9]{6}\/(?:manifest\.json|progress\.json|games\/[^/]+\.json)$/;
/** The commands whose looks belong in the log of a public evaluation: not `private-test`, and none that is not known. */
const PUBLIC_LOOKS = new Set(["progress", "report", "replay"]);
const LOOK_KEYS = "at,command,games,generations,matches,prev,run_id,schema_version,seq";

/** Refuse a root unless all of it is of this run and of teams that are known to be synthetic. */
function checkSynthetic(run: ArchivedRun, root: string, sources: readonly Source[], verified: readonly string[], campaign: CampaignPorts): void {
  const config = readTrainingRunConfig(parse(join(run.dir, ARCHIVED_RUN_CONFIG)));
  const own = config.team_dataset?.dataset_hash;
  const isSynthetic = ({ path, bytes }: Source): boolean => {
    const text = Buffer.from(bytes as Uint8Array).toString("utf8");
    if (path === root + LOOKS) {
      const looks = text.split("\n").filter((line) => line !== "").map((line) => JSON.parse(line) as { command: string; run_id: string; schema_version: number });
      return looks.every((look) => hasKeys(look, LOOK_KEYS) && look.schema_version === 1 && PUBLIC_LOOKS.has(look.command) && look.run_id === run.runKey);
    }
    const [name = "", ...rest] = path.slice(root.length + 1).split("/");
    const generation = Number(name.slice(1));
    const value = JSON.parse(text) as unknown;
    if (rest.join("/") === "manifest.json") {
      const manifest = value as { run_id: string; generation: number; files: object };
      return hasKeys(manifest, "files,generation,run_id,schema_version") && manifest.run_id === run.runKey && manifest.generation === generation;
    }
    if (rest.join("/") === "progress.json") {
      const record = readProgressEvaluationRecordV2(value);
      const other = record.teams.evaluation_dataset_hash;
      const known = record.teams.dataset_hash === own && (other === undefined || other === own || verified.includes(other));
      return known && (record.data_class as string) === "synthetic" && record.run_id === run.runKey && record.run_config_hash === run.configHash && record.generation === generation;
    }
    const game = readProgressGameRecord(value);
    return (game.data_class as string) === "synthetic" && game.run_id === run.runKey && game.generation === generation;
  };
  if (root === CAMPAIGN) {
    try {
      const isRecord = (path: string): boolean => PUBLIC_FILE.test(path) && isSynthetic({ path: `${root}/${path}`, bytes: readFileSync(evaluationPath(run.dir, `${root}/progress/${path}`)) });
      const isSound = campaignCheck(run, config, evaluationPath(run.dir, root), campaignList(sources), campaign, isRecord);
      if (sources.every(({ path }) => isSound(path.slice(root.length + 1)))) return;
    } catch {
      // as below
    }
    throw new RunArchiveError("evaluation_private");
  }
  if (sources.some(({ path }) => path !== root + LOOKS && !PUBLIC_FILE.test(path.slice(root.length + 1)))) {
    throw new RunArchiveError("evaluation_private", "; it holds another file than its manifest.json, its progress.json and the games in games/, and only those are allowed: move the rest elsewhere");
  }
  const recorded = new Set(sources.filter(({ path }) => path.endsWith("/progress.json")).map(({ path }) => dirname(path)));
  for (const source of sources) {
    let sound: boolean;
    try {
      sound = isSynthetic(source);
    } catch {
      sound = false; // the reader's own words could quote a team
    }
    if (!sound || (source.path !== root + LOOKS && !recorded.has(source.path.split("/").slice(0, 2).join("/")))) throw new RunArchiveError("evaluation_private");
  }
}

function readIndex(bytes: Uint8Array | null, runKey: string, root: string, sequence: number, previous: string | null): EvaluationIndex {
  const fail = (): never => {
    throw new RunArchiveError("evaluation_invalid");
  };
  if (bytes === null) return fail();
  let index: EvaluationIndex;
  try {
    index = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes)) as EvaluationIndex;
    const { files, parts, segment_size: segment } = index;
    const inRoot = (path: string): boolean => path === root + LOOKS || (path.startsWith(`${root}/`) && isSafeRelativePath(path));
    const sound =
      hasKeys(index, `files,format,parts,previous,root,run_config_hash,run_key,segment_size,sequence${root === CAMPAIGN ? ",state" : ""}`) &&
      (root !== CAMPAIGN || CAMPAIGN_STATES.has(index.state as string)) &&
      Buffer.from(bytesOf(index)).equals(Buffer.from(bytes)) &&
      index.format === "run-evaluation/1" && index.run_key === runKey && index.root === root && index.sequence === sequence && index.previous === previous &&
      HASH.test(index.run_config_hash) && isCount(segment) && segment > 0 &&
      files.every((file, at) => hasKeys(file, "path,sha256,size") && inRoot(file.path) && isCount(file.size) && HASH.test(file.sha256) && (at === 0 || (files[at - 1] as { path: string }).path < file.path)) &&
      parts.every((part, at) => hasKeys(part, "raw_size,sha256,size") && HASH.test(part.sha256) && isCount(part.size) && (at < parts.length - 1 ? part.raw_size === segment : isCount(part.raw_size) && part.raw_size <= segment)) &&
      files.reduce((sum, file) => sum + file.size, 0) === parts.reduce((sum, part) => sum + part.raw_size, 0);
    if (!sound) return fail();
  } catch {
    return fail();
  }
  return index;
}

/** Every stored root with its newest copy, read as chains: none may be missing in between. */
export async function storedEvaluations(store: ObjectStore, runKey: string): Promise<EvaluationIndex[]> {
  const prefix = evaluationsPrefix(runKey);
  const names = (await store.list(prefix)).map((key) => key.slice(prefix.length));
  const newest: EvaluationIndex[] = [];
  for (const root of new Set(names.map((name) => name.slice(0, -"-000000.json".length)))) {
    let last: EvaluationIndex | null = null;
    for (let sequence = 0; sequence < names.filter((name) => name.slice(0, -"-000000.json".length) === root).length; sequence += 1) {
      const previous: string | null = last === null ? null : sha256Of(bytesOf(last));
      last = readIndex(await store.get(evaluationKey(runKey, root, sequence)), runKey, root, sequence, previous);
    }
    newest.push(last as EvaluationIndex);
  }
  return newest;
}

/** Whether what is beside the run has everything a copy lists: the same files, and a log of looks that begins with the copy's. */
export function evaluationIsHere(runDir: string, index: EvaluationIndex): boolean {
  return index.files.every(({ path, size, sha256 }) => {
    const file = evaluationPath(runDir, path);
    if (!existsSync(file)) return false;
    const bytes = readFileSync(file);
    return sha256Of(path === index.root + LOOKS ? bytes.subarray(0, size) : bytes) === sha256;
  });
}

/** Whether what is beside the run may be stored after this copy: all of it is still there, or it is a campaign that went on. */
function goesOnFrom(runDir: string, last: EvaluationIndex): boolean {
  if (last.state === undefined || !campaignCanGoOn({ state: last.state })) return evaluationIsHere(runDir, last);
  return campaignGrewFrom(last.files, (path) => (existsSync(evaluationPath(runDir, path)) ? readFileSync(evaluationPath(runDir, path)) : null));
}

/** Nothing is known of the teams: every campaign is refused. */
const NO_CAMPAIGN: CampaignPorts = { teams: () => new Set(), readers: {} };

/**
 * Store one root unless its newest copy says it all already; returns the number of the copy that does. `verified`: the hashes
 * of team datasets that were read and found synthetic just before, beside the run config's own.
 */
export async function pushEvaluation(store: ObjectStore, run: ArchivedRun, root: string, verified: readonly string[] = [], segmentBytes = SEGMENT_BYTES, campaign: CampaignPorts = NO_CAMPAIGN): Promise<number> {
  checkPlain(evaluationPath(run.dir, root));
  const unlock = lockFile(join(evaluationPath(run.dir, root), ".lock"));
  if (unlock === null) throw new RunArchiveError("evaluation_running");
  try {
    let sources: Source[];
    try {
      sources = rootFiles(run.dir, root);
    } catch (error) {
      throw error instanceof RunArchiveError ? error : new RunArchiveError("evaluation_changed");
    }
    checkSynthetic(run, root, sources, verified, campaign);
    const last = (await storedEvaluations(store, run.runKey)).find((index) => index.root === root) ?? null;
    if (last !== null && (last.run_config_hash !== run.configHash || !goesOnFrom(run.dir, last))) throw new RunArchiveError("evaluation_changed");
    const { files } = await packFiles(run.dir, sources, undefined, segmentBytes);
    if (last !== null && jcs(files as unknown as Json) === jcs(last.files as unknown as Json)) return last.sequence;
    checkSources(run.dir, sources);
    const sink = async (bytes: Uint8Array): Promise<void> => putPart(store, partKey(run.runKey, sha256Of(bytes)), bytes, sha256Of(bytes));
    const packed = await packFiles(run.dir, sources, sink, segmentBytes);
    // The files were read before, to be checked: what went out must be the very same, or the copy gets no index and counts for nothing.
    const isSame = packed.files.every(({ size, sha256 }, at) => jcs({ size, sha256 }) === jcs(sources[at]?.stated ?? { size: files[at]?.size as number, sha256: files[at]?.sha256 as string }));
    if (!isSame) throw new RunArchiveError("evaluation_changed", "; a file changed while it was being stored");
    const sequence = (last?.sequence ?? -1) + 1;
    const previous = last === null ? null : sha256Of(bytesOf(last));
    const index: EvaluationIndex = { format: "run-evaluation/1", run_key: run.runKey, run_config_hash: run.configHash, root, sequence, previous, ...(root === CAMPAIGN ? { state: campaignList(sources).state } : {}), segment_size: segmentBytes, ...packed };
    const key = evaluationKey(run.runKey, root, sequence);
    try {
      await store.putIfAbsent(key, bytesOf(index));
    } catch (error) {
      if (!(error instanceof ObjectStoreError && error.code === "exists")) throw error; // an answer that was lost: compared below
    }
    const there = await store.get(key);
    if (there === null || !Buffer.from(there).equals(Buffer.from(bytesOf(index)))) throw new RunArchiveError("evaluation_invalid");
    return sequence;
  } finally {
    unlock();
  }
}
