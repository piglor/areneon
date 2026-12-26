// The battle campaign of a run's frozen pair, in `<run>.campaign/`: which of its
// files are kept in the results bucket, and the proof that they are of this run
// and of synthetic teams. The campaign command writes `files.json` at every end,
// with how it ended; a folder without it is being played or was cut off. A
// campaign that failed is kept like one that passed: a difference between the
// engines is a result. One that can still go on is kept as far as it is, and
// again when it has more; its shards only grow meanwhile.
//
// The proof is by content, never by a label: every battle names both its teams
// by hash, and each must be one of the run's own verified synthetic dataset;
// every other field of every line and file is known here, and no string in them
// has room for a team. A battle that could not be played names no team; its line
// is held to fixed words. Whether the battles are the ones their corpus draws is
// the ledger's question, not asked again here.
//
// This module reads plain JSON. It takes nothing from the campaign's own modules,
// because those reach the native engine and the archive must not.

import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { isUnlistedCampaignFile, jcs, type Json, readRunCampaignFiles, type RunCampaignFiles, runCampaignFilesBytes, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { type ArchivedRun, RunArchiveError, sha256Of, walk } from "./run-archive.ts";
import type { Source } from "./run-archive-pack.ts";

export const CAMPAIGN = "campaign";

/** What the check needs from outside. */
export interface CampaignPorts {
  /** The hashes of the teams the run config's dataset gives a run, after the dataset was read and verified as synthetic. */
  readonly teams: () => ReadonlySet<string>;
  /** The closed readers of the campaign command's own files, by name: each throws on anything it does not know; `campaign.json`'s gives the state it read. */
  readonly readers: Readonly<Record<string, (value: unknown) => unknown>>;
}

/** How a file is named while it is being written. */
const LEFTOVER = /(?:^|\/)\.|\.(?:part|partial|tmp)$/i;

/** The files a campaign lists, its list included, each held to the size and hash the list states. */
export function campaignFiles(at: string): Source[] {
  const hashOf = (path: string): { size: number; sha256: string } => {
    const bytes = readFileSync(join(at, path));
    return { size: bytes.byteLength, sha256: sha256Of(bytes) };
  };
  if (!existsSync(join(at, "files.json"))) throw new RunArchiveError("evaluation_unfinished");
  const changed = (detail: string): never => {
    throw new RunArchiveError("evaluation_changed", detail);
  };
  const bytes = readFileSync(join(at, "files.json"));
  const list = readRunCampaignFiles(JSON.parse(bytes.toString("utf8")));
  if (!Buffer.from(runCampaignFilesBytes(list)).equals(bytes)) changed("; the campaign's list is not as its command writes it");
  const listed = new Set(list.files.map((file) => file.path));
  const more = walk(at, ".").map((path) => path.slice(2)).filter((path) => !isUnlistedCampaignFile(path) && !listed.has(path));
  if (more.some((path) => LEFTOVER.test(path))) changed("; the campaign's folder holds a file whose writing was cut short (.part, .partial, .tmp or a hidden name): start the campaign's command once more, or remove that file");
  if (more.length > 0) changed("; the campaign's folder holds a file its list does not name: move it elsewhere");
  if (list.files.some(({ path, size, sha256 }) => !existsSync(join(at, path)) || jcs({ size, sha256 }) !== jcs(hashOf(path)))) changed("; a file of the campaign is gone, or is not the one its list names");
  const sources = list.files.map(({ path, size, sha256 }) => ({ path: `${CAMPAIGN}/${path}`, file: join(at, path), stated: { size, sha256 } }));
  return [...sources, { path: `${CAMPAIGN}/files.json`, bytes }];
}

/** The list among a campaign's sources: read once, so that what is checked, stored and said of its end is one and the same. */
export const campaignList = (sources: readonly Source[]): RunCampaignFiles => readRunCampaignFiles(JSON.parse(Buffer.from(sources.find(({ path }) => path === `${CAMPAIGN}/files.json`)?.bytes as Uint8Array).toString("utf8")));

/** How a campaign beside a run ended, or null when it has no list: it goes on, was cut off, or its list cannot be read. */
export function campaignState(at: string): RunCampaignFiles["state"] | null {
  try {
    return readRunCampaignFiles(JSON.parse(readFileSync(join(at, "files.json"), "utf8"))).state;
  } catch {
    return null;
  }
}

/** Whether the files of an earlier copy that could go on are still what the campaign grew from: every shard begins with the old one, and the pair is the same. */
export function campaignGrewFrom(files: readonly { path: string; size: number; sha256: string }[], read: (path: string) => Buffer | null): boolean {
  return files.every(({ path, size, sha256 }) => {
    const isPair = path === `${CAMPAIGN}/pair-identity.json`;
    if (!isPair && !path.endsWith(".jsonl")) return true;
    const bytes = read(path);
    return bytes !== null && sha256Of(isPair ? bytes : bytes.subarray(0, size)) === sha256;
  });
}

type Rec = Readonly<Record<string, unknown>>;
const isRec = (value: unknown): value is Rec => typeof value === "object" && value !== null && !Array.isArray(value);
/** An object with all the needed keys and none but these and the optional ones. */
const shaped = (value: unknown, needed: readonly string[], optional: readonly string[] = []): value is Rec =>
  isRec(value) && needed.every((key) => value[key] !== undefined) && Object.keys(value).every((key) => needed.includes(key) || optional.includes(key));
const text = (pattern: RegExp) => (value: unknown): value is string => typeof value === "string" && pattern.test(value);
const isCount = (value: unknown): boolean => Number.isSafeInteger(value) && (value as number) >= 0;
const isHash = text(/^[0-9a-f]{64}$/);
const isCommit = text(/^[0-9a-f]{40}$/);
const isEntity = text(/^[a-z_]{1,16}:[a-z0-9]{1,40}$/);
const isWord = text(/^[a-z][a-z0-9_-]{0,63}$/);
/** The words of a difference: the comparison's own fixed sentences. */
const isWords = text(/^[A-Za-z0-9 ,.'()[\]_:-]{1,160}$/);
const isFormat = text(/^[a-z0-9]{1,64}$/);
const every = (value: unknown, check: (item: unknown) => boolean): boolean => Array.isArray(value) && value.every(check);
const equal = (a: unknown, b: unknown): boolean => jcs(a as Json) === jcs(b as Json);

/** The frozen pair as the run's own command names it: this run's, by its config hash. */
export function isPairIdentity(value: unknown, run: ArchivedRun, lineage: string, generation: number): value is Rec {
  const play = isRec(value) ? value.play : undefined;
  return (
    shaped(value, ["lineage_id", "run_config_hash", "generation", "checkpoints", "encoder_version", "policy_id", "mode"], ["member", "features_hash", "play", "sheet_hash"]) &&
    value.lineage_id === lineage && value.run_config_hash === run.configHash && value.generation === generation && (value.member ?? null) === null && value.mode === "sample" &&
    shaped(value.checkpoints, ["preview", "battle"]) && isHash(value.checkpoints.preview) && isHash(value.checkpoints.battle) &&
    text(/^enc[0-9]+:[0-9a-f]{64}$/)(value.encoder_version) && text(/^policy:[0-9a-f]{64}$/)(value.policy_id) &&
    ((value.features_hash ?? null) === null || isHash(value.features_hash)) && ((play ?? null) === null || (shaped(play, ["temperature_ppm"]) && isCount(play.temperature_ppm))) &&
    (value.sheet_hash === undefined || isHash(value.sheet_hash))
  );
}

/** The results of the pair's tests: figures and hashes only. */
function isPairTests(value: unknown, policy: unknown): boolean {
  if (!shaped(value, ["format", "policy_id"], ["t1", "t2", "t3"]) || value.format !== "pair-tests/1" || value.policy_id !== policy) return false;
  const { t1, t2, t3 } = value;
  return (
    (t1 === undefined || (shaped(t1, ["preview_alarm", "battle_alarm", "report_sha256"]) && typeof t1.preview_alarm === "boolean" && typeof t1.battle_alarm === "boolean" && isHash(t1.report_sha256))) &&
    (t2 === undefined || (shaped(t2, ["games", "score_lower_bound_ppm", "record_sha256"]) && isCount(t2.games) && isCount(t2.score_lower_bound_ppm) && isHash(t2.record_sha256))) &&
    (t3 === undefined || (shaped(t3, ["steps_per_group", "distance_ppm", "scripted_distance_ppm", "shards_sha256"]) && [t3.steps_per_group, t3.distance_ppm, t3.scripted_distance_ppm].every(isCount) && every(t3.shards_sha256, isHash)))
  );
}

/** What a line says of its corpus: played by this pair, in the run's format or the one of its open-sheet half. */
function isSource(value: unknown, identity: Rec, format: string): value is Rec {
  if (!shaped(value, ["fork_commit", "pool_hash", "format_id", "max_turns", "actor_mix"], ["refused", "shown_species"])) return false;
  const { actor_mix: mix, refused } = value;
  return (
    isCommit(value.fork_commit) && isHash(value.pool_hash) && value.format_id === format && isCount(value.max_turns) && (value.shown_species === undefined || isHash(value.shown_species)) &&
    shaped(mix, ["mixes", "pair"], ["open_format", "pair_tests_sha256", "draws"]) && (mix.draws === undefined || isWord(mix.draws)) && every(mix.mixes, isWord) && equal(mix.pair, identity) &&
    (mix.open_format === undefined || isFormat(mix.open_format)) && (mix.pair_tests_sha256 === undefined || isHash(mix.pair_tests_sha256)) &&
    (refused === undefined || (shaped(refused, ["teams", "entities"]) && isCount(refused.teams) && every(refused.entities, (entry) => shaped(entry, ["entity", "teams"]) && isEntity(entry.entity) && isCount(entry.teams))))
  );
}

const SEATS = ["p1", "p2"];
function isUnplayable(line: Rec): boolean {
  const claim = line.unplayable;
  if (!shaped(line, ["source", "index", "unplayable"]) || !shaped(claim, ["phase", "engine_error"], ["forfeit", "turn", "request_seq"]) || claim.phase !== "record") return false;
  const { forfeit } = claim;
  const forfeited = shaped(forfeit, ["player", "request_seq", "cause", "detail"]) && SEATS.includes(forfeit.player as string) && isCount(forfeit.request_seq) && forfeit.cause === "crash" && text(/^no candidate features: [a-z_]{1,64}$/)(forfeit.detail);
  const known = ["choices-done-after-request", "queued-switch-offered"].includes(claim.engine_error as string) ? forfeit === undefined : claim.engine_error === "pair-actor-forfeit" && forfeited;
  return known && [claim.turn, claim.request_seq].every((value) => value === undefined || isCount(value));
}

function isBattle(line: Rec, source: Rec, teams: ReadonlySet<string>): boolean {
  const { team_hashes: hashes, difference, blocks, ms } = line;
  const formats = [source.format_id, (source.actor_mix as Rec).open_format];
  return (
    shaped(line, ["source", "index", "battle_id", "seed", "team_hashes", "steps", "base", "exercised", "classes", "difference", "ms"], ["format_id", "blocks"]) &&
    shaped(hashes, SEATS) && SEATS.every((seat) => teams.has(hashes[seat] as string)) &&
    text(/^fresh\/[a-z-]{1,32}\/[0-9]{1,9}$/)(line.battle_id) && text(/^sodium,[0-9a-f]{1,64}$/)(line.seed) && isCount(line.steps) &&
    (line.format_id === undefined || formats.includes(line.format_id)) &&
    every(line.base, isEntity) && every(line.exercised, (step) => every(step, isEntity)) && every(line.classes, (step) => every(step, isWord)) &&
    (difference === null || (shaped(difference, ["mode", "kind", "step", "seat", "where"]) && isWord(difference.mode) && isWord(difference.kind) && isCount(difference.step) && (difference.seat === null || SEATS.includes(difference.seat as string)) && isWords(difference.where))) &&
    (blocks === undefined || (shaped(blocks, ["requests", "refused"]) && isCount(blocks.requests) && isCount(blocks.refused))) &&
    shaped(ms, ["record", "natural", "forced"]) && Object.values(ms).every(isCount)
  );
}

/** Whether every line of a shard is a battle of this pair, on teams of the dataset, and nothing more. */
function isShard(content: string, identity: Rec, format: string, teams: ReadonlySet<string>): boolean {
  if (content !== "" && !content.endsWith("\n")) return false;
  let source: Rec | null = null;
  let stated = "";
  for (const row of content.split("\n").slice(0, -1)) {
    const line = JSON.parse(row) as unknown;
    if (!isRec(line) || !isCount(line.index)) return false;
    const now = JSON.stringify(line.source);
    if (source === null || now !== stated) {
      if (source !== null || !isSource(line.source, identity, format)) return false; // one shard is of one corpus
      [source, stated] = [line.source, now];
    }
    if (!("unplayable" in line ? isUnplayable(line) : isBattle(line, source, teams))) return false;
  }
  return true;
}

/** Whether a listed file is of this run, this pair and synthetic teams. `isRecord` judges the evaluation of the pair's second test. */
export function campaignCheck(run: ArchivedRun, config: TrainingRunConfig, at: string, list: RunCampaignFiles, ports: CampaignPorts, isRecord: (path: string) => boolean): (path: string) => boolean {
  const read = (path: string): unknown => JSON.parse(readFileSync(join(at, path), "utf8"));
  const own = config.team_dataset?.dataset_hash;
  const ofRun = own !== undefined && list.run_key === run.runKey && list.run_config_hash === run.configHash && equal(list.dataset_hashes, [own]);
  const identity = read("pair-identity.json");
  if (!ofRun || !isPairIdentity(identity, run, config.lineage_id, list.generation)) return () => false;
  let teams: ReadonlySet<string> | null = null;
  return (path) => {
    if (path === "files.json" || path === "pair-identity.json") return true; // read above
    if (path === "pair-tests.json") return isPairTests(read(path), identity.policy_id);
    if (path.startsWith("progress/")) return isRecord(path.slice("progress/".length));
    if (/^(?:tests|shards)\/shard-[0-9]{1,6}\.jsonl$/.test(path)) return isShard(readFileSync(join(at, path), "utf8"), identity, config.format_id, (teams ??= ports.teams()));
    const reader = Object.hasOwn(ports.readers, path) ? ports.readers[path] : undefined;
    const found = reader?.(read(path));
    if (path === "campaign.json") return isRec(found) && found.state === list.state; // a list cannot call passed what the campaign does not
    return reader !== undefined;
  };
}
