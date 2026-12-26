// Whether an order may be followed and a finished share may be merged, when several machines play one generation.
//
//   - `checkOrder`: a machine computes the generation itself (plan, checkpoints, ledger, native games) and refuses an order that says
//     otherwise. The learner's machine does the same with the stored order before it takes a share.
//   - `checkShare`: the learner's machine refuses a share that is not the one its order asks for, whose files are not the listed ones,
//     that holds a record that is not synthetic, or that found a difference.
//   - `sameShare`: whether two copies of one share agree on what they must have in common.
//
// Every refusal is a `ShareRefusedError` that names its rule; a message is fixed words and quotes no path or value. A record that is not
// well formed (a repeated game among them) is refused by its reader before.
import { createHash } from "node:crypto";
import { createReadStream, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { LEVEL_2_RULE, shadowSize } from "@areneon/differential";
import { readRefusedGame, type RefusedGameRecord } from "./refused-games.ts";
import { gamesOfShare, jcs, type Json, readShareManifest, type ShareManifest, type ShareOrder, shareOrderHash } from "@areneon/showdown-bridge";

const RULES = {
  "other-run": "it is of another run or run config",
  "other-attempt": "it is of another generation or attempt",
  "other-checkpoint": "it names other checkpoints",
  "other-plan": "it names another plan",
  "other-code": "it names another commit of this repository",
  "other-backend": "it names another engine",
  "other-ledger": "it names another admission ledger",
  "shadow-game-not-native": "a shadow game is not played natively",
  "shadow-sample-too-small": "the shadow sample is smaller than its rule asks for",
  "other-order": "it followed another order",
  "other-share": "it is another share of the order",
  "other-processor": "it was played on another processor",
  "other-environment": "it was played on another GPU or with other libraries or settings",
  "game-foreign": "it holds a game of another share",
  "game-missing": "a game of the share is missing",
  "audit-incomplete": "the audit did not compare what the order asks for",
  "audit-difference": "the audit found a difference",
  "extra-audit-difference": "an audit beyond the order found a difference",
  "refused-game-foreign": "it holds the record of a refused game that is not one of its games",
  "unfeatured-game-foreign": "it names a game without feature rows that is not one of its native games",
  "shadow-not-as-ordered": "the shadow did not look at the games the order asks for",
  "shadow-difference": "the shadow found a difference",
  "file-missing": "a listed file is missing",
  "file-extra": "there is a file that is not listed",
  "file-differs": "a file has another size or hash than listed",
  "unknown-format": "a file of games has a format this code does not know",
  "record-not-synthetic": "a record is not labelled synthetic",
} as const;
export type ShareRule = keyof typeof RULES;

export class ShareRefusedError extends Error {
  override name = "ShareRefusedError";
  readonly rule: ShareRule;
  constructor(rule: ShareRule) {
    super(`refused (${rule}): ${RULES[rule]}`);
    this.rule = rule;
  }
}

const refuseUnless = (holds: boolean, rule: ShareRule): void => {
  if (!holds) throw new ShareRefusedError(rule);
};
const same = (a: unknown, b: unknown): boolean => jcs(a as Json) === jcs(b as Json);

/** What a machine computed itself about the attempt it is to play or to take shares of. */
export interface OwnOrder extends Pick<ShareOrder, "run_key" | "run_config_hash" | "generation" | "attempt" | "pair" | "plan_hash" | "games" | "code_commit"> {
  play:
    | { kind: "showdown" }
    | {
        kind: "native";
        backend_commit: string;
        admission_hash: string;
        /** The plan indices of the games its routing gives to the native engine: what the shadow sample is drawn from. */
        native_games: readonly number[];
      };
}

/** Refuses an order (read by `readShareOrder`) that differs from what this machine computed, or whose shadow sample is too small or not of native games. */
export function checkOrder(order: ShareOrder, own: OwnOrder): void {
  refuseUnless(order.run_key === own.run_key && order.run_config_hash === own.run_config_hash, "other-run");
  refuseUnless(order.generation === own.generation && order.attempt === own.attempt, "other-attempt");
  refuseUnless(same(order.pair, own.pair), "other-checkpoint");
  refuseUnless(order.plan_hash === own.plan_hash && order.games === own.games, "other-plan");
  refuseUnless(order.code_commit === own.code_commit, "other-code");
  refuseUnless(order.play.kind === own.play.kind, "other-backend");
  if (order.play.kind !== "native" || own.play.kind !== "native") return;
  refuseUnless(order.play.backend_commit === own.play.backend_commit, "other-backend");
  refuseUnless(order.play.admission_hash === own.play.admission_hash, "other-ledger");
  const native = new Set(own.play.native_games);
  refuseUnless(order.play.shadow_games.every((game) => native.has(game)), "shadow-game-not-native");
  refuseUnless(order.play.shadow_games.length >= shadowSize(native.size, LEVEL_2_RULE), "shadow-sample-too-small");
}

export interface ShareCheck {
  /** The stored order of the running attempt, read by `readShareOrder`. */
  order: ShareOrder;
  own: OwnOrder;
  /** Which share was asked for. */
  share: number;
  /**
   * The environment of the run, which every machine must report; its `r_inv` is not compared. A manifest of Showdown play has no `graph_config_hash`
   * and no `r_inv`, so for an attempt on Showdown give it without them: otherwise every share is refused as `other-environment`.
   */
  environment: ShareManifest["environment"];
  /** The directory that holds the share's files and nothing else (the manifest is not in it). */
  dir: string;
  /** Hand the share back also when its shadow found a difference: the gatherer decides on it from the evidence. Everything else is still refused. */
  differing?: boolean;
}

/** Reads a share's manifest and refuses it unless it is the share asked for, whole, clean and synthetic. Hands the manifest back. */
export async function checkShare(value: unknown, input: ShareCheck): Promise<ShareManifest> {
  const { order, share } = input;
  checkOrder(order, input.own);
  const manifest = readShareManifest(value);
  refuseUnless(manifest.run_key === order.run_key, "other-run");
  refuseUnless(manifest.generation === order.generation && manifest.attempt === order.attempt, "other-attempt");
  refuseUnless(same(manifest.pair, order.pair), "other-checkpoint");
  refuseUnless(manifest.order_hash === (await shareOrderHash(order)), "other-order");
  refuseUnless(manifest.share === share, "other-share");
  refuseUnless(manifest.play.kind === order.play.kind, "other-backend");
  refuseUnless(same(manifest.environment.processor, input.environment.processor), "other-processor");
  refuseUnless(same(comparedEnvironment(manifest.environment), comparedEnvironment(input.environment)), "other-environment");
  checkGames(manifest, gamesOfShare(order, share));
  checkDifferences(manifest);
  await checkFiles(manifest.parts, input.dir);
  checkOutcome(manifest, order, input.own, reroutedGames(manifest, order, input.own, input.dir), input.differing === true);
  return manifest;
}

function comparedEnvironment({ r_inv: _outcome, ...compared }: ShareManifest["environment"]): Json {
  return compared as unknown as Json;
}

function checkGames({ games }: ShareManifest, asked: readonly number[]): void {
  const mine = new Set(asked);
  const listed = [...games.played, ...games.forfeited, ...games.skipped]; // each once: the reader checked it
  refuseUnless(listed.every((game) => mine.has(game)), "game-foreign");
  refuseUnless(listed.length === mine.size, "game-missing");
}

/** An audit that found a difference is told before anything that is wrong with the files: it ends native play. */
function checkDifferences({ play }: ShareManifest): void {
  if (play.kind !== "native") return;
  refuseUnless(play.audit.mismatched === 0, "audit-difference");
  refuseUnless((play.extra_audit?.mismatched ?? 0) === 0, "extra-audit-difference");
}

/** The format of the record of a refused game, a file of a share. */
export const REFUSED_GAME_FORMAT = "refused-game/1";

/** The format of the list of the games without feature rows, a file of a share. */
export const UNFEATURED_GAMES_FORMAT = "unfeatured-games/1";

const nativeOf = (order: ShareOrder, own: OwnOrder): ReadonlySet<number> => new Set(order.play.kind === "native" && own.play.kind === "native" ? own.play.native_games : []);

/** The games of a share that Showdown played because the native host could not build their feature rows, each with the rule that failed. */
export function unfeaturedGames({ parts, games }: Pick<ShareManifest, "parts" | "games">, order: ShareOrder, own: OwnOrder, dir: string): Map<number, string> {
  const native = nativeOf(order, own);
  const listed = new Set([...games.played, ...games.forfeited, ...games.skipped]);
  const unfeatured = new Map<number, string>();
  for (const { format, path } of parts) {
    if (format !== UNFEATURED_GAMES_FORMAT) continue;
    for (const line of lines(readFileSync(join(dir, path), "utf8"))) {
      const { game, why, ...more } = JSON.parse(line) as { game?: unknown; why?: unknown };
      refuseUnless(typeof game === "number" && typeof why === "string" && Object.keys(more).length === 0 && native.has(game) && listed.has(game) && !unfeatured.has(game), "unfeatured-game-foreign");
      unfeatured.set(game as number, why as string);
    }
  }
  return unfeatured;
}

/**
 * The games of a share that the routing gives to the native engine and Showdown played: the host could not build their feature rows, or the native engine offered
 * a wrong list in them. Each of the latter has its record in the share, and a record that is not of this play is refused.
 */
export function reroutedGames({ parts, games }: Pick<ShareManifest, "parts" | "games">, order: ShareOrder, own: OwnOrder, dir: string): Set<number> {
  const native = nativeOf(order, own);
  const listed = new Set([...games.played, ...games.forfeited, ...games.skipped]);
  const rerouted = new Set(unfeaturedGames({ parts, games }, order, own, dir).keys());
  for (const { format, path } of parts) {
    if (format !== REFUSED_GAME_FORMAT) continue;
    let record: RefusedGameRecord | undefined;
    try {
      record = readRefusedGame(readFileSync(join(dir, path), "utf8"));
    } catch {
      throw new ShareRefusedError("refused-game-foreign");
    }
    const { game, cause } = record;
    const mine = record.run_key === order.run_key && record.generation === order.generation && record.attempt === order.attempt && order.play.kind === "native" && record.backend_commit === order.play.backend_commit;
    // A share with a list of another cause has failed, and never comes here.
    refuseUnless(mine && native.has(game) && listed.has(game) && cause !== "other_list" && (cause === "candidate_list" || games.skipped.includes(game)), "refused-game-foreign");
    if (cause === "candidate_list") rerouted.add(game);
  }
  return rerouted;
}

function checkOutcome({ games, play }: ShareManifest, order: ShareOrder, own: OwnOrder, rerouted: ReadonlySet<number>, differing: boolean): void {
  if (play.kind !== "native" || order.play.kind !== "native" || own.play.kind !== "native") return;
  const { audit, shadow } = play;
  // Showdown's games have no tensor to compare and nothing to replay.
  const played = new Set(games.played.filter((game) => !rerouted.has(game)));
  const setting = order.play.audit;
  if (setting.kind === "full") refuseUnless(audit.checked === audit.eligible, "audit-incomplete");
  // How many decisions a sampled game has is not in the manifest, but it has some.
  else refuseUnless(audit.checked > 0 || !own.play.native_games.some((game) => game % setting.stride === 0 && played.has(game)), "audit-incomplete");
  const asked = order.play.shadow_games.filter((game) => played.has(game));
  refuseUnless(same([...shadow.replayed, ...shadow.reference_limit].sort((a, b) => a - b), asked), "shadow-not-as-ordered");
  refuseUnless(differing || shadow.differing.length === 0, "shadow-difference");
}

const SPOOL = "training-spool/2";
/** How the records of a file of games are read, and whether a record is one that needs no label or carries the right one. Every label found anywhere must be synthetic. */
const FORMATS: Record<string, { records: (text: string) => string[]; labelled: (record: Labelled, at: number) => boolean }> = {
  "episode/1": { records: (text) => [text], labelled: (record) => record.data_class === "synthetic" },
  // The first line, and only that, is the header.
  [SPOOL]: { records: lines, labelled: (record, at) => (at === 0 ? record.format === SPOOL : record.observation?.data_class === "synthetic") },
  [REFUSED_GAME_FORMAT]: { records: (text) => [text], labelled: (record) => record.data_class === "synthetic" },
  [UNFEATURED_GAMES_FORMAT]: { records: lines, labelled: () => true }, // plan places and the words of a rule
  "game-rows/1": { records: lines, labelled: () => true }, // seeds, policy ids and results: no team, no label
  "written-seats/1": { records: lines, labelled: () => true }, // hashes, request numbers and counts
  "shadow-evidence/1": { records: lines, labelled: () => true }, // counts by species, move, item and ability of synthetic teams
  "tensor-digests/1": { records: lines, labelled: () => true }, // request numbers and hashes
};
interface Labelled {
  format?: unknown;
  data_class?: unknown;
  observation?: { data_class?: unknown };
}
function lines(text: string): string[] {
  return text.split("\n").filter((line) => line !== "");
}

async function checkFiles(parts: ShareManifest["parts"], dir: string): Promise<void> {
  const found = new Set(filesUnder(dir));
  const listed = new Set(parts.map((part) => part.path));
  refuseUnless([...listed].every((path) => found.has(path)), "file-missing");
  refuseUnless(found.size === listed.size, "file-extra");
  for (const part of parts) {
    const file = join(dir, part.path);
    const { size, sha256 } = await digest(file);
    refuseUnless(size === part.size && sha256 === part.sha256, "file-differs");
    if (part.kind === "games") checkRecords(readFileSync(file, "utf8"), part.format);
  }
}

/** Every file under a directory by its relative path. What is neither a file nor a directory (a link) is refused. */
export function filesUnder(dir: string, prefix = ""): string[] {
  return readdirSync(join(dir, prefix), { withFileTypes: true }).flatMap((entry) => {
    const path = `${prefix}${entry.name}`;
    if (entry.isDirectory()) return filesUnder(dir, `${path}/`);
    refuseUnless(entry.isFile(), "file-extra");
    return [path];
  });
}

export async function digest(file: string): Promise<{ size: number; sha256: string }> {
  const hash = createHash("sha256");
  let size = 0;
  for await (const chunk of createReadStream(file) as AsyncIterable<Buffer>) {
    hash.update(chunk);
    size += chunk.length;
  }
  return { size, sha256: hash.digest("hex") };
}

function checkRecords(text: string, name: string): void {
  const format = Object.hasOwn(FORMATS, name) ? FORMATS[name] : undefined;
  if (format === undefined) throw new ShareRefusedError("unknown-format");
  format.records(text).forEach((line, at) => {
    let foreign = false;
    let record: Labelled | null;
    try {
      record = JSON.parse(line, (key, value: unknown) => {
        if (key === "data_class" && value !== "synthetic") foreign = true;
        return value;
      }) as Labelled | null;
    } catch {
      throw new ShareRefusedError("record-not-synthetic");
    }
    refuseUnless(!foreign && record !== null && format.labelled(record, at), "record-not-synthetic");
  });
}

/**
 * Whether two copies of one share agree on what they must have in common: everything in the manifest but the files of kind `report`, the audit beyond the
 * order and the row-invariance report. A fresh process may audit more than it was asked to; that alone never makes two good copies differ.
 */
export function sameShare(a: ShareManifest, b: ShareManifest): boolean {
  const common = ({ parts, environment, play, ...rest }: ShareManifest): Json => {
    const { extra_audit: _extra, ...asked } = play as Extract<ShareManifest["play"], { kind: "native" }>;
    return { ...rest, parts: parts.filter((part) => part.kind === "games"), environment: comparedEnvironment(environment), play: asked } as unknown as Json;
  };
  return same(common(a), common(b));
}
