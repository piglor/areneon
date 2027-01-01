// The writer of a native attempt's Episodes (ADR-032 section 6, step L4).
//
// Records of finished native games are consumed one at a time with at most `concurrency` in flight (bounded memory: the iterable
// is pulled only when a writer is free), each turned into its two Episodes by `nativeSeatEpisodes` (one Episode definition) and
// written as `episodes/<hash>.json`. A file is written under a dot-name and renamed into place, so a name ending in `.json` is
// always a whole Episode, whatever kills the writer; a dot-file left by a killed writer is removed when the next attempt starts.
// The rows sidecar (play-time rows) and the tensor audit run per record. Any failure (a refused record, an audit mismatch, a write
// error) discards the attempt: the Episodes and sidecars it wrote are removed with its directory and never reach a stream.
// Writers are concurrent tasks of one Node process here. Their heaviest step, the opponent sheet blocks, can be built elsewhere (`sheet.build`), and so can
// everything a writer does with a record (`elsewhere`: worker threads that call `writeRecord` themselves). What a record's files hold depends on the record alone.
import { closeSync, existsSync, fsyncSync, mkdirSync, openSync, readdirSync, renameSync, rmdirSync, rmSync, unlinkSync } from "node:fs";
import { open, readFile } from "node:fs/promises";
import { join } from "node:path";
import type { FeatureConfigs } from "./candidate-features.ts";
import { type Json, jcs } from "./canonical-json.ts";
import type { Engine } from "./engine.ts";
import type { VersionManifest } from "./formats.ts";
import type { StoredRef, TrainingPool } from "./league-generation.ts";
import { type HeldRecord, isHeld, type NativeGameRecord, nativeSeatEpisodes } from "./native-episode.ts";
import { type AuditDigest, auditNativeTensors, differingSheets, writeNativeRows } from "./native-rows.ts";
import { startPhase } from "./phase-log.ts";
import { nodeSha256 } from "./player-channel.ts";
import type { ChunkLimits } from "./chunked-file.ts";
import { decisionObservations, EpisodeError, readEpisodeObserved } from "./episode-io.ts";
import type { SheetSetup } from "./belief-features.ts";
import type { SheetCounts } from "./sheet-counts.ts";
import type { ScenarioCounts } from "./trap-effects.ts";
import { buildSheets, type EpisodeSheets, type SheetTask, sheetTask, Spooled, spoolExamples, type TrainSetup } from "./training-loader.ts";
import type { Player } from "./runner.ts";

/** Where what was played differs from its recomputation: one seat of one game, by its place in the plan. No value that was compared. */
export interface AuditDifference {
  comparison: "sheet_block_hash" | "tensor_digest";
  plan_index: number;
  player: Player;
  /** The decisions that differ, in play order; at least one. */
  request_seqs: number[];
}

/** What a decision was played with differs from the recomputation. The attempt ends at the first seat found, so `seen` is not a count of all. */
export class NativeAuditError extends Error {
  override name = "NativeAuditError";
  readonly seen: AuditDifference;
  constructor(seen: AuditDifference) {
    const [first, ...more] = seen.request_seqs;
    const what = seen.comparison === "tensor_digest" ? "tensor digest" : "opponent sheet hash";
    super(`the ${what} of game ${String(seen.plan_index)}, ${seen.player}, request ${String(first)}${more.length === 0 ? "" : ` and ${String(more.length)} more`} differs from the recomputation: the attempt fails`);
    this.seen = seen;
  }
}

/** The file operations the writer uses (a test seam; the default flushes each file and renames it into place). */
export interface NativeWriterFs {
  write(path: string, data: string): Promise<void>;
  rename(from: string, to: string): void;
  /** Flush a directory's entries (after renames into it); the default fsyncs the directory. */
  syncDir?(path: string): void;
  /** Test seam standing for a killed process, which cannot clean up: keep the directory when the attempt fails. */
  keepOnFailure?: boolean;
}

function syncDirectory(path: string): void {
  const descriptor = openSync(path, "r");
  try {
    fsyncSync(descriptor);
  } finally {
    closeSync(descriptor);
  }
}

/** The file is flushed by the thread pool, not the play loop; the caller renames it only after this resolves, so a committed file is always a flushed one. */
const durableFs: NativeWriterFs = {
  async write(path, data) {
    const handle = await open(path, "w");
    try {
      await handle.writeFile(data);
      await handle.sync();
    } finally {
      await handle.close();
    }
  },
  rename: renameSync,
  syncDir: syncDirectory,
};

/** One Episode's blocks and the time building them took. `scenarios`: what a builder that may leave trapping scenarios out (`trap-effects.ts`) did with them. */
export type BuiltSheets = EpisodeSheets & { ms: number; scenarios?: ScenarioCounts };
/** Builds the opponent sheet blocks of one Episode; `ms` is the time the building itself took. */
export type SheetBuild = (task: SheetTask) => Promise<BuiltSheets>;

/** What writing one record left, as plain data (it can come from another thread). */
export interface WrittenRecord {
  stored: StoredRef[];
  seats: WrittenSeat[];
  /** The decisions whose tensor digest was recomputed; each was the recorded one. */
  checked: number;
  /** The Episodes whose rows file was written. */
  rows: string[];
  /** With `sheet`: the opponent sheet blocks that were built again. */
  sheets?: NonNullable<NativeAttemptResult["sheets"]>;
  /** With `train`: the training examples of each trained Episode. */
  spooled: { hash: string; text: string; lines: number; candidates: readonly number[] }[];
}

export interface NativeWriterOptions {
  /** The attempt's partial directory; `episodes/` (and `rows/` with `features`) are made inside it. */
  dir: string;
  pool: TrainingPool;
  run_id: string;
  /** The run's version manifest, or (a run with `sheet_regimes`) the manifest of each record's own format. */
  manifest: VersionManifest | ((record: NativeGameRecord) => VersionManifest);
  /** Each seat's behaviour policy for a record (from the plan's sides). */
  sides: (record: NativeGameRecord) => Record<Player, string>;
  /** Records in flight at once (the number of writers), at least 1. */
  concurrency: number;
  fs?: NativeWriterFs;
  /**
   * Writes a record in place of this thread's `writeRecord`, with the same options and so the same files and the same errors. `keep`: whether the text of the
   * training examples is still wanted. When it rejects, nothing of it writes into `dir` any more once every call has settled.
   */
  elsewhere?: (record: NativeGameRecord | HeldRecord, keep: boolean) => Promise<WrittenRecord>;
  /** Called after each record's files are in place. */
  onGameDone?: (plan_index: number) => void;
  /** With `rowsSeat`: leave the play-time rows of every seat it accepts, in `features.dir`. */
  features?: { engine: Engine; configs: FeatureConfigs; dir: string; /** Gets the hash of every Episode whose rows file was written here. */ written?: Set<string> };
  rowsSeat?: (side: string) => boolean;
  /** With `auditSeat`: the writers' recomputed tensor digest of an observation; every seat it accepts is audited. */
  audit?: AuditDigest;
  auditSeat?: (side: string) => boolean;
  /** Narrows the audit to some games (a sampled audit); absent: every game. */
  auditGame?: (plan_index: number) => boolean;
  /**
   * The opponent sheet the run's pair reads: the blocks of every seat `seat` accepts are recomputed once from its verified Episode, under the
   * regime of that Episode's format (`formats`: the run's two, for a run with `sheet_regimes`). The audit's queries and the training examples both take them.
   * With `hashed` (a native loop, which names each played block by its hash) every recomputed block of every game must be the played one byte for byte,
   * whatever the audit mode; a difference is a `NativeAuditError`. Without it the seats played with blocks this process built.
   * `build` builds an Episode's blocks elsewhere (worker threads) and says how long that took there; absent, this thread builds them from `setup`.
   */
  sheet?: { setup: SheetSetup; formats?: readonly string[]; seat: (side: string) => boolean; hashed?: boolean; build?: SheetBuild };
  /**
   * With it, the training examples of every seat `seat` accepts are made here, from the Episode's one verification, and left as
   * `<spool_dir>/<hash>.jsonl` for the training pass to make its stream from (`StoredTrainingInput.spool`). `limits` bound a stream line as the pass does.
   */
  train?: {
    setup: TrainSetup;
    spool_dir: string;
    seat: (side: string) => boolean;
    limits?: ChunkLimits;
    /**
     * Also keep each spooled body in `into` (by Episode hash) for the stream pass (`StoredTrainingInput.spooled`), while the bodies kept hold at most
     * `max_chars` characters in all; one that would pass the bound is left to the spool file alone.
     */
    memory?: { into: Map<string, Spooled>; max_chars: number };
  };
}

/** One decision of a written seat. `graph` says which inference graph answered it: its kind and its number of candidates, for a trained seat (counted when its training examples were made). */
export interface WrittenDecision {
  request_seq: number;
  refused?: string;
  source_policy_id: string;
  graph?: { kind: "preview" | "battle"; candidates: number };
}

/** What a written seat's decisions say of themselves, as the writer holds them: enough to pick the decisions a re-score samples without reading the file back. */
export interface WrittenSeat {
  hash: string;
  player: Player;
  decisions: WrittenDecision[];
  /** The counts of the seat's opponent sheet blocks, for a seat that reads them. */
  sheet?: SheetCounts;
}

export interface NativeAttemptResult {
  /** Per game, in plan order: the Episodes written, in seat order, and (`seats`) each one's decisions. */
  games: { plan_index: number; stored: StoredRef[]; seats?: WrittenSeat[] }[];
  audit: { checked: number; mismatched: number[] };
  /** With `sheet`: the decisions whose opponent sheet block was built again from the written Episodes, and the milliseconds that took where they were built (summed over the workers with `build`), without the hash comparison. */
  sheets?: { recomputed: number; ms: number; scenarios?: ScenarioCounts };
}

const PLAYERS = ["p1", "p2"] as const;

function clean(dir: string): void {
  for (const name of readdirSync(dir)) if (name.startsWith(".")) unlinkSync(join(dir, name));
}

function addScenarios(sum: NonNullable<NativeAttemptResult["sheets"]>, more: ScenarioCounts | undefined): void {
  if (more === undefined) return;
  const { skipped, replayed } = sum.scenarios ?? { skipped: 0, replayed: 0 };
  sum.scenarios = { skipped: skipped + more.skipped, replayed: replayed + more.replayed };
}

async function sheetsOf({ setup, build }: NonNullable<NativeWriterOptions["sheet"]>, task: SheetTask): Promise<BuiltSheets> {
  if (build !== undefined) return build(task);
  // The thread is held until the blocks are there, so writers in flight do not count each other's time.
  const began = performance.now();
  return { ...buildSheets(setup, task), ms: performance.now() - began };
}

/** Writes one record's Episodes and all that is made from them, into directories that are there. It touches nothing but the record's own files. */
export async function writeRecord(record: NativeGameRecord, options: Omit<NativeWriterOptions, "concurrency" | "elsewhere" | "onGameDone">): Promise<WrittenRecord> {
  const fs = options.fs ?? durableFs;
  const sides = options.sides(record);
  // The Episodes are built unchecked: each is verified once below, from its persisted bytes, never from this in-memory object.
  const episodes = await nativeSeatEpisodes(record, options.pool, options.run_id, sides, typeof options.manifest === "function" ? options.manifest(record) : options.manifest, { verify: false });
  const stored: StoredRef[] = [];
  const seats: WrittenSeat[] = [];
  const recomputed = { recomputed: 0, ms: 0 } as NonNullable<WrittenRecord["sheets"]>;
  const rows: string[] = [];
  const examples: WrittenRecord["spooled"] = [];
  let checked = 0;
  for (const [index, episode] of episodes.entries()) {
    const player = PLAYERS[index] as Player;
    // The Episode is canonicalised once: its hash is the SHA-256 of the same text the file holds (`episodeHash`'s definition).
    const text = jcs(episode as unknown as Json);
    const hash = await nodeSha256(new TextEncoder().encode(text));
    const path = join(options.dir, "episodes", `${hash}.json`);
    const tmp = join(options.dir, "episodes", `.${hash}.tmp`);
    await fs.write(tmp, `${text}\n`);
    fs.rename(tmp, path);
    stored.push({ hash, behaviour_policy_id: episode.provenance.behaviour_policy_id });
    const seat: WrittenSeat = { hash, player, decisions: episode.decisions.map((d) => ({ request_seq: d.identity.request_seq, ...(d.refused === undefined ? {} : { refused: d.refused }), source_policy_id: d.source_policy_id })) };
    seats.push(seat);
    // The Episode is verified once, from the bytes just persisted: nothing is derived (rows, audit, spooled examples) from an Episode that has not passed.
    const verified = await verifyPersisted(path, hash, options.pool.known_synthetic);
    const observed = verified.observations ?? (await decisionObservations(verified.episode));
    const sheets = options.sheet?.seat(sides[player]) === true ? await sheetsOf(options.sheet, sheetTask(verified.episode, hash, options.sheet.formats, observed)) : undefined;
    if (sheets !== undefined) {
      recomputed.recomputed += sheets.blocks.length;
      recomputed.ms += sheets.ms;
      addScenarios(recomputed, sheets.scenarios);
    }
    if (sheets !== undefined) {
      seat.sheet = sheets.counts;
      const differing = options.sheet?.hashed === true ? await differingSheets(record, player, observed, sheets.blocks) : [];
      if (differing.length > 0) throw new NativeAuditError({ comparison: "sheet_block_hash", plan_index: record.plan_index, player, request_seqs: differing });
    }
    if (options.features !== undefined && options.rowsSeat?.(sides[player]) === true) {
      const wrote = await writeNativeRows({ engine: options.features.engine, configs: options.features.configs }, record, player, verified.episode, hash, options.features.dir, observed);
      if (wrote) rows.push(hash);
    }
    if (options.audit !== undefined && options.auditSeat?.(sides[player]) === true && (options.auditGame?.(record.plan_index) ?? true)) {
      const result = await auditNativeTensors(record, player, verified.episode, options.audit, observed, sheets?.blocks);
      checked += result.checked;
      if (result.mismatched.length > 0) throw new NativeAuditError({ comparison: "tensor_digest", plan_index: record.plan_index, player, request_seqs: result.mismatched });
    }
    if (options.train?.seat(sides[player]) === true) {
      const { setup } = options.train;
      // The blocks above are this Episode's: the examples take them instead of asking the belief again.
      const given = sheets === undefined || setup.sheet === undefined ? setup : { ...setup, sheet: { ...setup.sheet, precomputed: () => sheets.blocks } };
      const spooled = await spoolExamples({ episode: verified.episode, observations: observed }, hash, given, options.train.limits ?? {}, join(options.train.spool_dir, `${hash}.jsonl`));
      for (const [at, decision] of seat.decisions.entries()) decision.graph = { kind: (observed[at] as (typeof observed)[number]).kind, candidates: spooled.candidates[at] as number };
      examples.push({ hash, text: spooled.text, lines: spooled.lines, candidates: spooled.candidates });
    }
  }
  return { stored, seats, checked, rows, ...(options.sheet === undefined ? {} : { sheets: recomputed }), spooled: examples };
}

/**
 * Read the persisted Episode back and check it: the whole of `readEpisodeObserved`, and that the bytes on disk are the ones the writer hashed (`hash`,
 * the SHA-256 of the canonical text, which the file holds followed by one newline). The hash is the writer's own, so the Episode is not canonicalised
 * again: the file's bytes are hashed instead, which also refuses a file that parses as the same Episode but is not the canonical text.
 */
async function verifyPersisted(path: string, hash: string, known_synthetic: TrainingPool["known_synthetic"]): ReturnType<typeof readEpisodeObserved> {
  const bytes = await readFile(path);
  const verified = await readEpisodeObserved(JSON.parse(bytes.toString("utf8")), { known_synthetic, owned: true });
  if (bytes.length === 0 || bytes[bytes.length - 1] !== 0x0a || (await nodeSha256(bytes.subarray(0, bytes.length - 1))) !== hash) {
    throw new EpisodeError("a persisted Episode is not the one its name addresses");
  }
  return verified;
}


/** Remove what this attempt made (its Episodes, its rows directory and the directory itself if nothing else is in it). */
function discard(options: NativeWriterOptions): void {
  rmSync(join(options.dir, "episodes"), { recursive: true, force: true });
  if (options.train !== undefined) rmSync(options.train.spool_dir, { recursive: true, force: true });
  if (options.features !== undefined) rmSync(options.features.dir, { recursive: true, force: true });
  try {
    rmdirSync(options.dir);
  } catch {
    // other files of the partial directory are the caller's to discard
  }
}

export async function writeNativeAttempt(records: AsyncIterable<NativeGameRecord | HeldRecord> | Iterable<NativeGameRecord | HeldRecord>, options: NativeWriterOptions): Promise<NativeAttemptResult> {
  if (!Number.isInteger(options.concurrency) || options.concurrency < 1) throw new RangeError("the writer concurrency is a positive integer");
  const episodes = join(options.dir, "episodes");
  mkdirSync(episodes, { recursive: true });
  clean(episodes);
  if (options.train !== undefined) {
    rmSync(options.train.spool_dir, { recursive: true, force: true });
    mkdirSync(options.train.spool_dir, { recursive: true });
  }
  const audit = { checked: 0, mismatched: [] as number[] };
  const held = { chars: 0 };
  const recomputed = { recomputed: 0, ms: 0 } as NonNullable<NativeAttemptResult["sheets"]>;
  const memory = options.train?.memory;
  const write = options.elsewhere ?? ((record: NativeGameRecord | HeldRecord) => writeRecord(isHeld(record) ? record.whole() : record, options));
  /** Adds what a written record left to what the attempt holds. */
  const take = ({ checked, rows, sheets, spooled }: WrittenRecord): void => {
    audit.checked += checked;
    for (const hash of rows) options.features?.written?.add(hash);
    if (sheets !== undefined) {
      recomputed.recomputed += sheets.recomputed;
      recomputed.ms += sheets.ms;
      addScenarios(recomputed, sheets.scenarios);
    }
    for (const { hash, text, lines, candidates } of spooled) {
      if (memory === undefined || held.chars + text.length > memory.max_chars) continue;
      held.chars += text.length;
      memory.into.set(hash, new Spooled(text, lines, candidates));
    }
  };
  const games: NativeAttemptResult["games"] = [];
  const active = new Set<Promise<void>>();
  let failure: { error: unknown } | null = null;
  let written: (() => void) | undefined;
  try {
    for await (const record of records) {
      written ??= startPhase("play", "writing"); // from the first record on: what the play took before it is not the writers' time
      if (failure !== null) break;
      const task: Promise<void> = write(record, memory !== undefined && held.chars < memory.max_chars).then(
        (written) => {
          take(written);
          const { stored, seats } = written;
          games.push({ plan_index: record.plan_index, stored, seats });
          options.onGameDone?.(record.plan_index);
        },
        (error: unknown) => {
          failure ??= { error };
        },
      ).catch((error: unknown) => {
        failure ??= { error }; // a throwing onGameDone
      }).finally(() => active.delete(task));
      active.add(task);
      if (active.size >= options.concurrency) await Promise.race(active);
    }
  } catch (error) {
    failure ??= { error };
  }
  await Promise.all(active);
  written?.();
  if (failure !== null) {
    if ((options.fs ?? durableFs).keepOnFailure !== true) discard(options);
    throw (failure as { error: unknown }).error;
  }
  const fs = options.fs ?? durableFs;
  fs.syncDir?.(episodes);
  if (options.features !== undefined && existsSync(options.features.dir)) fs.syncDir?.(options.features.dir);
  return { games: games.sort((a, b) => a.plan_index - b.plan_index), audit, ...(options.sheet === undefined ? {} : { sheets: { ...recomputed, ms: Math.round(recomputed.ms) } }) };
}
