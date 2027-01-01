// One share of a generation, played with the native backend: the games whose index leaves `share` when divided by the order's `shares`, with the seeds and
// teams of the whole plan, the tensor audit the order asks for and the replay on Showdown of the order's shadow games that are in the share.
//
// What only the whole generation can settle is not done here: whether a shadow difference voids the attempt, the least number of audited decisions, the
// rows shadow, the re-score, the ledger's events, the training stream. For those a finished share leaves, in its directory:
//   - `episodes/<hash>.json`        every Episode;
//   - `game-rows.jsonl`             one played entry per line, in plan order;
//   - `spool/<hash>.jsonl`          the training examples of the native games' own seats;
//   - `written-seats.jsonl`         what the writers kept of those seats (their decisions and sheet counts), one game per line, in plan order;
//   - `shadow-evidence.jsonl`       each replayed game's comparison (`shadow-evidence/1`), from which the generation's one report is joined;
//   - `rescore-priors/`             the probabilities the host answered with for a sample of the decisions, when the host leaves them;
//   - `tensor-digests.jsonl`        the digests the loop recorded for each native game, one game per line, in plan order;
//   - `refused-games/`              the records of its games that may not count as the native engine played them (`refused-games.ts`), when there are any;
//   - `features/`                   the play-time rows, for a run whose pair reads candidate features or an opponent sheet.
// A share that fails leaves nothing. A tensor that differs is a `NativeAuditError`, which ends native play for the run; a native host that fails is a
// `NativeHostFailure`, which stops the generation. `shareFailure` says it in the record that the machine stores.
//
// A game in which the native engine offered a wrong list is Showdown's: the share is played again without it, and the record in `refused-games/` is what
// tells the gatherer that another engine than the routing's played it.
//
// An attempt on Showdown is shared the same way (`playShowdownShare`), without an audit or a shadow.
import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { admissionHash } from "@areneon/differential";
import type { InteractionClasses } from "@areneon/differential/battle";
import { type ForcedOutcome, type GameEvidence, gameEvidence, joinEvidence, readShadowEvidence, runShadow, shadowEvidenceText, type ShadowReport, type Standing } from "@areneon/native-engine-bridge";
import {
  gamesOfShare,
  type GamePlan,
  type GenerationOptions,
  jcs,
  type Json,
  type NativeAttemptResult,
  NativeAuditError,
  phasedAsync,
  planGeneration,
  playEntries,
  type PlayedEntry,
  poolShape,
  readShardFile,
  runConfigHash,
  type SheetBuild,
  type ShareFailure,
  shareOrderHash,
  type ShareOrder,
  skipCap,
  writeShardFile,
} from "@areneon/showdown-bridge";
import type { ShareManifest } from "@areneon/showdown-bridge";
import type { NativeBackend } from "./native-host.ts";
import { type AuditDigest, nativeRouting, nativeSeam, type RoutingInput } from "./native-seam.ts";
import { isHostFailure, WaveSkipCapError } from "./native-wave-host.ts";
import { countedGames, OfferedListError, REFUSED_GAMES, RerouteError } from "./refused-games.ts";
import { checkOrder, type OwnOrder } from "./share-checks.ts";

/** The files of a share beside its Episodes. */
export const ROWS = "game-rows.jsonl";
export const DIGESTS = "tensor-digests.jsonl";
/** The games Showdown played because the native host could not build their feature rows; only there when there is one. */
export const UNFEATURED = "unfeatured-games.jsonl";
export const SEATS = "written-seats.jsonl";
export const EVIDENCE = "shadow-evidence.jsonl";
export const PRIORS = "rescore-priors";

type NativeOrder = Extract<ShareOrder["play"], { kind: "native" }>;
type NativeOutcome = Extract<ShareManifest["play"], { kind: "native" }>;

export interface NativeOrderInput extends Omit<RoutingInput, "options"> {
  options: Omit<GenerationOptions, "episodes_dir" | "features_dir" | "stream_path" | "native" | "routed_policy_id" | "shard" | "others" | "skips_of">;
  standing: Standing;
  backend: NativeBackend;
  attempt: number;
  /** The two checkpoints this machine loaded, and the generation they come from. */
  pair: ShareOrder["pair"];
  /** The commit of this repository this machine runs. */
  code_commit: string;
}

export interface NativeShareInput extends NativeOrderInput {
  order: ShareOrder;
  /** Which share of the order to play. */
  share: number;
  routed_policy_id: string;
  /** The share's own directory; it must not be there yet, and nothing of it is left when the share fails. */
  dir: string;
  classes: InteractionClasses;
  writers: number;
  sheet_build?: SheetBuild;
  /** Where the host leaves an attempt's played priors; they are moved into the share. Whatever is there before play is removed. */
  priors_dir?: string;
  /** The files of the records the backend has kept of this share's refused games; they are copied into the share. */
  refused_games?: () => readonly string[];
  /** The writers' recomputation of a tensor digest, the seats it covers (absent: every seat), and whether to compare every decision whatever the order asks for. */
  audit: { digest: AuditDigest; seat?: (side: string) => boolean; everything?: boolean };
}

/** One game replayed on Showdown after its share was finished: the evidence, and the hashes of the Episodes the game gave when it was played again. */
export interface ShadowReplay {
  evidence: GameEvidence;
  episodes: string[];
}

export interface NativeShare extends Pick<NativeOutcome, "audit" | "extra_audit" | "shadow"> {
  games: ShareManifest["games"];
  /** The whole comparison, for the ledger's shadow evidence; null when no sampled game of the share was played to an end. */
  shadow_report: ShadowReport | null;
  /** For each differing game: whether the native engine still differs when it is given the draws of Showdown's replay. */
  forced: Map<number, ForcedOutcome>;
}

/** The native host crashed, hung or answered something invalid while it played. */
export class NativeHostFailure extends Error {
  override name = "NativeHostFailure";
}

/** What a machine stores about a share it could not finish well; null for a share that is finished and found no difference. */
export async function shareFailure(order: ShareOrder, share: number, outcome: { played: Pick<NativeShare, "shadow"> } | { error: unknown }): Promise<ShareFailure | null> {
  const ruleOf = (error: unknown): ShareFailure["rule"] => (error instanceof NativeAuditError || error instanceof OfferedListError ? "tensor_difference" : error instanceof NativeHostFailure ? "host_failure" : "other");
  if ("played" in outcome && outcome.played.shadow.differing.length === 0) return null;
  const { run_key, generation, attempt } = order;
  return { schema_version: 1, data_class: "synthetic", run_key, generation, attempt, share, order_hash: await shareOrderHash(order), rule: "played" in outcome ? "shadow_difference" : ruleOf(outcome.error) };
}

/** What this machine computes itself about an attempt under its standing: native play, or Showdown for a run that has left the native engine. */
export async function ownOrder(input: NativeOrderInput): Promise<OwnOrder> {
  const own = await ownNativeOrder(input);
  return input.standing.mode === "showdown" ? { ...own, play: { kind: "showdown" } } : own;
}

/** What this machine computes itself about a native attempt: what an order is held against, and what the first order is made from. */
export async function ownNativeOrder(input: NativeOrderInput): Promise<OwnOrder & { play: Extract<OwnOrder["play"], { kind: "native" }> }> {
  const { config, generation, pool } = input.options;
  // Shares can be played on several machines, and those get generated teams only.
  if (pool.private !== undefined) throw new Error("a generation is played in shares with generated teams only: this run names others, so play it in one process");
  const plan = planGeneration(config, generation, poolShape(pool));
  return {
    run_key: config.seeds.run_key,
    run_config_hash: await runConfigHash(config),
    generation,
    attempt: input.attempt,
    pair: input.pair,
    plan_hash: createHash("sha256").update(jcs(plan as unknown as Json)).digest("hex"),
    games: plan.length,
    code_commit: input.code_commit,
    play: {
      kind: "native",
      backend_commit: input.backend.backend_commit,
      admission_hash: admissionHash(input.standing.ledger),
      native_games: [...nativeRouting(input).route(plan, input.standing)].sort((a, b) => a - b),
    },
  };
}

/** Plays one share. Refuses an order this machine would not have written (`ShareRefusedError`) before it plays a game. */
export async function playNativeShare(input: NativeShareInput): Promise<NativeShare> {
  const own = await ownNativeOrder(input);
  return inItsDirectory(input, own, () => play(input, input.order.play as NativeOrder, own) /* checkOrder refused every other kind */);
}

/**
 * Plays the share again and replays `games` of it on Showdown, which the generation's sample needs and the order did not ask for (a sampled game was
 * forfeited or skipped). Hands back each game's evidence with the hashes of its Episodes, and leaves no file.
 */
export async function replayShadowGames(input: NativeShareInput, games: readonly number[]): Promise<ShadowReplay[]> {
  const own = await ownNativeOrder(input);
  const wanted = new Set(games.map((game) => input.backend.id({ game })));
  try {
    return await inItsDirectory(input, own, async () => {
      await play(input, { ...(input.order.play as NativeOrder), shadow_games: [...games] }, own);
      const hashes = new Map((readShardFile(join(input.dir, ROWS)) as PlayedEntry[]).map(({ game, stored }) => [input.backend.id({ game }), (stored ?? []).map(({ hash }) => hash)]));
      return readShadowEvidence(readFileSync(join(input.dir, EVIDENCE), "utf8")).filter(({ game }) => wanted.has(game)).map((evidence) => ({ evidence, episodes: hashes.get(evidence.game) as string[] }));
    });
  } finally {
    rmSync(input.dir, { recursive: true, force: true });
  }
}

/** Plays one share of an attempt on Showdown: the games' rows and Episodes. */
export async function playShowdownShare(input: NativeShareInput): Promise<Pick<NativeShare, "games">> {
  return inItsDirectory(input, await ownOrder({ ...input, standing: { ...input.standing, mode: "showdown" } }), async () => {
    const entries = await playGames(input, nativeSeam({ backend: input.backend, ctx: { generation: input.order.generation, attempt: input.order.attempt, ledger_hash: "" }, routed: new Set(), spool: join(input.dir, "spool"), writers: input.writers, keep_digests: false }).native, 0);
    return { games: outcomes(entries) };
  });
}

async function inItsDirectory<T>(input: NativeShareInput, own: OwnOrder, run: () => Promise<T>): Promise<T> {
  const { order, share, dir } = input;
  checkOrder(order, own);
  if (!Number.isInteger(share) || share < 0 || share >= order.shares) throw new Error("the order has no such share");
  if (existsSync(dir)) throw new Error("the share's directory is already there");
  mkdirSync(join(dir, "episodes"), { recursive: true });
  try {
    return await run();
  } catch (error) {
    rmSync(dir, { recursive: true, force: true });
    throw error;
  } finally {
    input.backend.forget();
  }
}

/** Plays the share's games into its directory and writes their rows. */
async function playGames(input: NativeShareInput, native: NonNullable<GenerationOptions["native"]>, native_games: number): Promise<PlayedEntry[]> {
  const { options, order, share, dir } = input;
  const reads = options.features !== undefined || options.sheet !== undefined;
  const entries = await playEntries(
    {
      ...options,
      routed_policy_id: input.routed_policy_id,
      episodes_dir: join(dir, "episodes"),
      ...(reads ? { features_dir: join(dir, "features") } : {}),
      // The examples kept in memory are for a stream pass, which a share has none of.
      native: { ...native, spool_memory_chars: 0 },
      skips_of: { planned: order.games, native: native_games },
    },
    { index: share, of: order.shares },
  ).catch((error: unknown) => {
    throw isHostFailure(error) ? new NativeHostFailure(error.message, { cause: error }) : error;
  });
  writeShardFile(join(dir, ROWS), entries);
  return entries;
}

async function play(input: NativeShareInput, asked: NativeOrder, own: Awaited<ReturnType<typeof ownNativeOrder>>): Promise<NativeShare> {
  const { options, order, share, dir, backend, audit } = input;
  const { generation, config, pool } = options;
  const mine = new Set(gamesOfShare(order, share));
  const native = own.play.native_games;
  const setting = asked.audit;
  const sampled = (game: number): boolean => setting.kind === "full" || game % setting.stride === 0;
  const seat = audit.seat ?? (() => true);
  const everything = audit.everything === true;
  const seamWithout = (rerouted: ReadonlySet<number>): ReturnType<typeof nativeSeam> => nativeSeam({
    backend,
    ctx: { generation, attempt: order.attempt, ledger_hash: asked.admission_hash, skips_of: native.length },
    routed: new Set(native.filter((game) => mine.has(game) && !rerouted.has(game))),
    spool: join(dir, "spool"),
    writers: input.writers,
    ...(input.sheet_build === undefined ? {} : { sheet_build: input.sheet_build }),
    audit: { digest: audit.digest, seat, ...(everything ? {} : { game: sampled }) },
    keep_digests: true,
  });
  const { seam, entries, unfeatured } = await withoutRerouted(input, async (rerouted) => {
    if (input.priors_dir !== undefined) rmSync(input.priors_dir, { recursive: true, force: true });
    const made = seamWithout(rerouted);
    return { seam: made, entries: await playGames(input, made.native, native.length) };
  });
  const records = input.refused_games?.() ?? [];
  if (records.length > 0) mkdirSync(join(dir, REFUSED_GAMES));
  for (const file of records) copyFileSync(file, join(dir, REFUSED_GAMES, basename(file)));
  if (unfeatured.size > 0) writeShardFile(join(dir, UNFEATURED), [...unfeatured].sort(([a], [b]) => a - b).map(([game, why]) => ({ game, why })));
  writeShardFile(join(dir, SEATS), (seam.seen.written?.games ?? []).map(({ plan_index, seats }) => ({ game: plan_index, seats: seats ?? [] })));
  if (input.priors_dir !== undefined) takePriors(input.priors_dir, join(dir, PRIORS));
  writeShardFile(
    join(dir, DIGESTS),
    [...seam.recorded].sort(([a], [b]) => a - b).map(([game, decisions]) => ({ game, decisions: decisions().map(({ player, request_seq, tensor_sha256 }) => ({ player, request_seq, tensor_sha256 })) })),
  );
  const counts = audited(seam.seen.written, seat, sampled, everything);
  const entities = nativeRouting(input).entities;
  const plan = planGeneration(config, generation, poolShape(pool));
  const replay = await shadow(input, own, asked, plan.filter(({ game }) => mine.has(game)), entities);
  return { games: outcomes(entries), ...counts, ...replay };
}

/** Plays the share, again and again without the games in which the native engine offered a wrong list or whose feature rows its host could not build: those are Showdown's. */
async function withoutRerouted<T extends object>({ dir, order, backend }: NativeShareInput, run: (rerouted: ReadonlySet<number>) => Promise<T>): Promise<T & { unfeatured: ReadonlyMap<number, string> }> {
  const rerouted = new Set<number>();
  const unfeatured = new Map<number, string>();
  for (;;) {
    try {
      return { ...(await run(rerouted)), unfeatured };
    } catch (error) {
      if (!(error instanceof RerouteError)) throw error;
      // A share alone may use up the generation's cap, not more; the gatherer counts all of them together.
      for (const game of error.games) rerouted.add(game);
      for (const [game, why] of error.unfeatured) unfeatured.set(game, why);
      if (rerouted.size + error.skipped > skipCap(order.games)) throw new WaveSkipCapError(`the share skipped games and sent games to Showdown: together more than the generation's cap allows: ${countedGames(rerouted.size, unfeatured, error.skipped)}`);
      backend.forget();
      rmSync(dir, { recursive: true, force: true });
      mkdirSync(join(dir, "episodes"), { recursive: true });
    }
  }
}

function takePriors(from: string, to: string): void {
  if (!existsSync(from)) return;
  mkdirSync(to);
  for (const name of readdirSync(from)) renameSync(join(from, name), join(to, name));
  rmSync(from, { recursive: true });
}

function outcomes(entries: readonly PlayedEntry[]): ShareManifest["games"] {
  const of = (outcome: PlayedEntry["row"]["outcome"]): number[] => entries.filter(({ row }) => row.outcome === outcome).map(({ game }) => game);
  return { played: of("played"), forfeited: of("forfeit"), skipped: of("skipped") };
}

/** What the writers compared, split into what the order asked for and what goes beyond it. They end at the first difference, so there is none here. */
function audited(written: NativeAttemptResult | undefined, seat: (side: string) => boolean, sampled: (game: number) => boolean, everything: boolean): Pick<NativeShare, "audit" | "extra_audit"> {
  const seats = (written?.games ?? []).flatMap(({ plan_index, stored, seats: kept }) =>
    (kept ?? []).filter((_seat, at) => seat((stored[at] as (typeof stored)[number]).behaviour_policy_id)).map(({ decisions }) => ({ asked: sampled(plan_index), decisions: decisions.length })),
  );
  const sum = (of: typeof seats): number => of.reduce((total, { decisions }) => total + decisions, 0);
  const eligible = sum(seats);
  const checked = sum(seats.filter(({ asked }) => asked));
  if ((written?.audit.checked ?? 0) !== (everything ? eligible : checked)) throw new Error("the tensor audit did not compare every decision it was to compare");
  return { audit: { eligible, checked, mismatched: 0 }, ...(everything && eligible > checked ? { extra_audit: { checked: eligible - checked, mismatched: 0 } } : {}) };
}

/** Replays the order's sampled games of this share that were played to an end. */
async function shadow(
  input: NativeShareInput,
  own: OwnOrder,
  asked: NativeOrder,
  mine: readonly GamePlan[],
  entities: (entry: GamePlan) => string[],
): Promise<Pick<NativeShare, "shadow" | "shadow_report" | "forced">> {
  const { backend } = input;
  const wanted = new Set(asked.shadow_games);
  const games = new Map(mine.filter((entry) => wanted.has(entry.game) && backend.has(backend.id(entry))).map((entry) => [backend.id(entry), entry]));
  const attempt = { generation: own.generation, attempt: own.attempt, plan_hash: own.plan_hash, ledger: input.standing.ledger };
  const shadowed = [...games].map(([id, entry]) => ({ id, entities: entities(entry) }));
  // Game by game: a game's evidence does not depend on which others were replayed beside it.
  const evidence = await phasedAsync("play", "shadow", async () => {
    const found = new Map<string, GameEvidence>();
    for (const game of shadowed) {
      const report = (await runShadow({
        ...attempt,
        games: [game],
        sample: [game.id],
        classes: input.classes,
        replay: (id) => backend.replay(id),
        recorded: (id) => backend.steps(id),
        backend_commit: backend.backend_commit,
      })) as ShadowReport;
      found.set(game.id, gameEvidence(report, report.differences.length === 0 ? null : await backend.forced(game.id)));
    }
    return found;
  });
  writeFileSync(join(input.dir, EVIDENCE), shadowEvidenceText([...evidence.values()]));
  const report = joinEvidence({ ...attempt, games: shadowed }, [...games.keys()], evidence);
  if (report === null) return { shadow: { replayed: [], reference_limit: [], differing: [], steps: 0 }, shadow_report: null, forced: new Map() };
  const plan = (ids: Iterable<string>): number[] => [...new Set(ids)].map((id) => (games.get(id) as GamePlan).game).sort((a, b) => a - b);
  const limited = new Set(report.reference_limit);
  const differing = new Set(report.differences.map(({ battle_id }) => battle_id));
  const forced = new Map<number, ForcedOutcome>();
  for (const id of differing) forced.set((games.get(id) as GamePlan).game, evidence.get(id)?.forced as ForcedOutcome);
  return {
    shadow: { replayed: plan(report.sample.filter((id) => !limited.has(id))), reference_limit: plan(limited), differing: plan(differing), steps: report.steps },
    shadow_report: report,
    forced,
  };
}
