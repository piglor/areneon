// One share of a generation, played with the native backend: the games whose index leaves `share` when divided by the order's `shares`, with the seeds and
// teams of the whole plan, the tensor audit the order asks for and the replay on Showdown of the order's shadow games that are in the share.
//
// What only the whole generation can settle is not done here: whether a shadow difference voids the attempt, the least number of audited decisions, the
// rows shadow, the re-score, the ledger's events, the training stream. For those a finished share leaves, in its directory:
//   - `episodes/<hash>.json`        every Episode;
//   - `game-rows.jsonl`             one played entry per line, in plan order;
//   - `spool/<hash>.jsonl`          the training examples of the native games' own seats;
//   - `tensor-digests.jsonl`        the digests the loop recorded for each native game, one game per line, in plan order;
//   - `features/`                   the play-time rows, for a run whose pair reads candidate features or an opponent sheet.
// A share that fails leaves nothing. A tensor that differs is a `NativeAuditError`, which ends native play for the run.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, rmSync } from "node:fs";
import { join } from "node:path";
import { admissionHash } from "@areneon/differential";
import type { InteractionClasses } from "@areneon/differential/battle";
import { type ForcedOutcome, runShadow, type ShadowReport, type Standing } from "@areneon/native-engine-bridge";
import {
  gamesOfShare,
  type GamePlan,
  type GenerationOptions,
  jcs,
  type Json,
  type NativeAttemptResult,
  phasedAsync,
  planGeneration,
  playEntries,
  type PlayedEntry,
  poolShape,
  runConfigHash,
  type SheetBuild,
  type ShareOrder,
  writeShardFile,
} from "@areneon/showdown-bridge";
import type { ShareManifest } from "@areneon/showdown-bridge";
import type { NativeBackend } from "./native-host.ts";
import { type AuditDigest, nativeRouting, nativeSeam, type RoutingInput } from "./native-seam.ts";
import { checkOrder, type OwnOrder } from "./share-checks.ts";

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
  /** The writers' recomputation of a tensor digest, the seats it covers (absent: every seat), and whether to compare every decision whatever the order asks for. */
  audit: { digest: AuditDigest; seat?: (side: string) => boolean; everything?: boolean };
}

export interface NativeShare extends Pick<NativeOutcome, "audit" | "extra_audit" | "shadow"> {
  games: ShareManifest["games"];
  /** The whole comparison, for the ledger's shadow evidence; null when no sampled game of the share was played to an end. */
  shadow_report: ShadowReport | null;
  /** For each differing game: whether the native engine still differs when it is given the draws of Showdown's replay. */
  forced: Map<number, ForcedOutcome>;
}

/** What this machine computes itself about a native attempt: what an order is held against, and what the first order is made from. */
export async function ownNativeOrder(input: NativeOrderInput): Promise<OwnOrder & { play: Extract<OwnOrder["play"], { kind: "native" }> }> {
  const { config, generation, pool } = input.options;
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
  const { order, share, dir } = input;
  const own = await ownNativeOrder(input);
  checkOrder(order, own);
  if (!Number.isInteger(share) || share < 0 || share >= order.shares) throw new Error("the order has no such share");
  if (existsSync(dir)) throw new Error("the share's directory is already there");
  mkdirSync(join(dir, "episodes"), { recursive: true });
  try {
    return await play(input, order.play as Extract<ShareOrder["play"], { kind: "native" }>, own) /* checkOrder refused every other kind */;
  } catch (error) {
    rmSync(dir, { recursive: true, force: true });
    throw error;
  } finally {
    input.backend.forget();
  }
}

async function play(input: NativeShareInput, asked: Extract<ShareOrder["play"], { kind: "native" }>, own: Awaited<ReturnType<typeof ownNativeOrder>>): Promise<NativeShare> {
  const { options, order, share, dir, backend, audit } = input;
  const { generation, config, pool } = options;
  const mine = new Set(gamesOfShare(order, share));
  const native = own.play.native_games;
  const setting = asked.audit;
  const sampled = (game: number): boolean => setting.kind === "full" || game % setting.stride === 0;
  const seat = audit.seat ?? (() => true);
  const everything = audit.everything === true;
  const seam = nativeSeam({
    backend,
    ctx: { generation, attempt: order.attempt, ledger_hash: asked.admission_hash, skips_of: native.length },
    routed: new Set(native.filter((game) => mine.has(game))),
    spool: join(dir, "spool"),
    writers: input.writers,
    ...(input.sheet_build === undefined ? {} : { sheet_build: input.sheet_build }),
    audit: { digest: audit.digest, seat, ...(everything ? {} : { game: sampled }) },
    keep_digests: true,
  });
  const reads = options.features !== undefined || options.sheet !== undefined;
  const entries = await playEntries(
    {
      ...options,
      routed_policy_id: input.routed_policy_id,
      episodes_dir: join(dir, "episodes"),
      ...(reads ? { features_dir: join(dir, "features") } : {}),
      // The examples kept in memory are for a stream pass, which a share has none of.
      native: { ...seam.native, spool_memory_chars: 0 },
      skips_of: { planned: order.games, native: native.length },
    },
    { index: share, of: order.shares },
  );
  writeShardFile(join(dir, "game-rows.jsonl"), entries);
  writeShardFile(
    join(dir, "tensor-digests.jsonl"),
    [...seam.recorded].sort(([a], [b]) => a - b).map(([game, decisions]) => ({ game, decisions: decisions.map(({ player, request_seq, tensor_sha256 }) => ({ player, request_seq, tensor_sha256 })) })),
  );
  const counts = audited(seam.seen.written, seat, sampled, everything);
  const entities = nativeRouting(input).entities;
  const plan = planGeneration(config, generation, poolShape(pool));
  const replay = await shadow(input, own, asked, plan.filter(({ game }) => mine.has(game)), entities);
  return { games: outcomes(entries), ...counts, ...replay };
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
  asked: Extract<ShareOrder["play"], { kind: "native" }>,
  mine: readonly GamePlan[],
  entities: (entry: GamePlan) => string[],
): Promise<Pick<NativeShare, "shadow" | "shadow_report" | "forced">> {
  const { backend } = input;
  const wanted = new Set(asked.shadow_games);
  const games = new Map(mine.filter((entry) => wanted.has(entry.game) && backend.has(backend.id(entry))).map((entry) => [backend.id(entry), entry]));
  const report = await phasedAsync("play", "shadow", () =>
    runShadow({
      generation: own.generation,
      attempt: own.attempt,
      plan_hash: own.plan_hash,
      games: [...games].map(([id, entry]) => ({ id, entities: entities(entry) })),
      sample: [...games.keys()],
      ledger: input.standing.ledger,
      classes: input.classes,
      replay: (id) => backend.replay(id),
      recorded: (id) => backend.steps(id),
      backend_commit: backend.backend_commit,
    }),
  );
  if (report === null) return { shadow: { replayed: [], reference_limit: [], differing: [], steps: 0 }, shadow_report: null, forced: new Map() };
  const plan = (ids: Iterable<string>): number[] => [...new Set(ids)].map((id) => (games.get(id) as GamePlan).game).sort((a, b) => a - b);
  const limited = new Set(report.reference_limit);
  const differing = new Set(report.differences.map(({ battle_id }) => battle_id));
  const forced = new Map<number, ForcedOutcome>();
  for (const id of differing) forced.set((games.get(id) as GamePlan).game, await backend.forced(id));
  return {
    shadow: { replayed: plan(report.sample.filter((id) => !limited.has(id))), reference_limit: plan(limited), differing: plan(differing), steps: report.steps },
    shadow_report: report,
    forced,
  };
}
