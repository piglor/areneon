// One generation played with the native backend (ADR-031 section 3, ADR-032 section 7, N7 S7f): the attempt machine over the real
// generation code. Each attempt plays the whole generation (routed games on Showdown, the others on the native host) into its own partial
// directory; the shadow check, the tensor audit and the canary decide whether it commits. A committed attempt's files are moved into `out`
// and the generation's own files written beside them; a discarded attempt leaves nothing. The standing's events, the history and the audit
// are handed back for the driver's one event writer (`backend_events.py`, under the run lock); nothing here appends to a log.
import { createHash } from "node:crypto";
import { mkdirSync, readdirSync, renameSync, rmdirSync, rmSync } from "node:fs";
import { join } from "node:path";
import { admissionHash, type BackendAdmission, type BackendEvent, LEVEL_2_RULE } from "@areneon/differential";
import { type LedgerDelta, ledgerDelta } from "./native-ledger-delta.ts";
import type { FormTable, InteractionClasses } from "@areneon/differential/battle";
import {
  type AttemptPlay,
  type AttemptRecord,
  type ForcedOutcome,
  type GameEvidence,
  GenerationAbort,
  type GenerationPorts,
  joinEvidence,
  runGeneration,
  runShadow,
  shadowInputOf,
  type ShadowInput,
  type RouteCounts,
  type SheetRouteData,
  type ShadowReport,
  type Standing,
  weightedShadowSample,
} from "@areneon/native-engine-bridge";
import {
  compareSidecarRows,
  type RowsEpisode,
  type SidecarRowsReport,
  type GenerationOptions,
  type GenerationResult,
  type NativeAttemptResult,
  type AuditDifference,
  NativeAuditError,
  type NativeWriterOptions,
  planGeneration,
  poolShape,
  readLeagueRunRecord,
  skipCap,
  writeGeneration,
} from "@areneon/showdown-bridge";
import { playGeneration } from "@areneon/showdown-bridge";
import { jcs, type Json, phased, phasedAsync, type ScenarioCounts, type SheetBuild, startPhase, startWhole } from "@areneon/showdown-bridge";
import { type AuditFloorSeen, auditToFloor } from "./native-audit-floor.ts";
import type { NativeBackend } from "./native-host.ts";
import { isHostFailure, WaveSkipCapError } from "./native-wave-host.ts";
import { countedGames, OfferedListError, REFUSED_GAMES, RerouteError } from "./refused-games.ts";
import { type ProbeRowsSeen, rowsShadowSample } from "./native-rows-shadow.ts";
import { type EarlyRows, earlyRows } from "./rows-check.ts";
import type { WriterThreads } from "./writer-pool.ts";
import { loadRescoreBound, readyWorkers, type ReadyWorkers, type RescoreInput, rescoreAttempt, type RescoreSeen, type RescoreWorker } from "./native-rescore.ts";
import { priorsDir, readPriors } from "./native-rescore-priors.ts";
import { nativeRouting, nativeSeam } from "./native-seam.ts";
import { type Gathered, gatherAttempt, gatheredShadow, nextFollowUp, replayMissing, type ShareSource, storedFailures } from "./share-gather.ts";
import { ShareStopError } from "./share-issues.ts";

/** A full tensor audit of a generation with native games checked no decision. */
export class NativeAuditEmptyError extends Error {
  override name = "NativeAuditEmptyError";
  constructor() {
    super("a full tensor audit checked no decision although native games were played: the audited seats or the recorded decisions are missing");
  }
}

export type AuditMode = "full" | "sampled" | "off";

export interface NativeAuditInput {
  mode: AuditMode;
  /** The writers' recomputation of an observation's tensor digest (the encoder; absent only with mode `off`). */
  digest?: NonNullable<NativeWriterOptions["audit"]>;
  /** With mode `sampled`: audit the games whose plan index is a multiple of this stride. */
  stride?: number;
  /** Test seam of a sampled audit's floor, the decisions it compares at least of the auditable ones (default `auditFloor`). */
  floor?: (eligible: number) => number;
  /** Audit only the seats whose side (the Episode's behaviour policy id) it accepts; absent: every seat. The wave path audits its own policy seats (the decisions it trains on). */
  seat?: (side: string) => boolean;
}

export interface NativeGenerationInput {
  /** The run's root ledger, when `standing` already holds a revised one (a resumed run): the summary's `ledger_delta` is relative to it. */
  root_ledger?: BackendAdmission;
  options: Omit<GenerationOptions, "generation" | "episodes_dir" | "features_dir" | "stream_path" | "native" | "routed_policy_id" | "on_finished"> & { generation: number };
  routed_policy_id: string;
  /** The generation's directory: the committed attempt's files end up here, the others leave nothing. */
  out: string;
  standing: Standing;
  backend: NativeBackend;
  forms: FormTable;
  classes: InteractionClasses;
  writers: number;
  /** Builds the writers' opponent sheet blocks elsewhere (worker threads); absent, the writers build them themselves. */
  sheet_build?: SheetBuild;
  /** Starts the threads that write an attempt's finished native games, one per writer (`writer-pool.ts`); absent, this thread writes them. */
  writer_threads?: () => WriterThreads | Promise<WriterThreads>;
  now: () => number;
  audit?: NativeAuditInput;
  max_attempts?: number;
  /** The driver's last committed generation (Showdown ones included). */
  last_committed?: number;
  /** Test seams: the routing (default `routePlan`), a game's entities (default the forms table's), the shadow check. */
  route?: (plan: readonly { game: number }[], standing: Standing) => ReadonlySet<number>;
  /** The actor-id prefixes the backend plays natively (default the router's: the learned pair, `random-legal` and `actor-rule`); the wave path adds the native damage-aware seat. */
  native_actors?: readonly string[];
  /** Set when the encoder builds `opponent_sheet` blocks: the belief's data, so the router also sends a game whose blocks can ask about an unadmitted entity to Showdown (the native rows' `unadmitted`). */
  sheet?: SheetRouteData | undefined;
  entities?: (entry: { game: number; teams: { p1: number; p2: number } }) => string[];
  shadow?: GenerationPorts["shadow"];
  /**
   * The attempts are played as shares, in other processes or on other machines, and this process puts them together (`share-gather.ts`): it plays no game and
   * settles what belongs to the whole generation. Needs a tensor audit; its mode is the one a new order asks for. Absent: every game is played here.
   */
  shares?: ShareSource;
  /** Called with what each attempt's probe-rows shadow saw, as it is seen (the runner's operational stats line sums them, also for an aborted generation). */
  on_probe_rows?: (seen: ProbeRowsSeen) => void;
  /**
   * The divergence tripwire (the wave path): scores a sample of the attempt's policy decisions again on the batch-1 worker `worker` makes, with the draws the
   * play used, and fails the attempt when an action differs. Absent: no re-score.
   */
  rescore?: { worker: () => RescoreWorker; /** Test seams: the reviewed bound (default the record under config/native) and where the played priors come from (default the host's sidecar of the attempt). */ bound_ppm?: number; played?: RescoreInput["played"]; /** At least 32 decisions of each used inference graph as well (default: the 1% alone). */ every_graph?: boolean };
  /**
   * Run the shadow check and the damage row check beside the re-score, not one after the other (default). The outcomes are the same: the attempt waits for all of them and
   * judges them in the order they have alone. A damage row that differs, or a row check that could not run, comes first, then a failed re-score, whatever the shadow says
   * (which is then only in the summary). Nothing is handed back before all have passed. Without a re-score it does nothing. The damage row check is among them only with
   * `compare_rows`: this process's own comparison gives no other work a turn, and a worker that starts meanwhile would pass its time limit, so it runs before them.
   */
  parallel_checks?: boolean;
  /**
   * How many of each check's parts run beside each other (default 1): the batch-1 workers that share the re-score's sample, and, above 1, whether the backend is told the
   * shadow's games ahead so that its threads replay them (the damage row check has its threads in `compare_rows`). Every sampled decision and game is still compared, here, and one that differs or cannot be checked voids the attempt.
   */
  check_processes?: number;
  /**
   * Compares the damage rows of the sampled Episodes with the pinned probe's (default: `compareSidecarRows`, in this process). The runner gives the one on threads for
   * `check_processes` above 1 or `parallel_checks`. One that is given must leave this thread free while it works.
   */
  compare_rows?: (episodes: readonly RowsEpisode[], dir: string) => Promise<SidecarRowsReport>;
  /**
   * Start the damage row check as soon as the attempt's last native game is written, beside the stream, not after it (default). What is compared, when it is judged and
   * what a difference does are the same. Needs `parallel_checks` and `compare_rows`.
   */
  early_rows?: boolean;
  /**
   * When the attempt's last native game is written, start the re-score's workers (`check_processes` of them) and, with more than one, tell the backend the shadow's games,
   * beside the stream and not after it (default). Both samples, every comparison and when each answer is judged are the same. Needs `parallel_checks` and `rescore`.
   */
  early_checks?: boolean;
  /** Called once an attempt's stream is written, before the checks that run beside each other or, without `parallel_checks`, before the last two: a check may still void it. The driver can read the stream ahead. */
  on_played?: (played: PlayedStream) => void;
  /**
   * Called when an attempt's last game is finished and its stream is not yet written, unless its games came from shares: what the driver makes from them counts only if
   * the stream then holds the same bytes and every check passes.
   */
  on_finished?: (finished: FinishedGames) => void;
}

/** The finished games of an attempt: the directory of their examples (`<hash>.jsonl`) and the Episodes in the order their stream will have. */
export interface FinishedGames {
  attempt: number;
  spool: string;
  episodes: string[];
}

/** The stream of an attempt whose checks have not all passed yet. */
export interface PlayedStream {
  attempt: number;
  stream_path: string;
  training_set: GenerationResult["set"];
}

/** How awaited work ended, as a value: it can be waited for later without an unhandled rejection. */
type Settled<T> = { ok: true; value: T } | { ok: false; error: unknown };
const settled = <T>(work: Promise<T>): Promise<Settled<T>> => work.then((value) => ({ ok: true as const, value }), (error: unknown) => ({ ok: false as const, error }));

/** The summary's `sheet_blocks` of what an attempt's writers wrote: null when they wrote nothing or its seats read no opponent sheet. */
function sheetBlocksOf(written: NativeAttemptResult | undefined, floorMs: number): NativeSummary["sheet_blocks"] {
  if (written?.sheets === undefined) return null;
  const decisions = written.games.flatMap((game) => game.seats ?? []).reduce((sum, seat) => sum + (seat.sheet?.requests ?? 0), 0);
  const { recomputed, ms, scenarios } = written.sheets;
  return { decisions, recomputed, ms: ms + Math.round(floorMs), ...(scenarios === undefined ? {} : { scenarios }) };
}

/**
 * The native host crashed, hung or answered something invalid. The run ends here and nothing of the generation is kept, so a new start plays it natively again: a
 * dead host never moves a run to Showdown, which would make it slow for good.
 */
export class NativeHostStopError extends Error {
  override name = "NativeHostStopError";
  constructor(why: string, cause?: unknown) {
    super(`the native host failed: ${why}. The generation stops here; a new start of the run plays it natively again`, { cause });
  }
}
/** An attempt that a recomputed input ended: which comparison, game, seat and decisions. */
export type AuditFailureSeen = { attempt: number } & (AuditDifference | OfferedListError["seen"]);

export interface NativeSummary {
  committed_attempt: number;
  attempts: AttemptRecord[];
  /** The events this generation added to the standing's log, in order: the driver appends them. */
  events: BackendEvent[];
  /** The committed generation's native entities (what a later revocation taints); null when it played no native game. */
  history: { generation: number; entities: string[] } | null;
  /** The tensor audit of the committed attempt: its mode, the decisions checked and mismatched, and the time the recomputation took. */
  tensor_audit: { mode: AuditMode; checked: number; mismatched: number; ms: number };
  /** A sampled audit's floor: what it had to compare, and how much of it the sample itself did; null for another mode. */
  audit_floor: AuditFloorSeen | null;
  /**
   * The opponent sheet blocks of the committed attempt's native games: the pair's decisions played with one, those whose block the writers built again to
   * compare it with the played one, and the wall-clock milliseconds building them took, without the comparison (with the ones the floor of a sampled audit built once more, which are not counted twice). Null for a run whose encoder reads none, and for a generation put together from shares. Outside every hash.
   */
  sheet_blocks: { decisions: number; recomputed: number; ms: number; scenarios?: ScenarioCounts } | null;
  native: NonNullable<GenerationResult["run_record"]["native"]>;
  /** Why the committed attempt's Showdown games were routed there (a diagnostic outside every hash and record): games by reason and detail. Null when a test seam routed. */
  routing: RouteCounts | null;
  /** The ledger in force after this generation, as a delta from the root (null when it is the root): a resume rebuilds the standing from it. */
  ledger_delta: LedgerDelta | null;
  /** What each attempt's probe-rows shadow saw (M-B PD): games sampled, rows compared, the differing rows. Empty without a candidate feature set. */
  probe_rows: ProbeRowsSeen[];
  /** The games the native host could not build feature rows for (Showdown played them), and how many by the rule that failed. Absent when there was none. Outside every hash. */
  unfeatured?: { games: number[]; by_cause: Record<string, number> };
  /** What the committed attempt's batch-1 re-score saw (decisions, sampled, differing, tolerated, mismatches, ms); null when it ran none. Outside every hash. */
  rescore: RescoreSeen | null;
  /** The attempts that ended because a decision's recomputed input differs from the played one: the first seat found, by its place in the plan; absent when none did. */
  audit_failures?: AuditFailureSeen[];
  /** The games Showdown played because the native engine offered a wrong list in them, by their place in the plan; absent when there was none. Each has its record in `refused-games/`. */
  rerouted?: number[];
  /** What each attempt's shadow check saw (counts and the first difference of each differing game): a diagnostic, outside every hash. */
  shadow: { attempt: number; battles: number; steps: number; reference_limit: number; count_mismatches: number; differences: { battle_id: string; kind: string; seat: string | null; step: number; where: string }[] }[];
}

/** The two formats a run with `sheet_regimes` plays, whose Episodes name the regime their sheet blocks are recomputed under (nothing for any other run). */
const sheetFormats = (config: NativeGenerationInput["options"]["config"]): { formats?: string[] } => (config.sheet_regimes === undefined ? {} : { formats: [config.format_id, config.sheet_regimes.open_format] });
/** The play truncation threshold of the run config (ppm), when it has one: the wave host's `truncation_min_ppm`. */
const truncationOf = (config: NativeGenerationInput["options"]["config"]): number | undefined => (config.generation.play as { truncation?: { min_ppm: number } } | undefined)?.truncation?.min_ppm;

const sha = (value: unknown): string => createHash("sha256").update(jcs(value as Json)).digest("hex");

/** The games without feature rows in order, and their number by cause (the causes sorted). */
const unfeaturedCounts = (games: ReadonlyMap<number, string>): NonNullable<NativeSummary["unfeatured"]> => ({
  games: [...games.keys()].sort((a, b) => a - b),
  by_cause: Object.fromEntries([...new Set(games.values())].sort().map((cause) => [cause, [...games.values()].filter((why) => why === cause).length])),
});

/** Remove the `attempts` directory when no attempt is left in it. */
function dropAttemptsDir(out: string): void {
  try {
    rmdirSync(join(out, "attempts"));
  } catch {
    // another attempt's files are still there, or it is already gone
  }
}

export async function playNativeGeneration(input: NativeGenerationInput): Promise<{ standing: Standing; summary: NativeSummary; result: GenerationResult }> {
  const { options, out, backend } = input;
  const { generation, config, pool } = options;
  const audit = input.audit ?? { mode: "off" as const };
  if (audit.mode !== "off" && audit.digest === undefined) throw new Error("a tensor audit needs its digest");
  if (audit.mode === "sampled" && (!Number.isInteger(audit.stride) || (audit.stride as number) < 1)) throw new Error("a sampled audit needs a stride of at least 1");
  if (input.shares !== undefined && input.parallel_checks === true) throw new Error("parallel_checks is for a generation played here: the parts of one played in shares replay their own games");
  const checkProcesses = input.check_processes ?? 1;
  if (!Number.isSafeInteger(checkProcesses) || checkProcesses < 1) throw new Error("check_processes is a whole number of at least 1");
  if (input.shares !== undefined && checkProcesses > 1) throw new Error("check_processes is for a generation played here: the parts of one played in shares check their own games");
  if (input.shares !== undefined && audit.mode === "off") throw new Error("a generation played in shares needs a tensor audit");
  const generationEnded = startWhole("play", "native_generation");
  const planEnded = startPhase("play", "plan");
  const plan = planGeneration(config, generation, poolShape(pool));
  const attemptDir = (attempt: number): string => join(out, "attempts", String(attempt));
  const state = new Map<number, { result: GenerationResult; natives: { id: string; entities: string[] }[]; routed: number; audit: { mode: AuditMode; checked: number; ms: number; floor: AuditFloorSeen | null }; rescore: RescoreSeen | null; sheets: NativeSummary["sheet_blocks"] }>();
  const seen: { report: ShadowReport | null } = { report: null };
  /** The shares the running attempt was put together from, or the evidence of those that found a shadow difference in an attempt that is void anyway. */
  const joined: { shares?: Gathered; differs?: Map<string, GameEvidence> } = {};
  const shadowSeen: NativeSummary["shadow"] = [];
  const rowsSeen: ProbeRowsSeen[] = [];
  const noted = (report: ShadowReport | null): ShadowReport | null => {
    if (report !== null) shadowSeen.push({ attempt: report.attempt, battles: report.battles, steps: report.steps, reference_limit: report.reference_limit.length, count_mismatches: report.tally.count_mismatches, differences: report.differences.map((d) => ({ battle_id: d.battle_id, kind: d.kind, seat: (d as { seat?: string | null }).seat ?? null, step: d.step, where: String((d as { where?: unknown }).where ?? "") })) });
    return report;
  };
  if (input.early_rows === true && (input.parallel_checks !== true || input.compare_rows === undefined)) throw new Error("early_rows needs parallel_checks and compare_rows");
  if (input.early_checks === true && (input.parallel_checks !== true || input.rescore === undefined)) throw new Error("early_checks needs parallel_checks and rescore");
  const startEvents = input.standing.events.length;

  const routing = nativeRouting(input);
  planEnded();

  const compareRows: NonNullable<typeof input.compare_rows> = input.compare_rows ?? ((sample, rows) => compareSidecarRows({ engine: options.engine, configs: options.features as NonNullable<typeof options.features>, known_synthetic: pool.known_synthetic }, sample, rows));
  /** The probe-rows shadow's sample of an attempt: the Episodes of the sampled native games. */
  const rowsSample = (dir: string, playedIds: readonly string[], written: NativeAttemptResult): { games: number; episodes: RowsEpisode[] } => {
    const idOfGame = new Map(plan.map((e) => [e.game, backend.id(e)]));
    const own = (id: string): boolean => id === options.policy_id || id === input.routed_policy_id;
    const decisions = new Map(written.games.map((g) => [idOfGame.get(g.plan_index) as string, (g.seats ?? []).filter((seat) => g.stored.some((ref) => ref.hash === seat.hash && own(ref.behaviour_policy_id))).reduce((n, seat) => n + seat.decisions.length, 0)]));
    const sampled = new Set(rowsShadowSample(playedIds, (id) => decisions.get(id) ?? 0));
    const episodes = written.games.filter((g) => sampled.has(idOfGame.get(g.plan_index) as string)).flatMap((g) => g.stored.filter((ref) => own(ref.behaviour_policy_id)).map(({ hash }) => ({ hash, path: join(dir, "episodes", `${hash}.json`) })));
    return { games: sampled.size, episodes };
  };
  /** The probe-rows shadow of an attempt: its sample against the pinned probe's rows. `begun`: the check of this sample that has started already. */
  const rowsShadow = async (attempt: number, dir: string, sample: ReturnType<typeof rowsSample>, begun?: EarlyRows): Promise<ProbeRowsSeen> => {
    const compared = await (begun === undefined ? compareRows(sample.episodes, join(dir, "features")) : begun.report());
    const seen: ProbeRowsSeen = { attempt, games: sample.games, ...compared };
    rowsSeen.push(seen);
    input.on_probe_rows?.(seen);
    return seen;
  };
  /** What a failed share asks for: native play ends for the run and the generation is played on Showdown, or it stops here, as for a dead host. */
  const followUp = (asked: "canary" | "rows" | "host" | "stop"): AttemptPlay => {
    if (asked === "stop") throw new ShareStopError("a share failed in a way that somebody has to look at first");
    if (asked === "host") throw new NativeHostStopError("the host of one share crashed, hung or answered something invalid");
    return { ...attemptPlay([]), canary_failed: true, rows_differ: asked === "rows" };
  };
  const attemptPlay = (games: AttemptPlay["games"]): AttemptPlay => ({ plan_hash: sha(plan), games, classes: input.classes, replay: (id) => backend.replay(id), recorded: (id) => backend.steps(id), backend_commit: backend.backend_commit });
  const tellAhead = ({ games, ledger, rule, routing_format }: ShadowInput): void => {
    if (checkProcesses > 1 && games.length > 0) backend.ahead?.(weightedShadowSample(games, ledger, rule ?? LEVEL_2_RULE, routing_format ?? 1));
  };
  const shadowOf = async (shadowInput: ShadowInput): Promise<ShadowReport | null> => {
    if (joined.differs !== undefined) return joinEvidence(shadowInput, shadowInput.games.map(({ id }) => id), joined.differs);
    // The sample is drawn by `runShadow` itself; a game that was not named here is replayed when it asks for it.
    if (joined.shares === undefined) tellAhead(shadowInput);
    return joined.shares === undefined ? runShadow(shadowInput) : gatheredShadow(shadowInput, joined.shares);
  };
  const shadowPort = input.shadow === undefined
    ? async (shadowInput: ShadowInput): Promise<ShadowReport | null> => (seen.report = noted(await phasedAsync("play", "shadow", () => shadowOf(shadowInput))))
    : async (shadowInput: ShadowInput): Promise<ShadowReport | null> => (seen.report = noted(await (input.shadow as NonNullable<typeof input.shadow>)(shadowInput)));
  /** The shadow check of the running attempt, when it was started beside the re-score (`parallel_checks`). */
  let early: { attempt: number; answer: Promise<Settled<ShadowReport | null>> } | undefined;
  let settleEnded = (): void => undefined;
  const auditFailures: AuditFailureSeen[] = [];
  /** Games in which the native engine offered a wrong list, and games whose feature rows its host could not build: Showdown plays them from then on, in every attempt. */
  const rerouted = new Set<number>();
  /** Those of them without feature rows, each with the rule that failed. */
  const unfeatured = new Map<number, string>();
  /** Together the games sent to Showdown and the skipped ones are held to the cap of skipped games: more is a defect, not a rare game. */
  const checkCap = (skipped: number): void => {
    if (rerouted.size + skipped > skipCap(plan.length)) throw new WaveSkipCapError(`the attempt skipped games and sent games to Showdown: together more than the cap allows: ${countedGames(rerouted.size, unfeatured, skipped)}`);
  };
  const ports: GenerationPorts = {
    now: input.now,
    async play({ attempt, standing }): Promise<AttemptPlay> {
      const dir = attemptDir(attempt);
      mkdirSync(join(dir, "episodes"), { recursive: true });
      const routeEnded = startPhase("play", "route");
      const ledger_hash = admissionHash(standing.ledger);
      const routed = new Set([...routing.route(plan, standing)].filter((game) => !rerouted.has(game)));
      const natives = plan.filter((e) => routed.has(e.game)).map((e) => ({ id: backend.id(e), entities: routing.entities(e) }));
      routeEnded();
      // Each Episode's persisted bytes are verified once, by its writer, which leaves its training examples here: the training pass and the re-score read these, not the Episode again. Scratch: removed below, whatever happens.
      const spool = join(dir, "spool");
      // Nothing an earlier run of this attempt left (a killed one) is read: the spool is made by this attempt's writers or not at all.
      rmSync(spool, { recursive: true, force: true });
      const digest = audit.digest;
      let shared: Gathered | undefined;
      delete joined.shares;
      delete joined.differs;
      early = undefined;
      if (input.shares !== undefined) {
        rmSync(priorsDir(out, attempt), { recursive: true, force: true });
        const gathered = await gatherAttempt({ ...input, source: input.shares, attempt, standing, plan, dir, priors_dir: priorsDir(out, attempt), refused_dir: join(out, REFUSED_GAMES), entities_of: routing.entities, audit: audit.mode === "sampled" ? { kind: "sampled", stride: audit.stride as number } : { kind: "full" } });
        if ("followUp" in gathered) return followUp(gathered.followUp);
        if ("differs" in gathered) {
          joined.differs = gathered.differs;
          return attemptPlay(natives.filter(({ id }) => gathered.differs.has(id)));
        }
        shared = joined.shares = gathered;
        for (const game of gathered.rerouted) rerouted.add(game);
        for (const [game, why] of gathered.unfeatured) unfeatured.set(game, why);
      }
      // With shares the stored order says how the tensors are audited, whoever wrote it.
      const audited = shared?.native?.audit;
      const sampledBy = audited === undefined ? (audit.mode === "sampled" ? audit.stride : undefined) : audited.kind === "sampled" ? audited.stride : undefined;
      let floor: AuditFloorSeen | null = null;
      let floorSheetMs = 0;
      let begun: { sample: ReturnType<typeof rowsSample>; check: EarlyRows } | undefined;
      const beginRows = (written: NativeAttemptResult): void => {
        const sample = rowsSample(dir, natives.filter(({ id }) => backend.has(id)).map(({ id }) => id), written);
        begun = { sample, check: earlyRows((episodes, rows) => phasedAsync("play", "rows_shadow", () => compareRows(episodes, rows)), sample.episodes, join(dir, "features")) };
      };
      let ready: ReadyWorkers | undefined;
      const beginChecks = (make: () => RescoreWorker): void => {
        const games = natives.filter(({ id }) => backend.has(id));
        if (games.length === 0 || shared !== undefined) return;
        ready = readyWorkers(make, checkProcesses);
        // The sample is the one the shadow draws later, unless the stream's games change it: a game not named here is then replayed when it asks.
        if (input.shadow === undefined) tellAhead(shadowInputOf(attemptPlay(games), { generation, attempt, standing }));
      };
      // They load while the first games are played, and end when the last one is written.
      const threads = shared === undefined && routed.size > 0 ? await input.writer_threads?.() : undefined;
      const { native, seen: kept, recorded: heard, digest: timedDigest } = nativeSeam({
        backend,
        ctx: { generation, attempt, ledger_hash },
        routed: shared === undefined ? routed : new Set(),
        spool,
        writers: input.writers,
        ...(input.sheet_build === undefined ? {} : { sheet_build: input.sheet_build }),
        ...(threads === undefined ? {} : { record_writer: threads.write, ...(threads.read === undefined ? {} : { record_reader: threads.read }) }),
        ...(audit.mode === "off" || digest === undefined
          ? {}
          : { audit: { digest, ...(audit.seat === undefined ? {} : { seat: audit.seat }), ...(audit.mode === "sampled" ? { game: (index: number) => index % (audit.stride as number) === 0 } : {}) } }),
        keep_digests: audit.mode === "sampled",
        written: (written) => {
          void threads?.close();
          if (input.early_rows === true && options.features !== undefined && input.rescore !== undefined) beginRows(written);
          if (input.early_checks === true && input.rescore !== undefined) beginChecks(input.rescore.worker);
        },
      });
      if (shared?.native !== null && shared !== undefined) kept.written = shared.native.written;
      const gathered = shared?.native?.recorded;
      const recorded = gathered === undefined ? heard : new Map([...gathered].map(([game, decisions]) => [game, () => decisions]));
      const ended = (id: string): boolean => (shared === undefined ? backend.has(id) : shared.native?.ended.has(id) === true);
      let checked: number;
      // The attempt's played priors are the ones this play leaves: a directory an earlier run of the attempt left is not read.
      if (shared === undefined) rmSync(priorsDir(out, attempt), { recursive: true, force: true });
      let result: GenerationResult;
      try {
        result = await playGeneration({ ...options, routed_policy_id: input.routed_policy_id, episodes_dir: join(dir, "episodes"), ...(options.features === undefined && options.sheet === undefined ? {} : { features_dir: join(dir, "features") }), stream_path: join(dir, "stream.jsonl"), ...(input.on_finished === undefined || shared !== undefined ? {} : { on_finished: (episodes: string[]) => input.on_finished?.({ attempt, spool, episodes }) }), native, ...(shared === undefined ? {} : { played: shared.entries }) });
        await threads?.close(); // it began when the last game was written
        checked = kept.written?.audit.checked ?? 0;
        if (sampledBy !== undefined && kept.written !== undefined) {
          const floorEnded = startPhase("play", "audit_floor");
          const seen = await auditToFloor({ written: kept.written, recorded, stride: sampledBy, seat: audit.seat ?? (() => true), digest: timedDigest as NonNullable<typeof timedDigest>, episodes_dir: join(dir, "episodes"), known_synthetic: pool.known_synthetic, ...(options.sheet === undefined ? {} : { sheet: { setup: options.sheet, ...sheetFormats(options.config) } }), ...(audit.floor === undefined ? {} : { floor: audit.floor }) });
          floorEnded();
          checked = seen.checked;
          floorSheetMs = seen.sheet_ms;
          floor = { eligible: seen.eligible, required: seen.required, sampled: seen.sampled };
        }
      } catch (error) {
        await threads?.close();
        await ready?.close(); // no check of this attempt will use them
        await begun?.check.ended; // it reads the attempt's files, which go now or are written again
        // A tensor the writers recompute differently from the one the loop recorded stops native play at once (a privacy canary class).
        rmSync(spool, { recursive: true, force: true });
        if (error instanceof NativeAuditError || error instanceof OfferedListError) {
          auditFailures.push({ attempt, ...error.seen });
          return { ...attemptPlay([]), canary_failed: true };
        }
        if (isHostFailure(error)) {
          rmSync(dir, { recursive: true, force: true });
          throw new NativeHostStopError(error.message, error);
        }
        // The same attempt again without the games that are Showdown's. What a game is does not depend on the others, so no other game changes.
        if (error instanceof RerouteError) {
          for (const game of error.games) rerouted.add(game);
          for (const [game, why] of error.unfeatured) unfeatured.set(game, why);
          checkCap(error.skipped);
          backend.forget();
          rmSync(dir, { recursive: true, force: true });
          return ports.play({ generation, attempt, standing });
        }
        throw error;
      }
      try {
        if (rerouted.size > 0) checkCap(result.games.filter((row) => row.outcome === "skipped").length);
        // A forfeited game has no Episode and nothing to compare: the shadow checks the games that were played to an end.
        const shadowed = natives.filter((g) => ended(g.id));
        // A full audit that compared nothing although native games were played (no seat accepted, no decision recorded) proves nothing: fail closed, the attempt's files go.
        if (audit.mode !== "off" && sampledBy === undefined && kept.written !== undefined && shadowed.length > 0 && checked === 0) {
          await begun?.check.ended;
          rmSync(dir, { recursive: true, force: true });
          throw new NativeAuditEmptyError();
        }
        // The rows a native seat played with are not the pinned probe's: nothing of this attempt may be trained on, as for a failed tensor audit.
        const rowsVoid = (seen: ProbeRowsSeen): AttemptPlay | undefined => (seen.differences.length > 0 ? { ...attemptPlay([]), canary_failed: true, rows_differ: true } : undefined);
        const checkRows =
          options.features === undefined || kept.written === undefined
            ? undefined
            : (): Promise<ProbeRowsSeen> =>
                begun === undefined
                  ? phasedAsync("play", "rows_shadow", () => rowsShadow(attempt, dir, rowsSample(dir, shadowed.map((g) => g.id), kept.written as NativeAttemptResult)))
                  : rowsShadow(attempt, dir, begun.sample, begun.check);
        const beside = input.parallel_checks === true && input.rescore !== undefined && kept.written !== undefined;
        const rowsBeside = beside && input.compare_rows !== undefined;
        if (!rowsBeside && checkRows !== undefined) {
          const failed = rowsVoid(await checkRows());
          if (failed !== undefined) return failed;
        }
        input.on_played?.({ attempt, stream_path: join(dir, "stream.jsonl"), training_set: result.set });
        // The tripwire: a sample of the policy decisions scored again at batch 1. A different action (or a sample that cannot be scored) voids the attempt, its files with it.
        const truncation = truncationOf(config);
        // The damage row check beside the others. Its answer is a value until the others have ended, so it is judged first, as when it runs alone.
        let rowsChecked: Promise<Settled<ProbeRowsSeen>> | undefined;
        const rescoring = async ({ worker, played, bound_ppm, every_graph }: NonNullable<typeof input.rescore>, written: NativeAttemptResult): Promise<RescoreSeen> => {
          try {
            const rescoreEnded = startPhase("play", "rescore");
            const seen = await rescoreAttempt({ attempt, every_graph: every_graph === true, bound_ppm: bound_ppm ?? loadRescoreBound().bound_ppm, played: played ?? (() => readPriors(priorsDir(out, attempt))), dir, engine: options.engine, pool, policy_id: options.policy_id, ...(config.generation.play?.temperature_ppm === undefined ? {} : { temperature_ppm: config.generation.play.temperature_ppm }), ...(truncation === undefined ? {} : { truncation_min_ppm: truncation }), ...(options.features === undefined ? {} : { features: options.features }), ...(options.sheet === undefined ? {} : { sheet: { setup: options.sheet, ...(config.sheet_regimes === undefined ? {} : { formats: [config.format_id, config.sheet_regimes.open_format] }) } }), written, seeds: new Map(plan.map((e) => [e.game, e.seed])), spool, worker: ready?.worker ?? worker, processes: checkProcesses });
            rescoreEnded();
            return seen;
          } catch (error) {
            await rowsChecked; // it still reads the attempt's files
            rmSync(dir, { recursive: true, force: true });
            throw error;
          } finally {
            // The played priors are scratch beside the attempt, read once: they never stay in a directory that is hashed into the generation.
            rmSync(priorsDir(out, attempt), { recursive: true, force: true });
          }
        };
        let rescored: RescoreSeen | null = null;
        if (input.rescore !== undefined && kept.written !== undefined) {
          const checksEnded = beside ? startPhase("play", "checks") : undefined;
          if (rowsBeside && checkRows !== undefined) rowsChecked = settled(checkRows());
          const scoring = settled(rescoring(input.rescore, kept.written));
          // The shadow check starts beside it; the attempt machine takes its answer when this play has ended.
          if (beside) early = { attempt, answer: settled(shadowPort(shadowInputOf(attemptPlay(shadowed), { generation, attempt, standing }))) };
          // Whatever one check says, the attempt is not settled while another still runs.
          const scored = await scoring;
          await early?.answer;
          const rows = await rowsChecked;
          checksEnded?.();
          if (rows !== undefined) {
            if (!rows.ok) throw rows.error;
            const failed = rowsVoid(rows.value);
            if (failed !== undefined) return failed;
          }
          if (!scored.ok) throw scored.error;
          rescored = scored.value;
        }
        if (input.shares !== undefined) {
          if (shared !== undefined) await phasedAsync("play", "shadow", () => replayMissing(shared as Gathered, shadowed, standing, input.shares as ShareSource, plan, backend));
          // A failure that was stored while this ran counts as well: nothing it speaks against may commit.
          const { run_key } = config.seeds;
          const late = nextFollowUp(standing, generation, attempt, await storedFailures(input.shares, { run_key, generation, attempt }));
          if (late !== null) return followUp(late);
        }
        state.set(attempt, { result, natives: shadowed, routed: [...routed].filter((game) => !rerouted.has(game)).length, audit: { mode: audited?.kind ?? audit.mode, checked, ms: Math.round(kept.digest_ms + (threads?.digestMs() ?? 0)), floor }, rescore: rescored, sheets: sheetBlocksOf(kept.written, floorSheetMs) });
        return attemptPlay(shadowed);
      } finally {
        await ready?.close(); // the workers the re-score did not need, or never came to
        await begun?.check.ended; // an attempt that failed before its checks leaves nobody reading its files
        phased("play", "drop_spool", () => rmSync(spool, { recursive: true, force: true }));
      }
    },
    forced: (game) => (input.shares === undefined ? backend.forced(game) : Promise.resolve((joined.differs ?? joined.shares?.native?.evidence)?.get(game)?.forced as ForcedOutcome)),
    async discard(_generation, attempt) {
      settleEnded();
      state.delete(attempt);
      backend.forget();
      rmSync(attemptDir(attempt), { recursive: true, force: true });
      rmSync(join(out, "rescore-priors"), { recursive: true, force: true });
      dropAttemptsDir(out);
    },
    async shadow(shadowInput) {
      let report: ShadowReport | null;
      if (early?.attempt === shadowInput.attempt) {
        const answer = await early.answer;
        if (!answer.ok) throw answer.error;
        report = answer.value;
      } else report = await shadowPort(shadowInput);
      // What the attempt machine does with the answer: the ledger takes the shadow's corpus and the standing decides.
      settleEnded = startPhase("play", "settle");
      return report;
    },
  };

  const ran = await (async () => {
    try {
      return await runGeneration(input.standing, generation, ports, { ...(input.max_attempts === undefined ? {} : { max_attempts: input.max_attempts }), ...(input.last_committed === undefined ? {} : { last_committed: input.last_committed }) });
    } catch (error) {
      throw error instanceof GenerationAbort ? new NativeGenerationAborted(error, startEvents, input.root_ledger ?? input.standing.ledger, shadowSeen, rowsSeen) : error;
    }
  })();
  settleEnded();
  const filesEnded = startPhase("play", "files");
  // Every attempt that can commit has played (the canary return is never a committed attempt), so its result is there.
  const kept = state.get(ran.committed_attempt) as NonNullable<ReturnType<typeof state.get>>;
  const dir = attemptDir(ran.committed_attempt);
  mkdirSync(out, { recursive: true });
  for (const name of readdirSync(dir)) renameSync(join(dir, name), join(out, name));
  rmSync(join(out, "attempts"), { recursive: true, force: true });
  // The play-time rows sidecar has been read into the stream: it is scratch and does not stay in the generation's directory.
  rmSync(join(out, "features"), { recursive: true, force: true });
  // The played priors (whatever a host left, with or without a re-score) are scratch too: the committed directory is hashed whole.
  rmSync(join(out, "rescore-priors"), { recursive: true, force: true });

  const exposure = seen.report?.exposure;
  const nativeGames = kept.routed;
  const counts = {
    native_games: nativeGames,
    routed_games: plan.length - nativeGames,
    shadow_games: seen.report?.sample.length ?? 0,
    divergences: seen.report?.differences.length ?? 0,
    unadmitted_pair_games: exposure?.games_with_pairs ?? 0,
    unadmitted_pair_sum: exposure?.pairs ?? 0,
    shadow_unadmitted_games: exposure?.sampled_with_pairs ?? 0,
  };
  // The record the generation wrote carries no native counts; they are added here and the whole record is read back, so a bad one cannot leave.
  const run_record = readLeagueRunRecord({ ...kept.result.run_record, native: counts });
  const result: GenerationResult = { ...kept.result, episodes_dir: join(out, "episodes"), stream_path: join(out, "stream.jsonl"), run_record };
  writeGeneration(out, result);
  filesEnded();
  generationEnded();
  const entities = [...new Set(kept.natives.flatMap((g) => g.entities))].sort();
  return {
    standing: ran.standing,
    result,
    summary: {
      committed_attempt: ran.committed_attempt,
      attempts: ran.attempts,
      events: ran.standing.events.slice(startEvents) as BackendEvent[],
      history: kept.natives.length === 0 ? null : { generation, entities },
      tensor_audit: { mode: kept.audit.mode, checked: kept.audit.checked, mismatched: 0, ms: kept.audit.ms },
      audit_floor: kept.audit.floor,
      sheet_blocks: kept.sheets,
      native: counts,
      routing: routing.counts(),
      ledger_delta: ledgerDelta(input.root_ledger ?? input.standing.ledger, ran.standing.ledger),
      shadow: shadowSeen,
      probe_rows: rowsSeen,
      rescore: kept.rescore,
      ...(auditFailures.length === 0 ? {} : { audit_failures: auditFailures }),
      ...(unfeatured.size === 0 ? {} : { unfeatured: unfeaturedCounts(unfeatured) }),
      ...(rerouted.size === unfeatured.size ? {} : { rerouted: [...rerouted].filter((game) => !unfeatured.has(game)).sort((a, b) => a - b) }),
    },
  };
}

/** What an aborted generation hands back (the play script writes it as the summary with `aborted: true`; the driver appends its events). */
export interface NativeAbortSummary {
  aborted: true;
  message: string;
  committed_attempt: null;
  attempts: AttemptRecord[];
  /** The events the generation added to the standing's log before it stopped (revocations, a canary's mode change, taints), in order. */
  events: BackendEvent[];
  /** Dropping the failed attempt's files failed too: they may remain. */
  discard_failed: boolean;
  ledger_delta: LedgerDelta | null;
  shadow: NativeSummary["shadow"];
  probe_rows: ProbeRowsSeen[];
}

/** A generation that did not commit, with the standing it left: its events must outlive it (a canary halt especially). */
export class NativeGenerationAborted extends Error {
  override name = "NativeGenerationAborted";
  readonly summary: NativeAbortSummary;
  readonly standing: Standing;
  constructor(abort: GenerationAbort, startEvents: number, root: BackendAdmission, shadow: NativeSummary["shadow"], probe_rows: ProbeRowsSeen[] = []) {
    super(abort.message, { cause: abort });
    this.standing = abort.standing;
    this.summary = { aborted: true, message: abort.message, committed_attempt: null, attempts: [...abort.attempts], events: abort.standing.events.slice(startEvents) as BackendEvent[], discard_failed: abort.discard_failed, ledger_delta: ledgerDelta(root, abort.standing.ledger), shadow, probe_rows };
  }
}
