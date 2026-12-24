// One generation played with the native backend (ADR-031 section 3, ADR-032 section 7, N7 S7f): the attempt machine over the real
// generation code. Each attempt plays the whole generation (routed games on Showdown, the others on the native host) into its own partial
// directory; the shadow check, the tensor audit and the canary decide whether it commits. A committed attempt's files are moved into `out`
// and the generation's own files written beside them; a discarded attempt leaves nothing. The standing's events, the history and the audit
// are handed back for the driver's one event writer (`backend_events.py`, under the run lock); nothing here appends to a log.
import { createHash } from "node:crypto";
import { mkdirSync, readdirSync, renameSync, rmdirSync, rmSync } from "node:fs";
import { join } from "node:path";
import { admissionHash, type BackendAdmission, type BackendEvent } from "@areneon/differential";
import { type LedgerDelta, ledgerDelta } from "./native-ledger-delta.ts";
import type { FormTable, InteractionClasses } from "@areneon/differential/battle";
import {
  type AttemptPlay,
  type AttemptRecord,
  gameEntities,
  GenerationAbort,
  type GenerationPorts,
  routePlan,
  runGeneration,
  runShadow,
  type ShadowInput,
  type RouteCounts,
  type SheetRouteData,
  type ShadowReport,
  type Standing,
} from "@areneon/native-engine-bridge";
import {
  compareSidecarRows,
  type GenerationOptions,
  type GenerationResult,
  type NativeAttemptResult,
  NativeAuditError,
  type NativeWriterOptions,
  planGeneration,
  poolShape,
  readLeagueRunRecord,
  skipCap,
  writeGeneration,
} from "@areneon/showdown-bridge";
import { playGeneration } from "@areneon/showdown-bridge";
import { jcs, type Json, phasedAsync, type SheetBuild, startPhase } from "@areneon/showdown-bridge";
import { poolHash } from "./differential-battle.ts";
import { type AuditFloorSeen, auditToFloor, keepingDigests } from "./native-audit-floor.ts";
import type { NativeBackend } from "./native-host.ts";
import { RerouteError } from "./native-wave-host.ts";
import { type ProbeRowsSeen, rowsShadowSample } from "./native-rows-shadow.ts";
import { loadRescoreBound, type RescoreInput, rescoreAttempt, type RescoreSeen, type RescoreWorker } from "./native-rescore.ts";
import { priorsDir, readPriors } from "./native-rescore-priors.ts";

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
  options: Omit<GenerationOptions, "generation" | "episodes_dir" | "features_dir" | "stream_path" | "native" | "routed_policy_id"> & { generation: number };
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
  sheet?: SheetRouteData;
  entities?: (entry: { game: number; teams: { p1: number; p2: number } }) => string[];
  shadow?: GenerationPorts["shadow"];
  /** Called with what each attempt's probe-rows shadow saw, as it is seen (the runner's operational stats line sums them, also for an aborted generation). */
  on_probe_rows?: (seen: ProbeRowsSeen) => void;
  /**
   * The divergence tripwire (the wave path): scores a sample of the attempt's policy decisions again on the batch-1 worker `worker` makes, with the draws the
   * play used, and fails the attempt when an action differs. Absent: no re-score.
   */
  rescore?: { worker: () => RescoreWorker; /** Test seams: the reviewed bound (default the record under config/native) and where the played priors come from (default the host's sidecar of the attempt). */ bound_ppm?: number; played?: RescoreInput["played"] };
}

/** The summary's `sheet_blocks` of what an attempt's writers wrote: null when they wrote nothing or its seats read no opponent sheet. */
function sheetBlocksOf(written: NativeAttemptResult | undefined, floorMs: number): NativeSummary["sheet_blocks"] {
  if (written?.sheets === undefined) return null;
  const decisions = written.games.flatMap((game) => game.seats ?? []).reduce((sum, seat) => sum + (seat.sheet?.requests ?? 0), 0);
  return { decisions, recomputed: written.sheets.recomputed, ms: written.sheets.ms + Math.round(floorMs) };
}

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
   * compare it with the played one, and the wall-clock milliseconds building them took, without the comparison (with the ones the floor of a sampled audit built once more, which are not counted twice). Null for a run whose encoder reads none. Outside every hash.
   */
  sheet_blocks: { decisions: number; recomputed: number; ms: number } | null;
  native: NonNullable<GenerationResult["run_record"]["native"]>;
  /** Why the committed attempt's Showdown games were routed there (a diagnostic outside every hash and record): games by reason and detail. Null when a test seam routed. */
  routing: RouteCounts | null;
  /** The ledger in force after this generation, as a delta from the root (null when it is the root): a resume rebuilds the standing from it. */
  ledger_delta: LedgerDelta | null;
  /** What each attempt's probe-rows shadow saw (M-B PD): games sampled, rows compared, the differing rows. Empty without a candidate feature set. */
  probe_rows: ProbeRowsSeen[];
  /** The games the native host could not build feature rows for (Showdown played them), and how many by the rule that failed. Absent when there was none. Outside every hash. */
  rerouted?: { games: number[]; by_cause: Record<string, number> };
  /** What the committed attempt's batch-1 re-score saw (decisions, sampled, differing, tolerated, mismatches, ms); null when it ran none. Outside every hash. */
  rescore: RescoreSeen | null;
  /** What each attempt's shadow check saw (counts and the first difference of each differing game): a diagnostic, outside every hash. */
  shadow: { attempt: number; battles: number; steps: number; reference_limit: number; count_mismatches: number; differences: { battle_id: string; kind: string; seat: string | null; step: number; where: string }[] }[];
}

/** The two formats a run with `sheet_regimes` plays, whose Episodes name the regime their sheet blocks are recomputed under (nothing for any other run). */
const sheetFormats = (config: NativeGenerationInput["options"]["config"]): { formats?: string[] } => (config.sheet_regimes === undefined ? {} : { formats: [config.format_id, config.sheet_regimes.open_format] });
/** The play truncation threshold of the run config (ppm), when it has one: the wave host's `truncation_min_ppm`. */
const truncationOf = (config: NativeGenerationInput["options"]["config"]): number | undefined => (config.generation.play as { truncation?: { min_ppm: number } } | undefined)?.truncation?.min_ppm;

const sha = (value: unknown): string => createHash("sha256").update(jcs(value as Json)).digest("hex");

/** The rerouted games in order, and their number by cause (the causes sorted). */
const reroutedCounts = (games: ReadonlyMap<number, string>): NonNullable<NativeSummary["rerouted"]> => ({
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
  const plan = planGeneration(config, generation, poolShape(pool));
  const attemptDir = (attempt: number): string => join(out, "attempts", String(attempt));
  const state = new Map<number, { result: GenerationResult; natives: { id: string; entities: string[] }[]; routed: number; audit: { checked: number; ms: number; floor: AuditFloorSeen | null }; rescore: RescoreSeen | null; sheets: NativeSummary["sheet_blocks"] }>();
  const seen: { report: ShadowReport | null } = { report: null };
  const shadowSeen: NativeSummary["shadow"] = [];
  const rowsSeen: ProbeRowsSeen[] = [];
  const noted = (report: ShadowReport | null): ShadowReport | null => {
    if (report !== null) shadowSeen.push({ attempt: report.attempt, battles: report.battles, steps: report.steps, reference_limit: report.reference_limit.length, count_mismatches: report.tally.count_mismatches, differences: report.differences.map((d) => ({ battle_id: d.battle_id, kind: d.kind, seat: (d as { seat?: string | null }).seat ?? null, step: d.step, where: String((d as { where?: unknown }).where ?? "") })) });
    return report;
  };
  const startEvents = input.standing.events.length;
  // Games whose feature rows the native host could not build: an attempt plays them on Showdown from then on.
  const rerouted = new Map<number, string>();

  const entitiesOf = input.entities ?? ((entry) => gameEntities(pool.teams[entry.teams.p1] as never, pool.teams[entry.teams.p2] as never, input.forms));
  const sideId = (entry: (typeof plan)[number], seat: "p1" | "p2"): string => (entry.opponent !== "self" && entry.policy_seat !== seat ? entry.opponent.policy_id : options.policy_id);
  // The default router's counts of its latest call: the committed attempt's routing is the latest (a rerun routes again from the revised standing).
  let routing: RouteCounts | null = null;
  const route =
    input.route ??
    ((entries, standing) => {
      const { routes, counts } = routePlan({ games: entries.map((e) => ({ game: e.game, teams: (e as (typeof plan)[number]).teams, actors: { p1: sideId(e as (typeof plan)[number], "p1"), p2: sideId(e as (typeof plan)[number], "p2") } })), standing, teams: pool.teams, forms: input.forms, pool_hash: poolHash(pool), ...(input.native_actors === undefined ? {} : { native_actors: input.native_actors }), ...(input.sheet === undefined ? {} : { sheet: input.sheet }), opponent_sheet: input.options.config.model.encoder.options?.opponent_sheet !== undefined });
      routing = counts;
      return new Set(routes.filter((r) => r.route === "native").map((r) => r.game));
    });

  /** The probe-rows shadow of an attempt, in this process: the sampled native games' Episodes against the pinned probe's rows. */
  const rowsShadow = async (attempt: number, dir: string, playedIds: readonly string[], written: NativeAttemptResult): Promise<ProbeRowsSeen> => {
    const idOfGame = new Map(plan.map((e) => [e.game, backend.id(e)]));
    const own = (id: string): boolean => id === options.policy_id || id === input.routed_policy_id;
    const decisions = new Map(written.games.map((g) => [idOfGame.get(g.plan_index) as string, (g.seats ?? []).filter((seat) => g.stored.some((ref) => ref.hash === seat.hash && own(ref.behaviour_policy_id))).reduce((n, seat) => n + seat.decisions.length, 0)]));
    const sampled = new Set(rowsShadowSample(playedIds, (id) => decisions.get(id) ?? 0));
    const episodes = written.games.filter((g) => sampled.has(idOfGame.get(g.plan_index) as string)).flatMap((g) => g.stored.filter((ref) => own(ref.behaviour_policy_id)).map(({ hash }) => ({ hash, path: join(dir, "episodes", `${hash}.json`) })));
    const compared = await compareSidecarRows({ engine: options.engine, configs: options.features as NonNullable<typeof options.features>, known_synthetic: pool.known_synthetic }, episodes, join(dir, "features"));
    const seen: ProbeRowsSeen = { attempt, games: sampled.size, ...compared };
    rowsSeen.push(seen);
    input.on_probe_rows?.(seen);
    return seen;
  };
  const attemptPlay = (games: AttemptPlay["games"]): AttemptPlay => ({ plan_hash: sha(plan), games, classes: input.classes, replay: (id) => backend.replay(id), recorded: (id) => backend.steps(id), backend_commit: backend.backend_commit });
  const ports: GenerationPorts = {
    now: input.now,
    async play({ attempt, standing }): Promise<AttemptPlay> {
      const dir = attemptDir(attempt);
      mkdirSync(join(dir, "episodes"), { recursive: true });
      const ledger_hash = admissionHash(standing.ledger);
      const routed = new Set([...route(plan, standing)].filter((game) => !rerouted.has(game)));
      const natives = plan.filter((e) => routed.has(e.game)).map((e) => ({ id: backend.id(e), entities: entitiesOf(e) }));
      let digestMs = 0;
      let checked = 0;
      const kept: { written?: NativeAttemptResult } = {};
      // Each Episode's persisted bytes are verified once, by its writer, which leaves its training examples here: the training pass and the re-score read these, not the Episode again. Scratch: removed below, whatever happens.
      const spool = join(dir, "spool");
      // Nothing an earlier run of this attempt left (a killed one) is read: the spool is made by this attempt's writers or not at all.
      rmSync(spool, { recursive: true, force: true });
      const digest = audit.digest;
      const timedDigest = async (...asked: Parameters<NonNullable<typeof digest>>): Promise<string> => {
        const t0 = performance.now();
        try {
          return await (digest as NonNullable<typeof digest>)(...asked);
        } finally {
          digestMs += performance.now() - t0;
        }
      };
      let floor: AuditFloorSeen | null = null;
      let floorSheetMs = 0;
      const recorded: Parameters<typeof keepingDigests>[1] = new Map();
      const native = {
        spool,
        route: () => routed,
        writers: input.writers,
        ...(input.sheet_build === undefined ? {} : { sheet_build: input.sheet_build }),
        sheet_hashes: backend.sheet_hashes === true,
        ...(backend.seat_counts === undefined ? {} : { seat_counts: (game: number) => backend.seat_counts?.(game) }),
        play: (entries: Parameters<NativeBackend["play"]>[0], tools: Parameters<NativeBackend["play"]>[1]) => {
          const played = backend.play(entries, tools, { generation, attempt, ledger_hash });
          return audit.mode === "sampled" ? keepingDigests(played, recorded) : played;
        },
        ...(audit.mode === "off" || digest === undefined
          ? {}
          : {
              audit: {
                digest: timedDigest,
                ...(audit.seat === undefined ? {} : { seat: audit.seat }),
                ...(audit.mode === "sampled" ? { game: (index: number) => index % (audit.stride as number) === 0 } : {}),
              },
            }),
        on_written: (result: NativeAttemptResult) => {
          kept.written = result;
          checked = result.audit.checked;
        },
      };
      // The attempt's played priors are the ones this play leaves: a directory an earlier run of the attempt left is not read.
      rmSync(priorsDir(out, attempt), { recursive: true, force: true });
      let result: GenerationResult;
      try {
        result = await playGeneration({ ...options, routed_policy_id: input.routed_policy_id, episodes_dir: join(dir, "episodes"), ...(options.features === undefined && options.sheet === undefined ? {} : { features_dir: join(dir, "features") }), stream_path: join(dir, "stream.jsonl"), native });
        if (audit.mode === "sampled" && kept.written !== undefined) {
          const floorEnded = startPhase("play", "audit_floor");
          const seen = await auditToFloor({ written: kept.written, recorded, stride: audit.stride as number, seat: audit.seat ?? (() => true), digest: timedDigest, episodes_dir: join(dir, "episodes"), known_synthetic: pool.known_synthetic, ...(options.sheet === undefined ? {} : { sheet: { setup: options.sheet, ...sheetFormats(options.config) } }), ...(audit.floor === undefined ? {} : { floor: audit.floor }) });
          floorEnded();
          checked = seen.checked;
          floorSheetMs = seen.sheet_ms;
          floor = { eligible: seen.eligible, required: seen.required, sampled: seen.sampled };
        }
      } catch (error) {
        // A tensor the writers recompute differently from the one the loop recorded stops native play at once (a privacy canary class).
        rmSync(spool, { recursive: true, force: true });
        if (error instanceof NativeAuditError) return { ...attemptPlay([]), canary_failed: true };
        // The same attempt again without the games it could not feature: play is a function of the plan, so no other game changes. More
        // of them than an attempt may skip is a defect, not a rare game.
        if (error instanceof RerouteError && rerouted.size + error.games.size <= skipCap(plan.length)) {
          for (const [game, why] of error.games) rerouted.set(game, why);
          backend.forget();
          rmSync(dir, { recursive: true, force: true });
          return ports.play({ generation, attempt, standing });
        }
        throw error;
      }
      try {
        // A forfeited game has no Episode and nothing to compare: the shadow checks the games that were played to an end.
        const shadowed = natives.filter((g) => backend.has(g.id));
        // A full audit that compared nothing although native games were played (no seat accepted, no decision recorded) proves nothing: fail closed, the attempt's files go.
        if (audit.mode === "full" && kept.written !== undefined && shadowed.length > 0 && checked === 0) {
          rmSync(dir, { recursive: true, force: true });
          throw new NativeAuditEmptyError();
        }
        if (options.features !== undefined && kept.written !== undefined) {
          const seen = await rowsShadow(attempt, dir, shadowed.map((g) => g.id), kept.written);
          // The rows a native seat played with are not the pinned probe's: nothing of this attempt may reach a stream, as for a failed tensor audit.
          if (seen.differences.length > 0) return { ...attemptPlay([]), canary_failed: true, rows_differ: true };
        }
        // The tripwire: a sample of the policy decisions scored again at batch 1. A different action (or a sample that cannot be scored) voids the attempt, its files with it.
        let rescored: RescoreSeen | null = null;
        const truncation = truncationOf(config);
        if (input.rescore !== undefined && kept.written !== undefined) {
          try {
            const rescoreEnded = startPhase("play", "rescore");
            rescored = await rescoreAttempt({ attempt, bound_ppm: input.rescore.bound_ppm ?? loadRescoreBound().bound_ppm, played: input.rescore.played ?? (() => readPriors(priorsDir(out, attempt))), dir, engine: options.engine, pool, policy_id: options.policy_id, ...(config.generation.play?.temperature_ppm === undefined ? {} : { temperature_ppm: config.generation.play.temperature_ppm }), ...(truncation === undefined ? {} : { truncation_min_ppm: truncation }), ...(options.features === undefined ? {} : { features: options.features }), ...(options.sheet === undefined ? {} : { sheet: { setup: options.sheet, ...(config.sheet_regimes === undefined ? {} : { formats: [config.format_id, config.sheet_regimes.open_format] }) } }), written: kept.written, seeds: new Map(plan.map((e) => [e.game, e.seed])), spool, worker: input.rescore.worker });
            rescoreEnded();
          } catch (error) {
            rmSync(dir, { recursive: true, force: true });
            throw error;
          } finally {
            // The played priors are scratch beside the attempt, read once: they never stay in a directory that is hashed into the generation.
            rmSync(priorsDir(out, attempt), { recursive: true, force: true });
          }
        }
        state.set(attempt, { result, natives: shadowed, routed: natives.length, audit: { checked, ms: Math.round(digestMs), floor }, rescore: rescored, sheets: sheetBlocksOf(kept.written, floorSheetMs) });
        return attemptPlay(shadowed);
      } finally {
        rmSync(spool, { recursive: true, force: true });
      }
    },
    forced: (game) => backend.forced(game),
    async discard(_generation, attempt) {
      state.delete(attempt);
      backend.forget();
      rmSync(attemptDir(attempt), { recursive: true, force: true });
      rmSync(join(out, "rescore-priors"), { recursive: true, force: true });
      dropAttemptsDir(out);
    },
    shadow: input.shadow ?? (async (shadowInput: ShadowInput) => (seen.report = noted(await phasedAsync("play", "shadow", () => runShadow(shadowInput))))),
  };
  if (input.shadow !== undefined) {
    const inner = input.shadow;
    ports.shadow = async (shadowInput) => (seen.report = noted(await inner(shadowInput)));
  }

  const generationEnded = startPhase("play", "native_generation");
  const ran = await (async () => {
    try {
      return await runGeneration(input.standing, generation, ports, { ...(input.max_attempts === undefined ? {} : { max_attempts: input.max_attempts }), ...(input.last_committed === undefined ? {} : { last_committed: input.last_committed }) });
    } catch (error) {
      throw error instanceof GenerationAbort ? new NativeGenerationAborted(error, startEvents, input.root_ledger ?? input.standing.ledger, shadowSeen, rowsSeen) : error;
    }
  })();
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
      tensor_audit: { mode: audit.mode, checked: kept.audit.checked, mismatched: 0, ms: kept.audit.ms },
      audit_floor: kept.audit.floor,
      sheet_blocks: kept.sheets,
      native: counts,
      routing,
      ledger_delta: ledgerDelta(input.root_ledger ?? input.standing.ledger, ran.standing.ledger),
      shadow: shadowSeen,
      probe_rows: rowsSeen,
      rescore: kept.rescore,
      ...(rerouted.size === 0 ? {} : { rerouted: reroutedCounts(rerouted) }),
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
