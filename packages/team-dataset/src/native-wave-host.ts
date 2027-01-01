// The wave host as a port, and the generation's native backend over it (ADR-032 sections 2, 3 and 7, #1538 L5a). The wave host plays the natively routed
// games of an attempt together (the Rust wave loop in one process, the policy's batched forward on the GPU); this module knows only what crosses that
// boundary, so a fake host and the real one are interchangeable. It is a `NativeBackend` (`native-host.ts`): `playNativeGeneration` hands its records to the
// existing L4 writers under the attempt machine, and the shadow check replays them on the pinned Showdown.
//
// Fail closed: a record the plan did not ask for, a second record for a game, a record that is not this attempt's, a stream that ends without its `done` line
// or short of a game, a host that dies or answers something unreadable, all end the attempt with a `WaveHostError`. A game the host did not finish never
// becomes a record, so never an Episode. The records are handed on as they come, in whatever order the games finish; the caller puts what it makes of them in plan order.
//
// Protocol limit: a record carries its attempt and ledger hash and is checked against them; a forfeit line carries only its `plan_index` (the
// `NativeForfeit` shape of the bridge has no attempt or ledger field). A forfeit is therefore tied to its attempt by the request alone: one `play` call is
// one request to one host stream, and `take` refuses a plan index the attempt did not ask for or sent twice. A host that served two attempts over one
// stream could not be told apart by forfeits, so the process host starts one child per `play` and the port is not to be multiplexed.
import { existsSync } from "node:fs";
import type { BattleBackend, BattleStepOutput, BattleTrace } from "@areneon/differential/battle";
import { compareBattles } from "@areneon/differential/battle";
import type { ForcedOutcome } from "@areneon/native-engine-bridge";
import { nativeBattleBackend, PLAY_JUDGE, playBackendGame, REFERENCE_LIMIT } from "@areneon/native-engine-bridge";
import { type Actor, declareReadsLegal, type Engine, type GamePlan, isHeld, loadEngine, type NativeForfeit, type NativeGameRecord, type NativeProbeCommand, type NativeSkip, type PokemonSet, recordBattleTrace, replayActor, SKIP_CAUSES, SKIP_REFUSED_CHOICE, type SkipCause, skipCap } from "@areneon/showdown-bridge";
import type { NativeBackend } from "./native-host.ts";
import type { ReadRecord, RecordReader } from "./held-record.ts";
import type { WaveCounters, WaveSample } from "./native-wave-counters.ts";
import { forcedListsOk, type RecordWithLists, type RefusedGame, refusedGameOk } from "./offered-lists.ts";
import { compareLists, OfferedListError, refusedChoice, RefusedGameError, RerouteError, type SeenGame } from "./refused-games.ts";
import { buildWaveRequest, SEAT_DAMAGE_AWARE, type WaveRequest, type WaveSampling } from "./native-wave-request.ts";
import type { ReplayPool } from "./native-wave-pool.ts";

export class WaveHostError extends Error {
  override name = "WaveHostError";
}

/** The cause of a game the host gave up because its feature rows could not be built. */
export const SKIP_FEATURE_ROWS = "feature_rows";

/** The host answered well and skipped more games than an attempt may: a defect to look at, not a host that failed. */
export class WaveSkipCapError extends WaveHostError {
  override name = "WaveSkipCapError";
}

export type { WaveRequest } from "./native-wave-request.ts";

/**
 * One line of a wave host's answer. A record's `steps` are optional: the Rust wave records none. A record without steps is shadow-checked from the native
 * replay of its choices (`natural`), the start output and each step's merged output, once the shadow samples the game; a record that carries steps keeps them.
 */
export type WaveEvent =
  | { kind: "record"; record: RecordWithLists; steps?: BattleStepOutput[] }
  /** A record that was read, checked and is held by the thread that will write it; only a host that was given a reader hands it over. */
  | { kind: "read"; record: ReadRecord }
  | { kind: "forfeit"; forfeit: NativeForfeit }
  /** `refused` is what is left of a `refused_choice` game, from a host that hands it over. */
  | { kind: "skipped"; skipped: { plan_index: number; cause: SkipCause; refused?: RefusedGame } }
  /** A game whose feature rows the host could not build (`detail` is the rule that failed): it is Showdown's to play. */
  | { kind: "skipped"; skipped: { plan_index: number; cause: typeof SKIP_FEATURE_ROWS; detail: string } }
  | ({ kind: "sample" } & WaveSample)
  /** `games` counts every game of the plan the host accounted for: its records, forfeits and skips. */
  | { kind: "done"; games: number; stats?: WaveHostStats; stages?: WaveStages; seat_reports?: WaveSeatReport[] };

/** One game's native damage-aware seat as the host reports it (integers and words; the nine counts, the probe routing and the shadow check). Operational. */
export interface WaveSeatReport {
  plan_index: number;
  seat: "p1" | "p2";
  counts: Record<string, number>;
  routing: { native: number; unadmitted: number; abstained: Record<string, number> };
  shadow: Record<string, number>;
}

/** Counters the host reports at its end (integers; names are the host's, lowercase words with underscores). Operational: they enter the summary only. */
export type WaveHostStats = Record<string, number>;
/** Time the host spent per stage, in nanoseconds (integers). */
export interface WaveStages {
  engine_ns: number;
  reducer_encoder_ns: number;
  policy_ns: number;
  sampler_ns: number;
}
export const STAGE_KEYS = ["engine_ns", "reducer_encoder_ns", "policy_ns", "sampler_ns"] as const;
const MAX_STATS = 64;

export interface WaveHost {
  /** Starts the host's start-up work early, so the first `play` finds it done or under way; optional, and `close` ends it if no `play` takes it. */
  warm?(): void;
  /** `read`: reads the record lines elsewhere. A host may leave it unused and hand over the records it read itself. */
  play(request: WaveRequest, read?: RecordReader): AsyncIterable<WaveEvent>;
  /** What the host runs on, as `inference-env.json` says it, also when it has played nothing; only a host that lives for the run knows it. */
  environment?(): unknown;
  /** Whether the host has shown before that it can play; only a host that lives for the run knows it. */
  started?(): boolean;
  close(): Promise<void>;
}

const isObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
const isText = (value: unknown): value is string => typeof value === "string";
const isSeat = (value: unknown): boolean => value === "p1" || value === "p2";
const isCount = (value: unknown): value is number => Number.isSafeInteger(value) && (value as number) >= 0;

const countMap = (value: unknown): boolean => isObject(value) && Object.values(value).every(isCount);
/** A game's `feature_state`, when the host sends one. */
const stateOk = (value: unknown): boolean => value === undefined || (isObject(value) && Object.keys(value).sort().join() === "rows,unpriced" && isCount(value.rows) && countMap(value.unpriced));

const recordShapeOk = (r: Record<string, unknown>): boolean =>
  stateOk(r.feature_state) && isCount(r.plan_index) && isCount(r.attempt) && isText(r.ledger_hash) && isText(r.seed) && isObject(r.team_indices) && isCount(r.team_indices.p1) && isCount(r.team_indices.p2) && Array.isArray(r.choices) && Array.isArray(r.decisions) && isObject(r.channels) && forcedListsOk(r.forced_lists);
const forfeitShapeOk = (f: Record<string, unknown>): boolean => stateOk(f.feature_state) && isCount(f.plan_index) && isSeat(f.loser) && isSeat(f.winner) && isText(f.cause) && isCount(f.request_seq) && isCount(f.turns);

const seatReportOk = (r: unknown): boolean =>
  isObject(r) && isCount(r.plan_index) && isSeat(r.seat) && countMap(r.counts) && countMap(r.shadow) && isObject(r.routing) && isCount(r.routing.native) && isCount(r.routing.unadmitted) && countMap(r.routing.abstained);

/** The host never got as far as playing (no such program, a missing module, another ABI, a failed check at its start): a wrong set-up, which stops the run. */
export class WaveStartError extends WaveHostError {
  override name = "WaveStartError";
}

/**
 * Whether an attempt ended because a host that had started crashed, hung or answered something invalid. Not so for too many skipped games, a rule of its own,
 * and for a host that never started.
 */
export const isHostFailure = (error: unknown): error is WaveHostError => error instanceof WaveHostError && !(error instanceof WaveSkipCapError) && !(error instanceof WaveStartError);

/**
 * A host's answer. A host has started when it said something, or wrote what it runs on: the hosts and the game workers write `inference-env.json` after the checks of
 * their start and before the first game. A host that lives for the run also knows it from what it played before.
 */
async function* answerOf(host: WaveHost, request: WaveRequest, read: RecordReader | undefined): AsyncGenerator<WaveEvent> {
  let spoke = false;
  const started = (): boolean => spoke || host.started?.() === true || existsSync(request.inference_env_path);
  try {
    for await (const event of host.play(request, read)) {
      spoke = true;
      yield event;
    }
  } catch (error) {
    if (!(error instanceof WaveHostError) || started()) throw error;
    throw new WaveStartError(`the native host did not start: ${error.message}`, { cause: error });
  }
  if (!started()) throw new WaveStartError("the native host did not start: it ended without a word");
}

/** The checked form of one line of a host's answer, or a `WaveHostError`. */
export function parseWaveEvent(value: unknown): WaveEvent {
  if (!isObject(value)) throw new WaveHostError("a wave host line is not an object");
  switch (value.kind) {
    case "record":
      if (!isObject(value.record) || (value.steps !== undefined && !Array.isArray(value.steps))) throw new WaveHostError("a wave host record line needs a record and, when it has them, its steps as a list");
      if (!recordShapeOk(value.record)) throw new WaveHostError("a wave host record is malformed");
      return value as unknown as WaveEvent;
    case "forfeit":
      if (!isObject(value.forfeit)) throw new WaveHostError("a wave host forfeit line needs a forfeit");
      if (!forfeitShapeOk(value.forfeit)) throw new WaveHostError("a wave host forfeit is malformed");
      return value as unknown as WaveEvent;
    case "skipped":
      if (isObject(value.skipped) && value.skipped.cause === SKIP_FEATURE_ROWS && Object.keys(value.skipped).sort().join() === "cause,detail,plan_index" && isCount(value.skipped.plan_index) && isText(value.skipped.detail)) return value as unknown as WaveEvent;
      if (isObject(value.skipped) && value.skipped.refused !== undefined) {
        const { refused, ...skipped } = value.skipped;
        if (skipped.cause !== SKIP_REFUSED_CHOICE || !refusedGameOk(refused)) throw new WaveHostError("a wave host skipped line's refused game belongs to a refused choice, with its choices, its turn and the list each refused choice was on");
        return { ...parseWaveEvent({ ...value, skipped }), skipped: value.skipped } as unknown as WaveEvent;
      }
      if (!isObject(value.skipped) || Object.keys(value.skipped).sort().join() !== "cause,plan_index" || !isCount(value.skipped.plan_index) || !(SKIP_CAUSES as readonly unknown[]).includes(value.skipped.cause)) throw new WaveHostError("a wave host skipped line needs a plan index and a known cause, and nothing else");
      return value as unknown as WaveEvent;
    case "sample":
      if (!isCount(value.dt_ms) || !isCount(value.live) || !isCount(value.slots) || typeof value.busy !== "boolean") throw new WaveHostError("a wave host sample line is malformed");
      return value as unknown as WaveEvent;
    case "done":
      if (!isCount(value.games)) throw new WaveHostError("a wave host done line needs a game count");
      for (const key of Object.keys(value)) if (!["kind", "games", "stats", "stages", "seat_reports"].includes(key)) throw new WaveHostError("a wave host done line has an unknown field");
      if (value.stats !== undefined) {
        const names = isObject(value.stats) ? Object.keys(value.stats) : [];
        if (!isObject(value.stats) || names.length > MAX_STATS || !names.every((name) => /^[a-z][a-z0-9_]*$/.test(name) && isCount((value.stats as Record<string, unknown>)[name]))) throw new WaveHostError("a wave host done line's stats are whole numbers under lowercase names");
      }
      if (value.stages !== undefined) {
        const stages = value.stages;
        if (!isObject(stages) || Object.keys(stages).length !== STAGE_KEYS.length || !STAGE_KEYS.every((key) => isCount(stages[key]))) throw new WaveHostError("a wave host done line's stages are the whole nanoseconds of engine, reducer_encoder, policy and sampler");
      }
      if (value.seat_reports !== undefined && !(Array.isArray(value.seat_reports) && value.seat_reports.every(seatReportOk))) throw new WaveHostError("a wave host done line's seat reports are each a plan index, a seat, and whole-number counts, routing and shadow");
      return value as unknown as WaveEvent;
    default:
      throw new WaveHostError("a wave host line has an unknown kind");
  }
}

export interface WaveBackendOptions {
  host: WaveHost;
  engine: Engine;
  format_id: string;
  teams: readonly (readonly PokemonSet[])[];
  /** The pool's team hashes, in pool order (the request names each team it carries by index and hash). */
  team_hashes: readonly string[];
  /** How the policy seats choose, from the run config. */
  sampling: WaveSampling;
  /** Where the host writes `inference-env.json`, inside the generation. */
  inference_env_path: string;
  max_turns: number;
  backend_commit: string;
  policy_id: string;
  threads: number;
  /**
   * The native engine in natural mode (the composition root builds it): the shadow's source of steps for a record that carries none. The wave's own engine
   * output is not what the shadow compares; the steps come from re-simulating the recorded choices here, checked by channel equality (ADR-032 erratum, proposed).
   */
  natural?: (format_id: string) => BattleBackend;
  /** The native engine in forced mode, for a game the shadow check found different (the composition root builds it). */
  forced: (format_id: string) => BattleBackend;
  /** A run with `sheet_regimes`: the open-sheet format's id. A plan entry of that format is played as an open entry, and `natural` and `forced` are asked for an engine of the entry's own format (a game of either format is replayed on its own format's export). */
  open_format?: string;
  /** The G-c and G-d counters this attempt feeds (the samples the host reports, the time the writers hold each record). */
  counters?: WaveCounters;
  /** The shadow's replays give the event loop a turn before each choice, so that work beside them (the re-score's worker, answered one query at a time) is not held up for a whole game. The replayed games are the same. */
  yields?: boolean;
  /** Threads that replay the shadow's games beside each other (`ahead`). Absent: this thread replays each when the shadow asks for it. The replays are the same. */
  replays?: Pick<ReplayPool, "warm" | "replay" | "close">;
  /**
   * Keeps the record of a game that may not go on as the native engine played it (`refused-games.ts`). It has ended when the record is on disk; one that
   * fails ends the attempt. Absent, a game with a wrong list ends the attempt, and a skipped game leaves no record.
   */
  keep?: (seen: SeenGame, entry: GamePlan, attempt: number) => Promise<unknown>;
  /** Test seam: a microsecond clock. */
  now_us?: () => number;
}

interface Kept {
  entry: GamePlan;
  record: () => NativeGameRecord;
  /** The carried steps, or those of the native replay once the shadow asked for the game. */
  steps?: BattleStepOutput[];
  trace?: BattleTrace;
  /** The replays a thread was asked for. */
  ahead?: Promise<Replayed>;
}

// The two replays the shadow check needs of a game, and the service that makes them in a thread (`native-wave-pool.ts`). The play process makes them itself or
// gives them to threads: it is the same code either way, and the comparison of the two stays with the play process.

/** One game to replay: plain data, so it can go to a thread. */
export interface ReplayTask {
  battle_id: string;
  format_id: string;
  seed: string;
  teams: { p1: PokemonSet[]; p2: PokemonSet[] };
  record: NativeGameRecord;
  max_turns: number;
  /** The record carried its steps: only Showdown replays it. */
  stepped: boolean;
}

export interface Replayed {
  trace: BattleTrace;
  /** The native replay's steps; absent for a record that carried its own. */
  steps?: BattleStepOutput[];
}

export type Closable = BattleBackend & { closeAndWait?(): Promise<void> };

/** A line's protocol token (up to its second bar, at most 16 characters): enough to name what differs, never a value of the line. */
const tokenOf = (line: string | undefined): string => (line === undefined ? "(none)" : line.slice(0, Math.min(16, line.indexOf("|", 1) < 0 ? 16 : line.indexOf("|", 1))));

/**
 * Where a replayed record first differs from the wave's own: the seat, the channel line or request-hash index, the two protocol tokens, the first differing character
 * of the line and the two lengths; null when the channels and the request hashes are equal. Integers and protocol tokens only, so the message states a rule, never a team or a seed.
 */
export function firstReplayDifference(record: Pick<NativeGameRecord, "channels" | "request_hashes">, replayed: Pick<NativeGameRecord, "channels" | "request_hashes">): string | null {
  for (const seat of ["p1", "p2"] as const) {
    const [a, b] = [record.channels[seat], replayed.channels[seat]];
    for (let i = 0; i < Math.max(a.length, b.length); i++) {
      if (a[i] === b[i]) continue;
      const [x, y] = [a[i] ?? "", b[i] ?? ""];
      let at = 0;
      while (at < x.length && at < y.length && x[at] === y[at]) at++;
      const differing = Array.from({ length: Math.max(a.length, b.length) }, (_, k) => k).filter((k) => a[k] !== b[k]).length;
      return `${seat} channel line ${i} of ${a.length} recorded and ${b.length} replayed lines: recorded ${tokenOf(a[i])}, replayed ${tokenOf(b[i])}, first difference at character ${at}, ${differing} lines differ`;
    }
    const [c, d] = [record.request_hashes?.[seat] ?? [], replayed.request_hashes?.[seat] ?? []];
    for (let i = 0; i < Math.max(c.length, d.length); i++) if (c[i] !== d[i]) return `${seat} request hash ${i} of ${c.length} recorded and ${d.length} replayed`;
  }
  return null;
}

type Wrap = (actor: Actor) => Actor;
const asIs: Wrap = (actor) => actor;
const actorsOf = (record: NativeGameRecord, wrap: Wrap): { p1: Actor; p2: Actor } => ({ p1: wrap(replayActor(record.choices as never, "p1")), p2: wrap(replayActor(record.choices as never, "p2")) });

/** Showdown's replay of the game from its plan entry with the recorded choices. */
export async function showdownReplay(engine: Engine, task: ReplayTask, wrap: Wrap = asIs): Promise<BattleTrace> {
  const { battle_id, format_id, seed, teams, record, max_turns } = task;
  return (await recordBattleTrace(engine, { battle_id, format_id, seed, teams, actors: actorsOf(record, wrap), max_turns, unjudged_runner: true })).trace as unknown as BattleTrace;
}

/** The steps of a game whose record carries none: its choices played again on the native engine, with the record's channels as the check. */
export async function nativeReplay(engine: Engine, backend: BattleBackend, task: ReplayTask, wrap: Wrap = asIs): Promise<BattleStepOutput[]> {
  const { battle_id, format_id, seed, teams, record, max_turns } = task;
  const played = await playBackendGame({
    engine,
    backend,
    battle_id,
    format_id,
    seed,
    teams,
    actors: actorsOf(record, wrap),
    plan_index: record.plan_index,
    team_indices: { p1: record.team_indices.p1, p2: record.team_indices.p2 },
    attempt: record.attempt,
    ledger_hash: record.ledger_hash,
    max_turns,
  }).catch((error: unknown) => {
    throw new WaveHostError(`the native replay of a wave record failed: ${error instanceof Error ? error.name : "error"}`);
  });
  const difference = played.record === null ? "the replay ended without a record" : firstReplayDifference(record, played.record);
  if (difference !== null) throw new WaveHostError(`the native replay of a wave record does not reproduce its channels and request hashes (game ${record.plan_index}, ${difference})`);
  return played.steps;
}

/** What a thread is started with. */
export interface ReplaySpec {
  /** The pinned engine the play process runs: a thread that loads another one refuses. */
  showdown_commit: string;
  backend_commit: string;
  /** The native engine's server command, by format. */
  commands: Readonly<Record<string, NativeProbeCommand>>;
}

/** A failure in a thread, as its error's name and message: the play process throws the same words. */
export interface ReplayFailure {
  name: string;
  message: string;
}
export type ReplayAnswer = { replayed: Replayed } | { failure: ReplayFailure };

export interface ReplayService {
  answer(task: ReplayTask): Promise<ReplayAnswer>;
  /** Ends the native engines it started and waits for them. */
  close(): Promise<void>;
}

/** `engine` and `open`: test seams, the pinned engine and the native engine of a format. */
export function createReplayService(spec: ReplaySpec, engine: Engine = loadEngine(process.env.SHOWDOWN_DIR || undefined), open?: (format_id: string) => Closable): ReplayService {
  if (engine.commit !== spec.showdown_commit) throw new Error("a replay thread loaded another Showdown than the play process");
  const backends = new Map<string, Closable>();
  const backendOf = (format_id: string): Closable => {
    let backend = backends.get(format_id);
    if (backend === undefined) {
      const command = spec.commands[format_id];
      if (open === undefined && command === undefined) throw new WaveHostError("a replay thread was given no native engine for a game's format");
      backend = open?.(format_id) ?? nativeBattleBackend(engine, { command: command as NativeProbeCommand, backend_commit: spec.backend_commit, mode: "natural", judge: PLAY_JUDGE });
      backends.set(format_id, backend);
    }
    return backend;
  };
  return {
    async answer(task) {
      try {
        const trace = await showdownReplay(engine, task);
        return { replayed: task.stepped ? { trace } : { trace, steps: await nativeReplay(engine, backendOf(task.format_id), task) } };
      } catch (error) {
        return { failure: error instanceof Error ? { name: error.name, message: error.message } : { name: "Error", message: String(error) } };
      }
    },
    async close() {
      const open_ones = [...backends.values()];
      backends.clear();
      await Promise.allSettled(open_ones.map((backend) => backend.closeAndWait?.()));
    },
  };
}

export function waveBackend(options: WaveBackendOptions): NativeBackend {
  const kept = new Map<string, Kept>();
  const forcedBackends = new Map<string, Closable>();
  const naturalBackends = new Map<string, Closable>();
  const formatOf = (entry: Pick<GamePlan, "format_id">): string => entry.format_id ?? options.format_id;
  const clock = options.now_us ?? ((): number => Math.round(performance.now() * 1000));
  const id = (entry: Pick<GamePlan, "game">): string => `game-${entry.game}`;
  const known = (name: string): Kept => {
    const game = kept.get(name);
    if (game === undefined) throw new WaveHostError("the shadow asked for a game this backend did not play");
    return game;
  };
  const teamsOf = (entry: GamePlan): { p1: PokemonSet[]; p2: PokemonSet[] } => ({ p1: options.teams[entry.teams.p1] as PokemonSet[], p2: options.teams[entry.teams.p2] as PokemonSet[] });
  const taskOf = (name: string, { entry, record, steps }: Kept): ReplayTask => ({ battle_id: name, format_id: formatOf(entry), seed: entry.seed, teams: teamsOf(entry), record: record(), max_turns: options.max_turns, stepped: steps !== undefined });
  const yielding = (actor: Actor): Actor => (options.yields === true ? declareReadsLegal(async (request) => (await new Promise<void>((resolve) => setImmediate(resolve)), actor(request)), false) : actor);
  const traceOf = async (name: string): Promise<BattleTrace> => {
    const game = known(name);
    return (game.trace ??= await showdownReplay(options.engine, taskOf(name, game), yielding));
  };
  /** The steps of a game the record did not carry: its choices played again on the native engine, with the record's channels as the check. */
  const resimulate = async (name: string, game: Kept): Promise<void> => {
    if (game.steps !== undefined) return;
    if (options.natural === undefined) throw new WaveHostError("a record without steps needs the native engine in natural mode to be shadow-checked");
    const format = formatOf(game.entry);
    if (!naturalBackends.has(format)) naturalBackends.set(format, options.natural(format) as Closable);
    game.steps = await nativeReplay(options.engine, naturalBackends.get(format) as Closable, taskOf(name, game), yielding);
  };
  const seatCounts = new Map<number, Record<string, number>>();
  return {
    backend_commit: options.backend_commit,
    sheet_hashes: true,
    id,
    seat_counts: (game) => seatCounts.get(game),
    async *play(entries, _tools, ctx) {
      seatCounts.clear();
      const wanted = new Map<number, GamePlan>();
      for (const entry of entries) {
        if (wanted.has(entry.game)) throw new WaveHostError("the plan names a game twice");
        wanted.set(entry.game, entry);
      }
      const ready = new Map<number, { record: NativeGameRecord | ReadRecord; steps?: BattleStepOutput[] } | { forfeit: NativeForfeit } | { skip: NativeSkip }>();
      const skipCauses: SkipCause[] = [];
      const rerouted = new Set<number>();
      const unfeatured = new Map<number, string>();
      let wrong: OfferedListError | undefined;
      const seen = new Set<number>();
      let handed = 0;
      let done = false;
      const take = (game: number, what: string): GamePlan => {
        const entry = wanted.get(game);
        if (entry === undefined) throw new WaveHostError(`the wave host sent a ${what} for a game the attempt did not ask for`);
        if (seen.has(game)) throw new WaveHostError(`the wave host sent a game twice (${what})`);
        seen.add(game);
        return entry;
      };
      const request: WaveRequest = buildWaveRequest({ engine: options.engine, teams: options.teams, team_hashes: options.team_hashes, plan: entries, ctx, policy_id: options.policy_id, threads: options.threads, sampling: options.sampling, inference_env_path: options.inference_env_path, max_turns: options.max_turns, ...(options.open_format === undefined ? {} : { open_format: options.open_format }) });
      options.counters?.expectSeats(request.entries.reduce((n, e) => n + (e.seats.p1 === SEAT_DAMAGE_AWARE ? 1 : 0) + (e.seats.p2 === SEAT_DAMAGE_AWARE ? 1 : 0), 0));
      for await (const raw of answerOf(options.host, request, ctx.read)) {
        const event = raw.kind === "read" ? raw : parseWaveEvent(raw);
        if (done) throw new WaveHostError("the wave host sent a line after its done line");
        if (event.kind === "sample") {
          options.counters?.sample(event);
        } else if (event.kind === "done") {
          if (event.games !== entries.length) throw new WaveHostError("the wave host's game count is not the plan's");
          options.counters?.host(event.stats, event.stages);
          options.counters?.seats(event.seat_reports);
          for (const report of event.seat_reports ?? []) seatCounts.set(report.plan_index, report.counts);
          done = true;
        } else if (event.kind === "forfeit") {
          take(event.forfeit.plan_index, "forfeit");
          ready.set(event.forfeit.plan_index, { forfeit: event.forfeit });
        } else if (event.kind === "skipped") {
          const entry = take(event.skipped.plan_index, "skip");
          if (event.skipped.cause === SKIP_REFUSED_CHOICE && options.keep !== undefined) {
            if (event.skipped.refused === undefined) throw new RefusedGameError("the wave host handed over nothing of a game whose choice was refused: there is nothing to keep");
            await options.keep(refusedChoice(entry.game, event.skipped.refused), entry, ctx.attempt);
          }
          // A skipped game's damage-aware seat has no report to wait for.
          const seats = (request.entries.find((e) => e.game === event.skipped.plan_index) as WaveRequest["entries"][number]).seats;
          options.counters?.skipSeats((seats.p1 === SEAT_DAMAGE_AWARE ? 1 : 0) + (seats.p2 === SEAT_DAMAGE_AWARE ? 1 : 0));
          // The attempt ends when the host has named every such game: its games are routed again without them.
          if (event.skipped.cause === SKIP_FEATURE_ROWS) {
            rerouted.add(event.skipped.plan_index);
            unfeatured.set(event.skipped.plan_index, event.skipped.detail);
            continue;
          }
          // The one place where the cap is held: a worker plays a share of the games and only names the ones it skips.
          skipCauses.push(event.skipped.cause);
          if (skipCauses.length > skipCap(ctx.skips_of ?? entries.length)) throw new WaveSkipCapError(`the wave host skipped more games than the attempt's cap allows: ${SKIP_CAUSES.map((cause) => `${skipCauses.filter((one) => one === cause).length} ${cause}`).join(", ")}`);
          ready.set(event.skipped.plan_index, { skip: { plan_index: event.skipped.plan_index, skipped: event.skipped.cause } });
        } else {
          const { record } = event;
          const entry = take(record.plan_index, "record");
          if (record.attempt !== ctx.attempt || record.ledger_hash !== ctx.ledger_hash) throw new WaveHostError("the wave host sent a record of another attempt or ledger");
          if (record.seed !== entry.seed || record.team_indices.p1 !== entry.teams.p1 || record.team_indices.p2 !== entry.teams.p2) throw new WaveHostError("the wave host sent a record that is not its plan entry's game");
          const found = event.kind === "read" ? event.record.lists : compareLists(event.record);
          if (found !== null) {
            if (event.kind === "read") event.record.drop();
            if (options.keep === undefined) throw new RefusedGameError("the native engine offered a wrong list, and there is no place to keep the game");
            await options.keep({ game: entry.game, ...found }, entry, ctx.attempt);
            // The attempt ends when the host has named every such game: one replay is enough for all of them.
            if (found.cause === "other_list") wrong ??= new OfferedListError(entry.game, found.at);
            else rerouted.add(entry.game);
            continue;
          }
          ready.set(record.plan_index, { record, ...(event.kind === "read" || event.steps === undefined ? {} : { steps: event.steps }) });
        }
        // Handed on as it comes, not in plan order: a long game would hold back the writing of every game after it.
        for (const [game, item] of ready) {
          ready.delete(game);
          handed++;
          const started = clock();
          if ("forfeit" in item) {
            yield item.forfeit;
            options.counters?.writer(clock() - started, 0);
          } else if ("skip" in item) {
            yield item.skip;
            options.counters?.writer(clock() - started, 0);
          } else {
            const { record } = item;
            kept.set(id({ game }), { entry: wanted.get(game) as GamePlan, record: isHeld(record) ? record.whole : () => record, ...(item.steps === undefined ? {} : { steps: item.steps }) });
            yield record;
            options.counters?.writer(clock() - started, isHeld(record) ? record.decided : record.decisions.length);
          }
        }
      }
      if (!done) throw new WaveHostError("the wave host's answer ended without its done line");
      if (wrong !== undefined) throw wrong;
      if (rerouted.size > 0) throw new RerouteError(rerouted, skipCauses.length, unfeatured);
      // The games are played: the threads load while the last ones are written.
      options.replays?.warm();
      if (handed !== entries.length) throw new WaveHostError("the wave host finished without all of the attempt's games");
    },
    has: (name) => kept.has(name),
    steps(name) {
      const { steps } = known(name);
      if (steps === undefined) throw new WaveHostError("the shadow asked for the steps of a game it did not replay");
      return steps;
    },
    // The shadow replays a sampled game before it reads its steps: this is where an unsampled game is not re-simulated and a sampled one is.
    async replay(name): Promise<BattleTrace | typeof REFERENCE_LIMIT> {
      const game = known(name);
      if (game.ahead !== undefined) {
        const { trace, steps } = await game.ahead;
        game.trace = trace;
        if (steps !== undefined) game.steps = steps;
        return trace;
      }
      const trace = await traceOf(name);
      await resimulate(name, known(name));
      return trace;
    },
    ahead(names) {
      for (const name of names) {
        const game = kept.get(name);
        if (game === undefined || options.replays === undefined) continue; // `replay` answers for it when it is asked
        game.ahead ??= options.replays.replay(taskOf(name, game));
        game.ahead.catch(() => undefined); // it is heard when the shadow asks for the game
      }
    },
    async forced(name): Promise<ForcedOutcome> {
      const trace = await traceOf(name);
      const format = formatOf(known(name).entry);
      if (!forcedBackends.has(format)) forcedBackends.set(format, options.forced(format) as Closable);
      const [result] = compareBattles(forcedBackends.get(format) as Closable, [trace]);
      return result?.difference === null ? "equal" : "differs";
    },
    forget: () => kept.clear(),
    async close() {
      try {
        await options.host.close();
      } finally {
        const open = [...forcedBackends.values(), ...naturalBackends.values()];
        forcedBackends.clear();
        naturalBackends.clear();
        await Promise.allSettled([...open.map((backend) => backend.closeAndWait?.()), options.replays?.close()]);
      }
    },
  };
}
