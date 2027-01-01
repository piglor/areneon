// `scripts/play-generation.ts`: one generation of A1 play for the Python driver
// (ml/areneon_ml/loop). It takes everything on the command line, starts the
// Python policy worker (CPU torch, stdio only) with the frozen pair, plays the
// generation, writes its files and prints one canonical JSON line, the
// generation's `generation.json`. Exit 0 ok, 1 a generation that failed, 2 a
// usage or configuration error. Nothing is retried.

import { closeSync, fsyncSync, mkdirSync, mkdtempSync, openSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { engineDataHash, readEngineDataAny } from "./engine-data.ts";
import { loadEngine } from "./engine.ts";
import type { Engine } from "./engine.ts";
import { type SeamStats, sumSeamStats } from "./probe-batch.ts";
import type { FeatureConfigs } from "./candidate-features.ts";
import { featureSetup, GenerationError, type GenerationOptions, labelSetup, type SearchSetupFactory, sheetSetup, type PoolRequest, playEntries, playGeneration, type Shard, type TrainingPool, trainingTeamPool, writeGeneration } from "./league-generation.ts";
import { type Json, jcs } from "./canonical-json.ts";
import { resolveFormat } from "./formats.ts";
import type { BeliefWorldsFactory } from "./damage-aware-worlds.ts";
import { type BeliefFeaturesFactory, type SheetSetup, SheetTotals } from "./belief-features.ts";
import { DivergenceRun, inferenceFlagsProblem } from "./inference-divergence.ts";
import { labelCounts } from "./search-labeller.ts";
import { type EvaluationClient, type PolicyClient, PolicyWorkerClient } from "./policy-worker.ts";
import { PastPoolError, readPastPool } from "./past-pool.ts";
import { leaveFigures, printProfile, startProfile, stopProfile, timed } from "./profile.ts";
import { exitWhenParentDies, vouchTo } from "./parent-link.ts";
import { obtainPool } from "./pool-share.ts";
import { type MemberFlag, parseMemberFlag, runCalibrationCli, runPopulationCli } from "./population-cli.ts";
import { concurrentStarts } from "./start-slots.ts";
import { largest, ownPeakRss } from "./process-usage.ts";
import { combineUsage, featuresDirOf, optionalFlag, ownShard, parallelCount, POOL_FILE, readShardFile, type ResourceUsage, SHARD_FILE, type ShardProcess, startShard, USAGE_FILE, usageOf, writeShardFile } from "./shard-process.ts";
import { readTrainingRunConfig, runConfigHash, type TrainingRunConfig } from "./training-run-config.ts";
import { type ReloadRequest, runSession, type SessionRound } from "./generation-session.ts";
import { phased, phasedAsync, startPhase, startWhole } from "./phase-log.ts";
import { SheetClock } from "./sheet-clock.ts";
import { servedWeights, writeServedWeights } from "./served-weights.ts";

// The further-game-process helpers live in `shard-process.ts` (the population generation uses them too); re-exported for the existing importers.
export { combineUsage, featuresDirOf, optionalFlag, readShardFile, type ResourceUsage, type ShardProcess, startShard, writeShardFile };

export class UsageError extends Error {
  override name = "UsageError";
}

/** Thrown for `--service-lifetime run` where this process has no run-lifetime host to give. */
export class ServiceLifetimeError extends UsageError {
  override name = "ServiceLifetimeError";
}

/** Where a run's teams come from: the CLI asks for the pool once the config and the engine are read. */
/** What a native generation runner is handed: the run's single process, its worker client and pool, and the driver's standing (JSON). */
/** The most policy workers a native generation spreads its routed Showdown games over. */
export const MAX_NATIVE_POLICY_WORKERS = 6;

export interface NativeGenerationContext {
  engine: Engine;
  config: TrainingRunConfig;
  generation: number;
  policy_id: string;
  routed_policy_id: string;
  client: PolicyWorkerClient;
  /** The further policy workers (`--policy-workers` beyond the first) the routed Showdown games are spread over with `client`. */
  peers?: readonly PolicyWorkerClient[];
  pool: TrainingPool;
  out: string;
  state: unknown;
  /** The candidate features the run's pair reads (its seats attach rows to their queries); absent when the config names none. */
  features?: FeatureConfigs;
  /** The opponent sheet the run's pair reads (`sheetSetup`), with the generation's own counter of its blocks; absent when the config names none. */
  sheet?: SheetSetup;
  on_sheet_counts?: NonNullable<GenerationOptions["on_sheet_counts"]>;
  sheet_clock?: SheetClock;
  /** The native probe router's opt-in (`--native-probe-ledger`, `--native-probe-admission-hash`): the probe admission ledger file and the hash it must have. Operational: no hashed record carries it. */
  native_probe?: { ledger: string; admission_hash?: string };
  /** `--native-wave` (ADR-032 section 7): the natively routed games are played by the batched wave loop; `routed` is `--native-routed`, the routed Showdown processes budgeted beside it. Operational. */
  native_wave?: { routed?: number; threads?: number; unit_threads?: number; workers?: number; units?: number };
  /** The checkpoints this generation is played with: a host started for the generation serves this pair and no other. */
  pair: ServedPair;
  /** What the runner started before the pool was read (see `NativeGenerationRunner.start`); the runner ends it with the generation. */
  early?: NativeEarlyStart;
  /** The batch seam's operational flag and its statistics hook (see `seamArgs`). */
  seam?: { on_seam_stats?: (stats: SeamStats) => void };
  /** Makes the batch-1 CPU worker of the run's own checkpoints (never batching): required on the wave path, which scores a sample of its decisions on it every generation. */
  batch1?: () => PolicyClient & EvaluationClient & { start(): Promise<void>; close(): Promise<void> };
  /** With `--next-round-early`: called when the last game of the generation is written. Its checks go on, and the next generation may start. */
  on_games_written?: () => void;
}
/** A generation's checkpoints, by id, and the run directory whose store holds them. */
export interface ServedPair {
  run_dir: string;
  preview: string;
  battle: string;
}
/** Work a native runner started before the pool was read: `handle` is the runner's own, handed back in the context; `cancel` ends it and may be called more than once. */
export interface NativeEarlyStart {
  handle: unknown;
  cancel(): Promise<void>;
}
/**
 * Plays the generation natively (the composition root supplies it: the bridge does not import the native engine bridge) and writes it into `out`.
 * `start` is called with the wave settings and the generation's checkpoints before the team pool is read, so the runner's own start-up (the inference service) runs beside that read.
 */
export type NativeGenerationRunner = ((context: NativeGenerationContext) => Promise<{ training_set_hash: string; examples: number; summary: unknown }>) & {
  start?: (wave: NonNullable<NativeGenerationContext["native_wave"]>, pair: ServedPair) => NativeEarlyStart | undefined;
  /** The host that lives for a whole `--session` (`--service-lifetime run`): made once, from the run's wave settings and run directory. */
  run_host?: (wave: NonNullable<NativeGenerationContext["native_wave"]>, run: NativeRunSetup) => NativeRunHost;
};
/** What a run-lifetime host is made from. */
export interface NativeRunSetup {
  run_dir: string;
  /** With `--next-round-early`: two generations use the host in turns, so a wave is played only on its own generation's pair. */
  next_round_early?: boolean;
  /** For `--native-units`: the interpreter of the policy workers, and the command that starts this run's play process again as a unit, with its inference service or (for Showdown) without. */
  worker_python?: string;
  unit_command?: (kind: "native" | "showdown", unit_threads: number) => string[];
}
/** A native host that outlives a generation: `begin` reloads it to the generation's pair between generations and returns the digests it serves and the handle the runner plays on. */
export interface NativeRunHost {
  warm?(first: { preview: string; battle: string }): void;
  begin(next: { generation: number; preview: string; battle: string }): Promise<{ handle: unknown; /** Absent for a host that loads no weights itself. */ served?: { preview: string; battle: string } }>;
  /** Throws what ended the host since its last reload. A host without it is not reloaded ahead of a generation: nobody would know that it had ended before the first game. */
  check?(): void;
  close(): Promise<void>;
}

export type PoolSource = (engine: Engine, config: PoolRequest) => TrainingPool;

/**
 * The pool of this package's own script: the interim fixture pool. A config
 * that names a team dataset is refused here, never played on the interim pool:
 * the dataset reader lives in `@areneon/team-dataset`, which depends on this
 * package, so its script supplies the pool through `runGenerationCli`'s port.
 */
export const interimPoolSource: PoolSource = (engine, config) => {
  if (config.team_dataset !== undefined) {
    throw new UsageError("this config names a team dataset: run packages/team-dataset/scripts/play-generation.ts");
  }
  return trainingTeamPool(engine, config.generation.excluded_abilities);
};

const FLAGS = {
  config: { type: "string" },
  generation: { type: "string" },
  "policy-id": { type: "string" },
  preview: { type: "string" },
  battle: { type: "string" },
  "run-dir": { type: "string" },
  "engine-data": { type: "string" },
  "encoder-version": { type: "string" },
  "worker-python": { type: "string" },
  out: { type: "string" },
  // Operational, not part of the run config: how many worker processes serve the games (default 1).
  "policy-workers": { type: "string" },
  // Operational too: game processes, this one included, each with its own workers (default 1).
  "game-processes": { type: "string" },
  // Operational: worker start-ups in flight across all game processes of a population run (default 2; #1355).
  "max-concurrent-starts": { type: "string" },
  // Internal: the directory of the start-up slots the game processes share (#1355).
  "start-slots-dir": { type: "string" },
  // Internal: set on the game processes this one starts (`INDEX/COUNT`); such a process plays its slice and writes `shard.jsonl`.
  shard: { type: "string" },
  // Internal: the directory the Episodes of the generation are written to as their games finish (the process that started this one gives it to the game processes; by default `<out>/episodes`).
  "episodes-dir": { type: "string" },
  // Internal: the scratch directory the game processes leave the recomputed candidate feature rows of their Episodes in (#1185; only with game processes and a candidate feature set).
  "features-dir": { type: "string" },
  // Internal: the scratch directory the game processes leave their search label files in (only with `generation.search_labels`, from its start generation).
  "labels-dir": { type: "string" },
  // Internal: the file the process that started this one leaves the team pool in once it has loaded it (#1192); a game process reads it instead of loading the pool itself.
  "pool-file": { type: "string" },
  // Operational: time the phases of this generation (ADR-028 section 1, #1191) and print the figures as one more output line; no file the manifest hashes changes.
  profile: { type: "boolean" },
  // Internal: the directory the game processes and policy workers leave their profile figures in (made by the process that starts the others when --profile is given).
  "profile-dir": { type: "string" },
  // Operational (ADR-030 step 1, #1455): advance the games of a wave in lockstep, answering their feature builds through one batched mechanics call and issuing their policy queries together. Every file the generation writes is the same with it and without it; a line `batch seam: {...}` of batch-size counts goes to stderr.
  "batch-seam": { type: "boolean" },
  // Operational (ADR-030 step 4, #1458), only for a run whose generation.inference says device: cuda: the Python of the unshipped
  // ml/gpu-env environment the play workers run on (CUDA torch); never the batch-1 control worker, which stays on --worker-python.
  "inference-worker-python": { type: "string" },
  // Operational rollback of a GPU-inference run: its play workers start on their CPU path (the stated setting and the policy id are unchanged; counted in run metrics).
  "inference-cpu": { type: "boolean" },
  // Operational: where each play worker of a GPU-inference run leaves its device counts when its session ends (the driver's scratch directory).
  "inference-stats-dir": { type: "string" },
  // A session: one process plays many generations, reading each generation's request as a JSON line on stdin (`generation-session.ts`).
  // The flags that name one generation (--generation, --preview, --battle, --policy-id, --out and the native ones) come in the request instead.
  session: { type: "boolean" },
  // Only with --session: how long the inference service lives. `run` (the default for a native wave session with workers, when the runner has a run-lifetime host) keeps one service and its workers for the whole run and reloads it between generations; `play` starts them for each generation.
  "service-lifetime": { type: "string" },
  // Operational, only for a --session whose inference service lives for the run: a generation that is asked for while another one plays starts when the last game of that one is written, beside its checks, and not after its end.
  "next-round-early": { type: "boolean" },
  // A population run (ADR-021): one `m<k>,PREVIEW,BATTLE,POLICY_ID` per member, in place of --preview, --battle and --policy-id.
  member: { type: "string", multiple: true },
  // A population run with a past-pool share (ADR-021 section 3, slice 10): the committed `past-pool.json` of the generation before.
  "past-pool": { type: "string" },
  // A population run's generation 0 (ADR-021 section 4): play the anchor calibration, no member and no worker.
  calibrate: { type: "boolean" },
  // A native generation (ADR-032 section 7, N7 S7f), played by the native backend through the attempt machine: the driver's JSON of the
  // standing (ledger, routing, event log, committed history), where the summary of what the generation did is written, and the policy id
  // the games routed to Showdown are labelled with. All three or none; one game process.
  "native-state": { type: "string" },
  "native-summary": { type: "string" },
  "routed-policy-id": { type: "string" },
  // Operational (M-B PC, #1539), only with --native-state and a candidate feature set: the committed probe admission ledger whose admitted
  // queries the native probe answers (the rest, and every abstention, the pinned probe), and the admission hash it must have (fail closed).
  "native-probe-ledger": { type: "string" },
  "native-probe-admission-hash": { type: "string" },
  // Operational (ADR-032 section 7, L5a), only with --native-state: play the native games with the wave host, and the routed Showdown processes (0 to 8) budgeted beside it.
  "native-wave": { type: "boolean" },
  "native-routed": { type: "string" },
  // Operational, only with --native-wave: the Rust pool's threads, replacing the budget's share. No hashed record or identity carries it.
  "native-threads": { type: "string" },
  // Operational, only with --native-wave: the processor threads this play process may count on (default 24), which the budget splits. Several of them on one machine each get their own part.
  "native-unit-threads": { type: "string" },
  // Operational, only with --native-wave: play the wave with the per-GPU inference service and this many Rust game workers (ADR-034) instead of one Python host process. The records, Episodes and hashes are the same while R-inv holds (tested: argmax, row-invariant batches); no hashed record or identity carries it.
  "native-workers": { type: "string" },
  // Operational, only for a --session with --native-workers: play each native generation in this many shares, each by a further play process with its own inference service, device and workers. 1 (the default) plays it in this process.
  "native-units": { type: "string" },
} as const;

const OPTIONAL: readonly (keyof typeof FLAGS)[] = ["session", "service-lifetime", "next-round-early", "native-state", "native-wave", "native-routed", "native-threads", "native-unit-threads", "native-workers", "native-units", "native-probe-ledger", "native-probe-admission-hash", "native-summary", "routed-policy-id", "policy-workers", "game-processes", "max-concurrent-starts", "start-slots-dir", "shard", "episodes-dir", "features-dir", "labels-dir", "pool-file", "profile", "profile-dir", "batch-seam", "member", "calibrate", "past-pool", "inference-worker-python", "inference-cpu", "inference-stats-dir"];
/** The flags a session takes in each generation's request instead (a session refuses them on the command line). */
const PER_REQUEST: readonly (keyof typeof FLAGS)[] = ["generation", "preview", "battle", "policy-id", "out", "native-state", "native-summary", "routed-policy-id", "shard", "episodes-dir", "features-dir", "labels-dir", "pool-file", "calibrate", "member"];
/** The flags a population run gives per member instead. */
const PER_MEMBER: readonly (keyof typeof FLAGS)[] = ["preview", "battle", "policy-id"];

/**
 * An upper bound on game processes x policy workers x games in flight per worker: past it the machine is
 * oversubscribed (every one is an operating system process or a live battle), so the generation warns on
 * stderr. A sanity bound for the operator, not a rule: nothing is refused (#980).
 */
export const MAX_COMBINED_LOAD = 256;

/** The most games the processes of a generation can have in flight at once, and whether that is past `MAX_COMBINED_LOAD`. */
export function combinedLoad(processes: number, workers: number, nParallel: number): { games: number; over: boolean } {
  const games = processes * workers * nParallel;
  return { games, over: games > MAX_COMBINED_LOAD };
}

/**
 * The generation options of the batch seam (ADR-030 step 1, #1455) and the report of its statistics: with the flag, `playEntries` makes a
 * seam per wave and hands each wave's statistics to `add`; `report` writes their sum as one `batch seam: {...}` line (default: to stderr).
 * Without the flag there are no options and nothing is written.
 */
export function seamArgs(on: boolean, write: (line: string) => void = (line) => void process.stderr.write(line)): { options: { batch_seam?: true; on_seam_stats?: (stats: SeamStats) => void }; report: () => void } {
  const waves: SeamStats[] = [];
  return {
    options: on ? { batch_seam: true, on_seam_stats: (stats) => void waves.push(stats) } : {},
    report: () => {
      if (waves.length > 0) write(`batch seam: ${jcs(sumSeamStats(waves) as unknown as Json)}\n`);
    },
  };
}

/** The flags a further game process is started with: the ones this process was given, but its own output, slice and internal directories. */
export function forwardedFlags(values: Record<string, string | string[] | boolean | undefined>): string[] {
  const internal = ["out", "service-lifetime", "next-round-early", "game-processes", "shard", "episodes-dir", "features-dir", "labels-dir", "pool-file", "start-slots-dir", "profile", "profile-dir"];
  return Object.entries(values).flatMap(([name, value]) => {
    if (name === "batch-seam") return value === true ? ["--batch-seam"] : []; // operational: every game process of the generation plays it
    if (name === "inference-cpu") return value === true ? ["--inference-cpu"] : []; // the rollback holds for every game process
    if (internal.includes(name) || value === undefined) return [];
    if (Array.isArray(value)) return value.flatMap((each) => [`--${name}`, each]); // --member, once per member
    return typeof value === "string" ? [`--${name}`, value] : [];
  });
}

/** The most play units a run starts on one machine. */
export const MAX_NATIVE_UNITS = 16;
/** The flags of a play process with an inference service. */
const SERVICE_FLAGS: readonly string[] = ["native-wave", "native-routed", "native-threads", "native-unit-threads", "native-workers"];

/** The command that starts this run's session once more, as one of its play units: the run's own flags with the unit's part of the processor, and for Showdown without the inference service. */
export function unitCommand(script: string, values: Record<string, string | string[] | boolean | undefined>, kind: "native" | "showdown", unit_threads: number): string[] {
  const own = ["native-units", "native-unit-threads", "service-lifetime", "next-round-early", "profile", ...(kind === "showdown" ? SERVICE_FLAGS : [])];
  const flags = Object.entries(values).flatMap(([name, value]) => (own.includes(name) || value === undefined || value === false ? [] : value === true ? [`--${name}`] : [`--${name}`, String(value)]));
  return [process.execPath, ...process.execArgv, script, ...flags, ...(kind === "native" ? ["--native-unit-threads", String(unit_threads)] : [])];
}

/** `{[key]: value}` when the flag was given, else nothing (so an absent flag leaves no key). */
function optionalValue<K extends string>(key: K, value: string | undefined): { [P in K]?: string } {
  return (value === undefined ? {} : { [key]: value }) as { [P in K]?: string };
}

/** Write `text` to `path` through a temporary file: fsynced, then renamed, so the file is whole or absent. */
function writeSummaryAtomically(path: string, text: string): void {
  const tmp = `${path}.tmp`;
  const fd = openSync(tmp, "w");
  try {
    writeFileSync(fd, text);
    fsyncSync(fd);
  } finally {
    closeSync(fd);
  }
  renameSync(tmp, path);
}

type FlagName = Exclude<keyof typeof FLAGS, "member" | "calibrate" | "profile" | "batch-seam" | "inference-cpu" | "native-wave" | "next-round-early" | "session">;
type FlagValues = Record<FlagName, string | undefined> & { member?: string[]; calibrate?: boolean; session?: boolean; profile?: boolean; "batch-seam"?: boolean; "inference-cpu"?: boolean; "native-wave"?: boolean; "next-round-early"?: boolean };

/** What the composition root supplies to a run: where the lines go, where the teams come from, the script further game processes run, and the optional ports. */
export interface GenerationRunPorts {
  print: (line: string) => void;
  poolSource: PoolSource;
  /** The script that started this process: `--game-processes` above 1 runs it again for each further game process. */
  shardScript?: string;
  /** The belief port factory, for a plan that names `damage-aware@v2`. */
  beliefWorlds?: BeliefWorldsFactory;
  /** The opponent sheet port factory, for a run config that names `opponent_sheet`. */
  beliefFeatures?: BeliefFeaturesFactory;
  /** The search setup factory, for a run config that asks for search labels. */
  searchSetups?: SearchSetupFactory;
  /** The native generation runner, for a run the driver plays natively (`--native-state`). */
  nativeRunner?: NativeGenerationRunner;
}

/** What differs from one generation to the next of a single-lineage run. */
export interface GenerationRequest {
  generation: number;
  preview: string;
  battle: string;
  policy_id: string;
  out: string;
  /** The driver's standing for a native generation; with `native_summary` and `routed_policy_id`, all three or none. */
  native_state?: string;
  native_summary?: string;
  routed_policy_id?: string;
}

/** The setup of a single-lineage run that depends on the config and the engine alone, validated once when the run opens. */
interface SingleSetup {
  inferenceFlags: { inference_worker_python?: string; force_cpu?: true; stats_dir?: string };
  workerCount: number;
  processes: number;
  own: Shard | undefined;
  features: ReturnType<typeof featureSetup>;
  sheet: ReturnType<typeof sheetSetup>;
  nativeWave: NativeGenerationContext["native_wave"] | undefined;
  nativeProbe: { ledger: string; admission_hash?: string } | undefined;
  /** Whether the native service lives for the whole session (`--service-lifetime run`, the default where it can) and not for each generation. */
  runLifetime: boolean;
}

/** Thrown when a closed run is asked to play or to load its pool. */
export class RunClosedError extends Error {
  override name = "RunClosedError";
}

/**
 * The scope of one `play-generation` run: the parsed flags, the loaded and validated config, the engine, the engine data hash, the setup
 * every generation of the run shares and the team pool once it is loaded. `close()` ends what the run still holds and may be called more
 * than once; a closed run plays nothing. Create it with `openGenerationRun`.
 */
export class GenerationRun {
  readonly values: FlagValues;
  readonly config: TrainingRunConfig;
  readonly engine: Engine;
  readonly dataFile: string;
  readonly dataHash: string;
  readonly ports: GenerationRunPorts;
  readonly generation: number;
  readonly calibrating: boolean;
  /** Whether this is a session (`--session`): the generations come as requests, not from the command line. */
  readonly session: boolean;
  /** Present for a single-lineage run (neither `--calibrate` nor a population config). */
  readonly single: SingleSetup | undefined;
  #closed = false;
  #pool: TrainingPool | undefined;
  #early: NativeEarlyStart | undefined;
  #earlyStarted = false;
  #runHost: NativeRunHost | undefined;
  /** The reload that was asked for before its generation (`reloadAhead`), until that generation takes it. */
  #ahead: { request: ReloadRequest; answer: ReturnType<NativeRunHost["begin"]>; check: () => void } | undefined;
  #setupHandedOut = false;

  constructor(parts: { values: FlagValues; config: TrainingRunConfig; engine: Engine; dataFile: string; dataHash: string; ports: GenerationRunPorts; generation: number; calibrating: boolean; session: boolean; single: SingleSetup | undefined }) {
    this.values = parts.values;
    this.config = parts.config;
    this.engine = parts.engine;
    this.dataFile = parts.dataFile;
    this.dataHash = parts.dataHash;
    this.ports = parts.ports;
    this.generation = parts.generation;
    this.calibrating = parts.calibrating;
    this.session = parts.session;
    this.single = parts.single;
  }

  get closed(): boolean {
    return this.#closed;
  }

  /** The value of a flag the run requires. */
  need(name: FlagName): string {
    const value = this.values[name];
    if (value === undefined) throw new UsageError(`--${name} is required`);
    return value;
  }

  /** Refuse further work once the run is closed. */
  assertOpen(): void {
    if (this.#closed) throw new RunClosedError("this generation run is closed");
  }

  /**
   * The team pool of this call's generation. The pool itself is loaded once per run (a failed load is not remembered, so a retry loads again);
   * `options` act on every call: a further game process reads its starter's file, and a starter writes the pool file for the game processes of
   * this generation and tells each of them its digest.
   */
  loadPool(options: Parameters<typeof obtainPool>[2]): Promise<TrainingPool> {
    this.assertOpen();
    return obtainPool(this.config, () => (this.#pool ??= this.ports.poolSource(this.engine, this.config)), options).then((found) => found.pool);
  }

  /**
   * The feature and sheet setups for one generation. The first generation gets the ones the run opened with; each later one gets its own,
   * built again, so no generation shares a port's state with another. A generation must not change `single` or `ports`.
   */
  setupForGeneration(): { features: ReturnType<typeof featureSetup>; sheet: ReturnType<typeof sheetSetup> } {
    this.assertOpen();
    const single = this.single as SingleSetup;
    if (!this.#setupHandedOut) {
      this.#setupHandedOut = true;
      return { features: single.features, sheet: single.sheet };
    }
    return { features: featureSetup(this.engine, this.config, this.ports.beliefWorlds, this.ports.beliefFeatures), sheet: sheetSetup(this.engine, this.config, this.ports.beliefFeatures) };
  }

  /** Start the native runner's own start-up (once until it is ended, also when it started nothing); what it started is handed to the runner and ended with `endEarly`. */
  startEarly(start: () => NativeEarlyStart | undefined): NativeEarlyStart | undefined {
    this.assertOpen();
    if (!this.#earlyStarted) {
      this.#earlyStarted = true;
      this.#early = start();
    }
    return this.#early;
  }

  /** The native host of the whole session, made on first use from the runner's factory (only for `runLifetime`). */
  runHost(wave: NonNullable<NativeGenerationContext["native_wave"]>, first: { preview: string; battle: string }): NativeRunHost {
    this.assertOpen();
    if (this.#runHost === undefined) {
      this.#runHost = (this.ports.nativeRunner?.run_host as NonNullable<NativeGenerationRunner["run_host"]>)(wave, { run_dir: this.need("run-dir"), ...(this.values["next-round-early"] === true ? { next_round_early: true } : {}), worker_python: this.need("worker-python"), unit_command: (kind, threads) => unitCommand(this.ports.shardScript as string, this.values, kind, threads) });
      this.#runHost.warm?.(first); // its start-up runs beside the pool read and the policy workers' start
    }
    return this.#runHost;
  }

  /** Reloads the run's host to the next generation's pair before that generation is asked for. A failure is kept and is that generation's. */
  reloadAhead(request: ReloadRequest): void {
    this.assertOpen();
    const { nativeWave, runLifetime = false } = this.single ?? {};
    if (nativeWave === undefined || !runLifetime) throw new UsageError("a reload request is for a run whose inference service lives for the run");
    if (this.#ahead !== undefined) throw new UsageError("a reload is asked for once before its generation");
    const host = this.runHost(nativeWave, request);
    const check = host.check?.bind(host);
    if (check === undefined) throw new UsageError("a reload ahead of its generation needs a host that says whether it still serves");
    const answer = phasedAsync("play", "reload_ahead", () => host.begin(request));
    answer.catch(() => undefined); // the generation that takes it fails with it
    this.#ahead = { request, answer, check };
  }

  /**
   * The run's host with this generation's pair, reloaded now or ahead of it. A reload made for another generation or pair is never played with, nor is a host that
   * has ended since: that is a failed reload of this generation, as without the reload ahead, and not a service lost in play.
   */
  async reloaded(host: NativeRunHost, next: ReloadRequest): ReturnType<NativeRunHost["begin"]> {
    const ahead = this.#ahead;
    this.#ahead = undefined;
    if (ahead === undefined) return host.begin(next);
    const { generation, preview, battle } = ahead.request;
    if (generation !== next.generation || preview !== next.preview || battle !== next.battle) throw new UsageError("the host was reloaded ahead for another generation or pair");
    const answer = await ahead.answer;
    ahead.check();
    return answer;
  }

  /** End what the native runner started early, once; safe to call again and when nothing was started. */
  async endEarly(): Promise<void> {
    const early = this.#early;
    this.#early = undefined;
    this.#earlyStarted = false;
    await early?.cancel();
  }

  /** End what the run holds. Idempotent. */
  async close(): Promise<void> {
    if (this.#closed) return;
    this.#closed = true;
    const host = this.#runHost;
    this.#runHost = undefined;
    try {
      await this.endEarly();
    } finally {
      await host?.close();
    }
  }
}

/**
 * Parse and validate the command line, read the run config and the engine data, and set up what every generation of the run shares.
 * Refuses (usage errors, a `GenerationError` for a feature, sheet or label setup the config cannot have) before anything starts.
 */
export function openGenerationRun(argv: readonly string[], ports: GenerationRunPorts): GenerationRun {
  let values: FlagValues;
  try {
    values = parseArgs({ args: [...argv], options: FLAGS, strict: true }).values as FlagValues;
  } catch (error) {
    throw new UsageError((error as Error).message);
  }
  const need = (name: FlagName): string => {
    const value = values[name];
    if (value === undefined) throw new UsageError(`--${name} is required`);
    return value;
  };
  const session = values.session === true;
  const lifetime = values["service-lifetime"];
  if (lifetime !== undefined && !session) throw new UsageError("--service-lifetime is for a --session");
  if (lifetime !== undefined && lifetime !== "play" && lifetime !== "run") throw new UsageError("--service-lifetime is run or play");
  if (session) {
    const given = PER_REQUEST.find((name) => values[name] !== undefined);
    if (given !== undefined) throw new UsageError(`--${given} is not for a --session: a generation's request carries it`);
  }
  for (const name of Object.keys(FLAGS) as (keyof typeof FLAGS)[]) {
    if (OPTIONAL.includes(name) || (session && PER_REQUEST.includes(name)) || ((values.member !== undefined || values.calibrate === true) && PER_MEMBER.includes(name))) continue;
    need(name as FlagName);
  } // refuse a missing flag before anything starts
  const generation = session ? 0 : Number(need("generation"));
  const calibrating = values.calibrate === true;
  if (session ? false : calibrating ? generation !== 0 : !Number.isInteger(generation) || generation < 1) throw new UsageError(calibrating ? "--calibrate plays generation 0" : "--generation must be a positive integer");
  if (calibrating && (values.member !== undefined || values.shard !== undefined || values["game-processes"] !== undefined || values["policy-workers"] !== undefined)) throw new UsageError("--calibrate takes no --member and plays in one process");
  // The native probe router's opt-in is refused before any worker starts or any game is played when it is half-given or has nothing to route.
  const probeLedger = values["native-probe-ledger"];
  const probeHash = values["native-probe-admission-hash"];
  if (probeHash !== undefined && probeLedger === undefined) throw new UsageError("--native-probe-admission-hash needs --native-probe-ledger");
  if (probeHash !== undefined && !/^[0-9a-f]{64}$/.test(probeHash)) throw new UsageError("--native-probe-admission-hash is 64 hex digits (lowercase)");
  if (probeLedger !== undefined && values["native-state"] === undefined && !session) throw new UsageError("--native-probe-ledger is for a native generation (--native-state)");
  const wave = values["native-wave"] === true;
  const routedText = values["native-routed"];
  if (wave && values["native-state"] === undefined && !session) throw new UsageError("--native-wave is for a native generation (--native-state)");
  if (routedText !== undefined && !wave) throw new UsageError("--native-routed is for a --native-wave generation");
  if (routedText !== undefined && !/^[0-8]$/.test(routedText)) throw new UsageError("--native-routed is a whole number from 0 to 8");
  const threadsText = values["native-threads"];
  if (threadsText !== undefined && !wave) throw new UsageError("--native-threads is for a --native-wave generation");
  if (threadsText !== undefined && !/^[1-9][0-9]{0,3}$/.test(threadsText)) throw new UsageError("--native-threads is a whole number from 1 to 1024");
  if (threadsText !== undefined && Number(threadsText) > 1024) throw new UsageError("--native-threads is a whole number from 1 to 1024");
  const unitText = values["native-unit-threads"];
  if (unitText !== undefined && !wave) throw new UsageError("--native-unit-threads is for a --native-wave generation");
  if (unitText !== undefined && (!/^[1-9][0-9]{0,3}$/.test(unitText) || Number(unitText) < 3 || Number(unitText) > 1024)) throw new UsageError("--native-unit-threads is a whole number from 3 to 1024");
  const workersText = values["native-workers"];
  if (workersText !== undefined && !wave) throw new UsageError("--native-workers is for a --native-wave generation");
  if (workersText !== undefined && !/^[1-9][0-9]{0,2}$/.test(workersText)) throw new UsageError("--native-workers is a whole number from 1 to 999");
  const unitsText = values["native-units"];
  if (unitsText !== undefined && (!/^[1-9][0-9]?$/.test(unitsText) || Number(unitsText) > MAX_NATIVE_UNITS)) throw new UsageError(`--native-units is a whole number from 1 to ${MAX_NATIVE_UNITS}`);
  const units = Number(unitsText ?? 1);
  const nativeWave = wave ? { ...(routedText === undefined ? {} : { routed: Number(routedText) }), ...(threadsText === undefined ? {} : { threads: Number(threadsText) }), ...(unitText === undefined ? {} : { unit_threads: Number(unitText) }), ...(workersText === undefined ? {} : { workers: Number(workersText) }), ...(units === 1 ? {} : { units }) } : undefined;
  const runHostPossible = session && nativeWave?.workers !== undefined && ports.nativeRunner?.run_host !== undefined;
  if (lifetime === "run" && !runHostPossible) throw new ServiceLifetimeError("--service-lifetime run needs a --session with --native-wave and --native-workers, and a native runner with a run-lifetime host: otherwise the service starts for each generation (play)");
  const runLifetime = lifetime === "play" ? false : runHostPossible;
  if (units > 1 && (!runLifetime || ports.shardScript === undefined)) throw new UsageError("--native-units is for a --session with --native-wave and --native-workers, whose service lives for the run");
  if (values["next-round-early"] === true && (!runLifetime || units > 1)) throw new UsageError("--next-round-early is for a --session with --native-wave and --native-workers, whose one inference service lives for the run");
  const nativeProbe = probeLedger === undefined ? undefined : { ledger: probeLedger, ...(probeHash === undefined ? {} : { admission_hash: probeHash }) };
  const config = readTrainingRunConfig(JSON.parse(readFileSync(need("config"), "utf8")));
  if (config.seeds.run_key.startsWith("CHANGE-ME")) throw new UsageError("seeds.run_key is still the CHANGE-ME placeholder: give the run its own name");
  // The GPU-inference flags fit the run's generation.inference, or the generation does not start (ADR-030 step 4).
  const inferenceFlags = { ...optionalValue("inference_worker_python", values["inference-worker-python"]), ...(values["inference-cpu"] === true ? { force_cpu: true as const } : {}), ...optionalValue("stats_dir", values["inference-stats-dir"]) };
  const flagsProblem = inferenceFlagsProblem(config.generation.inference, inferenceFlags);
  if (flagsProblem !== null) throw new UsageError(flagsProblem);
  const engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
  const dataFile = need("engine-data");
  const dataHash = engineDataHash(readEngineDataAny(JSON.parse(readFileSync(dataFile, "utf8"))));
  const parts = { values, config, engine, dataFile, dataHash, ports, generation, calibrating, session };
  if (calibrating) return new GenerationRun({ ...parts, single: undefined });
  if (session && config.population !== undefined) throw new UsageError("--session plays a single-lineage run, not a population config");
  if ((config.population !== undefined) !== (values.member !== undefined)) throw new UsageError("a population config is played with --member for each member, and --member only with a population config");
  if (config.population !== undefined) return new GenerationRun({ ...parts, single: undefined });
  const { n_parallel } = config.generation;
  const count = (name: "policy-workers" | "game-processes"): number => parallelCount(values[name], name, (message) => new UsageError(message));
  const workerCount = count("policy-workers");
  const processes = count("game-processes");
  if (values["pool-file"] !== undefined && values.shard === undefined) throw new UsageError("--pool-file is for a further game process only");
  const load = combinedLoad(processes, workerCount, n_parallel);
  if (load.over && values.shard === undefined) console.error(`play-generation: ${processes} game processes x ${workerCount} workers x ${n_parallel} games in flight is ${load.games} at once, over ${MAX_COMBINED_LOAD}: the machine may be oversubscribed`);
  const own: Shard | undefined = ownShard(values.shard, processes, ports.shardScript, (message) => new UsageError(message));
  // The candidate feature set the run's config names (none: nothing below changes). Built before any worker starts.
  const features = featureSetup(engine, config, ports.beliefWorlds, ports.beliefFeatures);
  if (nativeProbe !== undefined && features === undefined) throw new UsageError("--native-probe-ledger needs a candidate feature set in the run config: without one the generation asks no probe query");
  // The opponent sheet source the config names (none: nothing below changes), set up likewise.
  const sheet = sheetSetup(engine, config, ports.beliefFeatures);
  return new GenerationRun({ ...parts, single: { inferenceFlags, workerCount, processes, own, features, sheet, nativeWave, nativeProbe, runLifetime } });
}

/** The request of the one generation the command line names. */
export function requestOf(run: GenerationRun): GenerationRequest {
  const { values } = run;
  return {
    generation: run.generation,
    preview: run.need("preview"),
    battle: run.need("battle"),
    policy_id: run.need("policy-id"),
    out: run.need("out"),
    ...(values["native-state"] === undefined ? {} : { native_state: values["native-state"] }),
    ...(values["native-summary"] === undefined ? {} : { native_summary: values["native-summary"] }),
    ...(values["routed-policy-id"] === undefined ? {} : { routed_policy_id: values["routed-policy-id"] }),
  };
}

/** Run one generation; returns the process exit code and writes its one JSON line with `print`. */
export async function runGenerationCli(
  argv: readonly string[],
  print: (line: string) => void = console.log,
  poolSource: PoolSource = interimPoolSource,
  /** The script that started this process: `--game-processes` above 1 runs it again for each further game process. */
  shardScript?: string,
  /** The belief port factory, for a plan that names `damage-aware@v2` (the composition root supplies it: the bridge does not import the opponent model). */
  beliefWorlds?: BeliefWorldsFactory,
  /** The opponent sheet port factory, for a run config that names `opponent_sheet` (the composition root supplies it). */
  beliefFeatures?: BeliefFeaturesFactory,
  /** The search setup factory, for a run config that asks for search labels (the composition root supplies it). */
  searchSetups?: SearchSetupFactory,
  /** The native generation runner, for a run the driver plays natively (`--native-state`). */
  nativeRunner?: NativeGenerationRunner,
  /** The lines of a `--session`'s requests (default: the lines of stdin). */
  sessionInput?: AsyncIterable<string>,
): Promise<number> {
  let run: GenerationRun;
  try {
    run = openGenerationRun(argv, { print, poolSource, ...(shardScript === undefined ? {} : { shardScript }), ...(beliefWorlds === undefined ? {} : { beliefWorlds }), ...(beliefFeatures === undefined ? {} : { beliefFeatures }), ...(searchSetups === undefined ? {} : { searchSetups }), ...(nativeRunner === undefined ? {} : { nativeRunner }) });
  } catch (error) {
    if (!(error instanceof GenerationError)) throw error;
    console.error(`play-generation: ${error.message}`);
    return 1;
  }
  const leave = run.session ? closeOnSignals(() => run.close()) : undefined;
  try {
    if (run.session) return await playSession(run, sessionInput ?? createInterface({ input: process.stdin }));
    return await playRun(run);
  } finally {
    leave?.();
    await run.close();
  }
}

/** Play the generations a session's requests ask for in this process, one after the other or (`--next-round-early`) each beside the checks of the one before, with the run's setup and pool shared. */
function playSession(run: GenerationRun, input: AsyncIterable<string>): Promise<number> {
  return runSession({
    input,
    print: run.ports.print,
    reload: (request) => run.reloadAhead(request),
    early: run.values["next-round-early"] === true,
    play: async (request, round) => {
      try {
        // Fail closed: the native flags are the run's, so a request that is not native must not play with them silently ignored.
        const nativeFlags = (["native-wave", "native-routed", "native-probe-ledger"] as const).find((name) => run.values[name] !== undefined);
        if (request.native_state === undefined && nativeFlags !== undefined) throw new UsageError(`--${nativeFlags} is for native generations: a session request without native_state would ignore it`);
        return await playOneGeneration(run, request, round);
      } catch (error) {
        console.error(`play-generation: ${(error as Error).message}`);
        return error instanceof UsageError ? 2 : 1;
      }
    },
  });
}

/**
 * A session that is signalled (SIGTERM, SIGINT, SIGHUP) ends what it holds first (`close`: the run's host stops its service, which unlinks its rings), then exits with 128 plus the
 * signal number. A second signal while it closes is ignored, and a close that has not ended after `backstop_ms` is given up on. Returns the function that takes the handlers away again.
 */
export function closeOnSignals(close: () => Promise<void>, backstop_ms = 15_000): () => void {
  const numbers = { SIGHUP: 1, SIGINT: 2, SIGTERM: 15 } as const;
  let closing = false;
  const handlers = (Object.keys(numbers) as (keyof typeof numbers)[]).map((name) => {
    const handler = (): void => {
      if (closing) return;
      closing = true;
      setTimeout(() => process.exit(128 + numbers[name]), backstop_ms).unref(); // a close that hangs never swallows the signal
      void close().then(() => process.exit(128 + numbers[name]), () => process.exit(128 + numbers[name]));
    };
    process.on(name, handler);
    return [name, handler] as const;
  });
  return () => {
    for (const [name, handler] of handlers) process.off(name, handler);
  };
}

/** The one generation (or calibration, or population generation) the command line asks for. */
async function playRun(run: GenerationRun): Promise<number> {
  run.assertOpen();
  const { values, config, engine, dataFile, dataHash, generation } = run;
  const { print, poolSource, shardScript, beliefWorlds, beliefFeatures } = run.ports;
  const need = (name: FlagName): string => run.need(name);
  if (run.calibrating) {
    if (config.population === undefined) throw new UsageError("--calibrate needs a population config");
    return runCalibrationCli({ engine, config, pool: poolSource(engine, config), out: need("out"), belief_worlds: beliefWorlds }, print);
  }
  if (config.population !== undefined) {
    if (values.profile === true || values["profile-dir"] !== undefined) throw new UsageError("--profile does not apply to a population run");
    if (values["batch-seam"] === true) throw new UsageError("--batch-seam does not apply to a population run");
    let flags: MemberFlag[];
    try {
      flags = (values.member as string[]).map(parseMemberFlag);
    } catch (error) {
      throw new UsageError((error as Error).message);
    }
    const wantsPast = config.population.shares.past_pool_ppm !== 0;
    if (wantsPast !== (values["past-pool"] !== undefined)) throw new UsageError("--past-pool is required with a past-pool share and refused without one");
    let past: ReturnType<typeof readPastPool> | undefined;
    if (values["past-pool"] !== undefined) {
      try {
        past = readPastPool(JSON.parse(readFileSync(values["past-pool"], "utf8")), config, await runConfigHash(config));
      } catch (error) {
        if (error instanceof PastPoolError) throw new UsageError(error.message);
        throw error;
      }
    }
    // The game processes and policy workers of a population run: as in a single lineage, with each member's workers started in each process that plays one of its games (#1333).
    const refuse = (message: string): Error => new UsageError(message);
    const workerCount = parallelCount(values["policy-workers"], "policy-workers", refuse);
    const processes = parallelCount(values["game-processes"], "game-processes", refuse);
    if (values["pool-file"] !== undefined && values.shard === undefined) throw new UsageError("--pool-file is for a further game process only");
    const shard = ownShard(values.shard, processes, shardScript, refuse);
    const load = combinedLoad(processes, workerCount, config.generation.n_parallel);
    if (load.over && values.shard === undefined) console.error(`play-generation: ${processes} game processes x ${workerCount} workers x ${config.generation.n_parallel} games in flight is ${load.games} at once, over ${MAX_COMBINED_LOAD}: the machine may be oversubscribed`);
    let features: ReturnType<typeof featureSetup>;
    try {
      features = featureSetup(engine, config, beliefWorlds, beliefFeatures);
    } catch (error) {
      if (!(error instanceof GenerationError)) throw error;
      console.error(`play-generation: ${error.message}`);
      return 1;
    }
    return runPopulationCli(
      {
        engine, config, generation, members: flags, out: need("out"), run_dir: need("run-dir"), worker_python: need("worker-python"), engine_data: dataFile, engine_data_hash: dataHash, encoder_version: need("encoder-version"), belief_worlds: beliefWorlds,
        load_pool: (share) => obtainPool(config, () => poolSource(engine, config), share).then((found) => found.pool),
        features,
        policy_workers: workerCount,
        processes,
        max_concurrent_starts: concurrentStarts(values["max-concurrent-starts"], refuse),
        ...(values["start-slots-dir"] === undefined ? {} : { start_slots_dir: values["start-slots-dir"] }),
        ...(shard === undefined ? {} : { shard }),
        ...(values.shard === undefined ? {} : { further: true }),
        ...(shardScript === undefined ? {} : { shard_script: shardScript }),
        forward: forwardedFlags(values),
        ...(values["episodes-dir"] === undefined ? {} : { episodes_dir: values["episodes-dir"] }),
        ...(values["features-dir"] === undefined ? {} : { features_dir: values["features-dir"] }),
        ...(values["pool-file"] === undefined ? {} : { pool_file: values["pool-file"] }),
        ...(past === undefined ? {} : { past }),
      },
      print,
    );
  }
  return playOneGeneration(run, requestOf(run));
}

/**
 * Play one generation of a single-lineage run: start its policy workers and further game processes, play and write its files, and print its
 * summary line. Returns the process exit code (0 ok, 1 a generation that failed). The run's own setup and pool are shared, not redone.
 */
export async function playOneGeneration(run: GenerationRun, request: GenerationRequest, round: Partial<SessionRound> = {}): Promise<number> {
  run.assertOpen();
  const single = run.single;
  if (single === undefined) throw new UsageError("this run is not a single-lineage run");
  const { values, config, engine, dataFile, dataHash } = run;
  const { generation, preview, battle } = request;
  const { nativeRunner, beliefWorlds, shardScript } = run.ports;
  const print = round.print ?? run.ports.print;
  const { max_line_bytes, n_parallel, handshake_timeout_ms } = config.generation;
  const { inferenceFlags, workerCount, processes, own, nativeWave, nativeProbe, runLifetime } = single;
  // The whole of a native generation in this process, from its request to its last file; the phases inside divide it.
  const generationEnded = request.native_state === undefined ? undefined : startWhole("play", "generation");
  // It is written once the standing file has said that this is a whole generation, not a play unit's share: one that fails before that writes none.
  let wholeEnded: (() => void) | undefined;
  const setupEnded = startPhase("play", "setup");
  let setup: ReturnType<GenerationRun["setupForGeneration"]>;
  try {
    setup = run.setupForGeneration();
  } catch (error) {
    if (!(error instanceof GenerationError)) throw error;
    console.error(`play-generation: ${error.message}`);
    return 1;
  }
  const { features, sheet } = setup;
  // What a further game process is started with: the run's flags, but this generation's own values.
  const flagValues = { ...values, generation: String(generation), preview, battle, "policy-id": request.policy_id, "native-state": request.native_state, "native-summary": request.native_summary, "routed-policy-id": request.routed_policy_id };
  const need = (name: FlagName): string => run.need(name);
  // Batched self-play inference (ADR-028 section 2 F2): the training clients below alone ask for it; absent is today's batch 1.
  // A GPU setting (ADR-030 step 4) also picks the play workers' Python and flags; the batch-1 control stays on --worker-python.
  const divergence = new DivergenceRun(config.generation.inference, inferenceFlags);
  // The candidate feature set and the opponent sheet source were set up when the run opened.
  // The sheet builders' counts of this process's games, summed and written to stderr at the end (not in the run files yet).
  const totals = new SheetTotals();
  const sheetArgs =
    sheet === undefined
      ? { client: {}, options: {}, report: () => undefined }
      : { client: { sheet: sheet.statement }, options: { sheet: sheet.setup, on_sheet_counts: totals.add, sheet_clock: new SheetClock() }, report: totals.report };
  // What the blocks cost, for the run metrics (`sheet_cost`): a further game process leaves its figures, the first one prints the sum.
  const sheetClock = sheetArgs.options.sheet_clock;
  // The search labelling the config asks for (none: nothing below changes), at or after its start generation.
  let labels: ReturnType<typeof labelSetup>;
  try {
    labels = labelSetup(engine, config, { preview, battle }, run.ports.searchSetups, features?.configs);
  } catch (error) {
    if (!(error instanceof GenerationError)) throw error;
    console.error(`play-generation: ${error.message}`);
    return 1;
  }
  const labelling = labels !== undefined && generation >= labels.start_generation;
  // The batch seam (#1455): operational; each wave's statistics are kept and written to stderr when this process's games are done.
  const seam = seamArgs(values["batch-seam"] === true);
  // The profile (#1191): on for --profile, and for a game process whose starter gave it the directory. Timers only read clocks.
  const profile = startProfile(values["profile-dir"], values.profile === true);
  const profileDir = profile?.dir;
  // `batch1` is the control worker of the divergence measure: the same checkpoints, never batching, and no profile.
  const makeClient = (batch1: boolean): PolicyWorkerClient => new PolicyWorkerClient({
    command: divergence.command(batch1, need("worker-python")),
    args: [
      "-I", "-m", "areneon_ml.worker", "--run-dir", need("run-dir"), "--preview", preview, "--battle", battle,
      "--engine-data", dataFile, "--max-line-bytes", String(max_line_bytes),
      ...divergence.workerArgs(batch1),
      ...(batch1 ? [] : optionalFlag("--profile-dir", profileDir)),
    ],
    env: {},
    max_line_bytes,
    n_parallel,
    handshake_timeout_ms,
    ...divergence.clientOptions(batch1),
    ...(features === undefined ? {} : { features: features.statement }),
    ...sheetArgs.client,
    expect: {
      encoder_version: need("encoder-version"),
      engine_data_hash: dataHash,
      checkpoints: [
        { role: "battle", checkpoint_id: battle },
        { role: "preview", checkpoint_id: preview },
      ],
    },
  });
  const clients = Array.from({ length: workerCount }, () => makeClient(false));
  // The Episodes go to one directory as their games finish; a further game process writes into its starter's.
  const episodesDir = values["episodes-dir"] ?? join(request.out, "episodes");
  mkdirSync(episodesDir, { recursive: true });
  const scratch = values.shard === undefined && processes > 1 ? mkdtempSync(join(tmpdir(), "areneon-shards-")) : undefined;
  // With game processes and a feature set, every process recomputes the rows of its own Episodes when its games are done (#1185).
  const featuresDir = featuresDirOf(values["features-dir"], scratch, features !== undefined || sheet !== undefined);
  // With game processes and labels, every process labels its own Episodes when its games are done (#1290); a lone process leaves its files in a scratch directory of its own.
  const ownLabels = labelling && values["labels-dir"] === undefined && scratch === undefined ? mkdtempSync(join(tmpdir(), "areneon-labels-")) : undefined;
  const labelsDir = !labelling ? undefined : values["labels-dir"] ?? (scratch !== undefined ? join(scratch, "labels") : ownLabels);
  const labelArgs = labels === undefined || !labelling ? {} : { labels, labels_dir: labelsDir };
  const children: ShardProcess[] = [];
  const pair: ServedPair = { run_dir: need("run-dir"), preview, battle };
  let closed = false;
  let early: NativeEarlyStart | undefined;
  // The pool the further game processes read instead of loading it themselves (#1192).
  const poolFile = values["pool-file"] ?? (scratch !== undefined ? join(scratch, POOL_FILE) : undefined);
  try {
    // The native runner starts its inference service now, so its start-up runs while the pool is read and the policy workers start.
    // With the run's own host (`--service-lifetime run`) the first generation starts it here and every generation reloads it below; the host is the run's, not the generation's.
    const runHost = request.native_state !== undefined && nativeWave !== undefined && runLifetime ? run.runHost(nativeWave, { preview, battle }) : undefined;
    if (runHost === undefined && request.native_state !== undefined && values.shard === undefined && nativeWave !== undefined) early = run.startEarly(() => nativeRunner?.start?.(nativeWave, pair));
    const vouched = values.shard !== undefined ? exitWhenParentDies() : undefined; // before the pool and the workers, which take long; it also brings the digest of the pool file
    // A native generation is played by one process: refuse before any further game process starts, so the refusal is the first thing said.
    if (request.native_state !== undefined && (processes > 1 || labelling)) throw new UsageError("a native generation is played by one game process, with no search labels yet");
    if (request.native_state !== undefined && workerCount > MAX_NATIVE_POLICY_WORKERS) throw new UsageError(`a native generation takes at most ${MAX_NATIVE_POLICY_WORKERS} --policy-workers`);
    // Start the further game processes first: each loads its own pool while this one does.
    if (scratch !== undefined) {
      for (let index = 1; index < processes; index++) {
        const out = join(scratch, String(index));
        const rest = forwardedFlags(flagValues);
        children.push(startShard(shardScript as string, [...rest, "--out", out, "--shard", `${index}/${processes}`, "--episodes-dir", episodesDir, ...optionalFlag("--pool-file", poolFile), ...optionalFlag("--features-dir", featuresDir), ...optionalFlag("--labels-dir", labelsDir), ...optionalFlag("--profile-dir", profileDir)], out, index));
      }
    }
    setupEnded();
    // A further game process reads the pool its starter loaded, once the starter has sent the digest of the file, while its own workers start;
    // the starter sends it as soon as the file is written. A worker that fails to start ends the wait.
    const [pool] = await Promise.all([
      run.loadPool({ read: vouched === undefined || values["pool-file"] === undefined ? undefined : { file: values["pool-file"], digest: vouched }, ...(scratch === undefined ? {} : { write: poolFile, vouch: vouchTo(children) }) }),
      // A native generation plays its routed games on these workers and nothing else: each starts at the first `beginGame` of a game routed to it, so a generation with no routed game never pays for one.
      ...(request.native_state !== undefined ? [] : clients.map((client) => client.start())),
    ]);
    const [client, ...peers] = clients as [PolicyWorkerClient, ...PolicyWorkerClient[]];
    if (values.shard !== undefined) {
      // A further game process (it ends with the process that started it, see above). It plays the slice and leaves it for the process that started this one.
      const entries = await playEntries({ engine, config, generation, policy_id: request.policy_id, client, peers, pool, episodes_dir: episodesDir, belief_worlds: beliefWorlds, ...(features === undefined ? {} : { features: features.configs }), ...sheetArgs.options, ...labelArgs, ...divergence.observer, ...seam.options, features_dir: featuresDir }, own);
      seam.report();
      mkdirSync(request.out, { recursive: true });
      writeShardFile(join(request.out, SHARD_FILE), entries);
      await divergence.leave(request.out, client, makeClient);
      sheetClock?.leave(request.out);
      writeFileSync(join(request.out, USAGE_FILE), `${jcs(usageOf(ownPeakRss(), largest(clients.map((worker) => worker.peakRssBytes()))) as unknown as Json)}\n`);
      leaveFigures(profile, (own as Shard).index, ownPeakRss());
      return 0;
    }
    // The first game process to fail fails this one at once: `Promise.all` rejects with its message, `playGeneration` stops this process's own games, and the `finally` below kills the others (#1100).
    const others = Promise.all(children.map((child) => child.entries));
    others.catch(() => undefined); // `playGeneration` still awaits it; this keeps an early exit from turning a killed game process into an unhandled rejection that hides the real error
    // The stream goes straight to its file in chunks as the examples are made (#998).
    mkdirSync(request.out, { recursive: true });
    // The weights this generation is played with, read from the checkpoints it names (both arms; the generation's hashed tree carries it).
    // The run's host is reloaded to this generation's pair now (nothing is in play), and what it says it serves is what the record names.
    const began = runHost === undefined ? undefined : await phasedAsync("play", "reload", async () => run.reloaded(runHost, { generation, preview, battle }));
    if (began !== undefined) early = { handle: began.handle, cancel: () => Promise.resolve() };
    phased("play", "served_weights", () => writeServedWeights(request.out, servedWeights(need("run-dir"), preview, battle, began?.served)));
    if (request.native_state !== undefined) {
      if (nativeRunner === undefined) throw new UsageError("--native-state needs the native generation runner of the team-dataset script");
      if (request.native_summary === undefined || request.routed_policy_id === undefined) throw new UsageError("--native-state needs --native-summary and --routed-policy-id");
      const summaryPath = request.native_summary;
      const statePath = request.native_state;
      const state = phased("play", "read_standing", () => JSON.parse(readFileSync(statePath, "utf8")) as unknown);
      // A play unit is asked for one share: the generation is the asking process's.
      if ((state as { unit?: unknown }).unit === undefined) wholeEnded = generationEnded;
      const ran = await nativeRunner({ engine, config, generation, pair, policy_id: request.policy_id, routed_policy_id: request.routed_policy_id, client, ...(peers.length === 0 ? {} : { peers }), pool, out: request.out, state, ...(features === undefined ? {} : { features: features.configs }), ...sheetArgs.options, ...(nativeProbe === undefined ? {} : { native_probe: nativeProbe }), ...(nativeWave === undefined ? {} : { native_wave: nativeWave }), ...(early === undefined ? {} : { early }), batch1: () => makeClient(true), ...(run.values["next-round-early"] === true && round.written !== undefined ? { on_games_written: round.written } : {}), ...(seam.options.on_seam_stats === undefined ? {} : { seam: { on_seam_stats: seam.options.on_seam_stats } }) }).catch((error: unknown) => {
        // A generation that did not commit still leaves the events it wrote (a canary halt, revocations): the driver appends them.
        const summary = (error as { summary?: { aborted?: boolean } } | null)?.summary;
        if (summary?.aborted === true) {
          try {
            writeSummaryAtomically(summaryPath, `${jcs(summary as unknown as Json)}\n`);
          } catch {
            // The generation's own failure is what the driver must see; the events are lost with the write (a retry replays the plan).
          }
        }
        throw error;
      });
      phased("play", "write_summary", () => writeFileSync(summaryPath, `${jcs(ran.summary as Json)}\n`));
      sheetArgs.report();
      seam.report();
      print(jcs({ generation, run_config_hash: await runConfigHash(config), training_set_hash: ran.training_set_hash, examples: ran.examples }));
      sheetClock?.report(undefined, 1, print);
      return 0;
    }
    const result = await playGeneration({ engine, config, generation, policy_id: request.policy_id, client, peers, pool, ...divergence.observer, stream_path: join(request.out, "stream.jsonl"), episodes_dir: episodesDir, ...labelArgs, ...(labelling ? { labels_path: join(request.out, "labels.jsonl") } : {}), belief_worlds: beliefWorlds, ...(features === undefined ? {} : { features: features.configs }), ...sheetArgs.options, ...seam.options, features_dir: featuresDir, ...(own === undefined ? {} : { shard: own }), others: others.then((all) => all.flat()), live_children: () => children.filter((child) => child.alive()).length });
    timed("merge", () => writeGeneration(request.out, result));
    // The labelling counts of this generation (also in generation.json): a generation with no label is told from a broken labeller by them.
    if (result.labels !== undefined) process.stderr.write(`search labels: ${jcs(labelCounts(result.labels.totals) as unknown as Json)}\n`);
    sheetArgs.report();
    seam.report();
    print(jcs({ generation, run_config_hash: await runConfigHash(config), training_set_hash: result.training_set_hash, examples: result.set.examples }));
    // After the summary line, so a reader of the first line is unchanged: the peak memory of this process, its workers and the further game processes.
    const usage = combineUsage([usageOf(ownPeakRss(), largest(clients.map((worker) => worker.peakRssBytes()))), ...(await Promise.all(children.map((child) => child.usage)))]);
    if (Object.keys(usage).length > 0) print(jcs({ resource_usage: usage } as unknown as Json));
    // The batched run's divergence from batch 1 on a sample of its decisions, this process's and the further game processes' (a diagnostic line; no file the manifest hashes).
    await divergence.report(client, makeClient, scratch, processes, print);
    sheetClock?.report(scratch, processes, print);
    // The workers write their figures when they end, so they end now; the game processes have ended (their results were read above).
    await printProfile(profile, async () => {
      await Promise.all(clients.map((worker) => worker.close()));
      closed = true;
    }, ownPeakRss(), print);
    return 0;
  } catch (error) {
    if (error instanceof GenerationError) {
      console.error(`play-generation: ${error.message}`);
      return 1;
    }
    throw error;
  } finally {
    await run.endEarly();
    for (const child of children) child.stop();
    if (!closed) await phasedAsync("play", "close_workers", () => Promise.all(clients.map((client) => client.close())));
    if (scratch !== undefined) rmSync(scratch, { recursive: true, force: true });
    if (ownLabels !== undefined) rmSync(ownLabels, { recursive: true, force: true });
    stopProfile(profile);
    wholeEnded?.();
  }
}

/** `scripts/format-manifest.ts --format <id>`: print the version manifest of a supported format as one canonical JSON line. */
export function runManifestCli(argv: readonly string[], print: (line: string) => void = console.log): number {
  let format: string | undefined;
  try {
    format = parseArgs({ args: [...argv], options: { format: { type: "string" } }, strict: true }).values.format;
  } catch (error) {
    throw new UsageError((error as Error).message);
  }
  if (format === undefined) throw new UsageError("--format is required");
  print(jcs(resolveFormat(loadEngine(process.env.SHOWDOWN_DIR || undefined), format).manifest as unknown as Json));
  return 0;
}
