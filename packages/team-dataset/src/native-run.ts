// The native generation runner of the Python driver (ADR-032 section 7, N7 S7f): reads the driver's standing (the ledger in force, the routing
// policy, the run's event log, the committed generations' native entities), resumes it, plays the generation through `playNativeGeneration`
// on the real native engine and hands back the summary the driver stages and records. It appends to no log and writes nothing but the
// generation's own files: the events are the driver's, under the run lock.
//
// The native engine is the Ninjask module the `native-module.yml` artifact provides (`scripts/fetch-native-module.sh`); its interpreter,
// package and data directories are named by ARENEON_NINJASK_PYTHON, ARENEON_NINJASK_PYTHONPATH and ARENEON_NINJASK_DATA (as the CI job and
// the campaign set them). The tensor audit's encoder runs in Python: on the wave path (the loop records each decision's whole-query digest) the writers recompute
// it through the digest port (`native-audit-port.ts`, the process of ARENEON_AUDIT_COMMAND), full by default or sampled (ARENEON_NATIVE_AUDIT), and a mismatch voids
// the attempt. The other native paths record no digest here: their audit stays off, and the summary says so (`tensor_audit.mode` "off").
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync, renameSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { type BackendAdmission, readBackendAdmission } from "@areneon/differential";
import { readInteractionClasses } from "@areneon/differential/battle";
import { NATIVE_ACTOR_PREFIXES, nativeBattleBackend, nativeServerCommand, PLAY_JUDGE, resumeStanding, type ResumeInput } from "@areneon/native-engine-bridge";
import { configuredSetHash, type Engine, type FeatureConfigs, type GenerationOptions, type NativeEarlyStart, type NativeGenerationContext, type NativeGenerationRunner, type NativeRunHost, type NativeRunSetup, type ServedPair, loadEngine, NATIVE_PROBE_FORMAT, nativeProbeBackend, type NativeProbeBackend, PINNED_NINJASK_COMMIT, type PokemonSet, privateCount, type SyntheticTeamHashes, battleBackendOf, phasedAsync, readFormTable, startPhase, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { buildRecordProblem } from "./native-build-record.ts";
import { harnessConfigs } from "./differential-mechanics.ts";
import { auditModeOf, defaultAuditPort, type DigestPort } from "./native-audit-port.ts";
import { nativeProbeRoute, readProbeLedger, type NativeProbeRoute } from "./native-probe-route.ts";
import { applyLedgerDelta, type LedgerDelta } from "./native-ledger-delta.ts";
import { type FinishedGames, type NativeGenerationInput, type PlayedStream, playNativeGeneration } from "./native-generation.ts";
import { roundTurns } from "./round-turns.ts";
import { compareRowsOnThreads } from "./rows-check.ts";
import { keptWriterThreads, writerThreads } from "./writer-pool.ts";
import { priorsDir } from "./native-rescore-priors.ts";
import { playUnitTask, unitTaskOf } from "./native-unit.ts";
import { sheetRouteData } from "./native-sheet-route.ts";
import { sheetBuild } from "./sheet-pool.ts";
import type { ProbeRowsSeen } from "./native-rows-shadow.ts";
import { checkFeaturesServed, probeBackendOf } from "./native-features-config.ts";
import { type NativeBackend, nativeHost } from "./native-host.ts";
import { DAMAGE_AWARE_POLICY_ID } from "./native-wave-request.ts";
import { type PlayUnits, playUnits } from "./native-units.ts";
import { allowedProcessors, splitProcessors } from "./processors.ts";
import { DEFAULT_ROUTED, PYTHON_THREADS, routedCores, threadBudget, type ThreadBudget, TOTAL_THREADS } from "./native-wave-budget.ts";
import { WaveCounters } from "./native-wave-counters.ts";
import { nativeWaveRefusals } from "./native-wave-eligible.ts";
import { type WaveBackendOptions, type WaveHost, waveBackend } from "./native-wave-host.ts";
import { keepRefusedGame, REFUSED_GAMES, type RefusedGamesPlace } from "./refused-games.ts";
import { processWaveHost } from "./native-wave-process.ts";
import { ringWaveHost } from "./native-wave-ring.ts";
import { ReplayPool } from "./native-wave-pool.ts";
import { runRingHost } from "./native-wave-run-ring.ts";
import type { WaveSampling } from "./native-wave-request.ts";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));

export class NativeRunError extends Error {
  override name = "NativeRunError";
}

const need = (name: string): string => {
  const value = process.env[name];
  if (value === undefined || value === "") throw new NativeRunError(`${name} names the built native module and is not set`);
  return value;
};

const commandList = (name: string, what: string): string[] => {
  const text = process.env[name];
  if (text === undefined || text === "") throw new NativeRunError(`${name} names the ${what} and is not set`);
  let list: unknown;
  try {
    list = JSON.parse(text);
  } catch {
    list = null;
  }
  if (!Array.isArray(list) || list.length === 0 || !list.every((item) => typeof item === "string")) throw new NativeRunError(`${name} is a JSON list of strings: the program, then its arguments`);
  return list as string[];
};

/**
 * The wave host of the composition root. By default the in-process host: `ARENEON_WAVE_HOST_COMMAND` is a JSON list, the program and its arguments (one Python process plays the wave).
 * With `workers` (`--native-workers`) the service-and-workers host instead: `ARENEON_WAVE_SERVICE_COMMAND` is the JSON list of the per-GPU inference service's program and its fixed
 * arguments (the networks, the format export, `--worker-bin`), and the host starts that service with `workers` Rust game workers per attempt. The two hosts answer the same request with the same records.
 * The run config's `max_turns` reaches the host in each wave request. Either host serves `pair`, the generation's own checkpoints, which are added to the command: a command that names
 * another checkpoint, or seeds its own weights, is refused, because the generation would be played with weights that are not the ones its records name.
 */
export function defaultWaveHost(workers: number | undefined, pair: ServedPair, env: NodeJS.ProcessEnv = process.env): WaveHost {
  const name = workers === undefined ? "ARENEON_WAVE_HOST_COMMAND" : "ARENEON_WAVE_SERVICE_COMMAND";
  const list = commandList(name, workers === undefined ? "wave host program" : "inference service program");
  const args = [...list.slice(1), ...pairArguments(name, list, pair)];
  return workers === undefined ? processWaveHost({ command: list[0] as string, args }) : ringWaveHost({ command: list[0] as string, args: [...args, ...rinvCacheArguments(list, env)], workers });
}

const names = (command: readonly string[], flag: string): boolean => command.some((arg) => arg === flag || arg.startsWith(`${flag}=`));

/** The flags that name the generation's checkpoints, for a host command that may name them itself but only the same ones. */
function pairArguments(name: string, command: readonly string[], pair: ServedPair): string[] {
  if (names(command, "--seeded-config")) throw new NativeRunError(`${name} seeds its own weights (--seeded-config): a generation is played with its own checkpoints`);
  for (const role of ["preview", "battle"] as const) {
    const flag = `--${role}`;
    const named = command.flatMap((arg, index) => (arg === flag ? [command[index + 1]] : arg.startsWith(`${flag}=`) ? [arg.slice(flag.length + 1)] : []));
    if (named.some((id) => id !== pair[role])) throw new NativeRunError(`${name} names a ${flag} checkpoint that is not the generation's: leave the checkpoints out of the command`);
  }
  return ["--run-dir", pair.run_dir, "--preview", pair.preview, "--battle", pair.battle];
}

/**
 * The run-lifetime host of a `--session` (`--service-lifetime run`): one inference service and `workers` Rust workers for the whole run, from the same service command
 * as `defaultWaveHost`, serving the checkpoints of `run_dir`. It is given
 * every generation's pair, so a command that names any checkpoint, or seeds its own weights, is refused. `begin` reloads it between generations and hands the runner the host to play the generation on.
 */
export function defaultRunHost(workers: number, run: { run_dir: string; next_round_early?: boolean }, env: NodeJS.ProcessEnv = process.env): NativeRunHost {
  const list = commandList("ARENEON_WAVE_SERVICE_COMMAND", "inference service program");
  const fixed = ["--preview", "--battle", "--seeded-config"].find((flag) => names(list, flag));
  if (fixed !== undefined) throw new NativeRunError(`ARENEON_WAVE_SERVICE_COMMAND gives ${fixed}: the run's service is given each generation's own checkpoints`);
  const host = runRingHost({ command: list[0] as string, args: [...list.slice(1), ...rinvCacheArguments(list, env)], workers, run_dir: run.run_dir });
  return {
    warm: (first) => host.warm(first),
    // After a service that was lost in play the run is on Showdown: there is nothing to reload. If it were asked for a game all the same, that attempt fails again.
    begin: run.next_round_early === true ? roundTurns(host) : async (next) => (host.lost_in_play ? { handle: host.wave } : { handle: host.wave, served: await host.begin(next) }),
    check: () => {
      if (!host.lost_in_play) host.check();
    },
    close: () => host.close(),
  };
}

/** The launcher of a run with `--native-units`: every unit has a device and a part of the processors, and counts on its part of the run's threads. */
export function unitsHost(wave: NonNullable<NativeGenerationContext["native_wave"]> & { units: number }, run: NativeRunSetup, env: NodeJS.ProcessEnv = process.env, allowed: readonly number[] = allowedProcessors()): PlayUnits {
  const { units, routed = DEFAULT_ROUTED, unit_threads: total = TOTAL_THREADS } = wave;
  const command = run.unit_command as NonNullable<NativeRunSetup["unit_command"]>;
  // Not below what a budget needs for its other parts and one thread of the engine.
  const threads = (writers: number): number => Math.max(Math.floor(total / units), PYTHON_THREADS + writers + routedCores(routed) + 1);
  return playUnits({ units, command: (kind, writers) => command(kind, threads(writers)), devices: unitDevices(units, env), processors: splitProcessors(allowed, units), worker_python: run.worker_python as string, env });
}

/** What each unit sees as CUDA_VISIBLE_DEVICES: one of the devices this process may use. An empty list means no GPU for anybody. */
export function unitDevices(units: number, env: NodeJS.ProcessEnv): string[] {
  const visible = env.CUDA_VISIBLE_DEVICES;
  if (visible === undefined || visible === "") return Array.from({ length: units }, (_, unit) => (visible === undefined ? String(unit) : ""));
  const devices = visible.split(",").map((device) => device.trim());
  if (devices.length < units) throw new NativeRunError("CUDA_VISIBLE_DEVICES names fewer devices than the run has play units: each needs its own");
  return devices.slice(0, units);
}

/** The wave host of a process whose units play: it is asked for no game. */
const idleHost: WaveHost = { play: () => { throw new NativeRunError("the play units play the games of this run"); }, close: () => Promise.resolve() };

/** Where the inference services of a machine keep their passed start-up checks when nothing says otherwise. */
export const DEFAULT_RINV_CACHE = join(ROOT, ".tmp", "rinv-cache");

/**
 * The cache flag the service is started with. The service's own command wins when it names `--rinv-cache`, then `ARENEON_RINV_CACHE` (an empty value turns the cache off);
 * with neither, the cache is `DEFAULT_RINV_CACHE`. A cached result is adopted only under its exact key, so sharing the directory between runs is safe.
 */
export const rinvCacheArguments = (command: readonly string[], env: NodeJS.ProcessEnv): string[] => (command.includes("--rinv-cache") || env.ARENEON_RINV_CACHE !== undefined ? [] : ["--rinv-cache", DEFAULT_RINV_CACHE]);


/** The seats the audit checks: the run's own policy seats (an Episode's `behaviour_policy_id` is the run's policy id or its routed one), the decisions it trains on. */
export const auditedSeat = (policy_id: string, routed_policy_id?: string): ((side: string) => boolean) => (side) => side === policy_id || (routed_policy_id !== undefined && side === routed_policy_id);

/** Wall-clock seconds, the generation's event clock. */
export const nowSeconds = (): number => Math.floor(Date.now() / 1000);

/** The native probe process of the pinned fork commit, named by ARENEON_NINJASK_PROBE and ARENEON_NINJASK_DATA (as the CI job and the campaign set them). It starts on its first query. */
export function defaultProbeBackend(engine: Engine, config: TrainingRunConfig): NativeProbeBackend {
  const bin = need("ARENEON_NINJASK_PROBE");
  // The binary is held to its build record before anything can start it: `<root>/target/release/ninjask-probe`, `<root>/build.json` names the clean pinned fork commit.
  const problem = buildRecordProblem(dirname(dirname(dirname(bin))), PINNED_NINJASK_COMMIT);
  if (problem !== null) throw new NativeRunError(`the native probe binary ${problem}`);
  const configs = harnessConfigs(engine);
  return nativeProbeBackend(engine, { config: configs.oracle, snapshot: configs.snapshot, command: { bin, dex: `${need("ARENEON_NINJASK_DATA")}/format/${config.format_id}.json` }, backend_commit: PINNED_NINJASK_COMMIT });
}

/**
 * What is wrong with a probe ledger file's text for the live native probe (the pinned fork commit, the backend format, the pinned engine's commit and, when
 * named, the admission hash), as a rule sentence, or null when the runner would accept it. The harness arm `mb` asks it before it starts anything.
 */
export function probeLedgerProblem(text: string, admissionHash: string | null): string | null {
  try {
    readProbeLedger(text, loadEngine(process.env.SHOWDOWN_DIR || undefined), { backend_format: NATIVE_PROBE_FORMAT, backend_commit: PINNED_NINJASK_COMMIT }, admissionHash === null ? {} : { admission_hash: admissionHash });
    return null;
  } catch (error) {
    return (error as Error).message.split("\n")[0] as string;
  }
}

/** The probe-rows shadow's counts over a process's attempts (M-B PD): the native games sampled, their Episodes, those with no usable sidecar, the rows compared, the differing Episodes and the time it took. Integers. */
export interface RowsShadowTotals {
  games: number;
  episodes: number;
  without_sidecar: number;
  rows: number;
  differences: number;
  ms: number;
}
/** Add one attempt's probe-rows shadow counts to a process's totals. */
export function addRowsSeen(totals: RowsShadowTotals, seen: ProbeRowsSeen): void {
  totals.games += seen.games;
  totals.episodes += seen.episodes;
  totals.without_sidecar += seen.without_sidecar;
  totals.rows += seen.rows;
  totals.differences += seen.differences.length;
  totals.ms += seen.ms;
}
const noRowsShadow = (): RowsShadowTotals => ({ games: 0, episodes: 0, without_sidecar: 0, rows: 0, differences: 0, ms: 0 });

/** What a router's generation shares out, as one log line (integers and rule words only; the top reasons, never a query, a team or a seed). */
export function probeStatsLine(route: NativeProbeRoute, rows: RowsShadowTotals = noRowsShadow()): string {
  const { by_kind, by_reason, ...counts } = { ...route.drain(), frames: route.summary().frames, restarts: route.summary().restarts };
  const top = Object.entries(by_reason).sort(([a, x], [b, y]) => y - x || (a < b ? -1 : 1)).slice(0, 10);
  return `native probe: ${JSON.stringify({ ...counts, by_kind, by_reason: Object.fromEntries(top), rows_shadow: rows })}`;
}

/**
 * The native generation runner. `probe_batch` is the batched mechanics call of the candidate features' seam (default: the pinned engine's own
 * probe, inline). With the run's `native_probe` opt-in (`--native-probe-ledger`) the composition root builds the native probe backend
 * (`probe_backend`, default the real process), reads the ledger (fail closed), plays the generation through the ledger-aware router
 * (`native-probe-route.ts`: admitted queries to the native probe, everything else and every abstention to the pinned probe, so the rows are
 * the pinned-only rows), logs the share it answered (`log`, default stderr) and closes the backend, on success and on failure.
 */
export const nativeRunnerWith = (ports: { wave_host?: (budget: ThreadBudget) => WaveHost; audit?: () => DigestPort; probe_batch?: NonNullable<GenerationOptions["probe_batch"]>; probe_backend?: (engine: Engine, config: TrainingRunConfig) => NativeProbeBackend; run_host?: (workers: number, run: { run_dir: string }) => NativeRunHost; log?: (line: string) => void } = {}): NativeGenerationRunner => {
  const run = async (context: NativeGenerationContext): ReturnType<NativeGenerationRunner> => {
  if (context.native_wave !== undefined) {
    const refused = nativeWaveRefusals({ config: context.config });
    if (refused.length > 0) throw new NativeRunError(refused.join("; "));
    // The divergence tripwire cannot be skipped: a wave generation without its batch-1 worker plays nothing.
    if (context.batch1 === undefined) throw new NativeRunError("a native-wave generation re-scores a sample of its decisions on a batch-1 worker, and none was given");
    if (context.native_probe !== undefined) throw new NativeRunError("the native probe router is not served on the wave path: the wave host answers its own rows");
  }
  if (context.native_probe === undefined) return playGeneration(context, ports.probe_batch, undefined, ports.wave_host, ports.audit);
  if (ports.probe_batch !== undefined) throw new NativeRunError("the native probe router and a probe_batch of the caller are two answers to one query: give one");
  let text: string;
  try {
    text = readFileSync(context.native_probe.ledger, "utf8");
  } catch {
    throw new NativeRunError("the native probe ledger file cannot be read");
  }
  const native = (ports.probe_backend ?? defaultProbeBackend)(context.engine, context.config);
  let route: NativeProbeRoute | undefined;
  const totals = noRowsShadow();
  const onRows = addRowsSeen.bind(null, totals);
  try {
    const ledger = readProbeLedger(text, context.engine, native, context.native_probe.admission_hash === undefined ? {} : { admission_hash: context.native_probe.admission_hash });
    route = nativeProbeRoute({ native, ledger });
    return await playGeneration(context, route.probe_batch, onRows, ports.wave_host, ports.audit);
  } finally {
    // The share is logged even for a failed generation, and the native child never outlives it.
    try {
      if (route !== undefined) (ports.log ?? ((line) => void process.stderr.write(`${line}\n`)))(probeStatsLine(route, totals));
    } finally {
      native.close();
    }
  }
  };
  // A host started before the pool was read is ended with the run, whether or not the run used it.
  return Object.assign(async (context: NativeGenerationContext): ReturnType<NativeGenerationRunner> => {
    try {
      return await run(context);
    } finally {
      await context.early?.cancel();
    }
  }, { start: (wave: NonNullable<NativeGenerationContext["native_wave"]>, pair: ServedPair): NativeEarlyStart | undefined => startEarly(wave, pair, ports.wave_host), ...(ports.wave_host === undefined ? { run_host: (wave: NonNullable<NativeGenerationContext["native_wave"]>, found: NativeRunSetup): NativeRunHost => (wave.units === undefined ? (ports.run_host ?? defaultRunHost)(wave.workers as number, found) : unitsHost({ ...wave, units: wave.units }, found)) } : {}) });
};

/** The service host of the default wiring, started while the caller reads the team pool; the injected hosts of the tests and the in-process host start when their play does. */
function startEarly(wave: NonNullable<NativeGenerationContext["native_wave"]>, pair: ServedPair, injected: unknown): NativeEarlyStart | undefined {
  if (injected !== undefined || wave.workers === undefined) return undefined;
  let host: WaveHost;
  try {
    host = defaultWaveHost(wave.workers, pair);
  } catch {
    return undefined; // the run builds its host again and fails with the same words, in its own order
  }
  host.warm?.();
  let closing: Promise<void> | undefined;
  return { handle: host, cancel: () => (closing ??= Promise.resolve(host.close())) };
}

/** The root ledger the session's process last read, with the text it was read from. */
let heldRoot: { key: string; root: BackendAdmission } | undefined;

/** Forgets the held root: what a restarted process holds. */
export function forgetRoot(): void {
  heldRoot = undefined;
}

/**
 * The root ledger a standing carries, read as a ledger. One process plays every generation of a run and each generation's standing carries the same root, so the
 * schema check, the evidence checks and the rest of the reader run once. The key is the whole text of the ledger and the engine's commit, never a time: a ledger
 * that differs by a byte, or another commit, is read in full again and fails the reader's own `AdmissionError`; nothing of a failed read is kept. Every
 * caller gets the held ledger itself, which the reader froze: nobody can change it, and its hash is taken once.
 */
export function readRootOnce(ledger: BackendAdmission, commit: string): BackendAdmission {
  const key = `${commit}\n${JSON.stringify(ledger)}`;
  if (heldRoot?.key !== key) {
    heldRoot = undefined;
    readRootOnce.reads++;
    heldRoot = { key, root: readBackendAdmission(ledger, { showdown_commit: commit }) };
  }
  return heldRoot.root;
}
readRootOnce.reads = 0;

/** The wave block of a generation's native summary (outside every hash): the thread budget, the G-c/G-d counters and what the host reported (`host_stats`, `stages` in ns). */
export const waveSummary = (budget: ThreadBudget, counters: WaveCounters) => ({ routed_processes: budget.routed_processes, threads: budget, stats: counters.snapshot(), ...counters.hostReport() });

/** How the policy seats choose, from the run config: a generation samples, at the config's temperature and truncation (ADR-023 section 1). */
export const waveSampling = (config: TrainingRunConfig): WaveSampling => {
  const play = config.generation.play as { temperature_ppm?: number; truncation?: { min_ppm: number } } | undefined;
  return { mode: "sample", temperature_ppm: play?.temperature_ppm ?? 1_000_000, truncation_min_ppm: play?.truncation?.min_ppm ?? 0 };
};

/** The server commands of the run's formats (the closed one, and the open one of a run with `sheet_regimes`), read once. */
const commandsOf = (config: TrainingRunConfig, command: (format: string) => ReturnType<typeof nativeServerCommand>): Map<string, ReturnType<typeof nativeServerCommand>> =>
  new Map([config.format_id, ...(config.sheet_regimes === undefined ? [] : [config.sheet_regimes.open_format])].map((format) => [format, command(format)]));

/** The damage row check of a generation on `threads` threads, each with the engine and the feature set of this process. */
const rowsOnThreads = (threads: number, engine: Engine, config: TrainingRunConfig, features: FeatureConfigs, known_synthetic: SyntheticTeamHashes): NonNullable<NativeGenerationInput["compare_rows"]> => {
  const spec = { config, showdown_commit: engine.commit, feature_set_hash: configuredSetHash(engine, features), known_synthetic: [...known_synthetic] };
  return (episodes, dir) => compareRowsOnThreads(threads, spec, episodes, dir);
};

/** A thread for each writer, which have the engine, the feature set and the teams of this process; with `keep` the process keeps them from generation to generation. */
const writersOnThreads = (writers: number, engine: Engine, config: TrainingRunConfig, features: FeatureConfigs | undefined, known_synthetic: SyntheticTeamHashes, keep: boolean): NonNullable<NativeGenerationInput["writer_threads"]> => {
  const spec = { config, showdown_commit: engine.commit, feature_set_hash: features === undefined ? null : configuredSetHash(engine, features), known_synthetic: [...known_synthetic] };
  return () => (keep ? keptWriterThreads(writers, spec) : writerThreads(writers, spec));
};

/** The commit of this repository that plays. */
const headOf = (dir: string): string => execFileSync("git", ["-C", dir, "rev-parse", "HEAD"], { encoding: "utf8" }).trim();
/** Leaves word of a written stream or of finished games in the file the driver named (`played` or `finished` of the standing file), whole or not at all. */
export const wordAt = (path: string) => (word: PlayedStream | FinishedGames): void => {
  writeFileSync(`${path}.tmp`, JSON.stringify(word));
  renameSync(`${path}.tmp`, path);
};
/** Tells the driver (by the file it named) and the session that the games of an attempt are written. */
const tellFinished = (path: string | undefined, session: (() => void) | undefined) => (games: FinishedGames): void => {
  if (path !== undefined) wordAt(path)(games);
  session?.();
};
/** A share on Showdown recomputes no tensor. */
const noDigest = (): Promise<string> => Promise.reject(new NativeRunError("games on Showdown have no tensor audit"));

/** What keeps the records of a generation's refused games in `dir`. */
export function keeper({ engine, config, generation, pair, pool, policy_id }: Pick<NativeGenerationContext, "engine" | "config" | "generation" | "pair" | "pool" | "policy_id">, backend_commit: string, dir: string, env: NodeJS.ProcessEnv = process.env, kept?: (file: string) => void): NonNullable<WaveBackendOptions["keep"]> {
  const { preview, battle } = pair;
  const place: RefusedGamesPlace = {
    dir,
    engine,
    run: { run_key: config.seeds.run_key, generation, backend_commit, networks: { preview, battle }, max_turns: config.generation.max_turns, module_sha256: () => playedModule(env) },
    known_synthetic: pool.known_synthetic,
    ...(pool.private === undefined ? {} : { others: new Set(pool.hashes.slice(pool.teams.length - privateCount(pool))) }),
    log: (line) => void process.stderr.write(`${line}\n`),
    ...(kept === undefined ? {} : { kept }),
  };
  return (seen, entry, attempt) => {
    const seat = (player: "p1" | "p2"): string => (entry.opponent !== "self" && entry.policy_seat !== player ? entry.opponent.policy_id : policy_id);
    const team = (player: "p1" | "p2"): PokemonSet[] => pool.teams[entry.teams[player]] as PokemonSet[];
    return keepRefusedGame(place, { attempt, format_id: entry.format_id ?? config.format_id, seed: entry.seed, seats: { p1: seat("p1"), p2: seat("p2") }, teams: { p1: team("p1"), p2: team("p2") } }, seen);
  };
}

/** SHA-256 of the worker program that the service command names (`--worker-bin`); null when there is none: another host plays then. */
function playedModule(env: NodeJS.ProcessEnv): string | null {
  const list = env.ARENEON_WAVE_SERVICE_COMMAND === undefined ? [] : (JSON.parse(env.ARENEON_WAVE_SERVICE_COMMAND) as string[]);
  const at = list.indexOf("--worker-bin");
  const program = at < 0 ? list.find((word) => word.startsWith("--worker-bin="))?.slice("--worker-bin=".length) : list[at + 1];
  return program === undefined ? null : createHash("sha256").update(readFileSync(program)).digest("hex");
}

async function playGeneration(context: NativeGenerationContext, probe_batch: GenerationOptions["probe_batch"], on_probe_rows?: (seen: ProbeRowsSeen) => void, wave_host?: (budget: ThreadBudget) => WaveHost, audit_port?: () => DigestPort): ReturnType<NativeGenerationRunner> {
  const { engine, config, generation, out } = context;
  const backend = battleBackendOf(config);
  if (backend === undefined) throw new NativeRunError("the run config declares no native battle backend");
  const state = context.state as ResumeInput & { last_committed: number; ledger_delta?: LedgerDelta | null; writers?: number; threads?: number; audit?: string; parallel_checks?: boolean; check_processes?: number; rows_check_threads?: number; writer_threads?: boolean; keep_writer_threads?: boolean; early_checks?: boolean; rescore_every_graph?: boolean; played?: string; finished?: string };
  /** The files of the records that are kept of refused games. */
  const refused = new Set<string>();
  // A play unit is asked for one share; the ledger in force comes with the task, revisions included.
  const task = unitTaskOf(state);
  // A run's record names the probe its config names, so a host that would not ask that probe plays nothing. A unit's share on Showdown asks the pinned one, as Showdown play always does.
  if (context.native_wave === undefined && task?.order.play.kind !== "showdown" && probeBackendOf(config) !== undefined) throw new NativeRunError("the run config names a native probe, which only a native wave serves");
  if (context.native_wave !== undefined && wave_host === undefined && config.model.encoder.options?.candidate_features !== undefined) checkFeaturesServed(engine, config, context.native_wave.workers === undefined ? undefined : commandList("ARENEON_WAVE_SERVICE_COMMAND", "inference service program"));
  const standingEnded = startPhase("play", "standing");
  const root = readRootOnce(task?.standing.ledger ?? state.ledger, engine.commit);
  // The ledger in force: the root with the run-time revocations the driver kept (the log holds only their hash, which resumeStanding checks).
  const ledger = task !== undefined || state.ledger_delta === undefined || state.ledger_delta === null ? root : applyLedgerDelta(root, state.ledger_delta);
  const standing = task === undefined ? resumeStanding({ ...state, ledger }) : { ...task.standing, ledger };
  standingEnded();
  const hostsEnded = startPhase("play", "start_helpers");
  const forms = readFormTable(JSON.parse(readFileSync(join(ROOT, "fixtures/showdown", config.format_id, "form-table.json"), "utf8")), { showdown_commit: engine.commit, format_id: config.format_id });
  const classes = readInteractionClasses(JSON.parse(readFileSync(join(ROOT, "config/differential/battle-interaction-classes.v1.json"), "utf8")));
  const command = (format: string = config.format_id): ReturnType<typeof nativeServerCommand> => nativeServerCommand({ repoRoot: ROOT, python: need("ARENEON_NINJASK_PYTHON"), module: need("ARENEON_NINJASK_PYTHONPATH"), data: need("ARENEON_NINJASK_DATA"), format, threads: state.threads });
  const writers = state.writers ?? 2;
  if (state.keep_writer_threads === true && state.writer_threads !== true) throw new NativeRunError("only a run that writes its games in threads of their own can keep those threads");
  if (state.writer_threads === true && context.sheet !== undefined) throw new NativeRunError("a run that reads opponent sheet blocks cannot write its games in threads of their own");
  const checkProcesses = state.check_processes ?? 1;
  const wave = context.native_wave;
  // The wave path (ADR-032 section 7): the thread budget leaves the Rust pool what the Python host, the writers and the routed processes do not take.
  const computed = wave === undefined ? undefined : threadBudget({ writers, routed: wave.routed ?? DEFAULT_ROUTED, ...(wave.unit_threads === undefined ? {} : { total: wave.unit_threads }) });
  // `--native-threads` replaces the Rust pool's share of the budget. Operational: no hashed record or identity reads it (the budget enters the summary's wave block only).
  const budget = computed === undefined || wave?.threads === undefined ? computed : { ...computed, rust: wave.threads };
  const counters = new WaveCounters();
  // The wave path is always audited (ADR-032 section 5.4): the setting and the digest port are settled before any host starts, so a run with no audit plays nothing.
  // The driver's schedule (`audit` of the standing) names this generation's setting; without one it is the environment's.
  const setting = budget === undefined ? undefined : auditModeOf(state.audit === undefined ? process.env : { ARENEON_NATIVE_AUDIT: state.audit });
  // Each writer waits for its own digests, so each has a process.
  const auditPort = budget === undefined ? undefined : (audit_port?.() ?? defaultAuditPort(writers));
  let waveHost: WaveHost | undefined;
  let host: NativeBackend | undefined;
  try {
    // The wave host starts before the backend is built: whatever throws on the way, the host is closed below.
    waveHost = budget === undefined ? undefined : wave?.units !== undefined ? idleHost : wave_host === undefined ? (context.early?.handle as WaveHost | undefined) ?? defaultWaveHost(wave?.workers, context.pair) : wave_host(budget);
    // The forced-mode server command is read now, so a missing variable fails before the first game, not in the shadow check.
    host =
      budget === undefined || waveHost === undefined
        ? nativeHost({ engine, command: command(), backend_commit: backend.backend_commit, format_id: config.format_id, teams: context.pool.teams, max_turns: config.generation.max_turns })
        : waveBackend({
            host: waveHost,
            engine,
            format_id: config.format_id,
            teams: context.pool.teams,
            max_turns: config.generation.max_turns,
            backend_commit: backend.backend_commit,
            policy_id: context.policy_id,
            threads: budget.rust,
            team_hashes: context.pool.hashes,
            sampling: waveSampling(config),
            inference_env_path: resolve(out, "inference-env.json"),
            ...(config.sheet_regimes === undefined ? {} : { open_format: config.sheet_regimes.open_format }),
            // Each format's engine reads its own export: the commands are read now (a missing variable fails before the first game), the engines are built when the shadow asks.
            natural: ((commands) => (format: string): ReturnType<typeof nativeBattleBackend> => nativeBattleBackend(engine, { command: commands.get(format) ?? command(format), backend_commit: backend.backend_commit, mode: "natural", judge: PLAY_JUDGE }))(commandsOf(config, command)),
            forced: ((commands) => (format: string): ReturnType<typeof nativeBattleBackend> => nativeBattleBackend(engine, { command: commands.get(format) ?? command(format), backend_commit: backend.backend_commit, mode: "forced", judge: "all" }))(commandsOf(config, command)),
            counters,
            keep: keeper(context, backend.backend_commit, task?.refused_games ?? join(out, REFUSED_GAMES), process.env, (file) => void refused.add(file)),
            yields: state.parallel_checks === true,
            ...(checkProcesses === 1 ? {} : { replays: new ReplayPool(checkProcesses, { showdown_commit: engine.commit, backend_commit: backend.backend_commit, commands: Object.fromEntries(commandsOf(config, command)) }) }),
          });
    const sheet = sheetRouteData(config);
    const common = {
      options: {
        engine,
        config,
        generation,
        policy_id: context.policy_id,
        client: context.client,
        ...(context.peers === undefined ? {} : { peers: [...context.peers] }),
        pool: context.pool,
        ...(context.features === undefined ? {} : { features: context.features }),
        ...(context.sheet === undefined ? {} : { sheet: context.sheet }),
        ...(context.on_sheet_counts === undefined ? {} : { on_sheet_counts: context.on_sheet_counts }),
        ...(context.sheet_clock === undefined ? {} : { sheet_clock: context.sheet_clock }),
        ...(probe_batch === undefined ? {} : { probe_batch }),
        ...(context.seam?.on_seam_stats === undefined ? {} : { on_seam_stats: context.seam.on_seam_stats }),
      },
      routed_policy_id: context.routed_policy_id,
      // The wave host seats the admitted damage-aware@v3 natively (MC-DA); every other host plays only the router's default actors.
      ...(waveHost === undefined ? {} : { native_actors: [...NATIVE_ACTOR_PREFIXES, DAMAGE_AWARE_POLICY_ID] }),
      // A run whose encoder reads `opponent_sheet`: the router also screens the entities the blocks can ask about.
      ...(sheet === undefined ? {} : { sheet }),
      standing,
      backend: host,
      forms,
      classes,
      writers,
      // As many threads build sheet blocks as writers wait for them; a session keeps them for its later generations.
      ...(context.sheet === undefined ? {} : { sheet_build: await sheetBuild(config, writers, generation) }),
    };
    hostsEnded();
    const audited = auditedSeat(context.policy_id, context.routed_policy_id);
    // The two checkpoints this process plays with are those of the generation before.
    const pair = { of_generation: generation - 1, preview: context.pair.preview, battle: context.pair.battle };
    if (task !== undefined) {
      const { order } = task;
      if (order.play.kind === "native" && auditPort === undefined) throw new NativeRunError("a play unit plays its native shares with --native-wave");
      await playUnitTask({ ...common, task: { ...task, standing }, pair, code_commit: headOf(ROOT), environment_path: resolve(out, "inference-env.json"), service_environment: () => waveHost?.environment?.(), service_started: () => waveHost?.started?.() === true, scratch: join(out, "replay"), priors_dir: priorsDir(out, order.attempt), refused_games: () => [...refused], audit: { digest: auditPort?.digest ?? noDigest, seat: audited } });
      return { training_set_hash: "", examples: 0, summary: budget === undefined ? {} : { wave: waveSummary(budget, counters) } };
    }
    const shares = wave?.units === undefined ? undefined : (context.early?.handle as PlayUnits).generation({ generation, out, pair, policy_id: context.policy_id, routed_policy_id: context.routed_policy_id, code_commit: headOf(ROOT), state: { last_committed: state.last_committed, writers: state.writers, threads: state.threads, audit: state.audit } });
    const ran = await playNativeGeneration({
      ...common,
      out,
      root_ledger: root,
      ...(state.played === undefined ? {} : { on_played: wordAt(state.played) }),
      ...(state.finished === undefined && context.on_games_written === undefined ? {} : { on_finished: tellFinished(state.finished, context.on_games_written) }),
      now: nowSeconds,
      last_committed: state.last_committed,
      // The audited seats are the run's own policy seats: the decisions it trains on.
      ...(auditPort === undefined || setting === undefined ? {} : { audit: { ...setting, digest: auditPort.digest, seat: audited } }),
      ...(on_probe_rows === undefined ? {} : { on_probe_rows }),
      // On the wave path every generation scores a sample of its decisions again on the batch-1 worker (the runner refused a wave context without one).
      ...(budget === undefined ? {} : { rescore: { worker: context.batch1 as NonNullable<typeof context.batch1>, every_graph: state.rescore_every_graph === true }, parallel_checks: state.parallel_checks === true, check_processes: checkProcesses, ...(state.early_checks === true ? { early_checks: true } : {}) }),
      // One part runs in this process, unless the checks run at once: it would give the others no turn, so it has a thread then.
      ...((checkProcesses === 1 && state.parallel_checks !== true) || context.features === undefined ? {} : { compare_rows: rowsOnThreads(state.rows_check_threads ?? checkProcesses, engine, config, context.features, context.pool.known_synthetic) }),
      // A number of its own for the row check: its threads then start when the last native game is written.
      ...(state.rows_check_threads === undefined || context.features === undefined ? {} : { early_rows: true }),
      ...(state.writer_threads === true ? { writer_threads: writersOnThreads(writers, engine, config, context.features, context.pool.known_synthetic, state.keep_writer_threads === true) } : {}),
      ...(shares === undefined ? {} : { shares }),
    });
    shares?.finish();
    return { training_set_hash: ran.result.training_set_hash, examples: ran.result.set.examples, summary: budget === undefined ? ran.summary : { ...ran.summary, wave: waveSummary(budget, counters), ...(shares === undefined ? {} : { units: shares.reports }) } };
  } finally {
    await phasedAsync("play", "close_helpers", async () => {
      try {
        await (host ?? waveHost)?.close();
      } finally {
        await auditPort?.close();
      }
    });
  }
};

export const nativeGenerationRunner: NativeGenerationRunner = nativeRunnerWith();
