// The M-C measurement window's two gates (#1539, docs/training-run.md section 13, "The M-C measurement window"):
//
//   preconditions   refuse to start unless the checkout, the pins, the ledgers and the seat admission, the machine and the run config are as the
//                   window needs them (`checkPreconditions` over facts the CLI collects; every failure is listed, not just the first);
//   verdict         read the harness's records of a finished window, refuse a void or incomplete one, and give the ratio of the native wave
//                   arm to the Showdown baseline against the ADR-031 floor and target (`evaluateWindow`).
//
// The floor, the target, the slice list and the window's shape are reviewed data (`config/throughput/mc-window.json`, read by `readWindowPlan`),
// not constants here. Nothing in this file measures anything or touches the arms, and it imports no backend or ledger reader: the ledgers' headers
// are read as plain JSON, and the damage-aware record is verified by the admission tool's own `verify` command (its exit code is a fact given here).
import { createHash } from "node:crypto";
import { jcs, type Json, type ThroughputRecord } from "@areneon/showdown-bridge";
import { type GenerationFacts, generationChecks } from "./generation-facts.ts";
import { medianInt } from "./summary.ts";
import { hostChecks, type HostFacts } from "./window-host.ts";
import { readStartup, renderStartup, type Startup } from "./startup.ts";

export class WindowPlanError extends Error {
  override name = "WindowPlanError";
}

/** The fields every window plan format carries. */
export interface WindowPlanV3 {
  format: "mc-window/3";
  floor_permille: number;
  target_permille: number;
  floor_source: string;
  slices: { id: string; pr: number }[];
  repeats: number;
  min_games: number;
  min_decisions: number;
  native_threads: number[];
  /** The Rust game workers of every native run: 0 plays through the in-process wave host, N from 1 to 999 through the inference service and N `areneon-wave-worker` processes. It is part of the plan and its hash: a run with another count is not of this plan. */
  native_workers: number;
  game_processes: number[];
  max_game_processes: number;
  min_free_ram_gib: number;
  /** The audit mode every native run of the window plays under: `sampled:<stride>` (ADR-032 section 5.4 steady state) or `full` (an admission or correctness run). */
  audit_mode: string;
  /** The ADR-032 section 5.4 floor of a sampled audit: a native run checks at least max(`audit_min_share_permille` of its decisions, `audit_min_decisions`). */
  audit_floor_source: string;
  audit_min_share_permille: number;
  audit_min_decisions: number;
}

/**
 * The window plan of format `mc-window/4`: the fields of `mc-window/3` (`min_games` and `min_decisions` now bind the total of a run's warm generations) and the shape of a run of generations.
 * Every native run is one cold generation and `generations.warm` warm ones; the verdict reads them one by one (`evaluateGenerationWindow`).
 */
export interface WindowPlanV4 extends Omit<WindowPlanV3, "format"> {
  format: "mc-window/4";
  generations: { cold: number; warm: number };
  /** The game slots of each Rust worker the inference service is started with (`--slots` of its command); the command in force must carry exactly this count. */
  service_slots: number;
  /** The games each generation of a native run plays through the native play itself (not routed to Showdown); fewer voids the run. */
  min_native_games_per_generation: number;
  /** The battle shadow of a native generation checks at least max(`shadow_min_share_permille` of its native games, `shadow_min_games`), with no difference. */
  shadow_min_share_permille: number;
  shadow_min_games: number;
  /** The seat shadow every native run plays under, set explicitly: its sampling rate in parts per million and its seed. */
  seat_shadow: { rate_ppm: number; seed: number };
  /** The ceilings of a native run's cold generation, in ms: its fixed CPU (cold CPU less the warm generations' median CPU per game over the cold games) and its fixed wall time (likewise); `cold_fixed_wall_ms_max` bounds the cold FIXED wall, not the cold generation's whole wall time. */
  cold_fixed_cpu_ms_max: number;
  cold_fixed_wall_ms_max: number;
  /** A long run restarts its loop this often; the amortised ratio charges one cold fixed CPU per restart. */
  restart_hours: number;
  /** The run lengths, in generations, the amortised ratio is given at besides one window's own generations and `planned_run_generations`. */
  amortised_generations: number[];
  /** A run's reaped CPU and the sum of its generations' CPU may differ by at most this share of the reaped CPU, in parts per thousand, or this many ms, whichever is larger; a run beyond it is void. */
  cpu_tolerance_permille: number;
  cpu_tolerance_floor_ms: number;
  /** The generations of the separate full-audit cost run. */
  full_audit_cost_generations: number;
  /** How long one generation of a run (or the session's end) may take before the run is void, in minutes. */
  generation_timeout_minutes: number;
  /** The generations of the real run, for the amortised ratio and K1. */
  planned_run_generations: number;
  /** The K1 pass line of the amortised ratio at `planned_run_generations`, in parts per thousand. */
  amortised_floor_permille: number;
  /** The optimisations both arms share in this window, named in the record. */
  shared_improvements: string[];
}

export type WindowPlan = WindowPlanV3 | WindowPlanV4;

const KEYS_V3 = ["format", "floor_permille", "target_permille", "floor_source", "slices", "repeats", "min_games", "min_decisions", "native_threads", "native_workers", "game_processes", "max_game_processes", "min_free_ram_gib", "audit_mode", "audit_floor_source", "audit_min_share_permille", "audit_min_decisions"];
const KEYS_V4 = [...KEYS_V3, "generations", "service_slots", "min_native_games_per_generation", "shadow_min_share_permille", "shadow_min_games", "seat_shadow", "cold_fixed_cpu_ms_max", "cold_fixed_wall_ms_max", "restart_hours", "amortised_generations", "planned_run_generations", "amortised_floor_permille", "shared_improvements", "cpu_tolerance_permille", "cpu_tolerance_floor_ms", "full_audit_cost_generations", "generation_timeout_minutes"];
/** The most game slots a worker takes (`--slots` of the service). */
export const MAX_SERVICE_SLOTS = 1024;
/** The most workers a run takes (`--native-workers` of the play script). */
export const MAX_NATIVE_WORKERS = 999;
const isObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
const isCount = (value: unknown, min = 1): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= min;
const isCounts = (value: unknown): value is number[] => Array.isArray(value) && value.length > 0 && value.every((v) => isCount(v)) && new Set(value).size === value.length;

/** The window plan, closed: an unknown or missing field, a non-integer or a floor above the target is refused. */
export function readWindowPlan(text: string): WindowPlan {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    throw new WindowPlanError("the window plan is not JSON");
  }
  const plan = value as Record<string, unknown>;
  if (typeof value !== "object" || value === null || Array.isArray(value)) throw new WindowPlanError("the window plan is an object");
  if (plan.format !== "mc-window/3" && plan.format !== "mc-window/4") throw new WindowPlanError("the window plan is of an unknown format");
  const keys = plan.format === "mc-window/4" ? KEYS_V4 : KEYS_V3;
  if (Object.keys(plan).length !== keys.length || !keys.every((key) => key in plan)) throw new WindowPlanError("the window plan has exactly its fields");
  const slices = plan.slices;
  const slicesOk = Array.isArray(slices) && slices.length > 0 && slices.every((s) => typeof s === "object" && s !== null && Object.keys(s).length === 2 && typeof (s as { id: unknown }).id === "string" && isCount((s as { pr: unknown }).pr));
  const counts = ["floor_permille", "target_permille", "repeats", "min_games", "min_decisions", "max_game_processes", "min_free_ram_gib", "audit_min_share_permille", "audit_min_decisions"].every((key) => isCount(plan[key]));
  if (!slicesOk || !counts || typeof plan.floor_source !== "string" || typeof plan.audit_floor_source !== "string" || !isCounts(plan.native_threads) || !isCounts(plan.game_processes)) throw new WindowPlanError("the window plan's fields are whole numbers, a source and a list of slices");
  if (typeof plan.native_workers !== "number" || !Number.isSafeInteger(plan.native_workers) || plan.native_workers < 0 || plan.native_workers > MAX_NATIVE_WORKERS) throw new WindowPlanError(`the window plan's native_workers is a whole number from 0 (the in-process wave host) to ${MAX_NATIVE_WORKERS}`);
  if ((plan.floor_permille as number) > (plan.target_permille as number)) throw new WindowPlanError("the window plan's floor is above its target");
  if (typeof plan.audit_mode !== "string" || plan.audit_mode === "") throw new WindowPlanError("the window plan names its audit mode, full or sampled:<stride>");
  try {
    auditModeOf(plan.audit_mode);
  } catch {
    throw new WindowPlanError("the window plan's audit mode is full or sampled:<stride>, never off");
  }
  if (plan.format === "mc-window/4") checkGenerationFields(plan);
  return plan as unknown as WindowPlan;
}

/** The fields `mc-window/4` adds: whole numbers, one cold generation, two native-thread points, a seat shadow of a rate and a seed, and the shared improvements named. */
function checkGenerationFields(plan: Record<string, unknown>): void {
  const generations = plan.generations;
  const shape = isObject(generations) && Object.keys(generations).length === 2 && generations.cold === 1 && isCount(generations.warm);
  const shadow = plan.seat_shadow;
  const shadowOk = isObject(shadow) && Object.keys(shadow).length === 2 && isCount(shadow.rate_ppm) && shadow.rate_ppm <= 1_000_000 && isCount(shadow.seed, 0);
  const counts = ["min_native_games_per_generation", "shadow_min_share_permille", "shadow_min_games", "cold_fixed_cpu_ms_max", "cold_fixed_wall_ms_max", "restart_hours", "planned_run_generations", "amortised_floor_permille", "cpu_tolerance_permille", "cpu_tolerance_floor_ms", "full_audit_cost_generations", "generation_timeout_minutes"].every((key) => isCount(plan[key]));
  if (!isCount(plan.service_slots) || plan.service_slots > MAX_SERVICE_SLOTS) throw new WindowPlanError(`the window plan's service_slots is a whole number of slots from 1 to ${MAX_SERVICE_SLOTS}`);
  if (!shape || !shadowOk || !counts) throw new WindowPlanError("the window plan's generations are one cold and a number of warm, its seat shadow a rate and a seed, the rest whole numbers");
  if ((plan.cpu_tolerance_permille as number) > 1000 || (plan.full_audit_cost_generations as number) < 1 || (plan.generation_timeout_minutes as number) < 1) throw new WindowPlanError("the window plan's CPU tolerance is at most 1000 parts per thousand, its cost run has a generation and its generation timeout a minute");
  if ((plan.shadow_min_share_permille as number) > 1000) throw new WindowPlanError("the window plan's shadow share is at most 1000 parts per thousand");
  if ((plan.repeats as number) % 2 === 0) throw new WindowPlanError("the window plan's repeats are odd, so each setting has a median run");
  const lengths = plan.amortised_generations;
  if (!Array.isArray(lengths) || !lengths.every((v) => isCount(v)) || new Set(lengths).size !== lengths.length || lengths.some((v: number) => v < 1 + (generations as { warm: number }).warm)) throw new WindowPlanError("the window plan's amortised generations are distinct whole run lengths, none shorter than one window's generations");
  if ((plan.native_threads as number[]).length !== 2) throw new WindowPlanError("the window plan sweeps the native threads over two points");
  if ((plan.planned_run_generations as number) < 1 + (generations as { warm: number }).warm) throw new WindowPlanError("the window plan's planned run is shorter than one window's generations");
  const improvements = plan.shared_improvements;
  if (!Array.isArray(improvements) || !improvements.every((s) => typeof s === "string" && s !== "")) throw new WindowPlanError("the window plan's shared improvements are a list of names");
}

export interface Check {
  name: string;
  ok: boolean;
  detail: string;
}

/** What the CLI read of the machine and the checkout; texts are file contents, `null` is a file that is not there. */
export interface Facts {
  git: { branch: string | null; clean: boolean; head: string; subjects: readonly string[]; showdown_gitlink: string; ninjask_gitlink: string; seat_backend_is_ancestor: boolean | null };
  pinned: { showdown: string; ninjask: string };
  /** `build.json` of the native module the window uses. */
  module_build: { fork_commit: string; fork_clean: boolean } | null;
  /** The wave host's Python extension (`make native-loop-py`) is built where the window reads it. */
  wave_extension: boolean;
  /** The Rust game workers and the inference service a plan with `native_workers` above 0 plays through (read where the wave host's extension is installed, and from `ARENEON_WAVE_SERVICE_COMMAND`). */
  wave_workers: {
    /** `areneon-wave-worker` is a regular executable file beside the extension (`loop-py/bin`). */
    worker_ready: boolean;
    /** `build.json` of that install: the fork commit the artifact was built for and the worker file it names. */
    build: { fork_commit: string; worker: string } | null;
    /** The service command (`ARENEON_WAVE_SERVICE_COMMAND`): its list, or null when it is unset or not a JSON list of strings. */
    service_command: readonly string[] | null;
    /** The service command's `--worker-bin` is that very worker file. */
    service_worker_is_ours: boolean;
  };
  battle_form: string | null;
  battle_ledger: string | null;
  probe_ledger: string | null;
  /** The damage-aware seat's admission record: its backend commit, and the exit code and last line of the admission tool's `verify` over it. */
  seat: { backend_commit: string | null; verify: { code: number; detail: string } | null };
  /** The exit code of `throughput-bench.ts guard` (0: every condition holds) and its last output line. */
  guard: { code: number; detail: string };
  l1_pid: number | null;
  l1_alive: boolean | null;
  game_processes: number;
  mem_available_kib: number;
  other_runs: readonly string[];
  run_config: unknown;
  audit_mode: string | undefined;
  /** A `mc-window/4` plan's own facts: the two checkpoints, the seat shadow's configuration and the service command (`generation-facts.ts`). */
  generation?: GenerationFacts;
  /** A `mc-window/4` plan's host facts: the engine and native builds, the wave worker's identity and the GPU (`window-host.ts`). */
  host?: HostFacts;
}

const pass = (name: string, detail: string): Check => ({ name, ok: true, detail });
const fail = (name: string, detail: string): Check => ({ name, ok: false, detail });
const attempt = (name: string, ok: string, body: () => string): Check => {
  try {
    return pass(name, body() || ok);
  } catch (error) {
    return fail(name, (error as Error).message);
  }
};

const at = (value: unknown, ...path: string[]): unknown => path.reduce<unknown>((v, key) => (isObject(v) ? v[key] : undefined), value);

/** The audit mode a shell would run under: `full` when ARENEON_NATIVE_AUDIT is unset (the run's own default), `sampled:<stride>` for a chosen stride; `off` and anything else are refused. */
export function auditModeOf(value: string | undefined): string {
  const mode = value === undefined || value === "" ? "full" : value;
  if (mode === "full" || /^sampled:[1-9][0-9]{0,8}$/.test(mode)) return mode;
  throw new Error(`the audit mode is full or sampled:<stride>, never off`);
}

/** The `audit_stride` an ArmReport carries for an audit mode: 0 for full, the stride for sampled:<stride>. */
export const auditStrideOf = (mode: string): number => (mode === "full" ? 0 : Number(mode.slice("sampled:".length)));

/** The hash of a window plan (SHA-256 of its JCS): a change of any field, the audit mode included, is a new plan hash, which the journal and the verdict carry. */
export const planHashOf = (plan: WindowPlan): string => createHash("sha256").update(jcs(plan as unknown as Json)).digest("hex");

interface LedgerHeader {
  backend?: { backend_commit?: unknown; backend_format?: unknown };
  showdown_commit?: unknown;
  tier?: unknown;
  corpora?: unknown;
  admission_hash?: unknown;
}

/** The header line of a ledger or routing form (JSON lines), as plain data. */
function headerOf(text: string, what: string): LedgerHeader {
  try {
    const first = JSON.parse(text.slice(0, text.indexOf("\n") < 0 ? undefined : text.indexOf("\n"))) as { header?: LedgerHeader };
    if (isObject(first.header)) return first.header;
  } catch {
    // falls through to the refusal
  }
  throw new Error(`${what} does not start with a header line`);
}

const SECTION = { entity: "entities", pair: "pairs", revoked: "revoked" } as const;

/** `admission_hash` of a ledger's lines: SHA-256 of the JCS of the ledger (the header with its entities, pairs and revocations), as the ledger tool defines it. */
function ledgerHash(text: string): string {
  const [first, ...rest] = text.split("\n").filter((line) => line !== "");
  const ledger: Record<string, unknown> = { ...headerOf(`${first ?? ""}\n`, "the full ledger"), entities: [], pairs: [], revoked: [] };
  for (const line of rest) {
    const row = JSON.parse(line) as Record<string, unknown>;
    const kind = Object.keys(row)[0] as keyof typeof SECTION;
    if (Object.keys(row).length !== 1 || SECTION[kind] === undefined) throw new Error("a ledger line is not an entity, a pair or a revocation");
    (ledger[SECTION[kind]] as unknown[]).push(row[kind]);
  }
  return createHash("sha256").update(jcs(ledger as unknown as Json)).digest("hex");
}

/** Why the run config's native backend is not the full ledger's, or null. Names the rule, never a value. A ledger that the "battle ledger" check already refuses is that check's fault alone: the entry is then held to its own shape only. */
function backendProblem(runConfig: unknown, ledgerText: string | null, ledgerOk: boolean): string | null {
  const backends = at(runConfig, "generation", "backends");
  if (!Array.isArray(backends) || backends.length === 0) return "the run config declares no native battle backend (generation.backends)";
  if (backends.length !== 1) return "the run config must declare exactly one generation.backends entry";
  const entry = backends[0] as unknown;
  if (!isObject(entry) || entry.kind !== "battle-native") return "the generation.backends entry is not of kind battle-native";
  if (entry.tier !== "full") return "the generation.backends entry is not of the full tier";
  if (entry.routing_format !== 2) return "the generation.backends entry's routing_format is not 2";
  if (ledgerText === null || !ledgerOk) return null;
  const header = headerOf(ledgerText, "the full ledger");
  if (entry.backend_format !== header.backend?.backend_format || entry.backend_commit !== header.backend?.backend_commit) return "the generation.backends entry's backend_format and backend_commit are not the full ledger's";
  if (entry.admission_hash !== ledgerHash(ledgerText)) return "the generation.backends entry's admission_hash is not the full ledger's";
  return null;
}

/** The routing form keeps the identity of each corpus (id, kind, battles, actor mix); the full ledger's corpora carry more (hashes, tallies). Same corpora: same count, and every field of the form's corpus equal in the ledger's. */
function sameCorpora(form: unknown[], ledger: unknown): boolean {
  return Array.isArray(ledger) && ledger.length === form.length && form.every((corpus, i) => isObject(corpus) && isObject(ledger[i]) && Object.entries(corpus).every(([key, value]) => JSON.stringify((ledger[i] as Record<string, unknown>)[key]) === JSON.stringify(value)));
}

const GIB_KIB = 1024 * 1024;

/** The service command's module: the process the harness counts as `wave_service`. */
export const SERVICE_MODULE = "areneon_ml.native_play.service";
/** The worker file as the artifact's `loop-py/build.json` names it. */
export const WORKER_FILE = "bin/areneon-wave-worker";

/** The two checks of the Rust workers: the worker binary is the pinned artifact's, and the service command is set. A plan without workers needs neither. */
function workerChecks(plan: WindowPlan, facts: Facts): Check[] {
  if (plan.native_workers === 0) return [pass("wave workers", "the plan plays through the in-process wave host (native_workers 0)"), pass("wave service", "not used (native_workers 0)")];
  const { wave_workers: w, pinned, module_build: module } = facts;
  const worker = !w.worker_ready
    ? fail("wave workers", "areneon-wave-worker is not an executable file beside the wave host's extension (scripts/fetch-native-module.sh installs it at .tmp/loop-py/bin from the CI-built artifact)")
    : w.build === null || w.build.worker !== WORKER_FILE
      ? fail("wave workers", "the worker's install has no build.json naming bin/areneon-wave-worker")
      : w.build.fork_commit !== pinned.ninjask || module === null || w.build.fork_commit !== module.fork_commit
        ? fail("wave workers", `the worker was built for fork commit ${w.build.fork_commit.slice(0, 8)}, not the native module's and the pinned ${pinned.ninjask.slice(0, 8)}`)
        : pass("wave workers", `areneon-wave-worker is of the native module's artifact (fork commit ${pinned.ninjask.slice(0, 8)}), ${plan.native_workers} per run`);
  const command = w.service_command;
  const service = command === null || command.length === 0
    ? fail("wave service", "ARENEON_WAVE_SERVICE_COMMAND is not set to a JSON list of strings: the service's program, then its fixed arguments")
    : !command.includes(SERVICE_MODULE)
      ? fail("wave service", `ARENEON_WAVE_SERVICE_COMMAND does not run ${SERVICE_MODULE}`)
      : !w.service_worker_is_ours
        ? fail("wave service", "ARENEON_WAVE_SERVICE_COMMAND's --worker-bin is not the areneon-wave-worker checked above")
        : pass("wave service", `ARENEON_WAVE_SERVICE_COMMAND runs ${SERVICE_MODULE} with that worker`);
  return [worker, service];
}

/** Every precondition of the window as one check each, in the runbook's order. */
export function checkPreconditions(plan: WindowPlan, facts: Facts): Check[] {
  const checks: Check[] = [];
  const { git } = facts;
  checks.push(git.branch === "main" ? pass("branch", "the checkout is on main") : fail("branch", `the checkout is on ${git.branch ?? "no branch"}, not main`));
  checks.push(git.clean ? pass("clean tree", "no uncommitted change") : fail("clean tree", "the working tree has uncommitted changes"));
  const missing = plan.slices.filter((slice) => !git.subjects.some((subject) => subject.includes(`(#${slice.pr})`)));
  checks.push(missing.length === 0 ? pass("slices", `all ${plan.slices.length} M-C slices are in main's history`) : fail("slices", `main lacks ${missing.map((s) => `${s.id} (#${s.pr})`).join(", ")}`));

  const { showdown, ninjask } = facts.pinned;
  checks.push(
    git.showdown_gitlink === showdown && git.ninjask_gitlink === ninjask
      ? pass("pins", `Showdown ${showdown.slice(0, 8)} and the ninjask fork ${ninjask.slice(0, 8)}: the submodules equal the constants`)
      : fail("pins", `the submodule commits (Showdown ${git.showdown_gitlink.slice(0, 8)}, fork ${git.ninjask_gitlink.slice(0, 8)}) differ from the pinned ones (${showdown.slice(0, 8)}, ${ninjask.slice(0, 8)})`),
  );
  const build = facts.module_build;
  checks.push(
    build === null
      ? fail("module build", "the built native module has no build.json (run scripts/fetch-native-module.sh)")
      : build.fork_commit === ninjask && build.fork_clean
        ? pass("module build", "the native module is built from the pinned fork commit, clean")
        : fail("module build", `the native module is of fork commit ${build.fork_commit.slice(0, 8)}${build.fork_clean ? "" : " (not clean)"}, not the pinned ${ninjask.slice(0, 8)}`),
  );

  checks.push(facts.wave_extension ? pass("wave extension", "the wave host's Python extension is built") : fail("wave extension", "the wave host's Python extension is not built (scripts/fetch-native-module.sh installs it at .tmp/loop-py from the CI-built artifact)"));
  checks.push(...workerChecks(plan, facts));
  checks.push(
    facts.battle_form === null
      ? fail("battle ledger", "the battle routing form is missing")
      : attempt("battle ledger", "", () => {
          const form = headerOf(facts.battle_form as string, "the routing form");
          if (form.backend?.backend_commit !== ninjask || form.showdown_commit !== showdown) throw new Error("the routing form is not of the pinned fork and Showdown commits");
          if (form.tier !== "full") throw new Error("the routing form is not of the full tier");
          if (facts.battle_ledger === null) throw new Error("the full battle ledger is missing (fetch it with the ledger asset tool, which holds its hash)");
          const ledger = headerOf(facts.battle_ledger, "the full ledger");
          if (ledger.backend?.backend_commit !== ninjask || ledger.showdown_commit !== showdown || ledger.tier !== "full") throw new Error("the full ledger is not of the pinned commits and the full tier");
          if (!Array.isArray(form.corpora) || form.corpora.length === 0 || !sameCorpora(form.corpora, ledger.corpora)) throw new Error("the full ledger's corpora are not the routing form's");
          if (typeof form.admission_hash !== "string" || !/^[0-9a-f]{64}$/.test(form.admission_hash)) throw new Error("the routing form names no admission hash");
          if (ledgerHash(facts.battle_ledger) !== form.admission_hash) throw new Error("the full ledger's admission hash is not the routing form's");
          return `full-tier battle ledger ${form.admission_hash.slice(0, 8)} for the pins, hash recomputed`;
        }),
  );

  checks.push(
    facts.probe_ledger === null
      ? fail("probe ledger", "the native probe ledger is missing")
      : attempt("probe ledger", "", () => {
          const ledger = headerOf(facts.probe_ledger as string, "the probe ledger");
          if (ledger.backend?.backend_commit !== ninjask || ledger.showdown_commit !== showdown) throw new Error("the probe ledger is not of the pinned fork and Showdown commits");
          return "probe ledger for the pins";
        }),
  );

  const { seat } = facts;
  checks.push(
    seat.backend_commit === null || seat.verify === null
      ? fail("damage-aware admission", "the damage-aware seat's admission record is missing or unreadable (the window waits for the 200,000-decision admission at the new pin)")
      : seat.verify.code !== 0
        ? fail("damage-aware admission", `the admission tool refuses the record at these pins: ${seat.verify.detail}`)
        : git.seat_backend_is_ancestor !== true
          ? fail("damage-aware admission", "the admitted seat's commit is not in this checkout's history")
          : pass("damage-aware admission", `damage-aware@v3 admitted at the pins: ${seat.verify.detail}`),
  );

  checks.push(facts.guard.code === 0 ? pass("idle guard", facts.guard.detail) : fail("idle guard", `throughput-bench guard exited ${facts.guard.code}: ${facts.guard.detail}`));
  if (facts.l1_pid === null) checks.push(fail("l1 stopped", "give --l1-pid: l1 is stopped by its PID and the check confirms it is gone"));
  else checks.push(facts.l1_alive === false ? pass("l1 stopped", `no process ${facts.l1_pid}`) : fail("l1 stopped", `process ${facts.l1_pid} is still alive: stop l1 by that PID first`));
  checks.push(facts.game_processes <= plan.max_game_processes ? pass("game processes", `${facts.game_processes} running, at most ${plan.max_game_processes}`) : fail("game processes", `${facts.game_processes} game processes running, more than ${plan.max_game_processes}`));
  checks.push(
    facts.mem_available_kib >= plan.min_free_ram_gib * GIB_KIB
      ? pass("free RAM", `${(facts.mem_available_kib / GIB_KIB).toFixed(1)} GiB available, at least ${plan.min_free_ram_gib} GiB`)
      : fail("free RAM", `${(facts.mem_available_kib / GIB_KIB).toFixed(1)} GiB available, below ${plan.min_free_ram_gib} GiB`),
  );
  checks.push(facts.other_runs.length === 0 ? pass("no other work", "no other run, training, test or benchmark process") : fail("no other work", `other work is running: ${facts.other_runs.slice(0, 3).join("; ")}`));

  const games = at(facts.run_config, "generation", "games");
  const options = at(facts.run_config, "model", "encoder", "options");
  const featureKeys = isObject(options) ? ["candidate_features", "opponent_sheet"].filter((key) => key in options) : [];
  // A generation of a `mc-window/4` window is the config's `generation.games`: it must reach the plan's native games per generation (the plan's size, not the whole window's).
  const sizeMin = plan.format === "mc-window/4" ? plan.min_native_games_per_generation : plan.min_games;
  const baselines = at(facts.run_config, "generation", "baseline_games");
  const damageAwareNeeded = plan.format !== "mc-window/4"; // a window of generations plays the training loop's game mix, which seats no damage-aware baseline
  const damageAware = !damageAwareNeeded || (Array.isArray(baselines) && baselines.some((b) => isObject(b) && b.actor === "damage-aware" && b.policy_id === "damage-aware@v3"));
  const backendFault = backendProblem(facts.run_config, facts.battle_ledger, checks.find((c) => c.name === "battle ledger")?.ok === true);
  checks.push(
    isObject(facts.run_config) && typeof games === "number" && games >= sizeMin && featureKeys.length === 0 && damageAware && backendFault === null
      ? pass("run config", `generation.games ${games} (at least ${sizeMin}), features off, damage-aware@v3 among the baseline games, the native backend entry is the full ledger's`)
      : fail(
          "run config",
          featureKeys.length > 0
            ? `the run config turns features on (${featureKeys.join(", ")}): the go/no-go baseline is features-off`
            : typeof games === "number" && games >= sizeMin && backendFault !== null && damageAware
              ? backendFault
            : typeof games === "number" && games >= sizeMin
              ? "the baseline games lack damage-aware@v3: the first window includes the damage-aware seat"
              : `generation.games is not a number of at least ${sizeMin}`,
        ),
  );
  checks.push(
    attempt("audit mode", "", () => {
      const mode = auditModeOf(facts.audit_mode);
      if (mode !== plan.audit_mode) throw new Error(`ARENEON_NATIVE_AUDIT is ${mode} (unset means full) but the window plan's audit mode is ${plan.audit_mode}: export ARENEON_NATIVE_AUDIT=${plan.audit_mode}`);
      return `ARENEON_NATIVE_AUDIT is ${mode}, the plan's audit mode`;
    }),
  );
  if (plan.format === "mc-window/4") checks.push(...generationChecks(plan, facts.generation), ...hostChecks(plan, facts.pinned, facts.host));
  return checks;
}

export type WindowStatus = "go" | "no-go" | "void" | "incomplete";

export interface ArmPoint {
  /** `game_processes` or `native_threads` of the point. */
  value: number;
  runs: number;
  rate_median: number | null;
  gpu_rate_median: number | null;
}

export interface WindowVerdict {
  status: WindowStatus;
  reasons: string[];
  baseline: ArmPoint[];
  native: ArmPoint[];
  /** The native point with the highest median rate, the baseline point it is compared to (the faster one), and the ratio of the two in parts per thousand. */
  best_native: ArmPoint | null;
  reference: ArmPoint | null;
  ratio_permille: number | null;
  ratio_by_baseline_permille: { game_processes: number; ratio_permille: number | null }[];
  floor_permille: number;
  target_permille: number;
  /** The plan's audit mode, the decisions the native runs audited (summed) and, where the runs carry it, the audit's own time in ms (reported, never gated; the cost of a full audit is read here). */
  audit_mode: string;
  audited_decisions: number;
  audit_ms: number | null;
  /** The plan's Rust workers per native run (0: the in-process wave host). */
  native_workers: number;
}

const param = (record: ThroughputRecord, name: string): number | null => {
  const found = record.report.arm.parameters.find((p) => p.name === name)?.value;
  return typeof found === "number" ? found : null;
};

/** The audit's own ArmReport parameters of a native wave run: the stride (0 is full), the decisions it checked and the decisions it could have checked (the native games' decisions of the audited seats, the audit's own filter); `audit_ms` is optional. */
const AUDIT_PARAMS = ["audit_checked", "audit_eligible", "audit_stride"] as const;
/** The counts a native wave run's ArmReport carries of its shadow checks (the generation's and the damage-aware seats'): a window with any above 0, or without them, is void. */
const SHADOW_PARAMS = ["seat_shadow_differences", "seat_shadow_missing_reports", "seat_shadow_reference_errors", "shadow_count_mismatches", "shadow_differences", "shadow_reference_errors", "shadow_unsampled"] as const;

/**
 * The verdict of a finished window. A window is void when any run is void, was not idle, played under the protocol's size, or the runs are not
 * of one pool, config, commit and engine pin, or a native run's ArmReport shows a shadow difference or reference error above 0 or none at all (a void window is journaled and re-run, never judged); it is incomplete while a point of the plan
 * has fewer valid runs than the plan's repeats; otherwise the best native median over the faster baseline median is the ratio, and it is a go
 * at or above the floor. A GPU-hour rate is reported where the records carry one; it is not a gate.
 */
export function evaluateWindow(plan: WindowPlan, records: readonly ThroughputRecord[]): WindowVerdict {
  if (plan.format !== "mc-window/3") throw new WindowPlanError("a mc-window/4 plan is judged over generation reports (evaluateGenerationWindow), not one record per run");
  const reasons: string[] = [];
  const baselineRuns = records.filter((r) => r.report.arm.id === "showdown");
  const nativeRuns = records.filter((r) => r.report.arm.id === "native-wave");
  const stray = records.filter((r) => r.report.arm.id !== "showdown" && r.report.arm.id !== "native-wave");
  for (const r of stray) reasons.push(`${r.run_id}: arm ${r.report.arm.id} is not part of the M-C window`);
  for (const r of records) {
    if (!r.valid) reasons.push(`${r.run_id}: void (${r.void_reasons.join(", ")})`);
    else if (r.conditions.mode !== "idle") reasons.push(`${r.run_id}: run in ${r.conditions.mode} mode, never a gate figure`);
    else if (r.report.counts.games < plan.min_games || r.report.counts.decisions < plan.min_decisions) reasons.push(`${r.run_id}: ${r.report.counts.games} games and ${r.report.counts.decisions} decisions, below the protocol's ${plan.min_games} and ${plan.min_decisions}`);
  }
  for (const r of nativeRuns) {
    const values = SHADOW_PARAMS.map((name) => [name, param(r, name)] as const);
    if (values.some(([, v]) => v === null)) reasons.push(`${r.run_id}: the ArmReport has no ${SHADOW_PARAMS.join(", ")}`);
    else for (const [name, v] of values) if (v !== 0) reasons.push(`${r.run_id}: ${name} is ${v}, not 0`);
  }
  const stride = auditStrideOf(plan.audit_mode);
  let audited = 0;
  let auditMs: number | null = null;
  for (const r of nativeRuns) {
    const [checked, eligible, own] = [param(r, "audit_checked"), param(r, "audit_eligible"), param(r, "audit_stride")];
    if (checked === null || eligible === null || own === null) reasons.push(`${r.run_id}: the ArmReport has no ${AUDIT_PARAMS.join(", ")}: the audit mode of the run is unknown`);
    else if (own !== stride) reasons.push(`${r.run_id}: audited in ${own === 0 ? "full" : `sampled:${own}`} mode, but the window plan's audit mode is ${plan.audit_mode}`);
    else if (checked === 0) reasons.push(`${r.run_id}: no decision was audited`);
    else {
      // A sampled audit checks at least max(its share of the decisions it could audit (the native games' decisions of the audited seats, not the games routed to Showdown), the minimum count); a full audit is every decision, so it has no such floor.
      const floor = Math.max(Math.ceil((eligible * plan.audit_min_share_permille) / 1000), plan.audit_min_decisions);
      if (stride > 0 && checked < floor) reasons.push(`${r.run_id}: ${checked} decisions audited, below the sampled audit's floor of ${floor} (${plan.audit_floor_source})`);
      else audited += checked;
    }
    const ms = param(r, "audit_ms");
    if (ms !== null) auditMs = (auditMs ?? 0) + ms;
  }
  const seen = new Set<string>();
  for (const r of records) {
    if (seen.has(r.run_id)) reasons.push(`${r.run_id}: the run id appears twice (a copied record)`);
    seen.add(r.run_id);
  }
  const identity = (name: string, pick: (r: ThroughputRecord) => string): void => {
    if (new Set(records.map(pick)).size > 1) reasons.push(`the runs differ in ${name}: not comparable`);
  };
  identity("pool_hash", (r) => String(r.report.plan.pool_hash));
  identity("config_hash", (r) => String(r.report.plan.config_hash));
  identity("commit", (r) => r.code.commit);
  identity("engine_pin", (r) => r.code.engine_pin);
  for (const r of nativeRuns) {
    // A run without the parameter played through the in-process host.
    const own = param(r, "native_workers") ?? 0;
    if (own !== plan.native_workers) reasons.push(`${r.run_id}: played with ${own} native workers, but the window plan's native_workers is ${plan.native_workers}`);
  }
  for (const r of records) {
    const name = r.report.arm.id === "showdown" ? "game_processes" : r.report.arm.id === "native-wave" ? "native_threads" : null;
    const allowed = r.report.arm.id === "showdown" ? plan.game_processes : plan.native_threads;
    if (name !== null && !allowed.includes(param(r, name) ?? -1)) reasons.push(`${r.run_id}: ${name} ${param(r, name) ?? "none"} is not a point of the plan`);
    else if (r.valid && r.rates.decisions_per_core_hour <= 0) reasons.push(`${r.run_id}: a rate of ${r.rates.decisions_per_core_hour} decisions per host-core-hour is not a measurement`);
  }
  const point = (group: readonly ThroughputRecord[], name: string, value: number): ArmPoint => {
    const own = group.filter((r) => r.valid && param(r, name) === value);
    return { value, runs: own.length, rate_median: medianInt(own.map((r) => r.rates.decisions_per_core_hour)), gpu_rate_median: medianInt(own.flatMap((r) => (r.rates.decisions_per_gpu_hour === null ? [] : [r.rates.decisions_per_gpu_hour]))) };
  };
  const baseline = plan.game_processes.map((gp) => point(baselineRuns, "game_processes", gp));
  const native = plan.native_threads.map((t) => point(nativeRuns, "native_threads", t));
  const empty = { baseline, native, best_native: null, reference: null, ratio_permille: null, ratio_by_baseline_permille: [], floor_permille: plan.floor_permille, target_permille: plan.target_permille, audit_mode: plan.audit_mode, audited_decisions: audited, audit_ms: auditMs, native_workers: plan.native_workers };
  if (reasons.length > 0) return { status: "void", reasons, ...empty };
  for (const [kind, points] of [["Showdown baseline game_processes", baseline], ["native-wave native_threads", native]] as const) {
    for (const p of points) if (p.runs < plan.repeats) reasons.push(`${kind} ${p.value}: ${p.runs} valid runs of ${plan.repeats}`);
  }
  if (reasons.length > 0) return { status: "incomplete", reasons, ...empty };
  const best = native.reduce((a, b) => ((b.rate_median as number) > (a.rate_median as number) ? b : a));
  const reference = baseline.reduce((a, b) => ((b.rate_median as number) > (a.rate_median as number) ? b : a));
  const ratio = (a: ArmPoint, b: ArmPoint): number | null => ((b.rate_median as number) === 0 ? null : Math.floor(((a.rate_median as number) * 1000) / (b.rate_median as number)));
  const ratio_permille = ratio(best, reference);
  return {
    status: ratio_permille !== null && ratio_permille >= plan.floor_permille ? "go" : "no-go",
    reasons: [],
    baseline,
    native,
    best_native: best,
    reference,
    ratio_permille,
    ratio_by_baseline_permille: baseline.map((b) => ({ game_processes: b.value, ratio_permille: ratio(best, b) })),
    floor_permille: plan.floor_permille,
    target_permille: plan.target_permille,
    audit_mode: plan.audit_mode,
    audited_decisions: audited,
    audit_ms: auditMs,
    native_workers: plan.native_workers,
  };
}

const x = (permille: number | null): string => (permille === null ? "n/a" : `${Math.floor(permille / 1000)}.${String(permille % 1000).padStart(3, "0")}x`);
const num = (value: number | null): string => (value === null ? "n/a" : value.toLocaleString("en-US"));

/** The journal text of a verdict. */
export function renderVerdict(verdict: WindowVerdict, plan: WindowPlan): string {
  const head: Record<WindowStatus, string> = {
    go: "**GO**: the best native wave median is at or above the floor.",
    "no-go": "**NO-GO**: the best native wave median is below the floor.",
    void: "**WINDOW VOID**: no verdict is given; journal the reasons, keep the output directory and re-run the window.",
    incomplete: "**INCOMPLETE**: a point of the window has too few valid runs; no verdict is given.",
  };
  const lines = ["# M-C window verdict", "", head[verdict.status], ""];
  if (verdict.reasons.length > 0) lines.push(...verdict.reasons.map((reason) => `- ${reason}`), "");
  const table = (title: string, name: string, points: readonly ArmPoint[]): string[] => [
    `## ${title}`, "", `| ${name} | valid runs | decisions per host-core-hour, median | decisions per GPU-hour, median |`, "| --- | --- | --- | --- |",
    ...points.map((p) => `| ${p.value} | ${p.runs} | ${num(p.rate_median)} | ${num(p.gpu_rate_median)} |`), "",
  ];
  lines.push(...table("Showdown baseline (features off, today's loop)", "game processes", verdict.baseline), ...table("Native wave arm", "native threads", verdict.native));
  if (verdict.best_native !== null && verdict.reference !== null) {
    lines.push(
      `Best native point: ${verdict.best_native.value} threads. Reference baseline: ${verdict.reference.value} game processes (the faster of the two).`,
      `Ratio, decisions per host-core-hour: **${x(verdict.ratio_permille)}** against the floor ${x(verdict.floor_permille)} and the target ${x(verdict.target_permille)}${verdict.ratio_permille !== null && verdict.ratio_permille >= verdict.target_permille ? " (target met)" : ""}.`,
      `Against each baseline: ${verdict.ratio_by_baseline_permille.map((r) => `${r.game_processes} processes ${x(r.ratio_permille)}`).join(", ")}.`,
      "",
    );
  }
  lines.push(`Native workers per run: ${verdict.native_workers === 0 ? "0 (the in-process wave host)" : `${verdict.native_workers} (the inference service and ${verdict.native_workers} Rust game workers, their CPU counted with the rest of the tree)`}.`, "");
  lines.push(
    `Audit mode: ${verdict.audit_mode}; ${num(verdict.audited_decisions)} decisions audited across the native runs${verdict.audit_ms === null ? "" : `; audit time ${num(verdict.audit_ms)} ms (reported separately, not part of a gate)`}. Plan hash: ${planHashOf(plan)}.`,
    "",
  );
  lines.push(`Floor source: ${plan.floor_source}. The ratio is the native arm's median over the Showdown baseline's on the same plan, both measured as the CPU of the whole process tree; the GPU-hour column is reported, not gated.`);
  return `${lines.join("\n")}\n`;
}

// ---- the verdict over generations (mc-window/4) ----

/** What one generation of a run reports; the launcher that fills it is not part of this file. Whole numbers only. */
export interface GenerationReport {
  /** The games the generation played, and the ones the native play itself played (0 for a Showdown run). */
  games: number;
  native_games: number;
  decisions: number;
  /** CPU of the whole process tree and wall time of the generation, in ms. */
  cpu_ms: number;
  wall_ms: number;
  /** The battle shadow's games and differences (0 for a Showdown run). */
  shadow_games: number;
  shadow_diffs: number;
  /** The audit: its stride (0 is full), the decisions it checked and the decisions it could have checked (0 for a Showdown run). */
  audit_stride: number;
  audit_checked: number;
  audit_eligible: number;
  /**
   * What the audit's digests took in ms, and beside it what building the opponent sheet blocks again took: those of every own seat of every native game, which the
   * writers build for training and the hash check whatever is audited, and a second time those of the seats the audit's floor added. It is the summary's
   * `sheet_blocks.ms`: count it once. Reported, never part of a gate; absent for a Showdown run, the second also for seats that read no opponent sheet.
   */
  audit_ms?: number;
  audit_sheet_ms?: number;
}

/** One run of an arm: its generations in order, the cold one first. `setting` is its `game_processes` (Showdown) or `native_threads` (native-wave). */
export interface GenerationRun {
  run_id: string;
  arm: "showdown" | "native-wave";
  setting: number;
  generations: GenerationReport[];
  /** What the session's end cost after the last generation, in ms (reported, never part of a generation or a gate). */
  teardown?: { cpu_ms: number; wall_ms: number };
  /** Where the cold start went, by process role and by phase (`startup.ts`; reported, never part of a gate). */
  startup?: Startup;
}

export class WindowReportError extends Error {
  override name = "WindowReportError";
}

const REPORT_FIELDS = ["games", "native_games", "decisions", "cpu_ms", "wall_ms", "shadow_games", "shadow_diffs", "audit_stride", "audit_checked", "audit_eligible"] as const;
const OPTIONAL_REPORT_FIELDS = ["audit_ms", "audit_sheet_ms"] as const;

/** The generation reports, closed: a run with a missing, extra or non-integer field is refused, not judged. */
export function readGenerationRuns(value: unknown): GenerationRun[] {
  if (!Array.isArray(value)) throw new WindowReportError("the generation reports are a list of runs");
  return value.map((run: unknown) => {
    if (!isObject(run) || Object.keys(run).length !== 4 + (run.teardown === undefined ? 0 : 1) + (run.startup === undefined ? 0 : 1) || typeof run.run_id !== "string" || (run.arm !== "showdown" && run.arm !== "native-wave") || !isCount(run.setting) || !Array.isArray(run.generations)) throw new WindowReportError("a run has exactly a run_id, an arm, a setting, its generations and optionally its teardown");
    if (run.startup !== undefined && readStartup(run.startup) === null) throw new WindowReportError(`${run.run_id}: the startup has exactly roles and phases, each entry its fields with whole numbers`);
    if (run.teardown !== undefined && (!isObject(run.teardown) || Object.keys(run.teardown).length !== 2 || !isCount(run.teardown.cpu_ms, 0) || !isCount(run.teardown.wall_ms, 0))) throw new WindowReportError(`${run.run_id}: the teardown has exactly cpu_ms and wall_ms, whole numbers`);
    for (const gen of run.generations as unknown[]) {
      const fields = isObject(gen) ? [...REPORT_FIELDS, ...OPTIONAL_REPORT_FIELDS.filter((key) => key in gen)] : [];
      if (!isObject(gen) || Object.keys(gen).length !== fields.length || !fields.every((key) => isCount(gen[key], 0))) throw new WindowReportError(`${run.run_id}: a generation has exactly ${REPORT_FIELDS.join(", ")} and optionally ${OPTIONAL_REPORT_FIELDS.join(", ")}, whole numbers`);
    }
    return run as unknown as GenerationRun;
  });
}

/** The ratios of the native arm over the Showdown baseline in parts per thousand, each from the same two settings, each arm's best by the median warm rate; `null` where the baseline rate is 0. */
export interface RatioPoint {
  permille: number | null;
  native_setting: number;
  showdown_setting: number;
  native_rate: number;
  showdown_rate: number;
}

export interface ColdRun {
  run_id: string;
  arm: "showdown" | "native-wave";
  setting: number;
  cold_cpu_ms: number;
  cold_wall_ms: number;
  fixed_cpu_ms: number;
  fixed_wall_ms: number;
  /** The run's start-up breakdown, when its record has one. */
  startup?: Startup;
}

export interface GenerationVerdict {
  status: "go" | "no-go" | "void" | "incomplete";
  reasons: string[];
  /** (i) the warm generations, (ii) all generations, (iv) the cold generation alone; (iii) is `amortised`, one entry per run length (the window's own generations, the plan's `amortised_generations` and `planned_run_generations`). */
  warm: RatioPoint | null;
  all: RatioPoint | null;
  cold: RatioPoint | null;
  amortised: ({ generations: number } & RatioPoint)[];
  cold_runs: ColdRun[];
  /** The largest cold fixed CPU and cold fixed wall of the native runs, against the plan's ceilings. */
  native_cold_fixed_cpu_ms_max: number | null;
  native_cold_fixed_wall_ms_max: number | null;
  ceilings_ok: boolean;
  k1: { warm_ok: boolean; amortised_ok: boolean; ceilings_ok: boolean; pass: boolean };
  floor_permille: number;
  target_permille: number;
  amortised_floor_permille: number;
  planned_run_generations: number;
  plan_hash: string;
}

const MS_PER_HOUR = 3_600_000n;
/** Decisions per host-core-hour from decisions and CPU ms, floored, for display only. */
const perCoreHour = (f: Frac): number => Number((f.n * MS_PER_HOUR) / f.d);
const sum = (values: readonly number[]): bigint => values.reduce((a, b) => a + BigInt(b), 0n);

/** A rate as an exact fraction (decisions over CPU ms), `d` above 0. Every gate decides on these by cross-multiplication; the floored figures are for display. */
interface Frac {
  n: bigint;
  d: bigint;
}
const cmp = (a: Frac, b: Frac): number => { const l = a.n * b.d; const r = b.n * a.d; return l < r ? -1 : l > r ? 1 : 0; };
/** The median of the fractions: the middle one of an odd count (the plan's repeats are odd and a setting has exactly that many runs, so no two are averaged). */
const median = (values: readonly Frac[]): Frac => [...values].sort(cmp)[values.length >> 1] as Frac;
/** `native` over `showdown` is at least `permille`/1000, decided exactly; false where the baseline's rate is 0. */
const atLeast = (native: Frac, showdown: Frac, permille: number): boolean => showdown.n > 0n && native.n * showdown.d * 1000n >= BigInt(permille) * showdown.n * native.d;

/**
 * The CPU (or wall) the cold generation costs beyond what its games would cost warm: cold less the MEDIAN warm cost per game times the cold games, never below 0, rounded up to a whole ms
 * (so it is within a ceiling exactly when the unrounded figure is). The median is over the warm generations' exact per-game fractions (the mean of the middle two for an even count, as an exact
 * fraction), so one slow warm generation cannot lower the fixed cost.
 */
export function coldFixed(cold: GenerationReport, warm: readonly GenerationReport[], pick: (g: GenerationReport) => number): number {
  const sorted = warm.map((g): Frac => ({ n: BigInt(pick(g)), d: BigInt(g.games) })).sort(cmp);
  const hi = sorted[sorted.length >> 1] as Frac;
  const lo = sorted[(sorted.length - 1) >> 1] as Frac;
  const mean: Frac = { n: lo.n * hi.d + hi.n * lo.d, d: 2n * lo.d * hi.d };
  const over = BigInt(pick(cold)) * mean.d - mean.n * BigInt(cold.games);
  return over <= 0n ? 0 : Number((over + mean.d - 1n) / mean.d);
}

interface RunMetrics {
  warm: Frac;
  all: Frac;
  cold: Frac;
  amortised: Map<number, Frac>;
  fixed_cpu_ms: number;
  fixed_wall_ms: number;
}

/** The rates of one run, its generations already checked: warm 2..N, all, cold, and the amortised rate of an N-generation run. */
function metricsOf(plan: WindowPlanV4, run: GenerationRun, lengths: readonly number[]): RunMetrics {
  const [cold, ...warm] = run.generations as [GenerationReport, ...GenerationReport[]];
  const decisionsOf = (gens: readonly GenerationReport[]): bigint => sum(gens.map((g) => g.decisions));
  const cpuOf = (gens: readonly GenerationReport[]): bigint => sum(gens.map((g) => g.cpu_ms));
  const fixedCpu = coldFixed(cold, warm, (g) => g.cpu_ms);
  const fixedWall = coldFixed(cold, warm, (g) => g.wall_ms);
  const [w, coldDecisions, coldCpu, warmDecisions, warmCpu, fixed, restartMs, gens] = [BigInt(warm.length), BigInt(cold.decisions), BigInt(cold.cpu_ms), decisionsOf(warm), cpuOf(warm), BigInt(fixedCpu), BigInt(plan.restart_hours) * MS_PER_HOUR, BigInt(run.generations.length)];
  const totalWall = sum(run.generations.map((g) => g.wall_ms));
  const amortised = new Map<number, Frac>();
  for (const length of lengths) {
    const n = BigInt(length);
    // N generations: one cold, N-1 at the warm mean, and a restart (one cold fixed CPU) for each restart_hours of the mean generation's wall time; every term is scaled by the warm generation count so the means stay whole numbers.
    const restarts = (n * totalWall) / (gens * restartMs);
    amortised.set(length, { n: coldDecisions * w + (n - 1n) * warmDecisions, d: coldCpu * w + (n - 1n) * warmCpu + restarts * fixed * w });
  }
  return { warm: { n: warmDecisions, d: warmCpu }, all: { n: decisionsOf(run.generations), d: cpuOf(run.generations) }, cold: { n: coldDecisions, d: coldCpu }, amortised, fixed_cpu_ms: fixedCpu, fixed_wall_ms: fixedWall };
}

/** The checks of one generation of a run; each failure is one reason. */
function checkGeneration(plan: WindowPlanV4, run: GenerationRun, index: number): string[] {
  const g = run.generations[index] as GenerationReport;
  const at = `${run.run_id} generation ${index + 1}`;
  const out: string[] = [];
  if (g.games === 0 || g.cpu_ms === 0 || g.wall_ms === 0) out.push(`${at}: ${g.games} games, ${g.cpu_ms} ms of CPU and ${g.wall_ms} ms of wall time are not a measurement`);
  if (run.arm === "showdown") {
    if (g.native_games + g.shadow_games + g.shadow_diffs + g.audit_stride + g.audit_checked + g.audit_eligible > 0) out.push(`${at}: a Showdown run reports no native, shadow or audit counts`);
    return out;
  }
  if (g.native_games > g.games) out.push(`${at}: ${g.native_games} natively played games of ${g.games} games`);
  if (g.shadow_games > g.native_games) out.push(`${at}: the battle shadow checked ${g.shadow_games} games of ${g.native_games} native games`);
  if (g.audit_checked > g.audit_eligible) out.push(`${at}: ${g.audit_checked} decisions audited of ${g.audit_eligible} eligible`);
  if (g.native_games < plan.min_native_games_per_generation) out.push(`${at}: ${g.native_games} natively played games, below ${plan.min_native_games_per_generation}`);
  const shadowFloor = Math.max(Math.ceil((g.native_games * plan.shadow_min_share_permille) / 1000), plan.shadow_min_games);
  if (g.shadow_games < shadowFloor) out.push(`${at}: the battle shadow checked ${g.shadow_games} games, below the floor of ${shadowFloor}`);
  if (g.shadow_diffs !== 0) out.push(`${at}: the battle shadow found ${g.shadow_diffs} differences, not 0`);
  const stride = auditStrideOf(plan.audit_mode);
  if (g.audit_stride !== stride) out.push(`${at}: audited in ${g.audit_stride === 0 ? "full" : `sampled:${g.audit_stride}`} mode, but the window plan's audit mode is ${plan.audit_mode}`);
  else if (g.audit_checked === 0) out.push(`${at}: no decision was audited`);
  else {
    const floor = Math.max(Math.ceil((g.audit_eligible * plan.audit_min_share_permille) / 1000), plan.audit_min_decisions);
    if (stride > 0 && g.audit_checked < floor) out.push(`${at}: ${g.audit_checked} decisions audited, below the sampled audit's floor of ${floor}`);
  }
  return out;
}

const byRunId = (a: GenerationRun, b: GenerationRun): number => (a.run_id < b.run_id ? -1 : a.run_id > b.run_id ? 1 : 0);

/**
 * The verdict of a finished mc-window/4 window over the generations of every run, the same for the runs in any order (they are sorted by run id, the reasons too). A run is void when
 * its generation count is not the plan's, its counts cannot be true (more native games than games, more shadow games than native games, more audited than eligible decisions, any
 * native, shadow or audit count on a Showdown run), the warm generations' total is under the minimums, a native generation played fewer than the plan's native games, its battle
 * shadow is under its floor or found a difference, or its audit is not the plan's; the window is void when any run is or a setting has more runs than the plan's repeats, and
 * incomplete while a setting has fewer. Otherwise each arm's best setting is chosen once, by the median warm rate, and those two settings give every ratio (warm, all generations,
 * amortised, cold) in decisions per host-core-hour. K1 passes when the warm ratio is at or above the floor, the amortised ratio at the planned run length is at or above the
 * amortised floor, and every native run's cold fixed CPU and cold fixed wall time are within their ceilings. Every one of those is decided on exact decisions and CPU ms, not on the displayed figures.
 */
export function evaluateGenerationWindow(plan: WindowPlanV4, input: readonly GenerationRun[]): GenerationVerdict {
  const runs = [...input].sort(byRunId);
  const reasons: string[] = [];
  const expected = plan.generations.cold + plan.generations.warm;
  const seen = new Set<string>();
  const perSetting = new Map<string, number>();
  for (const run of runs) {
    if (seen.has(run.run_id)) reasons.push(`${run.run_id}: the run id appears twice`);
    seen.add(run.run_id);
    const allowed = run.arm === "showdown" ? plan.game_processes : plan.native_threads;
    if (!allowed.includes(run.setting)) reasons.push(`${run.run_id}: ${run.arm === "showdown" ? "game_processes" : "native_threads"} ${run.setting} is not a point of the plan`);
    perSetting.set(`${run.arm} ${run.setting}`, (perSetting.get(`${run.arm} ${run.setting}`) ?? 0) + 1);
    if (run.generations.length !== expected) reasons.push(`${run.run_id}: ${run.generations.length} generations, not the plan's ${expected}`);
    else {
      run.generations.forEach((_, index) => reasons.push(...checkGeneration(plan, run, index)));
      const warm = run.generations.slice(plan.generations.cold);
      const [games, decisions] = [sum(warm.map((g) => g.games)), sum(warm.map((g) => g.decisions))];
      if (games < BigInt(plan.min_games) || decisions < BigInt(plan.min_decisions)) reasons.push(`${run.run_id}: the warm generations total ${games} games and ${decisions} decisions, below the protocol's ${plan.min_games} and ${plan.min_decisions}`);
    }
  }
  for (const [key, count] of perSetting) if (count > plan.repeats) reasons.push(`${key}: ${count} runs, more than the plan's ${plan.repeats}`);
  const lengths = [...new Set([plan.generations.cold + plan.generations.warm, ...plan.amortised_generations, plan.planned_run_generations])].sort((a, b) => a - b);
  const base = { floor_permille: plan.floor_permille, target_permille: plan.target_permille, amortised_floor_permille: plan.amortised_floor_permille, planned_run_generations: plan.planned_run_generations, plan_hash: planHashOf(plan) };
  const empty = { warm: null, all: null, cold: null, amortised: [], cold_runs: [], native_cold_fixed_cpu_ms_max: null, native_cold_fixed_wall_ms_max: null, ceilings_ok: false, k1: { warm_ok: false, amortised_ok: false, ceilings_ok: false, pass: false }, ...base };
  if (reasons.length > 0) return { status: "void", reasons: reasons.sort(), ...empty };
  for (const [arm, points] of [["showdown", plan.game_processes], ["native-wave", plan.native_threads]] as const) {
    for (const setting of points) {
      const own = perSetting.get(`${arm} ${setting}`) ?? 0;
      if (own < plan.repeats) reasons.push(`${arm} ${setting}: ${own} runs of ${plan.repeats}`);
    }
  }
  if (reasons.length > 0) return { status: "incomplete", reasons: reasons.sort(), ...empty };

  const metrics = new Map(runs.map((run) => [run, metricsOf(plan, run, lengths)] as const));
  const of = (arm: GenerationRun["arm"], setting: number): RunMetrics[] => runs.filter((r) => r.arm === arm && r.setting === setting).map((r) => metrics.get(r) as RunMetrics);
  // Each arm's best setting, chosen once by the median warm rate (the first of equals, in the plan's order); every ratio below uses these two.
  const best = (arm: GenerationRun["arm"], settings: readonly number[]): number => settings.reduce((a, b) => (cmp(median(of(arm, b).map((m) => m.warm)), median(of(arm, a).map((m) => m.warm))) > 0 ? b : a));
  const [nativeSetting, showdownSetting] = [best("native-wave", plan.native_threads), best("showdown", plan.game_processes)];
  const point = (measure: (m: RunMetrics) => Frac): RatioPoint & { ok: (permille: number) => boolean } => {
    const native = median(of("native-wave", nativeSetting).map(measure));
    const showdown = median(of("showdown", showdownSetting).map(measure));
    return { permille: showdown.n === 0n ? null : Number((native.n * showdown.d * 1000n) / (showdown.n * native.d)), native_setting: nativeSetting, showdown_setting: showdownSetting, native_rate: perCoreHour(native), showdown_rate: perCoreHour(showdown), ok: (permille) => atLeast(native, showdown, permille) };
  };
  const plain = ({ ok: _ok, ...rest }: RatioPoint & { ok: unknown }): RatioPoint => rest;
  const warm = point((m) => m.warm);
  const amortisedPoints = lengths.map((generations) => ({ generations, ...point((m) => m.amortised.get(generations) as Frac) }));
  const cold_runs = runs.map((r): ColdRun => {
    const cold = r.generations[0] as GenerationReport;
    const m = metrics.get(r) as RunMetrics;
    return { run_id: r.run_id, arm: r.arm, setting: r.setting, cold_cpu_ms: cold.cpu_ms, cold_wall_ms: cold.wall_ms, fixed_cpu_ms: m.fixed_cpu_ms, fixed_wall_ms: m.fixed_wall_ms, ...(r.startup === undefined ? {} : { startup: r.startup }) };
  });
  const nativeCold = cold_runs.filter((c) => c.arm === "native-wave");
  const cpuMax = Math.max(...nativeCold.map((c) => c.fixed_cpu_ms));
  const wallMax = Math.max(...nativeCold.map((c) => c.fixed_wall_ms));
  const ceilings_ok = cpuMax <= plan.cold_fixed_cpu_ms_max && wallMax <= plan.cold_fixed_wall_ms_max;
  const planned = amortisedPoints.find((a) => a.generations === plan.planned_run_generations) as (typeof amortisedPoints)[number];
  const warm_ok = warm.ok(plan.floor_permille);
  const amortised_ok = planned.ok(plan.amortised_floor_permille);
  const pass = warm_ok && amortised_ok && ceilings_ok;
  return { status: pass ? "go" : "no-go", reasons: [], warm: plain(warm), all: plain(point((m) => m.all)), cold: plain(point((m) => m.cold)), amortised: amortisedPoints.map(({ ok: _ok, ...rest }) => rest), cold_runs, native_cold_fixed_cpu_ms_max: cpuMax, native_cold_fixed_wall_ms_max: wallMax, ceilings_ok, k1: { warm_ok, amortised_ok, ceilings_ok, pass }, ...base };
}

/** The start-up breakdown of each native run that has one (`startup.ts`), under its own heading; nothing when none has. */
function startupLines(runs: readonly ColdRun[]): string[] {
  const shown = runs.filter((c) => c.arm === "native-wave" && c.startup !== undefined);
  if (shown.length === 0) return [];
  return ["## Native cold start, by role and phase", "", ...shown.flatMap((c) => renderStartup(c.run_id, c.startup as Startup))];
}

/** The journal text of a generation verdict: every ratio, the cold breakdown and the K1 reading, from whole numbers only. */
export function renderGenerationVerdict(verdict: GenerationVerdict, plan: WindowPlanV4): string {
  const head: Record<GenerationVerdict["status"], string> = {
    go: "**K1 PASS**: the warm ratio and the amortised ratio are at their floors and the cold ceilings hold.",
    "no-go": "**K1 NOT PASSED**: see the readings below.",
    void: "**WINDOW VOID**: no verdict is given; journal the reasons, keep the output directory and re-run the window.",
    incomplete: "**INCOMPLETE**: a setting has too few runs; no verdict is given.",
  };
  const lines = ["# M-C window verdict (generations)", "", head[verdict.status], ""];
  if (verdict.reasons.length > 0) lines.push(...verdict.reasons.map((reason) => `- ${reason}`), "");
  const row = (name: string, point: RatioPoint | null): string => (point === null ? `| ${name} | n/a | n/a | n/a | n/a | n/a |` : `| ${name} | ${x(point.permille)} | ${point.native_setting} | ${num(point.native_rate)} | ${point.showdown_setting} | ${num(point.showdown_rate)} |`);
  if (verdict.warm !== null && verdict.all !== null && verdict.cold !== null) {
    lines.push(
      "## Ratios, native over Showdown, decisions per host-core-hour", "",
      "| measure | ratio | native threads | native rate | game processes | Showdown rate |", "| --- | --- | --- | --- | --- | --- |",
      row("warm generations 2 to " + String(plan.generations.cold + plan.generations.warm), verdict.warm),
      row(`all ${plan.generations.cold + plan.generations.warm} generations`, verdict.all),
      ...verdict.amortised.map((a) => row(`amortised over ${a.generations} generations`, a)),
      row("cold generation alone", verdict.cold),
      "",
      "## Cold generation", "",
      "| run | arm | setting | cold CPU ms | cold wall ms | fixed CPU ms | fixed wall ms |", "| --- | --- | --- | --- | --- | --- | --- |",
      ...verdict.cold_runs.map((c) => `| ${c.run_id} | ${c.arm} | ${c.setting} | ${num(c.cold_cpu_ms)} | ${num(c.cold_wall_ms)} | ${num(c.fixed_cpu_ms)} | ${num(c.fixed_wall_ms)} |`),
      "",
      `Native cold fixed CPU, largest: ${num(verdict.native_cold_fixed_cpu_ms_max)} ms against the ceiling ${num(plan.cold_fixed_cpu_ms_max)} ms. Native cold fixed wall, largest: ${num(verdict.native_cold_fixed_wall_ms_max)} ms against the ceiling ${num(plan.cold_fixed_wall_ms_max)} ms. Ceilings ${verdict.ceilings_ok ? "hold" : "BREACHED"}.`,
      "",
      ...startupLines(verdict.cold_runs),
      `K1: warm ratio ${verdict.k1.warm_ok ? "at or above" : "below"} the floor ${x(plan.floor_permille)} (target ${x(plan.target_permille)}); amortised ratio at ${plan.planned_run_generations} generations ${verdict.k1.amortised_ok ? "at or above" : "below"} ${x(plan.amortised_floor_permille)}; ceilings ${verdict.k1.ceilings_ok ? "hold" : "breached"}: ${verdict.k1.pass ? "pass" : "not passed"}.`,
      "",
    );
  }
  lines.push(
    `Native workers per run: ${plan.native_workers}. Seat shadow: rate ${plan.seat_shadow.rate_ppm} ppm, seed ${plan.seat_shadow.seed}. Restart every ${plan.restart_hours} hours. Shared improvements: ${plan.shared_improvements.length === 0 ? "none" : plan.shared_improvements.join("; ")}.`,
    `Plan hash: ${verdict.plan_hash}. Floor source: ${plan.floor_source}.`,
  );
  return `${lines.join("\n")}\n`;
}
