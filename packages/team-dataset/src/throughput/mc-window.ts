// The M-C measurement window's two gates (#1539, docs/training-run.md section 13, "The M-C measurement window"):
//
//   preconditions   refuse to start unless the checkout, the pins, the ledgers and the seat admission, the machine and the run config are as the
//                   window needs them (`checkPreconditions` over facts the CLI collects; every failure is listed, not just the first);
//   verdict         read the harness's records of a finished window, refuse a void or incomplete one, and give the ratio of the native wave
//                   arm to the Showdown baseline against the ADR-031 floor and target (`evaluateWindow`).
//
// The floor, the target, the slice list and the window's shape are reviewed data (`config/throughput/mc-window.json`, read by `readWindowPlan`),
// not constants here. Nothing in this file measures anything or touches the arms.
import { admissionHash, AdmissionError, checkRoutingForm, readAdmissionLines, readRoutingForm } from "@areneon/differential";
import type { ThroughputRecord } from "@areneon/showdown-bridge";
import { readSeatAdmission } from "../differential-native-seat.ts";
import { medianInt } from "./summary.ts";

export class WindowPlanError extends Error {
  override name = "WindowPlanError";
}

export interface WindowPlan {
  format: "mc-window/1";
  floor_permille: number;
  target_permille: number;
  floor_source: string;
  slices: { id: string; pr: number }[];
  repeats: number;
  min_games: number;
  min_decisions: number;
  native_threads: number[];
  game_processes: number[];
  max_game_processes: number;
  min_free_ram_gib: number;
}

const KEYS = ["format", "floor_permille", "target_permille", "floor_source", "slices", "repeats", "min_games", "min_decisions", "native_threads", "game_processes", "max_game_processes", "min_free_ram_gib"];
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
  if (Object.keys(plan).length !== KEYS.length || !KEYS.every((key) => key in plan)) throw new WindowPlanError("the window plan has exactly its fields");
  if (plan.format !== "mc-window/1") throw new WindowPlanError("the window plan is of an unknown format");
  const slices = plan.slices;
  const slicesOk = Array.isArray(slices) && slices.length > 0 && slices.every((s) => typeof s === "object" && s !== null && Object.keys(s).length === 2 && typeof (s as { id: unknown }).id === "string" && isCount((s as { pr: unknown }).pr));
  const counts = ["floor_permille", "target_permille", "repeats", "min_games", "min_decisions", "max_game_processes", "min_free_ram_gib"].every((key) => isCount(plan[key]));
  if (!slicesOk || !counts || typeof plan.floor_source !== "string" || !isCounts(plan.native_threads) || !isCounts(plan.game_processes)) throw new WindowPlanError("the window plan's fields are whole numbers, a source and a list of slices");
  if ((plan.floor_permille as number) > (plan.target_permille as number)) throw new WindowPlanError("the window plan's floor is above its target");
  return plan as unknown as WindowPlan;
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
  /** `.tmp/ninjask/build.json` of the module the window uses. */
  module_build: { fork_commit: string; fork_clean: boolean } | null;
  /** The wave host's Python extension (`make native-loop-py`) is built where the window reads it. */
  wave_extension: boolean;
  battle_form: string | null;
  battle_ledger: string | null;
  probe_ledger: string | null;
  seat_record: string | null;
  /** The exit code of `throughput-bench.ts guard` (0: every condition holds) and its last output line. */
  guard: { code: number; detail: string };
  l1_pid: number | null;
  l1_alive: boolean | null;
  game_processes: number;
  mem_available_kib: number;
  other_runs: readonly string[];
  run_config: unknown;
  audit_mode: string | undefined;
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

const isObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
const at = (value: unknown, ...path: string[]): unknown => path.reduce<unknown>((v, key) => (isObject(v) ? v[key] : undefined), value);

/** The audit mode of the window: `full` by default (owner decision pending), `sampled:<stride>` for a chosen stride; `off` and anything else are refused. */
export function auditModeOf(value: string | undefined): string {
  const mode = value === undefined || value === "" ? "full" : value;
  if (mode === "full" || /^sampled:[1-9][0-9]{0,8}$/.test(mode)) return mode;
  throw new Error(`the audit mode is full or sampled:<stride>, never off`);
}

const GIB_KIB = 1024 * 1024;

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

  checks.push(facts.wave_extension ? pass("wave extension", "the wave host's Python extension is built") : fail("wave extension", "the wave host's Python extension is not built (make native-loop-py, on the owner's machine)"));
  checks.push(
    facts.battle_form === null
      ? fail("battle ledger", "the battle routing form is missing")
      : attempt("battle ledger", "", () => {
          const form = readRoutingForm(facts.battle_form as string, { showdown_commit: showdown });
          if (form.backend.backend_commit !== ninjask) throw new AdmissionError(`the routing form is of fork commit ${form.backend.backend_commit.slice(0, 8)}, not ${ninjask.slice(0, 8)}`);
          if (form.tier !== "full") throw new AdmissionError("the routing form is not of the full tier");
          if (facts.battle_ledger === null) throw new AdmissionError("the full battle ledger is missing (fetch it with native-campaign-ledger-asset.ts)");
          const ledger = readAdmissionLines(facts.battle_ledger, { showdown_commit: showdown });
          if (ledger.backend.backend_commit !== ninjask) throw new AdmissionError("the full ledger is of another fork commit");
          checkRoutingForm(form, ledger);
          return `full-tier ledger ${admissionHash(ledger).slice(0, 8)} for the pins, held to its routing form`;
        }),
  );

  checks.push(
    facts.probe_ledger === null
      ? fail("probe ledger", "the native probe ledger is missing")
      : attempt("probe ledger", "", () => {
          const ledger = readAdmissionLines(facts.probe_ledger as string, { showdown_commit: showdown });
          if (ledger.backend.backend_commit !== ninjask) throw new AdmissionError(`the probe ledger is of fork commit ${ledger.backend.backend_commit.slice(0, 8)}, not ${ninjask.slice(0, 8)}`);
          return `probe ledger ${admissionHash(ledger).slice(0, 8)} for the pins`;
        }),
  );

  checks.push(
    facts.seat_record === null || facts.probe_ledger === null
      ? fail("damage-aware admission", "the damage-aware seat's admission record is missing (the window waits for the 200,000-decision admission at the new pin)")
      : attempt("damage-aware admission", "", () => {
          const wrapped = JSON.parse((facts.seat_record as string).split("\n")[0] as string) as { record?: { backend?: { backend_commit?: unknown } } };
          const backend = wrapped.record?.backend?.backend_commit;
          if (typeof backend !== "string") throw new AdmissionError("the admission record names no backend commit");
          const record = readSeatAdmission(facts.seat_record as string, { backend_commit: backend, probe_commit: ninjask, showdown_commit: showdown, ledger: facts.probe_ledger as string });
          if (!record.admitted) throw new AdmissionError(`the record is not an admission (${record.decisions} decisions, floor 200,000, or a difference)`);
          if (git.seat_backend_is_ancestor !== true) throw new AdmissionError("the admitted seat's commit is not in this checkout's history");
          return `damage-aware@v3 admitted over ${record.decisions} decisions at the pins, probe ledger bound`;
        }),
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
  const baselines = at(facts.run_config, "generation", "baseline_games");
  const damageAware = Array.isArray(baselines) && baselines.some((b) => isObject(b) && b.actor === "damage-aware" && b.policy_id === "damage-aware@v3");
  checks.push(
    isObject(facts.run_config) && typeof games === "number" && games >= plan.min_games && featureKeys.length === 0 && damageAware
      ? pass("run config", `generation.games ${games} (at least ${plan.min_games}), features off, damage-aware@v3 among the baseline games`)
      : fail(
          "run config",
          featureKeys.length > 0
            ? `the run config turns features on (${featureKeys.join(", ")}): the go/no-go baseline is features-off`
            : typeof games === "number" && games >= plan.min_games
              ? "the baseline games lack damage-aware@v3: the first window includes the damage-aware seat"
              : `generation.games is not a number of at least ${plan.min_games}`,
        ),
  );
  checks.push(attempt("audit mode", "", () => `ARENEON_NATIVE_AUDIT is ${auditModeOf(facts.audit_mode)}`));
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
}

const param = (record: ThroughputRecord, name: string): number | null => {
  const found = record.report.arm.parameters.find((p) => p.name === name)?.value;
  return typeof found === "number" ? found : null;
};

/**
 * The verdict of a finished window. A window is void when any run is void, was not idle, played under the protocol's size, or the runs are not
 * of one pool, config, commit and engine pin (a void window is journaled and re-run, never judged); it is incomplete while a point of the plan
 * has fewer valid runs than the plan's repeats; otherwise the best native median over the faster baseline median is the ratio, and it is a go
 * at or above the floor. A GPU-hour rate is reported where the records carry one; it is not a gate.
 */
export function evaluateWindow(plan: WindowPlan, records: readonly ThroughputRecord[]): WindowVerdict {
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
  const identity = (name: string, pick: (r: ThroughputRecord) => string): void => {
    if (new Set(records.map(pick)).size > 1) reasons.push(`the runs differ in ${name}: not comparable`);
  };
  identity("pool_hash", (r) => String(r.report.plan.pool_hash));
  identity("config_hash", (r) => String(r.report.plan.config_hash));
  identity("commit", (r) => r.code.commit);
  identity("engine_pin", (r) => r.code.engine_pin);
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
  const empty = { baseline, native, best_native: null, reference: null, ratio_permille: null, ratio_by_baseline_permille: [], floor_permille: plan.floor_permille, target_permille: plan.target_permille };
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
  lines.push(`Floor source: ${plan.floor_source}. The ratio is the native arm's median over the Showdown baseline's on the same plan, both measured as the CPU of the whole process tree; the GPU-hour column is reported, not gated.`);
  return `${lines.join("\n")}\n`;
}
