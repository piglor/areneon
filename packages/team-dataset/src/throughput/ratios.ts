// The ratios the M-A protocol asks for (#1539, ADR-031): the native loop-play arm against the Showdown loop-play arm on the same plan.
//
//   effective ratio      decisions per host-core-hour of the native arm over the Showdown arm's, on the FULL plan: what a run pays,
//                        routed games and shadow replays included. Exact: both numbers are measured.
//   same-pool ratio      the same, for the games the native arm played natively against the same games on Showdown. The harness
//                        measures the CPU of a process tree, not of a game, and the game process plays native, routed and shadow games
//                        in turn, so this one is ATTRIBUTED: the Showdown arm's measured CPU per decision prices the routed games and
//                        the shadow replays, and what is left of the native arm's CPU is the native games. It is an estimate under
//                        that one assumption (Showdown costs the same CPU per decision wherever it is used), stated with every figure.
import type { ThroughputRecord } from "@areneon/showdown-bridge";
import type { LoopPlay } from "./loop-play.ts";
import { NATIVE_PROBE_ARM } from "./native-loop-arm.ts";
import { medianInt } from "./summary.ts";

export interface Run {
  record: ThroughputRecord;
  play: LoopPlay | null;
}

export interface SamePool {
  /** Parts per thousand (1000 = equal speed), or null with the reason. */
  ratio_permille: number | null;
  reason: string | null;
  native_games: number;
  native_decisions: number;
  routed_decisions: number;
  shadow_decisions_estimate: number;
  attributed_native_cpu_ms: number;
}

export interface RatioReport {
  runs_showdown: number;
  runs_native: number;
  showdown_rate_median: number | null;
  native_rate_median: number | null;
  /** Parts per thousand, or null when an arm has no valid run. */
  effective_permille: number | null;
  showdown_cpu_ms_per_decision_milli: number | null;
  same_pool: SamePool[];
  same_pool_median_permille: number | null;
  routed_share_ppm: number[];
  shadow: { games: number; divergences: number }[];
  notes: string[];
}

export const SHOWDOWN_ARM = "showdown";
export const NATIVE_ARM = "native-loop";

const permille = (a: number, b: number): number => Math.floor((a * 1000) / b);

export function computeRatios(runs: readonly Run[]): RatioReport {
  const notes: string[] = [];
  const valid = runs.filter((run) => run.record.valid);
  const void_ = runs.length - valid.length;
  if (void_ > 0) notes.push(`${void_} void run${void_ === 1 ? "" : "s"} left out`);
  const showdown = valid.filter((run) => run.record.report.arm.id === SHOWDOWN_ARM);
  const native = valid.filter((run) => run.record.report.arm.id === NATIVE_ARM || run.record.report.arm.id === NATIVE_PROBE_ARM);
  if (new Set(native.map((run) => run.record.report.arm.id)).size > 1) notes.push("NOT COMPARABLE: the native runs are of both the M-A and the M-B arm");
  const sdRate = medianInt(showdown.map((run) => run.record.rates.decisions_per_core_hour));
  const natRate = medianInt(native.map((run) => run.record.rates.decisions_per_core_hour));
  const identity = (arm: readonly Run[], pick: (r: Run) => string): string[] => [...new Set(arm.map(pick))];
  for (const [name, pick] of [["pool_hash", (r: Run) => String(r.record.report.plan.pool_hash)], ["config_hash", (r: Run) => String(r.record.report.plan.config_hash)], ["commit", (r: Run) => r.record.code.commit]] as const) {
    if (identity([...showdown, ...native], pick).length > 1) notes.push(`NOT COMPARABLE: the runs differ in ${name}`);
  }
  // Showdown's measured CPU per decision (thousandths of a ms), the price of a decision outside the native engine.
  const perDecision = medianInt(showdown.filter((run) => run.record.report.counts.decisions > 0).map((run) => Math.floor((run.record.cpu.total_ms * 1000) / run.record.report.counts.decisions)));
  // The shadow replays re-play recorded choices on Showdown: no policy worker runs for them, so they are priced without that role's CPU.
  const perDecisionNoWorker = medianInt(
    showdown.filter((run) => run.record.report.counts.decisions > 0).map((run) => {
      const worker = run.record.cpu.by_role.filter((r) => r.role === "policy_worker").reduce((n, r) => n + r.cpu_ms, 0);
      return Math.floor(((run.record.cpu.total_ms - worker) * 1000) / run.record.report.counts.decisions);
    }),
  );
  const same_pool: SamePool[] = [];
  const routed_share_ppm: number[] = [];
  const shadow: RatioReport["shadow"] = [];
  const param = (r: Run, name: string): string => String(r.record.report.arm.parameters.find((p) => p.name === name)?.value ?? "none");
  for (const name of ["policy_workers", "game_processes"]) {
    if (identity([...showdown, ...native], (r) => param(r, name)).length > 1) notes.push(`NOT COMPARABLE: the arms differ in ${name}`);
  }
  for (const run of native) {
    const play = run.play;
    if (play !== null && play.decisions !== run.record.report.counts.decisions) {
      notes.push(`${run.record.run_id}: REFUSED: loop-play.json holds ${play.decisions} decisions and the record ${run.record.report.counts.decisions}`);
      continue;
    }
    if (play === null || play.native === null) {
      notes.push(`${run.record.run_id}: no ${"loop-play.json"} beside the record: no same-pool figure`);
      continue;
    }
    routed_share_ppm.push(Math.floor((play.native.routed_games * 1_000_000) / Math.max(1, play.games)));
    shadow.push({ games: play.native.shadow_games, divergences: play.native.divergences });
    const nativeDecisions = play.per_game.filter((g) => g.engine === "native").reduce((n, g) => n + g.decisions, 0);
    const routedDecisions = play.per_game.filter((g) => g.engine !== "native").reduce((n, g) => n + g.decisions, 0);
    const shadowEstimate = play.native.native_games === 0 ? 0 : Math.round((play.native.shadow_games * nativeDecisions) / play.native.native_games);
    const empty = { native_games: play.native.native_games, native_decisions: nativeDecisions, routed_decisions: routedDecisions, shadow_decisions_estimate: shadowEstimate };
    if (perDecision === null || perDecisionNoWorker === null || nativeDecisions === 0) {
      same_pool.push({ ...empty, ratio_permille: null, reason: perDecision === null ? "no valid Showdown run" : "the arm played no decision natively", attributed_native_cpu_ms: 0 });
      continue;
    }
    const attributed = run.record.cpu.total_ms - Math.round((routedDecisions * perDecision + shadowEstimate * perDecisionNoWorker) / 1000);
    if (attributed <= 0) {
      same_pool.push({ ...empty, ratio_permille: null, reason: "the CPU attributed to the routed games and shadow replays exceeds the arm's", attributed_native_cpu_ms: attributed });
      continue;
    }
    // Showdown's CPU for the same native-played decisions over the native arm's attributed CPU for them.
    same_pool.push({ ...empty, ratio_permille: Math.floor((nativeDecisions * perDecision) / attributed), reason: null, attributed_native_cpu_ms: attributed });
  }
  return {
    runs_showdown: showdown.length,
    runs_native: native.length,
    showdown_rate_median: sdRate,
    native_rate_median: natRate,
    effective_permille: sdRate === null || natRate === null || sdRate === 0 ? null : permille(natRate, sdRate),
    showdown_cpu_ms_per_decision_milli: perDecision,
    same_pool,
    same_pool_median_permille: medianInt(same_pool.flatMap((s) => (s.ratio_permille === null ? [] : [s.ratio_permille]))),
    routed_share_ppm,
    shadow,
    notes,
  };
}

const x = (permilleValue: number | null): string => (permilleValue === null ? "n/a" : `${(permilleValue / 1000).toFixed(2)}x`);
const num = (value: number | null): string => (value === null ? "n/a" : value.toLocaleString("en-US"));

export function renderRatios(report: RatioReport): string {
  const lines = ["# Native loop play against Showdown loop play (M-A)", ""];
  lines.push(`Valid runs: Showdown ${report.runs_showdown}, native ${report.runs_native}.`, "");
  lines.push("| ratio | value |", "| --- | --- |");
  lines.push(`| effective, full plan (routed games and shadow replays included), decisions per host-core-hour, medians | ${x(report.effective_permille)} (${num(report.native_rate_median)} against ${num(report.showdown_rate_median)}) |`);
  lines.push(`| same admitted pool, ATTRIBUTED upward-biased estimate (see below), median over native runs | ${x(report.same_pool_median_permille)} |`);
  lines.push("", "## Native runs", "", "| run | native games | native decisions | routed decisions | shadow decisions (est.) | attributed native CPU ms | same-pool ratio |", "| --- | --- | --- | --- | --- | --- | --- |");
  report.same_pool.forEach((s, i) => lines.push(`| ${i + 1} | ${s.native_games} | ${num(s.native_decisions)} | ${num(s.routed_decisions)} | ${num(s.shadow_decisions_estimate)} | ${num(s.attributed_native_cpu_ms)} | ${s.ratio_permille === null ? `n/a (${s.reason})` : x(s.ratio_permille)} |`));
  lines.push("", `Routed to Showdown, share of the plan's games (ppm): ${report.routed_share_ppm.map(num).join(", ") || "n/a"}.`);
  lines.push(`Shadow replays (games, divergences) per native run: ${report.shadow.map((s) => `${s.games}/${s.divergences}`).join(", ") || "n/a"}. A divergence voids a run, so none appears in a valid one.`);
  lines.push("", "The effective ratio is the ONLY measured number: both arms' host CPU is the whole process tree's. The same-pool ratio is an attributed, upward-biased estimate: the harness measures a process tree, not a game, so Showdown's CPU per decision" + (report.showdown_cpu_ms_per_decision_milli === null ? "" : ` (${(report.showdown_cpu_ms_per_decision_milli / 1000).toFixed(3)} ms)`) + " prices what the native arm spent on Showdown and the rest of its CPU is taken as the native games'. Routed decisions are priced at Showdown's full CPU per decision; shadow-replay decisions at its CPU per decision without the policy-worker role (a replay asks no policy). The number of shadow decisions is ESTIMATED as the shadow games times the native games' mean length (loop-play.json does not name the shadowed games). It assumes Showdown costs the same CPU per decision wherever it runs.");
  if (report.notes.length > 0) lines.push("", ...report.notes.map((n) => `Note: ${n}.`));
  return `${lines.join("\n")}\n`;
}
