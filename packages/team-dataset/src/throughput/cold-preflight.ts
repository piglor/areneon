// The cold-start preflight of the M-C window: ONE short native run (the plan's cold generation and `--warm` warm ones, 1 by default) measures the cold
// fixed CPU the window's ceiling judges (`coldFixed`: the cold generation's CPU less the median warm CPU per game times the cold games), and fails
// when it is above `--max-permille` parts per thousand (900 by default) of the plan's `cold_fixed_cpu_ms_max`. A window takes hours of an idle
// machine; this takes the minutes of three generations, so a window that would miss the ceiling is refused before it starts. Usage:
//
//   mc-cold-preflight.ts <the mc-generations.ts arguments of one native run> [--warm N] [--max-permille P]
//
// The run is a real launcher run (`runGenerationLauncher`, the same session, idle guard and checks) of a copy of the plan with `generations.warm` set to
// `--warm`, written to `<work-dir>/preflight-plan.json`; its record, with the start-up breakdown, is in `<out>/<run id>/` as for any run. The fixed CPU of
// so short a run is the same quantity the window measures, with the warm median taken over fewer generations (one slow warm generation lowers it).
// Exit 0: at or under the limit; 1: above it, or the run was void (no reading); 2: usage.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { UsageError } from "./errors.ts";
import { type GenerationLauncherIo, LAUNCHER_OPTIONS, type LaunchOutcome, runGenerationLauncher } from "./generation-launcher.ts";
import { coldFixed, type GenerationRun, readWindowPlan, type WindowPlanV4 } from "./mc-window.ts";
import { renderStartup } from "./startup.ts";

/** The default share of the ceiling a preflight allows, in parts per thousand. */
export const PREFLIGHT_PERMILLE = 900;
export const PREFLIGHT_PLAN_FILE = "preflight-plan.json";

/** The plan of a preflight: the window's own, with `warm` warm generations after its one cold generation. */
export function preflightPlan(plan: WindowPlanV4, warm: number): WindowPlanV4 {
  return { ...plan, generations: { cold: plan.generations.cold, warm } };
}

export interface PreflightReading {
  fixed_cpu_ms: number;
  ceiling_ms: number;
  limit_ms: number;
  ok: boolean;
}

/** The run's cold fixed CPU against `permille` of the plan's ceiling (rounded down to a whole ms). */
export function judgePreflight(run: GenerationRun, plan: WindowPlanV4, permille: number): PreflightReading {
  const [cold, ...warm] = run.generations;
  if (cold === undefined || warm.length === 0) throw new UsageError("a preflight run has a cold generation and at least one warm one");
  const fixed = coldFixed(cold, warm, (g) => g.cpu_ms);
  const limit = Math.floor((plan.cold_fixed_cpu_ms_max * permille) / 1000);
  return { fixed_cpu_ms: fixed, ceiling_ms: plan.cold_fixed_cpu_ms_max, limit_ms: limit, ok: fixed <= limit };
}

/** The preflight's report: the reading, then the run's start-up breakdown when its record has one. */
export function renderPreflight(run: GenerationRun, reading: PreflightReading, permille: number): string {
  const verdict = reading.ok ? "PASS" : "FAIL";
  const lines = [
    `cold preflight ${verdict}: ${run.run_id} cold fixed CPU ${reading.fixed_cpu_ms} ms, limit ${reading.limit_ms} ms (${permille} per mille of the ceiling ${reading.ceiling_ms} ms)`,
    `generations (CPU ms / games): ${run.generations.map((g) => `${g.cpu_ms}/${g.games}`).join(", ")}`,
  ];
  if (run.startup !== undefined) lines.push("", ...renderStartup(run.run_id, run.startup));
  return `${lines.join("\n")}\n`;
}

export interface PreflightResult {
  code: number;
  text: string;
  outcome: LaunchOutcome;
}

const OPTIONS = { ...LAUNCHER_OPTIONS, warm: { type: "string", default: "1" }, "max-permille": { type: "string", default: String(PREFLIGHT_PERMILLE) } } as const;

const whole = (name: string, text: string, min: number, max: number): number => {
  if (!/^[0-9]{1,6}$/.test(text) || Number(text) < min || Number(text) > max) throw new UsageError(`--${name} is a whole number from ${min} to ${max}`);
  return Number(text);
};

/** `mc-cold-preflight.ts`: the launcher's arguments of one native run, plus `--warm` and `--max-permille`. */
export async function runColdPreflight(argv: readonly string[], io: GenerationLauncherIo, launch: typeof runGenerationLauncher = runGenerationLauncher): Promise<PreflightResult> {
  let values: Record<string, string | boolean | undefined>;
  try {
    ({ values } = parseArgs({ args: [...argv], options: OPTIONS, strict: true }));
  } catch (error) {
    throw new UsageError((error as Error).message);
  }
  if (values.arm !== "native-wave") throw new UsageError("the cold preflight runs the native arm: --arm native-wave");
  if (values["full-audit-cost"] === true) throw new UsageError("the cold preflight is not a full-audit cost run");
  const warm = whole("warm", values.warm as string, 1, 16);
  const permille = whole("max-permille", values["max-permille"] as string, 1, 1000);
  if (typeof values["work-dir"] !== "string" || values["work-dir"] === "") throw new UsageError("--work-dir is required");
  const plan = readWindowPlan(readFileSync(resolve(io.repoRoot, values.plan as string), "utf8"));
  if (plan.format !== "mc-window/4") throw new UsageError("the cold preflight plays a mc-window/4 plan");
  const workDir = resolve(values["work-dir"]);
  mkdirSync(workDir, { recursive: true });
  const planPath = join(workDir, PREFLIGHT_PLAN_FILE);
  writeFileSync(planPath, `${JSON.stringify(preflightPlan(plan, warm), null, 2)}\n`);
  const forwarded: string[] = [];
  for (const [name, value] of Object.entries(values)) {
    if (name === "warm" || name === "max-permille" || name === "plan" || value === undefined || value === false) continue;
    forwarded.push(`--${name}`, ...(value === true ? [] : [value]));
  }
  const { outcome } = await launch([...forwarded, "--plan", planPath], io);
  if (outcome.status === "void") return { code: 1, text: `cold preflight VOID: ${outcome.run_id}: ${outcome.reason}\n`, outcome };
  const reading = judgePreflight(outcome.run, plan, permille);
  return { code: reading.ok ? 0 : 1, text: renderPreflight(outcome.run, reading, permille), outcome };
}
