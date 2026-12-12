// `mc-window.ts preconditions|verdict`: the runbook's two gates (docs/training-run.md, "The M-C measurement window"). The CLI only reads: git, files,
// /proc and the harness's own `guard`; it starts and stops nothing (l1 is stopped by its PID, by the owner, before this runs).
//   preconditions --config RUN_CONFIG --battle-ledger LEDGER --seat-admission RECORD --l1-pid PID [--plan P] [--probe-ledger L] [--battle-form F] [--ninjask-root DIR]
//       exit 0: every precondition holds; 1: at least one fails (each is printed); 2: usage
//   verdict OUT_DIR [--plan P]
//       exit 0: go; 1: no-go; 3: void or incomplete (no verdict); 2: usage
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { PINNED_NINJASK_COMMIT, PINNED_SHOWDOWN_COMMIT, readThroughputRecord, type ThroughputRecord } from "@areneon/showdown-bridge";
import { UsageError } from "./errors.ts";
import { BUSY_PATTERNS, findOtherRuns, ownLineage } from "./guard.ts";
import { auditModeOf, checkPreconditions, evaluateWindow, type Facts, readWindowPlan, renderVerdict } from "./mc-window.ts";
import { Proc } from "./procfs.ts";

export interface McWindowIo {
  out(line: string): void;
  err(line: string): void;
  repoRoot: string;
  env: Readonly<Record<string, string | undefined>>;
  /** Runs a program to completion: its exit code and stdout (stderr is not kept). */
  run(command: string, args: readonly string[], cwd: string): { code: number; stdout: string };
  proc?: Proc;
}

const OPTIONS = {
  plan: { type: "string", default: "config/throughput/mc-window.json" },
  config: { type: "string" }, "battle-ledger": { type: "string" }, "battle-form": { type: "string", default: "config/backends/gen9championsvgc2026regmc.native-battle.routing.jsonl" },
  "probe-ledger": { type: "string", default: "config/backends/gen9championsvgc2026regmc.native-probe.admission.jsonl" },
  "seat-admission": { type: "string" }, "l1-pid": { type: "string" }, "ninjask-root": { type: "string", default: ".tmp/ninjask" },
  "loop-py-root": { type: "string", default: ".tmp/loop-py/python" },
} as const;

/** A file's text, or null when it is not there. */
const textOf = (path: string): string | null => (existsSync(path) ? readFileSync(path, "utf8") : null);

/** The game processes are the play script's (`play-generation.ts`); a /proc entry that is gone is not counted. */
const countGameProcesses = (proc: Proc, exclude: ReadonlySet<number>): number => proc.pids().filter((pid) => !exclude.has(pid) && (proc.cmdline(pid) ?? []).join(" ").includes("play-generation.ts")).length;

function collect(values: Record<string, string | boolean | string[] | undefined>, io: McWindowIo): Facts {
  const root = io.repoRoot;
  const path = (name: keyof typeof OPTIONS): string => resolve(root, values[name] as string);
  const git = (...args: string[]): { code: number; stdout: string } => io.run("git", ["-C", root, ...args], root);
  const out = (...args: string[]): string => git(...args).stdout.trim();
  const proc = io.proc ?? new Proc();
  const exclude = ownLineage(proc);
  const pidText = values["l1-pid"];
  const l1Pid = typeof pidText === "string" && /^[1-9][0-9]{0,8}$/.test(pidText) ? Number(pidText) : null;
  const l1Stat = l1Pid === null ? null : proc.stat(l1Pid);
  const seatRecord = typeof values["seat-admission"] === "string" ? textOf(path("seat-admission")) : null;
  const seatBackend = ((): string | null => {
    try {
      const backend = (JSON.parse((seatRecord ?? "").split("\n")[0] as string) as { record?: { backend?: { backend_commit?: unknown } } }).record?.backend?.backend_commit;
      return typeof backend === "string" && /^[0-9a-f]{40}$/.test(backend) ? backend : null;
    } catch {
      return null;
    }
  })();
  const guard = io.run(process.execPath, [join(root, "packages/team-dataset/scripts/throughput-bench.ts"), "guard"], root);
  let build: Facts["module_build"] = null;
  try {
    const parsed = JSON.parse(readFileSync(join(path("ninjask-root"), "build.json"), "utf8")) as { fork_commit?: unknown; fork_clean?: unknown };
    if (typeof parsed.fork_commit === "string" && typeof parsed.fork_clean === "boolean") build = { fork_commit: parsed.fork_commit, fork_clean: parsed.fork_clean };
  } catch {
    build = null;
  }
  const runConfig = ((): unknown => {
    try {
      return JSON.parse(readFileSync(path("config"), "utf8"));
    } catch {
      return null;
    }
  })();
  const head = out("rev-parse", "HEAD");
  const branch = out("rev-parse", "--abbrev-ref", "HEAD");
  return {
    git: {
      branch: branch === "" || branch === "HEAD" ? null : branch,
      clean: out("status", "--porcelain") === "",
      head,
      subjects: out("log", "--first-parent", "--format=%s", "HEAD").split("\n"),
      showdown_gitlink: out("rev-parse", "HEAD:vendor/pokemon-showdown"),
      ninjask_gitlink: out("rev-parse", "HEAD:vendor/ninjask"),
      seat_backend_is_ancestor: seatBackend === null ? null : git("merge-base", "--is-ancestor", seatBackend, "HEAD").code === 0,
    },
    pinned: { showdown: PINNED_SHOWDOWN_COMMIT, ninjask: PINNED_NINJASK_COMMIT },
    module_build: build,
    wave_extension: existsSync(join(path("loop-py-root"), "areneon_loop_py.abi3.so")),
    battle_form: textOf(path("battle-form")),
    battle_ledger: typeof values["battle-ledger"] === "string" ? textOf(path("battle-ledger")) : null,
    probe_ledger: textOf(path("probe-ledger")),
    seat_record: seatRecord,
    guard: { code: guard.code, detail: (guard.stdout.trim().split("\n").at(-1) ?? "").slice(0, 300) },
    l1_pid: l1Pid,
    l1_alive: l1Pid === null ? null : l1Stat !== null && l1Stat.state !== "Z",
    game_processes: countGameProcesses(proc, exclude),
    mem_available_kib: proc.meminfo().availableKib,
    other_runs: findOtherRuns(proc, BUSY_PATTERNS, { exclude, group: null }),
    run_config: runConfig,
    audit_mode: io.env.ARENEON_NATIVE_AUDIT,
  };
}

function preconditions(values: Record<string, string | boolean | string[] | undefined>, io: McWindowIo): number {
  for (const name of ["config", "battle-ledger", "seat-admission", "l1-pid"] as const) if (typeof values[name] !== "string") throw new UsageError(`--${name} is required`);
  const plan = readWindowPlan(readFileSync(resolve(io.repoRoot, values.plan as string), "utf8"));
  const facts = collect(values, io);
  const checks = checkPreconditions(plan, facts);
  for (const check of checks) io.out(`${check.ok ? "ok  " : "FAIL"} ${check.name}: ${check.detail}`);
  const ok = checks.every((check) => check.ok);
  const audit = ((): string => {
    try {
      return auditModeOf(facts.audit_mode);
    } catch {
      return "invalid";
    }
  })();
  // One line for the journal: no clock, no path, only what the window ran under.
  io.out(JSON.stringify({ format: "mc-window-preconditions/1", ok, head: facts.git.head, showdown: facts.pinned.showdown, ninjask: facts.pinned.ninjask, audit_mode: audit, failed: checks.filter((c) => !c.ok).map((c) => c.name) }));
  if (!ok) io.err("the window does not start: fix the failed preconditions above");
  return ok ? 0 : 1;
}

/** The records of a window's output directory: `OUT/<run id>/record.json`, and `OUT/record.json` itself. */
function recordsOf(dir: string): ThroughputRecord[] {
  if (!statSync(dir).isDirectory()) throw new UsageError("verdict takes the harness's output directory");
  const files = [join(dir, "record.json"), ...readdirSync(dir).sort().map((name) => join(dir, name, "record.json"))].filter((file) => existsSync(file));
  if (files.length === 0) throw new UsageError("the output directory holds no record.json");
  return files.map((file) => readThroughputRecord(JSON.parse(readFileSync(file, "utf8")) as unknown));
}

function verdict(values: Record<string, string | boolean | string[] | undefined>, positionals: readonly string[], io: McWindowIo): number {
  if (positionals.length !== 1) throw new UsageError("verdict takes one output directory");
  const plan = readWindowPlan(readFileSync(resolve(io.repoRoot, values.plan as string), "utf8"));
  const result = evaluateWindow(plan, recordsOf(resolve(positionals[0] as string)));
  io.out(renderVerdict(result, plan));
  return result.status === "go" ? 0 : result.status === "no-go" ? 1 : 3;
}

export function runMcWindowCli(argv: readonly string[], io: McWindowIo): number {
  try {
    const { values, positionals } = parseArgs({ args: [...argv], options: OPTIONS, allowPositionals: true, strict: true });
    const [command, ...rest] = positionals;
    if (command === "preconditions" && rest.length === 0) return preconditions(values, io);
    if (command === "verdict") return verdict(values, rest, io);
    throw new UsageError("usage: mc-window.ts preconditions|verdict (docs/training-run.md, the M-C measurement window)");
  } catch (error) {
    // a usage error, an unreadable plan or record, a refused file: nothing is judged
    io.err(`mc-window: ${(error as Error).message}`);
    return 2;
  }
}
