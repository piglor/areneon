// `mc-window.ts preconditions|verdict`: the runbook's two gates (docs/training-run.md, "The M-C measurement window"). The CLI only reads: git, files,
// /proc and the harness's own `guard`; it starts and stops nothing (l1 is stopped by its PID, by the owner, before this runs).
//   preconditions --config RUN_CONFIG --battle-ledger LEDGER --seat-admission RECORD --l1-pid PID [--plan P] [--probe-ledger L] [--battle-form F] [--form-table T] --module-root DIR --wave-extension-dir DIR
//       exit 0: every precondition holds; 1: at least one fails (each is printed); 2: usage
//     with a `mc-window/4` plan also --run-dir RUN_DIR --checkpoint-a GEN --checkpoint-b GEN (the two generations of the run whose checkpoints the loop alternates) and the host's own checks (engine and native
//     builds, the wave worker's hash and fork commit, a visible GPU; `--showdown-root`, default vendor/pokemon-showdown): the one command that tells whether the window can start
//   verdict OUT_DIR [--plan P]
//       exit 0: go; 1: no-go; 3: void or incomplete (no verdict); 2: usage
//       a `mc-window/3` plan reads `OUT/<run id>/record.json` (the harness's records); a `mc-window/4` plan reads `OUT/<run id>/generation-run.json` (and `generation-void.json`,
//       `generation-cost-run.json`) from `mc-generations.ts`
import { ACTIVE_FORMAT } from "@areneon/showdown-bridge";
import { accessSync, constants, existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { PINNED_NINJASK_COMMIT, PINNED_SHOWDOWN_COMMIT, readThroughputRecord, type ThroughputRecord } from "@areneon/showdown-bridge";
import { UsageError } from "./errors.ts";
import { BUSY_PATTERNS, findOtherRuns, ownLineage } from "./guard.ts";
import { COST_FILE, RUN_FILE, VOID_FILE } from "./generation-launcher.ts";
import { readGenerationFacts } from "./generation-facts.ts";
import { auditModeOf, checkPreconditions, evaluateGenerationWindow, evaluateWindow, type Facts, type GenerationRun, planHashOf, readGenerationRuns, readWindowPlan, renderGenerationVerdict, renderVerdict, type WindowPlan } from "./mc-window.ts";
import { Proc } from "./procfs.ts";
import { readHostFacts } from "./window-host.ts";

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
  config: { type: "string" }, "battle-ledger": { type: "string" }, "battle-form": { type: "string", default: `config/backends/${ACTIVE_FORMAT}.native-battle.routing.27c735b6-b50684fa-c50d7fe32bcd.jsonl` },
  "probe-ledger": { type: "string", default: `config/backends/${ACTIVE_FORMAT}.native-probe.admission.27c735b6-f1623a2d.jsonl` },
  "form-table": { type: "string", default: `fixtures/showdown/${ACTIVE_FORMAT}/form-table.json` },
  "seat-admission": { type: "string" }, "l1-pid": { type: "string" }, "module-root": { type: "string" }, "wave-extension-dir": { type: "string" },
  "showdown-root": { type: "string", default: "vendor/pokemon-showdown" }, "run-dir": { type: "string" }, "checkpoint-a": { type: "string" }, "checkpoint-b": { type: "string" },
} as const;

/** A file's text, or null when it is not there. */
const textOf = (path: string): string | null => (existsSync(path) ? readFileSync(path, "utf8") : null);

/** The game processes are the play script's (`play-generation.ts`); a /proc entry that is gone is not counted. */
const countGameProcesses = (proc: Proc, exclude: ReadonlySet<number>): number => proc.pids().filter((pid) => !exclude.has(pid) && (proc.cmdline(pid) ?? []).join(" ").includes("play-generation.ts")).length;

/** The two vendored submodules' commits from `git ls-tree HEAD:vendor` (`160000 commit <sha>\t<name>` lines). */
function gitlinks(listing: string): { showdown_gitlink: string; ninjask_gitlink: string } {
  const commitOf = (name: RegExp): string => /^160000 commit ([0-9a-f]{40})\t/.exec(listing.split("\n").find((line) => name.test(line)) ?? "")?.[1] ?? "";
  return { showdown_gitlink: commitOf(/\tpokemon-showdown$/), ninjask_gitlink: commitOf(/\tninjask$/) };
}

/** The Rust workers' facts: the worker file and the `build.json` of the install beside the wave host's extension (`<loop-py>/python`), and `ARENEON_WAVE_SERVICE_COMMAND`. */
function workerFacts(extensionDir: string, env: McWindowIo["env"], root: string): Facts["wave_workers"] {
  const install = dirname(extensionDir);
  const worker = join(install, "bin", "areneon-wave-worker");
  const worker_ready = ((): boolean => {
    try {
      accessSync(worker, constants.X_OK);
      return statSync(worker).isFile();
    } catch {
      return false;
    }
  })();
  let build: Facts["wave_workers"]["build"] = null;
  try {
    const parsed = JSON.parse(readFileSync(join(install, "build.json"), "utf8")) as { fork_commit?: unknown; worker?: unknown };
    if (typeof parsed.fork_commit === "string" && typeof parsed.worker === "string") build = { fork_commit: parsed.fork_commit, worker: parsed.worker };
  } catch {
    build = null;
  }
  let service_command: string[] | null = null;
  try {
    const list = JSON.parse(env.ARENEON_WAVE_SERVICE_COMMAND ?? "") as unknown;
    if (Array.isArray(list) && list.every((item) => typeof item === "string")) service_command = list as string[];
  } catch {
    service_command = null;
  }
  const at = service_command === null ? -1 : service_command.indexOf("--worker-bin");
  const given = at < 0 ? undefined : service_command?.[at + 1];
  return { worker_ready, build, service_command, service_worker_is_ours: given !== undefined && resolve(root, given) === worker };
}

/** A generation number given as a flag: whole and positive, or undefined (the check then says what to give). */
const generationFlag = (text: unknown): number | undefined => (typeof text === "string" && /^[1-9][0-9]{0,8}$/.test(text) ? Number(text) : undefined);

function collect(values: Record<string, string | boolean | string[] | undefined>, io: McWindowIo, plan: WindowPlan): Facts {
  const root = io.repoRoot;
  const path = (name: keyof typeof OPTIONS): string => resolve(root, values[name] as string);
  const git = (...args: string[]): { code: number; stdout: string } => io.run("git", ["-C", root, ...args], root);
  const out = (...args: string[]): string => git(...args).stdout.trim();
  const proc = io.proc ?? new Proc();
  const exclude = ownLineage(proc);
  const pidText = values["l1-pid"] as string;
  const l1Pid = /^[1-9][0-9]{0,8}$/.test(pidText) ? Number(pidText) : null;
  const l1Stat = l1Pid === null ? null : proc.stat(l1Pid);
  const seatRecord = textOf(path("seat-admission"));
  const seatBackend = ((): string | null => {
    try {
      const backend = (JSON.parse((seatRecord ?? "").split("\n")[0] as string) as { record?: { backend?: { backend_commit?: unknown } } }).record?.backend?.backend_commit;
      return typeof backend === "string" && /^[0-9a-f]{40}$/.test(backend) ? backend : null;
    } catch {
      return null;
    }
  })();
  // The admission tool's own `verify` holds the record to its hash, ledger, the engine's form table (the seat answers a declared Mega natively, #1687),
  // both pins, zero differences and the 200,000-decision floor.
  const verified = seatBackend === null ? null : io.run(process.execPath, [join(root, "packages/team-dataset/scripts/differential-native-seat.ts"), "verify", "--backend-commit", seatBackend, "--probe-commit", PINNED_NINJASK_COMMIT, "--showdown-commit", PINNED_SHOWDOWN_COMMIT, "--ledger", path("probe-ledger"), "--forms", path("form-table"), "--record", path("seat-admission")], root);
  const guard = io.run(process.execPath, [join(root, "packages/team-dataset/scripts/throughput-bench.ts"), "guard"], root);
  let build: Facts["module_build"] = null;
  try {
    const parsed = JSON.parse(readFileSync(join(path("module-root"), "build.json"), "utf8")) as { fork_commit?: unknown; fork_clean?: unknown };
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
      ...gitlinks(out("ls-tree", "HEAD:vendor")),
      seat_backend_is_ancestor: seatBackend === null ? null : git("merge-base", "--is-ancestor", seatBackend, "HEAD").code === 0,
    },
    pinned: { showdown: PINNED_SHOWDOWN_COMMIT, ninjask: PINNED_NINJASK_COMMIT },
    module_build: build,
    wave_extension: existsSync(path("wave-extension-dir")) && readdirSync(path("wave-extension-dir")).some((name) => name.endsWith(".abi3.so")),
    wave_workers: workerFacts(path("wave-extension-dir"), io.env, root),
    battle_form: textOf(path("battle-form")),
    battle_ledger: textOf(path("battle-ledger")),
    probe_ledger: textOf(path("probe-ledger")),
    seat: { backend_commit: seatBackend, verify: verified === null ? null : { code: verified.code, detail: (verified.stdout.trim().split("\n").at(-1) ?? "").slice(0, 300) } },
    guard: { code: guard.code, detail: (guard.stdout.trim().split("\n").at(-1) ?? "").slice(0, 300) },
    l1_pid: l1Pid,
    l1_alive: l1Pid === null ? null : l1Stat !== null && l1Stat.state !== "Z",
    game_processes: countGameProcesses(proc, exclude),
    mem_available_kib: proc.meminfo().availableKib,
    other_runs: findOtherRuns(proc, BUSY_PATTERNS, { exclude, group: null }),
    run_config: runConfig,
    audit_mode: io.env.ARENEON_NATIVE_AUDIT,
    ...(plan.format === "mc-window/4"
      ? { generation: readGenerationFacts({ plan, config: path("config"), repoRoot: root, env: io.env, runDir: typeof values["run-dir"] === "string" ? resolve(root, values["run-dir"]) : undefined, a: generationFlag(values["checkpoint-a"]), b: generationFlag(values["checkpoint-b"]) }) }
      : {}),
    ...(plan.format === "mc-window/4" ? { host: readHostFacts({ showdownRoot: path("showdown-root"), moduleRoot: path("module-root"), extensionDir: path("wave-extension-dir"), run: (command, args) => io.run(command, args, root) }) } : {}),
  };
}

function preconditions(values: Record<string, string | boolean | string[] | undefined>, io: McWindowIo): number {
  for (const name of ["config", "battle-ledger", "seat-admission", "l1-pid", "module-root", "wave-extension-dir"] as const) if (typeof values[name] !== "string") throw new UsageError(`--${name} is required`);
  const plan = readWindowPlan(readFileSync(resolve(io.repoRoot, values.plan as string), "utf8"));
  const facts = collect(values, io, plan);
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
  io.out(JSON.stringify({ format: "mc-window-preconditions/1", ok, head: facts.git.head, showdown: facts.pinned.showdown, ninjask: facts.pinned.ninjask, audit_mode: audit, plan_audit_mode: plan.audit_mode, plan_hash: planHashOf(plan), ...(facts.host?.worker == null ? {} : { worker_sha256: facts.host.worker.sha256, worker_fork_commit: facts.host.worker.fork_commit }), failed: checks.filter((c) => !c.ok).map((c) => c.name) }));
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

/** What `mc-generations.ts` left in a window's output directory (`OUT/<run id>/`, or `OUT/` itself): the runs, the runs it voided with their reasons, and the full-audit cost runs. */
interface GenerationFiles {
  runs: GenerationRun[];
  voids: { run_id: string; reason: string }[];
  cost: GenerationRun[];
}

function generationFilesOf(dir: string): GenerationFiles {
  if (!statSync(dir).isDirectory()) throw new UsageError("verdict takes the launcher's output directory");
  const folders = [dir, ...readdirSync(dir).sort().map((name) => join(dir, name))].filter((folder) => statSync(folder).isDirectory());
  const read = (name: string): unknown[] => folders.map((folder) => join(folder, name)).filter((file) => existsSync(file)).map((file) => JSON.parse(readFileSync(file, "utf8")) as unknown);
  const voids = read(VOID_FILE).map((value) => {
    const v = value as { run_id?: unknown; reason?: unknown };
    if (typeof value !== "object" || value === null || Object.keys(value).length !== 2 || typeof v.run_id !== "string" || typeof v.reason !== "string") throw new UsageError(`${VOID_FILE} is a run id and a reason`);
    return { run_id: v.run_id, reason: v.reason };
  });
  const files = { runs: readGenerationRuns(read(RUN_FILE)), voids, cost: readGenerationRuns(read(COST_FILE)) };
  if (files.runs.length + files.voids.length + files.cost.length === 0) throw new UsageError(`the output directory holds no ${RUN_FILE}`);
  return files;
}

/** The full-audit cost runs, reported apart: what each generation cost with every decision audited. Never part of the verdict. */
function renderCostRuns(cost: readonly GenerationRun[]): string[] {
  if (cost.length === 0) return [];
  return [
    "", "## Full-audit cost run (reported apart, not judged)", "",
    "| run | generation | games | decisions | CPU ms | wall ms | audit stride | audit checked | audit eligible |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ...cost.flatMap((run) => run.generations.map((g, i) => `| ${run.run_id} | ${i + 1} | ${g.games} | ${g.decisions} | ${g.cpu_ms} | ${g.wall_ms} | ${g.audit_stride} | ${g.audit_checked} | ${g.audit_eligible} |`)),
  ];
}

function generationVerdict(plan: WindowPlan & { format: "mc-window/4" }, dir: string, io: McWindowIo): number {
  const files = generationFilesOf(dir);
  if (files.voids.length > 0) {
    io.out([
      "# M-C window verdict (generations)", "", "**WINDOW VOID**: a run is void; no verdict is given. Journal the reasons, keep the output directory and re-run the window.", "",
      ...files.voids.map((v) => `- ${v.run_id}: void (${v.reason})`), `Plan hash: ${planHashOf(plan)}.`, ...renderCostRuns(files.cost), "",
    ].join("\n"));
    return 3;
  }
  const result = evaluateGenerationWindow(plan, files.runs);
  io.out(`${renderGenerationVerdict(result, plan).trimEnd()}${renderCostRuns(files.cost).join("\n")}\n`);
  return result.status === "go" ? 0 : result.status === "no-go" ? 1 : 3;
}

function verdict(values: Record<string, string | boolean | string[] | undefined>, positionals: readonly string[], io: McWindowIo): number {
  if (positionals.length !== 1) throw new UsageError("verdict takes one output directory");
  const plan = readWindowPlan(readFileSync(resolve(io.repoRoot, values.plan as string), "utf8"));
  if (plan.format === "mc-window/4") return generationVerdict(plan, resolve(positionals[0] as string), io);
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
