// `mc-window.ts`: the collector over a fake /proc, a scripted git and guard, and real files; and the verdict over a records directory.
import { chmodSync, existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createHash } from "node:crypto";
import { ACTIVE_FORMAT, jcs, type Json, PINNED_NINJASK_COMMIT, PINNED_SHOWDOWN_COMMIT, ratesOf } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { type McWindowIo, runMcWindowCli } from "../../src/throughput/mc-window-cli.ts";
import { Proc } from "../../src/throughput/procfs.ts";
import { readFileSync } from "node:fs";
import { BATTLE_A, BATTLE_B, hashOfFile, PREVIEW_A, PREVIEW_B, writeGeneration } from "./generation-fixture.ts";

const repo = new URL("../../../../", import.meta.url).pathname;
const SAMPLE = readFileSync(join(repo, "fixtures/contracts/v1/throughput-record/valid/showdown-idle-4-processes.json"), "utf8");
const plan = JSON.parse(readFileSync(join(repo, "config/throughput/mc-window.json"), "utf8")) as { slices: { pr: number }[]; game_processes: number[]; native_threads: number[] };

const statLine = (pid: number, comm: string, state = "S", ppid = 1): string => `${pid} (${comm}) ${[state, ppid, pid, pid, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 20, 0, 1, 0, 1000, 0, 0, ...Array.from({ length: 28 }, () => 0)].join(" ")}\n`;
/** A fake /proc: the given processes (pid, comm, command line), MemAvailable in KiB. */
function fakeProc(processes: { pid: number; comm: string; cmd: string[]; state?: string }[], availableKib = 20 * 1024 * 1024): Proc {
  const root = mkdtempSync(join(tmpdir(), "mc-window-proc-"));
  writeFileSync(join(root, "meminfo"), `MemTotal: 33554432 kB\nMemAvailable: ${availableKib} kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n`);
  for (const p of processes) {
    mkdirSync(join(root, String(p.pid)));
    writeFileSync(join(root, String(p.pid), "stat"), statLine(p.pid, p.comm, p.state));
    writeFileSync(join(root, String(p.pid), "cmdline"), `${p.cmd.join("\0")}\0`);
  }
  return new Proc(root);
}

const PROBE_PATH = join(repo, "config/backends/gen9championsvgc2026regmc.native-probe.admission.27c735b6-b50684fa.jsonl");
const PROBE = readFileSync(PROBE_PATH, "utf8");
const probeHeader = (JSON.parse(PROBE.split("\n")[0] as string) as { header: { backend: { backend_commit: string }; showdown_commit: string } }).header;
const ledgerHeader = { backend: { backend_commit: probeHeader.backend.backend_commit, backend_format: 1, kind: "battle-native" }, corpora: [{ id: "fresh-x" }], showdown_commit: probeHeader.showdown_commit, tier: "full" };
const ledgerLines = `${JSON.stringify({ header: ledgerHeader })}\n`;
const hash = createHash("sha256").update(jcs({ ...ledgerHeader, entities: [], pairs: [], revoked: [] } as unknown as Json)).digest("hex");
const BACKEND = { kind: "battle-native", backend_format: 1, backend_commit: probeHeader.backend.backend_commit, admission_hash: hash, routing_format: 2, tier: "full" };
const formLines = `${JSON.stringify({ header: { ...ledgerHeader, admission_hash: hash } })}\n`;

/** The files of a window at the real pins; the checkout says the pins the constants say. */
function files(): { dir: string; config: string; ledger: string; form: string; seat: string; build: string; ext: string } {
  const dir = mkdtempSync(join(tmpdir(), "mc-window-"));
  writeFileSync(join(dir, "seat.json"), `${JSON.stringify({ record: { backend: { backend_commit: "a".repeat(40) } }, record_hash: "0".repeat(64) })}\n`);
  writeFileSync(join(dir, "ledger.jsonl"), ledgerLines);
  writeFileSync(join(dir, "form.jsonl"), formLines);
  writeFileSync(join(dir, "config.json"), JSON.stringify({ generation: { games: 2048, backends: [BACKEND], baseline_games: [{ actor: "damage-aware", policy_id: "damage-aware@v3", games: 64 }] }, model: { encoder: { options: {} } } }));
  mkdirSync(join(dir, "module"));
  mkdirSync(join(dir, "ext"));
  writeFileSync(join(dir, "ext", "areneon_ext.abi3.so"), "");
  writeFileSync(join(dir, "module", "build.json"), JSON.stringify({ fork_commit: probeHeader.backend.backend_commit, fork_clean: true }));
  // the pinned engine's build, and the native probe and its format export
  mkdirSync(join(dir, "showdown", "dist", "sim"), { recursive: true });
  writeFileSync(join(dir, "showdown", "dist", "sim", "index.js"), "");
  mkdirSync(join(dir, "module", "target", "release"), { recursive: true });
  writeFileSync(join(dir, "module", "target", "release", "ninjask-probe"), "#!/bin/sh\n");
  chmodSync(join(dir, "module", "target", "release", "ninjask-probe"), 0o755);
  mkdirSync(join(dir, "module", "data", "format"), { recursive: true });
  writeFileSync(join(dir, "module", "data", "format", "gen9championsvgc2026regmc.json"), "{}");
  return { dir, config: join(dir, "config.json"), ledger: join(dir, "ledger.jsonl"), form: join(dir, "form.jsonl"), seat: join(dir, "seat.json"), build: join(dir, "module"), ext: join(dir, "ext") };
}

const verifyCalls: string[][] = [];
interface Script { tree?: string; guard?: number; verify?: number; dirty?: boolean; branch?: string; subjects?: string[]; ancestor?: number; engineHead?: string; engineDirty?: boolean; gpu?: { code: number; stdout: string } }
function io(proc: Proc, script: Script = {}, env: Record<string, string | undefined> = { ARENEON_NATIVE_AUDIT: "sampled:13" }): McWindowIo & { lines: string[]; errors: string[] } {
  const lines: string[] = [];
  const errors: string[] = [];
  return {
    lines, errors, repoRoot: repo, env, proc, out: (l) => lines.push(l), err: (l) => errors.push(l),
    run: (command, args) => {
      if (args.includes("verify")) verifyCalls.push([...args]);
      if (command === "nvidia-smi") return script.gpu ?? { code: 0, stdout: "NVIDIA GeForce RTX 4070\n" };
      if (command === "git" && String(args[1]).endsWith("showdown") && args[2] === "status") return { code: 0, stdout: script.engineDirty === true ? " M sim/battle.ts\n" : "" };
      if (command === "git" && String(args[1]).endsWith("showdown") && args[2] === "rev-parse") return { code: 0, stdout: `${script.engineHead ?? PINNED_SHOWDOWN_COMMIT}\n` };
      if (command !== "git") return args.includes("verify") ? { code: script.verify ?? 0, stdout: "decisions 200000 (floor 200000), differences 0, admitted true\n" } : { code: script.guard ?? 0, stdout: "idle: every condition holds\n" };
      const rest = args.slice(2);
      const key = rest.join(" ");
      if (key === "rev-parse HEAD") return { code: 0, stdout: `${"f".repeat(40)}\n` };
      if (key === "rev-parse --abbrev-ref HEAD") return { code: 0, stdout: `${script.branch ?? "main"}\n` };
      if (key === "status --porcelain") return { code: 0, stdout: script.dirty === true ? " M x\n" : "" };
      if (rest[0] === "log") return { code: 0, stdout: `${(script.subjects ?? plan.slices.map((s) => `feat: slice (#${s.pr})`)).join("\n")}\n` };
      if (key === "ls-tree HEAD:vendor") return { code: 0, stdout: script.tree ?? `160000 commit ${PINNED_NINJASK_COMMIT}\tninjask\n160000 commit ${PINNED_SHOWDOWN_COMMIT}\tpokemon-showdown\n` };
      if (rest[0] === "merge-base") return { code: script.ancestor ?? 0, stdout: "" };
      throw new Error(`unscripted ${key}`);
    },
  };
}
const args = (f: ReturnType<typeof files>, extra: string[] = []): string[] => [
  "preconditions", "--config", f.config, "--battle-ledger", f.ledger, "--battle-form", f.form, "--seat-admission", f.seat, "--module-root", f.build, "--wave-extension-dir", f.ext, "--l1-pid", "424242", "--showdown-root", join(f.dir, "showdown"), ...extra,
];

/** A plan with workers, and the install the worker facts are read from: `<dir>/bin/areneon-wave-worker` and `<dir>/build.json` beside the extension directory `<dir>/ext`. */
function withWorkers(f: ReturnType<typeof files>, over: { build?: object | null; chmod?: number | null; workers?: number } = {}): { plan: string; worker: string; env: Record<string, string> } {
  const worker = join(f.dir, "bin", "areneon-wave-worker");
  mkdirSync(join(f.dir, "bin"), { recursive: true });
  writeFileSync(worker, "#!/bin/sh\n");
  if (over.chmod !== null) chmodSync(worker, over.chmod ?? 0o755);
  if (over.build !== null) writeFileSync(join(f.dir, "build.json"), JSON.stringify(over.build ?? { fork_commit: probeHeader.backend.backend_commit, worker: "bin/areneon-wave-worker" }));
  const planPath = join(f.dir, "plan.json");
  writeFileSync(planPath, JSON.stringify({ ...JSON.parse(readFileSync(join(repo, "config/throughput/mc-window.json"), "utf8")) as object, native_workers: over.workers ?? 6 }));
  return { plan: planPath, worker, env: { ARENEON_NATIVE_AUDIT: "sampled:13", ARENEON_WAVE_SERVICE_COMMAND: JSON.stringify(["env", "py", "-m", "areneon_ml.native_play.service", "--worker-bin", join(f.dir, "bin", "areneon-wave-worker"), "--run-dir", "r"]) } };
}
const failedOf = (fake: { lines: string[] }): string[] => (JSON.parse(fake.lines.at(-1) as string) as { failed: string[] }).failed;

describe("mc-window preconditions with native workers", () => {
  it("passes with the worker of the artifact beside the extension and the service command naming it, and the journal line carries the plan hash of the plan with workers", () => {
    const f = files();
    const w = withWorkers(f);
    const fake = io(fakeProc([]), {}, w.env);
    expect(runMcWindowCli(args(f, ["--plan", w.plan]), fake)).toBe(0);
    expect(fake.lines.filter((l) => l.startsWith("FAIL"))).toEqual([]);
    expect(fake.lines.some((l) => l.includes("wave workers: areneon-wave-worker is of the native module's artifact"))).toBe(true);
    const plain = io(fakeProc([]), {}, { ARENEON_NATIVE_AUDIT: "sampled:13" });
    runMcWindowCli(args(f), plain);
    expect((JSON.parse(fake.lines.at(-1) as string) as { plan_hash: string }).plan_hash).not.toBe((JSON.parse(plain.lines.at(-1) as string) as { plan_hash: string }).plan_hash);
  });
  it("refuses a worker that is not executable, has no build record, is of another commit, and a service command that is unset, not a list or names another worker", () => {
    const f = files();
    expect(failedOf((() => { const w = withWorkers(f, { chmod: 0o644 }); const fake = io(fakeProc([]), {}, w.env); runMcWindowCli(args(f, ["--plan", w.plan]), fake); return fake; })())).toEqual(["wave workers"]);
    const none = withWorkers(f, { build: null });
    rmSync(join(f.dir, "build.json"), { force: true });
    const a = io(fakeProc([]), {}, none.env);
    runMcWindowCli(args(f, ["--plan", none.plan]), a);
    expect(failedOf(a)).toEqual(["wave workers"]);
    const other = withWorkers(f, { build: { fork_commit: "9".repeat(40), worker: "bin/areneon-wave-worker" } });
    const b = io(fakeProc([]), {}, other.env);
    runMcWindowCli(args(f, ["--plan", other.plan]), b);
    expect(failedOf(b)).toEqual(["wave workers"]);
    const w = withWorkers(f);
    for (const value of [undefined, "not json", '{"a":1}', "[1]", JSON.stringify(["py", "-m", "areneon_ml.native_play.service", "--worker-bin", "/elsewhere/areneon-wave-worker"]), JSON.stringify(["py", "-m", "areneon_ml.native_play.service"])]) {
      const fake = io(fakeProc([]), {}, { ARENEON_NATIVE_AUDIT: "sampled:13", ...(value === undefined ? {} : { ARENEON_WAVE_SERVICE_COMMAND: value }) });
      runMcWindowCli(args(f, ["--plan", w.plan]), fake);
      expect(failedOf(fake), String(value)).toEqual(["wave service"]);
    }
    const missing = io(fakeProc([]), {}, w.env);
    expect(runMcWindowCli(args(f, ["--plan", w.plan, "--wave-extension-dir", join(f.dir, "none", "python")]), missing)).toBe(1);
    expect(failedOf(missing)).toEqual(["wave extension", "wave workers", "wave service"]);
  });
  it("counts a process running the service or a worker as other work", () => {
    const f = files();
    const w = withWorkers(f);
    const fake = io(fakeProc([{ pid: 700, comm: "python", cmd: ["python", "-m", "areneon_ml.native_play.service"] }, { pid: 701, comm: "areneon-wave-wo", cmd: ["/x/bin/areneon-wave-worker", "--index", "0"] }]), {}, w.env);
    expect(runMcWindowCli(args(f, ["--plan", w.plan]), fake)).toBe(1);
    expect(failedOf(fake)).toEqual(["no other work"]);
  });
});

describe("mc-window preconditions", () => {
  it("passes on a coherent window at the repository's pins and prints the journal line", () => {
    // the toy ledger is at PIN and the probe ledger's commit, which are the repository's pins today
    expect(probeHeader.showdown_commit).toBe(PINNED_SHOWDOWN_COMMIT);
    expect(probeHeader.backend.backend_commit).toBe(PINNED_NINJASK_COMMIT);
    const f = files();
    const fake = io(fakeProc([{ pid: 1, comm: "init", cmd: ["init"] }]), {}, { ARENEON_NATIVE_AUDIT: "sampled:13" });
    expect(runMcWindowCli(args(f), fake)).toBe(0);
    expect(fake.errors).toEqual([]);
    expect(fake.lines.filter((l) => l.startsWith("FAIL"))).toEqual([]);
    expect(JSON.parse(fake.lines.at(-1) as string)).toEqual({ format: "mc-window-preconditions/1", ok: true, head: "f".repeat(40), showdown: PINNED_SHOWDOWN_COMMIT, ninjask: PINNED_NINJASK_COMMIT, audit_mode: "sampled:13", plan_audit_mode: "sampled:13", plan_hash: expect.stringMatching(/^[0-9a-f]{64}$/), failed: [] });
  });
  it("holds the seat record to the engine's form table (#1687): `verify` gets --forms, so a record made without the table is refused", () => {
    verifyCalls.length = 0;
    const f = files();
    expect(runMcWindowCli(args(f), io(fakeProc([{ pid: 1, comm: "init", cmd: ["init"] }]), {}, { ARENEON_NATIVE_AUDIT: "sampled:13" }))).toBe(0);
    const call = verifyCalls[0] as string[];
    const forms = call[call.indexOf("--forms") + 1] as string;
    expect(forms.endsWith(`fixtures/showdown/${ACTIVE_FORMAT}/form-table.json`)).toBe(true);
    expect(existsSync(forms)).toBe(true);
  });
  it("refuses, naming every failure: a live l1, other work, too many game processes, low RAM, a failed guard, a dirty tree", () => {
    const f = files();
    const processes = [
      { pid: 424242, comm: "python", cmd: ["python", "-m", "areneon_ml.loop", "run"] },
      ...Array.from({ length: 7 }, (_, i) => ({ pid: 500 + i, comm: "node", cmd: ["node", "packages/team-dataset/scripts/play-generation.ts"] })),
    ];
    const fake = io(fakeProc(processes, 1024), { guard: 3, dirty: true, branch: "feature" }, { ARENEON_NATIVE_AUDIT: "off" });
    expect(runMcWindowCli(args(f), fake)).toBe(1);
    const failed = (JSON.parse(fake.lines.at(-1) as string) as { failed: string[]; audit_mode: string });
    expect(failed.failed).toEqual(["branch", "clean tree", "idle guard", "l1 stopped", "game processes", "free RAM", "no other work", "audit mode"]);
    expect(failed.audit_mode).toBe("invalid");
    expect(fake.errors).toEqual(["the window does not start: fix the failed preconditions above"]);
  });
  it("sees a zombie l1 as gone, a missing file or build as a failure, and a seat outside the history", () => {
    const f = files();
    const zombie = io(fakeProc([{ pid: 424242, comm: "python", cmd: ["python"], state: "Z" }]), { ancestor: 1 });
    expect(runMcWindowCli(args(f, ["--probe-ledger", join(f.dir, "missing")]), zombie)).toBe(1);
    expect((JSON.parse(zombie.lines.at(-1) as string) as { failed: string[] }).failed).toEqual(["probe ledger", "damage-aware admission"]);
    const bare = io(fakeProc([]));
    expect(runMcWindowCli(args({ ...f, build: join(f.dir, "nowhere"), config: join(f.dir, "none.json"), seat: join(f.dir, "none") }), bare)).toBe(1);
    expect((JSON.parse(bare.lines.at(-1) as string) as { failed: string[] }).failed).toEqual(["module build", "damage-aware admission", "run config"]);
    const noExt = io(fakeProc([]));
    expect(runMcWindowCli(args(f, ["--wave-extension-dir", join(f.dir, "none")]), noExt)).toBe(1);
    expect((JSON.parse(noExt.lines.at(-1) as string) as { failed: string[] }).failed).toEqual(["wave extension"]);
  });
  it("reads a seat record that is not JSON as no admission, and treats a detached HEAD as no branch", () => {
    const f = files();
    writeFileSync(f.seat, "not json\n");
    const fake = io(fakeProc([]), { branch: "HEAD" });
    expect(runMcWindowCli(args(f), fake)).toBe(1);
    expect((JSON.parse(fake.lines.at(-1) as string) as { failed: string[] }).failed).toEqual(["branch", "damage-aware admission"]);
  });
  it("reads no pin from a checkout without the submodules, and a missing seat record or ledger as absent", () => {
    const f = files();
    const bare = io(fakeProc([]), { tree: "100644 blob abc\tREADME\n" });
    expect(runMcWindowCli(args(f, ["--seat-admission", join(f.dir, "none"), "--battle-ledger", join(f.dir, "none")]), bare)).toBe(1);
    expect((JSON.parse(bare.lines.at(-1) as string) as { failed: string[] }).failed).toEqual(["pins", "battle ledger", "damage-aware admission"]);
  });
  it("fails the admission when the admission tool refuses the record", () => {
    const f = files();
    const fake = io(fakeProc([]), { verify: 1 });
    expect(runMcWindowCli(args(f), fake)).toBe(1);
    expect((JSON.parse(fake.lines.at(-1) as string) as { failed: string[] }).failed).toEqual(["damage-aware admission"]);
  });
  it("is a usage error without a required flag, with an unknown flag or command", () => {
    const f = files();
    for (const argv of [["preconditions"], ["preconditions", "--config", f.config], ["frobnicate"], [], ["preconditions", "--nope"], ["preconditions", "extra"]]) {
      const fake = io(fakeProc([]));
      expect(runMcWindowCli(argv, fake)).toBe(2);
      expect(fake.errors[0]).toMatch(/^mc-window: /);
    }
  });
  it("treats an l1 PID that is not a number as missing", () => {
    const f = files();
    const fake = io(fakeProc([]));
    expect(runMcWindowCli(args(f).map((a) => (a === "424242" ? "abc" : a)), fake)).toBe(1);
    expect((JSON.parse(fake.lines.at(-1) as string) as { failed: string[] }).failed).toContain("l1 stopped");
  });
});

describe("mc-window verdict", () => {
  const writeRun = (out: string, id: string, arm: "showdown" | "native-wave", point: number, rate: number, extra: object = {}): void => {
    const record = JSON.parse(SAMPLE) as Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any
    record.run_id = id;
    record.report.arm = { id: arm, label: arm, parameters: [...(arm === "showdown" ? [] : [{ name: "audit_checked", value: 5000 }, { name: "audit_eligible", value: 50_000 }, { name: "audit_stride", value: 13 }]), { name: arm === "showdown" ? "game_processes" : "native_threads", value: point }, ...(arm === "showdown" ? [] : ["seat_shadow_differences", "seat_shadow_missing_reports", "seat_shadow_reference_errors", "shadow_count_mismatches", "shadow_differences", "shadow_reference_errors", "shadow_unsampled"].map((name) => ({ name, value: 0 })))] };
    record.report.counts = { ...record.report.counts, games: 2048, decisions: 79_000 };
    // a consistent record: the CPU that gives the rate, one role, no GPU, and the rates the record itself implies
    const total = Math.ceil((79_000 * 3_600_000) / rate);
    record.cpu = { ...record.cpu, total_ms: total, user_ms: total, system_ms: 0, sampled_ms: total, unsampled_ms: 0, processes_seen: 1, by_role: [{ role: "game_process", processes: 1, cpu_ms: total, peak_rss_bytes: 1 }] };
    Object.assign(record, extra);
    if (extra !== null && Object.keys(extra).length > 0) record.window = { ...record.window, exit_code: 1 };
    record.rates = ratesOf(record as never);
    mkdirSync(join(out, id), { recursive: true });
    writeFileSync(join(out, id, "record.json"), JSON.stringify(record));
  };
  const window = (nativeRate: number, voidRun = false): string => {
    const out = mkdtempSync(join(tmpdir(), "mc-window-out-"));
    for (const gp of plan.game_processes) for (const n of [1, 2, 3]) writeRun(out, `sd-${gp}-${n}`, "showdown", gp, 20_000);
    for (const t of plan.native_threads) for (const n of [1, 2, 3]) writeRun(out, `nat-${t}-${n}`, "native-wave", t, nativeRate, voidRun && t === 1 && n === 1 ? { valid: false, void_reasons: ["arm_failed"] } : {});
    return out;
  };
  it("exits 0 for a go, 1 for a no-go, 3 for a void window, and prints the journal text", () => {
    const go = io(fakeProc([]));
    const code = runMcWindowCli(["verdict", window(250_000)], go);
    expect(go.errors).toEqual([]);
    expect(code).toBe(0);
    expect(go.lines.join("\n")).toContain("**GO**");
    const nogo = io(fakeProc([]));
    expect(runMcWindowCli(["verdict", window(150_000)], nogo)).toBe(1);
    expect(nogo.lines.join("\n")).toContain("**NO-GO**");
    const voided = io(fakeProc([]));
    expect(runMcWindowCli(["verdict", window(250_000, true)], voided)).toBe(3);
    expect(voided.lines.join("\n")).toContain("nat-1-1: void (arm_failed)");
  });
  it("reads a single record's own directory, and refuses a directory with none, a file, or no argument", () => {
    const own = mkdtempSync(join(tmpdir(), "mc-window-one-"));
    writeFileSync(join(own, "record.json"), SAMPLE);
    const one = io(fakeProc([]));
    expect(runMcWindowCli(["verdict", own], one)).toBe(3);
    const empty = io(fakeProc([]));
    expect(runMcWindowCli(["verdict", mkdtempSync(join(tmpdir(), "mc-window-empty-"))], empty)).toBe(2);
    expect(empty.errors[0]).toMatch(/holds no record/);
    expect(runMcWindowCli(["verdict", join(own, "record.json")], io(fakeProc([])))).toBe(2);
    expect(runMcWindowCli(["verdict"], io(fakeProc([])))).toBe(2);
  });
});

const V4_PLAN = join(repo, "config/throughput/mc-window-generations.json");

/** A native window of generations ready for `preconditions`: the worker install, a v4 plan, two generations of one lineage and the seat configuration. */
function v4Window(f: ReturnType<typeof files>, over: { seat?: object; command?: (seat: string, worker: string) => string[] } = {}): { env: Record<string, string>; run: string; seat: string } {
  const w = withWorkers(f);
  const seat = join(f.dir, "seat-config.json");
  writeFileSync(seat, JSON.stringify(over.seat ?? { shadow_rate_ppm: 100000, shadow_seed: "1" }));
  const run = join(f.dir, "run");
  writeGeneration(run, 1, { preview: PREVIEW_A, battle: BATTLE_A }, { configHash: hashOfFile(f.config) });
  writeGeneration(run, 2, { preview: PREVIEW_B, battle: BATTLE_B }, { configHash: hashOfFile(f.config) });
  const command = over.command?.(seat, w.worker) ?? ["env", "py", "-m", "areneon_ml.native_play.service", "--worker-bin", w.worker, "--slots", "512", "--run-dir", "r", "--damage-aware-config", seat];
  return { env: { ARENEON_NATIVE_AUDIT: "sampled:13", ARENEON_WAVE_SERVICE_COMMAND: JSON.stringify(command) }, run, seat };
}
const v4Args = (f: ReturnType<typeof files>, run: string, extra: string[] = []): string[] => args(f, ["--plan", V4_PLAN, "--run-dir", run, "--checkpoint-a", "1", "--checkpoint-b", "2", ...extra]);

describe("mc-window preconditions with an mc-window/4 plan", () => {
  it("passes with two lineage checkpoints, the seat shadow set as the plan says and a service command without checkpoints", () => {
    const f = files();
    const v = v4Window(f);
    const fake = io(fakeProc([]), {}, v.env);
    expect(runMcWindowCli(v4Args(f, v.run), fake)).toBe(0);
    expect(fake.lines.filter((l) => l.startsWith("FAIL"))).toEqual([]);
    expect(fake.lines.filter((l) => /^ok {3}(checkpoints|seat shadow|service command)/.test(l))).toHaveLength(3);
  });
  it("names each rule it refuses: no checkpoints given, a config under the generation size, a seat shadow not set, a service command with a checkpoint id", () => {
    const f = files();
    const v = v4Window(f);
    const none = io(fakeProc([]), {}, v.env);
    expect(runMcWindowCli(args(f, ["--plan", V4_PLAN]), none)).toBe(1);
    expect(failedOf(none)).toEqual(["checkpoints"]);
    writeFileSync(f.config, JSON.stringify({ generation: { games: 1000, backends: [BACKEND], baseline_games: [{ actor: "damage-aware", policy_id: "damage-aware@v3", games: 64 }] }, model: { encoder: { options: {} } } }));
    const small = io(fakeProc([]), {}, v.env);
    runMcWindowCli(v4Args(f, v.run), small);
    expect(failedOf(small)).toEqual(["run config", "checkpoints"]);
    expect(small.lines.find((l) => l.startsWith("FAIL run config"))).toContain("at least 1280");
    const g = files();
    const open = v4Window(g, { seat: { root: "/r" } });
    const seat = io(fakeProc([]), {}, open.env);
    runMcWindowCli(v4Args(g, open.run), seat);
    expect(failedOf(seat)).toEqual(["seat shadow"]);
    const h = files();
    const named = v4Window(h, { command: (seat2, worker) => ["env", "py", "-m", "areneon_ml.native_play.service", "--worker-bin", worker, "--slots", "512", "--battle", BATTLE_A, "--damage-aware-config", seat2] });
    const cmd = io(fakeProc([]), {}, named.env);
    runMcWindowCli(v4Args(h, named.run), cmd);
    expect(failedOf(cmd)).toEqual(["service command"]);
  });
});

describe("mc-window preconditions: the service's slots", () => {
  const withSlots = (slots: string[]): ReturnType<typeof io> & { code: number } => {
    const f = files();
    const v = v4Window(f, { command: (seat, worker) => ["env", "py", "-m", "areneon_ml.native_play.service", "--worker-bin", worker, ...slots, "--damage-aware-config", seat] });
    const fake = io(fakeProc([]), {}, v.env);
    return Object.assign(fake, { code: runMcWindowCli(v4Args(f, v.run), fake) });
  };
  it("passes when the service command's --slots is the plan's", () => {
    const fake = withSlots(["--slots", "512"]);
    expect(fake.code).toBe(0);
    expect(fake.lines.find((l) => l.startsWith("ok   service slots"))).toContain("512");
  });
  it("refuses a command with another slot count or none, naming the rule", () => {
    for (const slots of [["--slots", "64"], ["--slots=128"], []]) {
      const fake = withSlots(slots);
      expect(fake.code, slots.join(" ")).toBe(1);
      expect(failedOf(fake)).toEqual(["service slots"]);
      expect(fake.lines.find((l) => l.startsWith("FAIL service slots"))).toContain("512");
    }
  });
});

describe("mc-window preflight: the host's own preconditions with an mc-window/4 plan", () => {
  const run = (f: ReturnType<typeof files>, script: Script = {}, extra: string[] = []): ReturnType<typeof io> & { code: number } => {
    const v = v4Window(f);
    const fake = io(fakeProc([]), script, v.env);
    return Object.assign(fake, { code: runMcWindowCli(v4Args(f, v.run, extra), fake) });
  };
  it("checks the engine build, the native build, the wave worker and the GPU beside the rest, and records the worker's hash and fork commit in the journal line", () => {
    const f = files();
    const fake = run(f);
    expect(fake.errors).toEqual([]);
    expect(fake.code).toBe(0);
    for (const name of ["engine build", "ninjask build", "wave worker record", "GPU"]) expect(fake.lines.some((l) => l.startsWith(`ok   ${name}:`))).toBe(true);
    const journal = JSON.parse(fake.lines.at(-1) as string) as { worker_sha256: string; worker_fork_commit: string };
    expect(journal.worker_sha256).toBe(createHash("sha256").update("#!/bin/sh\n").digest("hex"));
    expect(journal.worker_fork_commit).toBe(probeHeader.backend.backend_commit);
    expect(fake.lines.find((l) => l.startsWith("ok   wave worker record"))).toContain(journal.worker_sha256.slice(0, 16));
  });
  it("names the engine rule: no build, or a checkout at another commit than the pin", () => {
    const f = files();
    rmSync(join(f.dir, "showdown", "dist"), { recursive: true });
    const missing = run(f);
    expect(missing.code).toBe(1);
    expect(failedOf(missing)).toEqual(["engine build"]);
    expect(missing.lines.find((l) => l.startsWith("FAIL engine build"))).toContain("make showdown");
    const moved = run(files(), { engineHead: "7244fe8e28fa8bc4d0809ae30d183c608b62bb2b" });
    expect(failedOf(moved)).toEqual(["engine build"]);
    expect(moved.lines.find((l) => l.startsWith("FAIL engine build"))).toContain("7244fe8e");
    const unreadable = run(files(), { engineHead: "" });
    expect(failedOf(unreadable)).toEqual(["engine build"]);
    const dirty = run(files(), { engineDirty: true });
    expect(failedOf(dirty)).toEqual(["engine build"]);
    expect(dirty.lines.find((l) => l.startsWith("FAIL engine build"))).toContain("uncommitted");
  });
  it("names the native build rule: no probe binary, a probe that cannot run, no format export", () => {
    const f = files();
    rmSync(join(f.build, "target"), { recursive: true });
    expect(failedOf(run(f))).toEqual(["ninjask build"]);
    const g = files();
    chmodSync(join(g.build, "target", "release", "ninjask-probe"), 0o644);
    expect(failedOf(run(g))).toEqual(["ninjask build"]);
    const h = files();
    rmSync(join(h.build, "data"), { recursive: true });
    const noDex = run(h);
    expect(failedOf(noDex)).toEqual(["ninjask build"]);
    expect(noDex.lines.find((l) => l.startsWith("FAIL ninjask build"))).toContain("gen9championsvgc2026regmc.json");
  });
  it("names the worker record rule: no worker to hash, or an install without a fork commit", () => {
    const f = files();
    const v = v4Window(f);
    rmSync(join(f.dir, "bin", "areneon-wave-worker"));
    const fake = io(fakeProc([]), {}, v.env);
    runMcWindowCli(v4Args(f, v.run), fake);
    expect(failedOf(fake)).toContain("wave worker record");
    expect(fake.lines.at(-1)).not.toContain("worker_sha256");
  });
  it("fails closed when the worker's build record names no fork commit", () => {
    const f = files();
    const v = v4Window(f);
    writeFileSync(join(f.dir, "build.json"), JSON.stringify({ worker: "bin/areneon-wave-worker" }));
    const fake = io(fakeProc([]), {}, v.env);
    runMcWindowCli(v4Args(f, v.run), fake);
    expect(failedOf(fake)).toContain("wave worker record");
  });
  it("names the GPU rule: no card visible, nvidia-smi failing or listing nothing", () => {
    for (const gpu of [{ code: 1, stdout: "" }, { code: 0, stdout: "\n" }]) {
      const fake = run(files(), { gpu });
      expect(fake.code).toBe(1);
      expect(failedOf(fake)).toEqual(["GPU"]);
      expect(fake.lines.find((l) => l.startsWith("FAIL GPU"))).toMatch(/nvidia-smi/);
    }
  });
  it("does not ask for a damage-aware baseline entry of a generation plan: the training loop seats none", () => {
    const f = files();
    writeFileSync(f.config, JSON.stringify({ generation: { games: 1536, backends: [BACKEND], baseline_games: [] }, model: { encoder: { options: {} } } }));
    const v = v4Window(f);
    const fake = io(fakeProc([]), {}, v.env);
    runMcWindowCli(v4Args(f, v.run), fake);
    expect(fake.lines.filter((l) => l.startsWith("FAIL run config"))).toEqual([]);
  });
  it("is the only gate of the host's checks: a plan without generations asks for none of them", () => {
    const f = files();
    const fake = io(fakeProc([]), {}, { ARENEON_NATIVE_AUDIT: "sampled:13" });
    runMcWindowCli(args(f), fake);
    expect(fake.lines.some((l) => /GPU|engine build|ninjask build/.test(l))).toBe(false);
    expect(fake.lines.at(-1)).not.toContain("worker_sha256");
  });
  it("accepts the window's reviewed training config, which is the training config with the generation scaled and nothing else", () => {
    const source = JSON.parse(readFileSync(join(repo, "config/training/public-gpu16.json"), "utf8")) as { generation: { games: number; baseline_games: { games: number }[] } };
    const reviewed = JSON.parse(readFileSync(join(repo, "config/training/public-gpu16-window.json"), "utf8")) as typeof source;
    const without = (c: typeof source): unknown => ({ ...c, generation: { ...c.generation, games: 0, baseline_games: c.generation.baseline_games.map((b) => ({ ...b, games: 0 })) } });
    expect(without(reviewed)).toEqual(without(source));
    expect(reviewed.generation.games).toBeGreaterThanOrEqual((JSON.parse(readFileSync(V4_PLAN, "utf8")) as { min_native_games_per_generation: number }).min_native_games_per_generation);
    // the baseline share is the training config's, exactly
    const share = (c: typeof source): [number, number] => [c.generation.baseline_games.reduce((n, b) => n + b.games, 0), c.generation.games];
    expect(share(reviewed)[0] * share(source)[1]).toBe(share(source)[0] * share(reviewed)[1]);
    expect(reviewed.generation.baseline_games.map((b) => b.games)).toEqual(source.generation.baseline_games.map((b) => (b.games * reviewed.generation.games) / source.generation.games));
    const f = files();
    // the reviewed config names no backend entry (the window's run adds the one of its ledger)
    writeFileSync(f.config, JSON.stringify({ ...reviewed, generation: { ...reviewed.generation, backends: [BACKEND] } }));
    const v = v4Window(f);
    const fake = io(fakeProc([]), {}, v.env);
    runMcWindowCli(v4Args(f, v.run), fake);
    expect(fake.lines.filter((l) => l.startsWith("FAIL"))).toEqual([]);
    expect(fake.lines.find((l) => l.startsWith("ok   run config"))).toContain("generation.games 1536 (at least 1280), features off");
  });
});

/** A generation of a native or Showdown run, in the numbers a passing window has. */
const gen = (arm: "native-wave" | "showdown", cpu: number, wall = 5000): object => (arm === "native-wave"
  ? { games: 1500, native_games: 1400, decisions: 6000, cpu_ms: cpu, wall_ms: wall, shadow_games: 100, shadow_diffs: 0, audit_stride: 13, audit_checked: 1100, audit_eligible: 6000 }
  : { games: 1500, native_games: 0, decisions: 6000, cpu_ms: cpu, wall_ms: wall, shadow_games: 0, shadow_diffs: 0, audit_stride: 0, audit_checked: 0, audit_eligible: 0 });
const runOf = (id: string, arm: "native-wave" | "showdown", setting: number): object => ({ run_id: id, arm, setting, generations: [gen(arm, arm === "native-wave" ? 20_000 : 200_000, 10_000), ...Array.from({ length: 6 }, () => gen(arm, arm === "native-wave" ? 10_000 : 200_000))] });
function writeRuns(dir: string, runs: object[], file = "generation-run.json"): void {
  for (const run of runs) {
    const id = (run as { run_id: string }).run_id;
    mkdirSync(join(dir, id), { recursive: true });
    writeFileSync(join(dir, id, file), `${JSON.stringify(run)}\n`);
  }
}
const fullWindow = (): object[] => [2, 4].flatMap((t) => [1, 2, 3].map((r) => runOf(`mc-t${t}-r${r}`, "native-wave", t))).concat([4, 6].flatMap((g) => [1, 2, 3].map((r) => runOf(`mc-gp${g}-r${r}`, "showdown", g))));

describe("mc-window verdict with an mc-window/4 plan", () => {
  const verdictOf = (dir: string): ReturnType<typeof io> & { code: number } => {
    const fake = io(fakeProc([]));
    return Object.assign(fake, { code: runMcWindowCli(["verdict", dir, "--plan", V4_PLAN], fake) });
  };
  it("judges the generation runs of a finished window: a go with K1 passed, over the launcher's own records", () => {
    const dir = mkdtempSync(join(tmpdir(), "mc-window-v4-"));
    writeRuns(dir, fullWindow());
    const fake = verdictOf(dir);
    expect(fake.lines.join("\n")).toContain("K1 PASS");
    expect(fake.code).toBe(0);
    expect(fake.lines.join("\n")).toContain("Plan hash:");
  });
  it("is incomplete while a setting has fewer runs than the plan's repeats, and never judges a run's records read from a half window as a go", () => {
    const dir = mkdtempSync(join(tmpdir(), "mc-window-v4-"));
    writeRuns(dir, fullWindow().slice(1));
    const fake = verdictOf(dir);
    expect(fake.code).toBe(3);
    expect(fake.lines.join("\n")).toContain("INCOMPLETE");
  });
  it("is void, with the launcher's reason, when a run is void, and reports the full-audit cost run apart", () => {
    const dir = mkdtempSync(join(tmpdir(), "mc-window-v4-"));
    writeRuns(dir, fullWindow());
    mkdirSync(join(dir, "mc-t2-r9"));
    writeFileSync(join(dir, "mc-t2-r9", "generation-void.json"), JSON.stringify({ run_id: "mc-t2-r9", reason: "the session exited with code 9 before generation 3 ended" }));
    writeRuns(dir, [{ ...(runOf("cost-t2", "native-wave", 2) as object), generations: [gen("native-wave", 30_000), gen("native-wave", 20_000)] }], "generation-cost-run.json");
    const fake = verdictOf(dir);
    expect(fake.code).toBe(3);
    const text = fake.lines.join("\n");
    expect(text).toContain("WINDOW VOID");
    expect(text).toContain("- mc-t2-r9: void (the session exited with code 9 before generation 3 ended)");
    expect(text).toContain("Full-audit cost run (reported apart, not judged)");
    expect(text).toContain("| cost-t2 | 2 |");
  });
  it("appends the cost run to a judged window, and refuses a directory with nothing in it, a file that is not a directory and a malformed void record", () => {
    const dir = mkdtempSync(join(tmpdir(), "mc-window-v4-"));
    writeRuns(dir, fullWindow());
    writeRuns(dir, [runOf("cost-t2", "native-wave", 2)], "generation-cost-run.json");
    expect(verdictOf(dir).lines.join("\n")).toContain("Full-audit cost run");
    const empty = verdictOf(mkdtempSync(join(tmpdir(), "mc-window-v4-")));
    expect(empty.code).toBe(2);
    expect(empty.errors[0]).toMatch(/holds no generation-run.json/);
    expect(verdictOf(join(dir, "mc-t2-r1", "generation-run.json")).code).toBe(2);
    const bad = mkdtempSync(join(tmpdir(), "mc-window-v4-"));
    writeFileSync(join(bad, "generation-void.json"), JSON.stringify({ run_id: "x" }));
    expect(verdictOf(bad).errors[0]).toMatch(/a run id and a reason/);
  });
});
