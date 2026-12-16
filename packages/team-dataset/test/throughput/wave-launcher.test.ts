// The M-C wave launcher (#1539): it prepares the standing, runs the play script's native wave path with the thread count and the wave host
// command, and writes the harness's ArmReport from the run record and the native summary's wave block. A stand-in play script and a fake wave host process stand for the real ones.
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { readArmReport } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { UsageError } from "../../src/throughput/errors.ts";
import { classifyMc, mcArm } from "../../src/throughput/mc-arm.ts";
import { evaluateWindow, readWindowPlan } from "../../src/throughput/mc-window.ts";
import type { ThroughputRecord } from "@areneon/showdown-bridge";
import { nsToMs, runWaveLauncher, WaveLauncherError, type WaveLauncherIo } from "../../src/throughput/wave-launcher.ts";
import { tempDir } from "./support.ts";

const FAKE_WAVE_PLAY = new URL("./fake-wave-play.ts", import.meta.url).pathname;
const POLICY = `policy:${"a".repeat(64)}`;
const HOST = JSON.stringify([process.execPath, "-e", "const t=Date.now();for(let u=process.cpuUsage();u.user+u.system<20000;u=process.cpuUsage()){}", "areneon_ml.native_play"]);

const argv = (dir: string, extra: string[] = []): string[] => [
  "--native-wave", "--native-threads", "3", "--arm-report", join(dir, "report.json"), "--work-dir", join(dir, "work"),
  "--config", join(dir, "config.json"), "--run-dir", "/runs/lr1", "--preview", "p".repeat(64), "--battle", "b".repeat(64), "--engine-data", "/repo/engine-data.json",
  "--worker-python", "/repo/.venv/bin/python", "--ids-python", "/repo/.venv/bin/python", "--backend-ledger", "/l.jsonl", "--policy-id", POLICY, "--encoder-version", "enc1:abc",
  "--play-script", FAKE_WAVE_PLAY, "--node", process.execPath, "--wave-host-command", HOST, ...extra,
];
const io = (calls: { command: string; args: readonly string[] }[] = []): WaveLauncherIo => ({
  repoRoot: process.cwd(),
  env: {},
  run: (command, args) => {
    calls.push({ command, args });
    return `${JSON.stringify({ state: args[args.indexOf("--state-out") + 1] })}\n`;
  },
});
const withConfig = (dir: string): void => writeFileSync(join(dir, "config.json"), JSON.stringify({}));

const voided = async (env: Record<string, string>, message: string): Promise<void> => {
  const dir = tempDir();
  withConfig(dir);
  await expect(runWaveLauncher(argv(dir), { ...io(), env })).rejects.toThrow(message);
  await expect(runWaveLauncher(argv(dir), { ...io(), env })).rejects.toBeInstanceOf(WaveLauncherError);
  expect(existsSync(join(dir, "report.json"))).toBe(false);
};

describe("the launcher's own report through mcArm and the window", () => {
  const root = new URL("../../../../", import.meta.url);
  const sample = JSON.parse(readFileSync(new URL("fixtures/contracts/v1/throughput-record/valid/showdown-idle-4-processes.json", root), "utf8")) as ThroughputRecord;
  const plan = readWindowPlan(readFileSync(new URL("packages/team-dataset/test/throughput/mc-window-3.plan.json", root), "utf8"));
  const collect = async (env: Record<string, string>) => {
    const dir = tempDir();
    withConfig(dir);
    await runWaveLauncher(argv(dir), { ...io(), env });
    const reportPath = join(dir, "report.json");
    const arm = mcArm({ command: "x", args: [], cwd: dir, threads: 3, reportPath, poolId: "p", poolHash: null, gpu: false });
    return arm.collect({ runDir: dir, stdoutPath: "", stderrPath: "", exitCode: 0, wallMs: 1 });
  };
  const judge = (report: Awaited<ReturnType<typeof collect>>) => evaluateWindow(plan, [
    { ...sample, run_id: "mc-t3-r1", report: { ...sample.report, arm: report.arm, plan: report.plan } },
    { ...sample, run_id: "mc-gp4-r1", report: { ...sample.report, plan: report.plan } },
  ]);
  it("accepts the launcher's native_threads (the harness's value) and keeps its shadow counts, so the window is not void for them", async () => {
    const report = await collect({});
    expect(report.arm.parameters.map((p) => p.name)).toEqual(["audit_checked", "audit_eligible", "audit_ms", "audit_stride", "native_threads", "seat_shadow_differences", "seat_shadow_missing_reports", "seat_shadow_reference_errors", "shadow_count_mismatches", "shadow_differences", "shadow_reference_errors", "shadow_unsampled"]);
    expect(judge(report).reasons.filter((r) => /shadow|ArmReport|differ in|parameter/.test(r))).toEqual([]);
  });
  it("carries a nonzero shadow count through to the verdict", async () => {
    const report = await collect({ FAKE_DIVERGENCES: "1" });
    expect(judge(report).reasons).toContain("mc-t3-r1: shadow_differences is 1, not 0");
  });
});

describe("runWaveLauncher: the report", () => {
  it("writes an ArmReport that validates, from the run record, the summary and the stage figures, and runs the standing first", async () => {
    const dir = tempDir();
    withConfig(dir);
    const calls: { command: string; args: readonly string[] }[] = [];
    await runWaveLauncher(argv(dir), io(calls));
    expect(calls).toHaveLength(1);
    expect(calls[0]?.args).toContain("areneon_ml.loop.native_standing");
    const report = readArmReport(JSON.parse(readFileSync(join(dir, "report.json"), "utf8")));
    expect(report.arm.parameters).toEqual([{ name: "audit_checked", value: 122 }, { name: "audit_eligible", value: 122 }, { name: "audit_ms", value: 7 }, { name: "audit_stride", value: 0 }, { name: "native_threads", value: 3 }, { name: "seat_shadow_differences", value: 0 }, { name: "seat_shadow_missing_reports", value: 0 }, { name: "seat_shadow_reference_errors", value: 0 }, { name: "shadow_count_mismatches", value: 0 }, { name: "shadow_differences", value: 0 }, { name: "shadow_reference_errors", value: 0 }, { name: "shadow_unsampled", value: 0 }]);
    expect(report.counts).toMatchObject({ decisions: 122, games_on_showdown: expect.any(Number) });
    expect(report.counts.games).toBeGreaterThan(0);
  });

  it("records the shadow differences and reference errors of the check and of the damage-aware seat as parameters, for the window to judge", async () => {
    const dir = tempDir();
    withConfig(dir);
    const env = { FAKE_DIVERGENCES: "2", FAKE_REFERENCE_LIMIT: "3", FAKE_SEAT_DIFFS: "4", FAKE_SEAT_REF_ERRORS: "5", FAKE_SEAT_MISSING: "6", FAKE_COUNT_MISMATCHES: "7" };
    await runWaveLauncher(argv(dir), { ...io(), env });
    const report = readArmReport(JSON.parse(readFileSync(join(dir, "report.json"), "utf8")));
    expect(report.arm.parameters.slice(5)).toEqual([{ name: "seat_shadow_differences", value: 4 }, { name: "seat_shadow_missing_reports", value: 6 }, { name: "seat_shadow_reference_errors", value: 5 }, { name: "shadow_count_mismatches", value: 7 }, { name: "shadow_differences", value: 2 }, { name: "shadow_reference_errors", value: 3 }, { name: "shadow_unsampled", value: 0 }]);
  });

  it("records a shadow check that sampled no game as unsampled, and an empty list of shadow checks too", async () => {
    for (const env of [{ FAKE_NO_SAMPLE: "1" }, { FAKE_EMPTY_SHADOW: "1" }]) {
      const dir = tempDir();
      withConfig(dir);
      await runWaveLauncher(argv(dir), { ...io(), env });
      const report = readArmReport(JSON.parse(readFileSync(join(dir, "report.json"), "utf8")));
      expect(report.arm.parameters.find((p) => p.name === "shadow_unsampled")?.value).toBe(1);
    }
  });

  it("records the audit the run carried out: full (stride 0) when unset or full, the stride when sampled, with the decisions it checked and its time", async () => {
    const parameters = async (env: Record<string, string>): Promise<Record<string, number>> => {
      const dir = tempDir();
      withConfig(dir);
      await runWaveLauncher(argv(dir), { ...io(), env });
      const report = readArmReport(JSON.parse(readFileSync(join(dir, "report.json"), "utf8")));
      return Object.fromEntries(report.arm.parameters.filter((p) => p.name.startsWith("audit_")).map((p) => [p.name, p.value]));
    };
    expect(await parameters({ ARENEON_NATIVE_AUDIT: "full" })).toEqual({ audit_checked: 122, audit_eligible: 122, audit_ms: 7, audit_stride: 0 });
    expect(await parameters({ ARENEON_NATIVE_AUDIT: "sampled:13", FAKE_AUDIT_MODE: "sampled", FAKE_AUDIT_CHECKED: "6", FAKE_AUDIT_MS: "3" })).toEqual({ audit_checked: 6, audit_eligible: 122, audit_ms: 3, audit_stride: 13 });
  });

  it("counts as eligible for the audit only the native games' decisions, not those of a game routed to Showdown", async () => {
    const dir = tempDir();
    withConfig(dir);
    await runWaveLauncher(argv(dir), { ...io(), env: { FAKE_ROUTED_DECISIONS: "50", FAKE_EXAMPLES: "172" } });
    const report = readArmReport(JSON.parse(readFileSync(join(dir, "report.json"), "utf8")));
    expect(report.counts.decisions).toBe(172);
    expect(report.arm.parameters.find((p) => p.name === "audit_eligible")?.value).toBe(122);
  });

  it("is void when the summary has no tensor audit, a malformed one, an audit mode other than the setting's, or the setting is off", async () => {
    await voided({ FAKE_NO_AUDIT: "1" }, "tensor audit");
    await voided({ FAKE_AUDIT_CHECKED: "-1" }, "tensor audit");
    await voided({ FAKE_AUDIT_MODE: "sampled" }, "ran in sampled mode, not the full of ARENEON_NATIVE_AUDIT");
    await voided({ ARENEON_NATIVE_AUDIT: "sampled:13" }, "ran in full mode, not the sampled of ARENEON_NATIVE_AUDIT");
    await voided({ ARENEON_NATIVE_AUDIT: "off", FAKE_AUDIT_MODE: "off" }, "audited, full or sampled");
  });

  it("is void when the summary lists no shadow check", async () => {
    await voided({ FAKE_NO_SHADOW: "1" }, "shadow list");
  });

  it("maps every stage of the wave block: nanoseconds to whole milliseconds (rounded half up), probes 0, sorted by name", async () => {
    const dir = tempDir();
    withConfig(dir);
    await runWaveLauncher(argv(dir), io());
    const report = readArmReport(JSON.parse(readFileSync(join(dir, "report.json"), "utf8")));
    expect(report.stages).toEqual([{ name: "engine", ms: 2 }, { name: "policy", ms: 3 }, { name: "probes", ms: 0 }, { name: "reducer_encoder", ms: 2 }, { name: "sampler", ms: 0 }]);
    expect([nsToMs(0), nsToMs(499_999), nsToMs(500_000), nsToMs(1_499_999)]).toEqual([0, 0, 1, 1]);
  });

  it("gives the play command the thread count, the wave flags and the host command, and the standing the thread count", async () => {
    const dir = tempDir();
    withConfig(dir);
    const calls: { command: string; args: readonly string[] }[] = [];
    await runWaveLauncher(argv(dir), io(calls));
    const seen = JSON.parse(readFileSync(join(dir, "work", "play", "flags.json"), "utf8")) as { argv: string[]; host: string[] };
    expect(seen.argv).toEqual(expect.arrayContaining(["--native-state", "--native-wave", "--native-summary", "--profile"]));
    expect(seen.argv[seen.argv.indexOf("--native-threads") + 1]).toBe("3");
    expect(seen.host).toEqual(JSON.parse(HOST));
    expect(calls[0]?.args.slice(calls[0].args.indexOf("--threads"))).toEqual(["--threads", "3"]);
  });

  it("gives the play the tensor audit's digest command from the run config and the engine data, unless the environment names one", async () => {
    const dir = tempDir();
    withConfig(dir);
    await runWaveLauncher(argv(dir), io());
    const seen = (): { audit: string } => JSON.parse(readFileSync(join(dir, "work", "play", "flags.json"), "utf8")) as { audit: string };
    expect(JSON.parse(seen().audit)).toEqual(["/repo/.venv/bin/python", "-m", "areneon_ml.loop.digest_service", "--config", join(dir, "config.json"), "--engine-data", "/repo/engine-data.json"]);
    await runWaveLauncher(argv(dir), { ...io(), env: { ARENEON_AUDIT_COMMAND: '["audit","--mine"]' } });
    expect(JSON.parse(seen().audit)).toEqual(["audit", "--mine"]);
  });

  it("takes the host command from the environment when no flag gives it, and the process is named a wave host by the harness", async () => {
    const dir = tempDir();
    withConfig(dir);
    const flags = argv(dir);
    flags.splice(flags.indexOf("--wave-host-command"), 2);
    await runWaveLauncher(flags, { ...io(), env: { ARENEON_WAVE_HOST_COMMAND: HOST } });
    expect(existsSync(join(dir, "report.json"))).toBe(true);
    expect(classifyMc(["/py", "-m", "areneon_ml.native_play"], "python")).toBe("wave_host");
  });
});

describe("runWaveLauncher: the Rust workers", () => {
  const SERVICE = JSON.stringify([process.execPath, "-e", "0", "areneon_ml.native_play.service", "--worker-bin", "/w/areneon-wave-worker"]);
  const withoutHost = (dir: string, extra: string[]): string[] => {
    const flags = argv(dir, extra);
    flags.splice(flags.indexOf("--wave-host-command"), 2);
    return flags;
  };
  const seen = (dir: string): { argv: string[]; host_env?: string; service_env?: string } => JSON.parse(readFileSync(join(dir, "work", "play", "flags.json"), "utf8"));

  it("gives the play --native-workers and the service command, not the host command, and records native_workers beside the thread count", async () => {
    const dir = tempDir();
    withConfig(dir);
    await runWaveLauncher(withoutHost(dir, ["--native-workers", "12"]), { ...io(), env: { ARENEON_WAVE_SERVICE_COMMAND: SERVICE, ARENEON_WAVE_HOST_COMMAND: HOST } });
    const flags = seen(dir);
    expect(flags.argv[flags.argv.indexOf("--native-workers") + 1]).toBe("12");
    expect(flags.service_env).toBe(SERVICE);
    expect(flags.host_env).toBe(HOST);
    const report = readArmReport(JSON.parse(readFileSync(join(dir, "report.json"), "utf8")));
    expect(report.arm.parameters.filter((p) => p.name.startsWith("native_"))).toEqual([{ name: "native_threads", value: 3 }, { name: "native_workers", value: 12 }]);
  });

  it("gives the play no --native-workers and no worker parameter when the in-process host plays", async () => {
    const dir = tempDir();
    withConfig(dir);
    await runWaveLauncher(argv(dir), io());
    expect(seen(dir).argv).not.toContain("--native-workers");
    expect(seen(dir).service_env).toBeUndefined();
    expect(readArmReport(JSON.parse(readFileSync(join(dir, "report.json"), "utf8"))).arm.parameters.map((p) => p.name)).not.toContain("native_workers");
  });

  it("refuses workers without a usable service command, a bad worker count and a command that is not the service", async () => {
    const dir = tempDir();
    withConfig(dir);
    const env = { ARENEON_WAVE_SERVICE_COMMAND: SERVICE };
    await expect(runWaveLauncher(withoutHost(dir, ["--native-workers", "2"]), io())).rejects.toThrow("ARENEON_WAVE_SERVICE_COMMAND");
    await expect(runWaveLauncher(withoutHost(dir, ["--native-workers", "2"]), { ...io(), env: { ARENEON_WAVE_SERVICE_COMMAND: "not json" } })).rejects.toThrow("JSON list");
    await expect(runWaveLauncher(withoutHost(dir, ["--native-workers", "2"]), { ...io(), env: { ARENEON_WAVE_SERVICE_COMMAND: "[]" } })).rejects.toBeInstanceOf(UsageError);
    await expect(runWaveLauncher(withoutHost(dir, ["--native-workers", "2"]), { ...io(), env: { ARENEON_WAVE_SERVICE_COMMAND: '["py","-m","other"]' } })).rejects.toThrow("does not run");
    for (const bad of ["0", "1000", "x"]) await expect(runWaveLauncher(withoutHost(dir, ["--native-workers", bad]), { ...io(), env })).rejects.toBeInstanceOf(UsageError);
    expect(existsSync(join(dir, "report.json"))).toBe(false);
  });

  it("passes the harness's check: the worker count is a parameter the window's arm and the launcher agree on", async () => {
    const dir = tempDir();
    withConfig(dir);
    await runWaveLauncher(withoutHost(dir, ["--native-workers", "4"]), { ...io(), env: { ARENEON_WAVE_SERVICE_COMMAND: SERVICE } });
    const reportPath = join(dir, "report.json");
    const agree = await mcArm({ command: "x", args: ["{workers}"], cwd: dir, threads: 3, workers: 4, reportPath, poolId: "p", poolHash: null, gpu: false }).collect({ runDir: dir, stdoutPath: "", stderrPath: "", exitCode: 0, wallMs: 1 });
    expect(agree.arm.parameters.filter((p) => p.name === "native_workers")).toEqual([{ name: "native_workers", value: 4 }]);
    await expect(Promise.resolve().then(() => mcArm({ command: "x", args: ["{workers}"], cwd: dir, threads: 3, workers: 5, reportPath, poolId: "p", poolHash: null, gpu: false }).collect({ runDir: dir, stdoutPath: "", stderrPath: "", exitCode: 0, wallMs: 1 }))).rejects.toThrow("void");
  });
});

describe("runWaveLauncher: the cases that void the run", () => {

  it("is void with a typed error when the play left no summary, no wave block or no stages, or did not commit its first attempt", async () => {
    await voided({ FAKE_NO_SUMMARY: "1" }, "no readable summary");
    await voided({ FAKE_NO_WAVE: "1" }, "wave block");
    await voided({ FAKE_NO_STAGES: "1" }, "stages");
    await voided({ FAKE_ATTEMPTS: "2" }, "first attempt");
    await voided({ FAKE_DIVERGENCES: "-1" }, "divergence count");
    await voided({ FAKE_BAD_SHADOW: "1" }, "shadow list lacks");
    await voided({ FAKE_BAD_SEAT: "1" }, "seat shadow counts");
    await voided({ FAKE_BAD_STAGE: "1" }, "engine_ns");
    await voided({ FAKE_NO_LEAGUE: "1" }, "league-run.json");
    await voided({ FAKE_HASH: "x" }, "run config hash");
    await voided({ FAKE_EXIT: "3" }, "exited with code 3 (play-generation: the fake play stopped by rule): the run is void");
  });

  it("refuses a missing or malformed wave host command, a bad thread count and a play that fails, as usage or void errors", async () => {
    const dir = tempDir();
    withConfig(dir);
    const without = argv(dir);
    without.splice(without.indexOf("--wave-host-command"), 2);
    await expect(runWaveLauncher(without, io())).rejects.toBeInstanceOf(UsageError);
    await expect(runWaveLauncher(argv(dir, ["--wave-host-command", "not json"]), io())).rejects.toThrow("JSON list");
    await expect(runWaveLauncher(argv(dir, ["--native-threads", "0"]), io())).rejects.toBeInstanceOf(UsageError);
    await expect(runWaveLauncher(argv(dir, ["--play-script", "/no/such/script.ts"]), io())).rejects.toBeInstanceOf(WaveLauncherError);
  });
});

describe("runWaveLauncher: the inputs", () => {
  it("asks the Python package for the policy ids when they are not given, and refuses what it cannot use", async () => {
    const dir = tempDir();
    withConfig(dir);
    const flags = argv(dir);
    flags.splice(flags.indexOf("--policy-id"), 4);
    const run: WaveLauncherIo["run"] = (_command, args) => (args.includes("areneon_ml.loop.play_ids") ? JSON.stringify({ policy_id: POLICY, encoder_version: "enc1:abc" }) : JSON.stringify({ state: args[args.indexOf("--state-out") + 1] }));
    await runWaveLauncher(flags, { ...io(), run });
    expect(existsSync(join(dir, "report.json"))).toBe(true);
    await expect(runWaveLauncher(argv(dir, ["--bogus"]), io())).rejects.toBeInstanceOf(UsageError);
    await expect(runWaveLauncher(argv(dir).filter((a) => a !== "--native-wave"), io())).rejects.toThrow("--native-wave");
    await expect(runWaveLauncher(argv(dir, ["--config", join(dir, "absent.json")]), io())).rejects.toThrow("--config");
    await expect(runWaveLauncher(argv(dir, ["--wave-host-command", "[]"]), io())).rejects.toThrow("JSON list");
    await expect(runWaveLauncher(argv(dir, ["--node", "/no/such/node"]), io())).rejects.toThrow("cannot start");
    await expect(runWaveLauncher(argv(dir, ["--run-dir", ""]), io())).rejects.toThrow("--run-dir is required");
  });

  it("reports no phases for a play that printed no profile, names one thread in the singular, and passes the writers and a pool through", async () => {
    const dir = tempDir();
    writeFileSync(join(dir, "config.json"), JSON.stringify({ team_dataset: { path: "/data/pool-v1/", dataset_hash: "7".repeat(64) } }));
    await runWaveLauncher(argv(dir, ["--native-threads", "1", "--writers", "2"]), { ...io(), env: { FAKE_NO_PROFILE: "1" } });
    const report = readArmReport(JSON.parse(readFileSync(join(dir, "report.json"), "utf8")));
    expect(report.phases).toEqual([]);
    expect(report.arm.label).toContain("1 native thread");
    expect(report.plan).toMatchObject({ pool_id: "pool-v1", pool_hash: "7".repeat(64) });
  });

  it("prepares the standing alone with --prepare-only, plays on a given --standing without any standing process, and never reads a previous run's files", async () => {
    const dir = tempDir();
    withConfig(dir);
    const calls: { command: string; args: readonly string[] }[] = [];
    await runWaveLauncher(argv(dir, ["--prepare-only"]), io(calls));
    expect(calls).toHaveLength(1);
    expect(existsSync(join(dir, "report.json"))).toBe(false);
    const again: { command: string; args: readonly string[] }[] = [];
    await runWaveLauncher(argv(dir, ["--standing", join(dir, "work", "native-state.json")]), io(again));
    expect(again).toHaveLength(0);
    const seen = JSON.parse(readFileSync(join(dir, "work", "play", "flags.json"), "utf8")) as { argv: string[] };
    expect(seen.argv[seen.argv.indexOf("--native-state") + 1]).toBe(join(dir, "work", "native-state.json"));
    // the second run played over the first one's directory; a play that then leaves no summary is void, not read from the last run
    await expect(runWaveLauncher(argv(dir), { ...io(), env: { FAKE_NO_SUMMARY: "1" } })).rejects.toThrow("no readable summary");
    const bare = argv(dir, ["--standing", "/s.json"]);
    bare.splice(bare.indexOf("--policy-id"), 4);
    await expect(runWaveLauncher(bare, io())).rejects.toBeInstanceOf(UsageError);
  });

  it("is void, typed, when the play printed no summary line or its Episodes do not add up", async () => {
    await voided({ FAKE_NO_SUMMARY_LINE: "1" }, "no summary line");
    await voided({ FAKE_EXAMPLES: "7" }, "number of decisions");
  });
});
