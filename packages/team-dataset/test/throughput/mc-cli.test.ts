// `--arm mc` (M-C slice 8, #1539): the native wave arm against the Showdown baseline at 4 and 6 game processes, the native-thread sweep, the CPU of the
// whole process tree (a thread of the wave host included) and the phase split, with fake arms: the wave launcher is a stand-in command and the play is
// the loop-play stand-in, so the path from flags to records runs for real processes without a game.
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { readThroughputRecord, type ThroughputRecord } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { runThroughputCli } from "../../src/throughput/cli.ts";
import { FAKE_ARM, fakeDeps, tempDir } from "./support.ts";

const FAKE_PLAY = new URL("./fake-play.ts", import.meta.url).pathname;
const REPO = new URL("../../../..", import.meta.url).pathname;
const POLICY = `policy:${"a".repeat(64)}`;
const quick = ["--proc-interval-ms", "50", "--condition-interval-ms", "150", "--start-window-ms", "5"];
const STAGES = "engine=40,policy=30,probes=20,reducer_encoder=10,sampler=5";

async function cli(argv: string[]) {
  const out: string[] = [];
  const err: string[] = [];
  const code = await runThroughputCli(argv, { out: (line) => out.push(line), err: (line) => err.push(line), repoRoot: REPO, deps: () => ({ ...fakeDeps(), sleep: () => Promise.resolve() }) });
  return { code, out: out.join("\n"), err: err.join("\n") };
}

const record = (out: string, id: string): ThroughputRecord => readThroughputRecord(JSON.parse(readFileSync(join(out, id, "record.json"), "utf8")) as unknown);
/** The wave stand-in: the fake arm named like a wave launcher, with the thread count and the report path where the harness puts them. */
const wave = (extra: string[] = []): string[] => ["--", process.execPath, FAKE_ARM, "--native-wave", "--burn-ms", "10", "--hold-ms", "120", "--decisions", "50", "--games", "5", "--stages", STAGES, "--report", "{report}", "--echo-env={report}.env", ...extra];
const order = (text: string): string[] => text.split("\n").filter((line) => /^mc-\S+-r\d: (VALID|VOID)/.test(line)).map((line) => line.split(":")[0] as string);

describe("run --arm mc, the sweep alone", () => {
  const argv = (out: string, extra: string[]): string[] => ["run", "--arm", "mc", "--no-baseline", "--out", out, "--run-id", "mc", "--pool-id", "train-v1", "--pool-hash", "7".repeat(64), ...quick, ...extra];

  it("runs the wave command at every native thread count of the sweep, in every round, one record each, with the arm's own thread count in its environment", async () => {
    const out = join(tempDir(), "out");
    const run = await cli(argv(out, ["--mode", "non-idle", "--native-threads", "1,2", "--repeats", "2", "--keep-arm-output", ...wave()]));
    expect(run.err).toBe("");
    expect(run.code).toBe(0);
    expect(readdirSync(out).filter((name) => !name.startsWith(".")).sort()).toEqual(["mc-t1-r1", "mc-t1-r2", "mc-t2-r1", "mc-t2-r2"]);
    expect(order(run.out)).toEqual(["mc-t1-r1", "mc-t2-r1", "mc-t1-r2", "mc-t2-r2"]);
    const two = record(out, "mc-t2-r1");
    expect(two.report.arm.id).toBe("native-wave");
    expect(two.report.arm.parameters).toEqual([{ name: "children", value: 0 }, { name: "native_threads", value: 2 }]);
    expect(two.report.counts).toMatchObject({ decisions: 50, games: 5 });
    expect(two.report.plan).toMatchObject({ pool_id: "train-v1", pool_hash: "7".repeat(64) });
    expect(two.cpu.by_role.some((role) => role.role === "wave_host")).toBe(true);
    expect(JSON.parse(readFileSync(join(out, ".wave-reports", "mc-t2-r1.json.env"), "utf8"))).toEqual({ rayon: "2", native: "2" });
    expect(run.out).toContain("native-wave children=0,native_threads=1");
    expect(run.out).toContain("native-wave children=0,native_threads=2");
  });

  it("sweeps 1 to 8 by default and removes the wave reports it asked for unless told to keep them", async () => {
    const out = join(tempDir(), "out");
    const run = await cli(argv(out, ["--mode", "non-idle", ...wave()]));
    expect(run.code).toBe(0);
    expect(order(run.out)).toEqual([1, 2, 3, 4, 5, 6, 7, 8].map((n) => `mc-t${n}-r1`));
    expect(existsSync(join(out, ".wave-reports"))).toBe(false);
  });

  it("counts the CPU of every process of the wave's tree and of a thread of the wave host", async () => {
    const out = join(tempDir(), "out");
    const run = await cli(argv(out, ["--mode", "non-idle", "--native-threads", "1", "--", process.execPath, FAKE_ARM, "--native-wave", "--children", "2", "--burn-ms", "200", "--thread-burn-ms", "400", "--hold-ms", "120", "--decisions", "9", "--report", "{report}"]));
    expect(run.code).toBe(0);
    const one = record(out, "mc-t1-r1");
    // three processes burn 30 ms each and the host's second thread burns 400 ms of CPU of its own: the tree's total holds all of it
    expect(one.cpu.total_ms).toBeGreaterThanOrEqual(400 + 200);
    expect(one.cpu.processes_seen).toBeGreaterThanOrEqual(3);
    expect(one.cpu.survivors).toBe(0);
  });

  it("counts the inference service and every Rust worker in the tree's CPU, each by its role", async () => {
    const out = join(tempDir(), "out");
    const run = await cli(argv(out, ["--mode", "non-idle", "--native-threads", "1", "--native-workers", "3", "--", process.execPath, FAKE_ARM, "--native-wave", "--workers-arg", "{workers}", "--service-burn-ms", "300", "--workers", "3", "--worker-burn-ms", "200", "--hold-ms", "150", "--decisions", "9", "--report", "{report}"]));
    expect(run.code).toBe(0);
    const one = record(out, "mc-t1-r1");
    const role = (name: string) => one.cpu.by_role.find((r) => r.role === name);
    expect(role("wave_worker")).toMatchObject({ processes: 3 });
    expect(role("wave_worker")?.cpu_ms).toBeGreaterThanOrEqual(3 * 200 * 0.5);
    expect(role("wave_service")).toMatchObject({ processes: 1 });
    expect(role("wave_service")?.cpu_ms).toBeGreaterThanOrEqual(300 * 0.5);
    // the services's and the workers' CPU is in the total, not beside it
    expect(one.cpu.total_ms).toBeGreaterThanOrEqual(300 + 3 * 200);
    expect(one.cpu.survivors).toBe(0);
  });

  it("gives the arm the worker count: {workers} in its arguments, and the record's native_workers parameter", async () => {
    const out = join(tempDir(), "out");
    const run = await cli(argv(out, ["--mode", "non-idle", "--native-threads", "1", "--native-workers", "4", "--", process.execPath, FAKE_ARM, "--native-wave", "--hold-ms", "50", "--decisions", "9", "--report", "{report}", "--children", "{workers}", "--workers-arg", "{workers}"]));
    expect(run.err).toBe("");
    expect(record(out, "mc-t1-r1").report.arm.parameters).toEqual([{ name: "children", value: 4 }, { name: "native_threads", value: 1 }, { name: "native_workers", value: 4 }]);
    const without = await cli(argv(join(tempDir(), "out"), ["--mode", "non-idle", "--native-threads", "1", "--", process.execPath, FAKE_ARM, "--children", "{workers}", "--report", "{report}"]));
    expect(without.code).toBe(2);
    expect(without.err).toContain("--native-workers");
    const bad = await cli(argv(join(tempDir(), "out"), ["--native-workers", "1000", ...wave()]));
    expect(bad.code).toBe(2);
  });

  it("voids a run whose wave command fails and goes on with the sweep", async () => {
    const out = join(tempDir(), "out");
    const run = await cli(argv(out, ["--mode", "non-idle", "--native-threads", "1,2", ...wave(["--exit", "4"])]));
    expect(run.code).toBe(1);
    expect(run.out).toContain("mc-t1-r1: VOID");
    expect(run.out).toContain("mc-t2-r1: VOID");
  });

  it("prints the phase split after the runs with --profile, which also makes the run non-idle by default", async () => {
    const out = join(tempDir(), "out");
    const run = await cli(argv(out, ["--profile", "--native-threads", "1", ...wave()]));
    expect(run.code).toBe(0);
    expect(run.out).toContain("# Phase split per decision");
    expect(run.out).toContain("| native-wave children=0,native_threads=1 | 1 |");
    expect(run.out).toContain("**NON-IDLE**");
    expect(record(out, "mc-t1-r1").conditions.mode).toBe("non-idle");
    const idle = await cli(argv(join(tempDir(), "out"), ["--profile", "--mode", "idle", "--native-threads", "1", ...wave()]));
    expect(idle.out).not.toContain("**NON-IDLE**");
  });

  it("refuses what it cannot use before anything starts", async () => {
    const out = join(tempDir(), "out");
    const bad = async (extra: string[]): Promise<string> => {
      const run = await cli(argv(out, extra));
      expect(run.code).toBe(2);
      return run.err;
    };
    expect(await bad([])).toContain("the native wave command follows --");
    expect(await bad(["--native-threads", "1,1", ...wave()])).toContain("twice");
    expect(await bad(["--native-threads", "0", ...wave()])).toContain("--native-threads");
    expect(await bad(["--native-threads", "x", ...wave()])).toContain("--native-threads");
    expect(existsSync(join(out, "mc-t1-r1"))).toBe(false);
    const file = join(tempDir(), "file");
    writeFileSync(file, "");
    const asFile = await cli(["run", "--arm", "mc", "--no-baseline", "--pool-id", "p", "--out", file, ...quick, ...wave()]);
    expect(asFile.code).toBe(2);
    expect(asFile.err).toContain("not a directory");
    const noPool = await cli(["run", "--arm", "mc", "--no-baseline", "--out", out, ...quick, ...wave()]);
    expect(noPool.code).toBe(2);
    expect(noPool.err).toContain("--pool-id is required");
  });
});

describe("run --arm mc, with the Showdown baseline", () => {
  function project(): { out: string; base: string[] } {
    const repo = tempDir();
    const config = join(repo, "config.json");
    writeFileSync(config, JSON.stringify({ team_dataset: { path: "/data/train-v1", dataset_hash: "7".repeat(64) } }));
    const out = join(repo, "out");
    mkdirSync(repo, { recursive: true });
    const base = ["run", "--arm", "mc", "--out", out, "--run-id", "mc", "--repo-root", repo, "--play-script", FAKE_PLAY, "--config", config, "--run-dir", join(repo, "run"), "--preview", "1".repeat(64), "--battle", "2".repeat(64), "--engine-data", join(repo, "engine-data.json"), "--worker-python", "python3", "--policy-id", POLICY, "--encoder-version", "enc1:x", "--mode", "non-idle", ...quick];
    return { out, base };
  }

  it("interleaves the Showdown arm at 4 and 6 game processes with the sweep, the sides alternating by round, on the pool of the config", async () => {
    const { out, base } = project();
    const run = await cli([...base, "--native-threads", "1,2", "--repeats", "2", ...wave()]);
    expect(run.err).toBe("");
    expect(run.code).toBe(0);
    expect(order(run.out)).toEqual(["mc-gp4-r1", "mc-gp6-r1", "mc-t1-r1", "mc-t2-r1", "mc-t1-r2", "mc-t2-r2", "mc-gp4-r2", "mc-gp6-r2"]);
    expect(record(out, "mc-gp6-r1").report.arm.id).toBe("showdown");
    expect(record(out, "mc-gp6-r1").report.arm.parameters).toContainEqual({ name: "game_processes", value: 6 });
    expect(record(out, "mc-t1-r1").report.plan).toMatchObject({ pool_id: "train-v1", pool_hash: "7".repeat(64) });
    expect(existsSync(join(out, "mc-gp4-r1", "arm"))).toBe(false);
    expect(run.out).toContain("showdown game_processes=4,generation=1,policy_workers=1");
    expect(run.out).toContain("native-wave children=0,native_threads=2");
  });

  it("takes the baseline's game processes from the command line and needs the Showdown arm's inputs", async () => {
    const { out, base } = project();
    const run = await cli([...base, "--game-processes", "3", "--native-threads", "1", ...wave()]);
    expect(run.code).toBe(0);
    expect(order(run.out)).toEqual(["mc-gp3-r1", "mc-t1-r1"]);
    expect(existsSync(join(out, "mc-gp3-r1", "record.json"))).toBe(true);
    const missing = await cli(["run", "--arm", "mc", "--out", join(tempDir(), "o"), "--mode", "non-idle", ...quick, ...wave()]);
    expect(missing.code).toBe(2);
    expect(missing.err).toContain("--config is required");
    const wrong = await cli([...base, "--game-processes", "0", ...wave()]);
    expect(wrong.code).toBe(2);
    expect(wrong.err).toContain("--game-processes");
  });
});

describe("profile", () => {
  it("prints the phase split of records and run directories, the CPU by role, and refuses what it cannot read", async () => {
    const out = join(tempDir(), "out");
    const make = await cli(["run", "--arm", "mc", "--no-baseline", "--pool-id", "train-v1", "--out", out, "--run-id", "mc", "--mode", "non-idle", "--native-threads", "1,2", ...quick, ...wave()]);
    expect(make.code).toBe(0);
    const run = await cli(["profile", out]);
    expect(run.code).toBe(0);
    expect(run.out).toContain("| native-wave children=0,native_threads=1 | 1 |");
    expect(run.out).toContain("| native-wave children=0,native_threads=2 | 1 |");
    expect(run.out).toContain("## Host CPU by role (microseconds per decision)");
    expect(run.out).toContain("wave_host");
    const one = await cli(["profile", join(out, "mc-t1-r1")]);
    expect(one.out).toContain("native_threads=1");
    expect(one.out).not.toContain("native_threads=2");
    expect((await cli(["profile"])).code).toBe(2);
    const bad = join(tempDir(), "record.json");
    writeFileSync(bad, "{}");
    const refused = await cli(["profile", bad]);
    expect(refused.code).toBe(1);
    expect(refused.err).not.toBe("");
  });
});
