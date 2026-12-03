// The M-A arms through the harness's command line: `--arm native-loop` and `--arm ma` (the native loop play interleaved with the matching
// Showdown loop play), the idle guard in front of them, the standing preparation, and the `ratios` command. The play is a stand-in with the
// real flags and a child process standing for the engine's server; the Python helpers are a fake `runCommand`.
import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { readThroughputRecord } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { runThroughputCli } from "../../src/throughput/cli.ts";
import { readLoopPlay } from "../../src/throughput/loop-play.ts";
import { fakeDeps, type Script, tempDir } from "./support.ts";

const FAKE_PLAY = new URL("./fake-native-play.ts", import.meta.url).pathname;
const POLICY = `policy:${"a".repeat(64)}`;
const quick = ["--proc-interval-ms", "50", "--condition-interval-ms", "150", "--start-window-ms", "5", "--mode", "non-idle"];

interface Run {
  code: number;
  out: string;
  err: string;
  calls: { command: string; args: readonly string[] }[];
}

function project(): { repo: string; out: string; base: (arm: string) => string[] } {
  const repo = tempDir();
  const config = join(repo, "config.json");
  writeFileSync(config, JSON.stringify({ team_dataset: { path: "/data/train-v1", dataset_hash: "7".repeat(64) } }));
  const out = join(repo, "out");
  const base = (arm: string): string[] => ["run", "--arm", arm, "--out", out, "--run-id", "ma", "--repo-root", repo, "--play-script", FAKE_PLAY, "--config", config, "--run-dir", join(repo, "run"), "--preview", "1".repeat(64), "--battle", "2".repeat(64), "--engine-data", join(repo, "engine-data.json"), "--worker-python", "python3", "--policy-id", POLICY, "--encoder-version", "enc1:x", "--ids-python", "/venv/python", "--backend-ledger", join(repo, "ledger.jsonl"), "--ninjask-python", "/py312", "--ninjask-data", "/nj/data", "--ninjask-pythonpath", "/nj/python", ...quick];
  return { repo, out, base };
}

async function cli(argv: string[], script: Script = {}, standing: "ok" | "fails" = "ok"): Promise<Run> {
  const out: string[] = [];
  const err: string[] = [];
  const calls: Run["calls"] = [];
  const code = await runThroughputCli(argv, {
    out: (line) => out.push(line),
    err: (line) => err.push(line),
    repoRoot: "/unused",
    deps: () => ({ ...fakeDeps(script), sleep: () => Promise.resolve() }),
    runCommand: (command, args) => {
      calls.push({ command, args });
      if (standing === "fails") throw new Error("the ledger is not the one the config names\nmore");
      return JSON.stringify({ state: args[args.indexOf("--state-out") + 1] });
    },
  });
  return { code, out: out.join("\n"), err: err.join("\n"), calls };
}

describe("run --arm ma", () => {
  it("plays the Showdown loop and the native loop on one plan in interleaved rounds, one record each, and ratios them", async () => {
    const { out, base } = project();
    const run = await cli([...base("ma"), "--repeats", "2", "--native-threads", "4"]);
    expect(run.err).toBe("");
    expect(run.code).toBe(0);
    expect(readdirSync(out).sort()).toEqual(["ma-nat-r1", "ma-nat-r2", "ma-sd-r1", "ma-sd-r2"]); // the standing file is removed at the end
    const order = run.out.split("\n").filter((line) => /^ma-(sd|nat)-r\d: VALID/.test(line)).map((line) => line.split(":")[0]);
    expect(order).toEqual(["ma-sd-r1", "ma-nat-r1", "ma-nat-r2", "ma-sd-r2"]); // the order alternates per round
    const nat = readThroughputRecord(JSON.parse(readFileSync(join(out, "ma-nat-r1", "record.json"), "utf8")) as unknown);
    expect(nat.report.arm.id).toBe("native-loop");
    expect(nat.report.arm.parameters).toContainEqual({ name: "native_threads", value: 4 });
    expect(nat.report.counts).toMatchObject({ games: 6, games_on_showdown: 1, decisions: 122 });
    expect(nat.cpu.by_role.map((r) => r.role)).toContain("native_server"); // the engine's child process is in the tree's CPU
    const sd = readThroughputRecord(JSON.parse(readFileSync(join(out, "ma-sd-r1", "record.json"), "utf8")) as unknown);
    expect(sd.report.arm.id).toBe("showdown");
    expect(sd.report.counts.games_on_showdown).toBe(sd.report.counts.games);
    expect(readLoopPlay(join(out, "ma-nat-r1"))?.per_game.filter((g) => g.engine === "native")).toHaveLength(5);
    expect(readLoopPlay(join(out, "ma-sd-r1"))?.native).toBeNull();
    expect(existsSync(join(out, "ma-nat-r1", "arm"))).toBe(false);

    const standing = run.calls[0] as Run["calls"][number];
    expect(standing.args).toContain("areneon_ml.loop.native_standing");
    expect(standing.args.slice(standing.args.indexOf("--threads"))).toEqual(["--threads", "4"]);

    const ratios = await cli(["ratios", out]);
    expect(ratios.code).toBe(0);
    expect(ratios.out).toContain("Native loop play against Showdown loop play");
    expect(ratios.out).toContain("Routed to Showdown, share of the plan's games (ppm): 166,666, 166,666.");
    expect(ratios.out).toContain("Shadow replays (games, divergences) per native run: 2/0, 2/0.");
  });

  it("records a native run whose shadow check saw a difference as void, and still writes the sidecar", async () => {
    const { out, base } = project();
    process.env.FAKE_DIVERGENCES = "1";
    try {
      const run = await cli(base("native-loop"));
      expect(run.code).toBe(1);
      expect(run.out).toContain("ma-nat-r1: VOID");
    } finally {
      delete process.env.FAKE_DIVERGENCES;
    }
    const record = readThroughputRecord(JSON.parse(readFileSync(join(out, "ma-nat-r1", "record.json"), "utf8")) as unknown);
    expect(record.valid).toBe(false);
    expect(readLoopPlay(join(out, "ma-nat-r1"))?.native?.divergences).toBe(1);
  });

  it("measures the native loop alone with `--arm native-loop`", async () => {
    const { out, base } = project();
    const run = await cli(base("native-loop"));
    expect(run.code).toBe(0);
    expect(readdirSync(out)).toEqual(["ma-nat-r1"]);
  });

  it("refuses to start on a busy machine with exit 3, and starts no arm", async () => {
    const { out, base } = project();
    const argv = base("ma").filter((a) => a !== "non-idle" && a !== "--mode");
    const run = await cli(argv, { samples: () => ({ load1_centi: 900 }), others: () => ["python -m areneon_ml.loop run"] });
    expect(run.code).toBe(3);
    expect(run.err).toContain("not idle");
    expect(readdirSync(out)).toEqual([]); // no run directory; the standing the fake helper did not write is removed anyway
  });

  it("refuses what it cannot use, before an arm starts", async () => {
    const { base } = project();
    const bad = async (extra: string[], without: string[] = [], standing: "ok" | "fails" = "ok"): Promise<string> => {
      const argv = base("ma").filter((a, i, all) => !without.includes(a) && !without.includes(all[i - 1] as string)).concat(extra);
      const run = await cli(argv, {}, standing);
      expect(run.code, extra.join(" ")).toBe(2);
      return run.err;
    };
    expect(await bad([], ["--backend-ledger"])).toContain("--backend-ledger is required");
    expect(await bad([], ["--ids-python"])).toContain("--ids-python");
    expect(await bad(["--native-threads", "0"])).toContain("--native-threads");
    expect(await bad(["--native-writers", "x"])).toContain("--native-writers");
    expect(await bad(["--game-processes", "4,6"])).toContain("--game-processes");
    expect(await bad(["--game-processes", "2"])).toContain("--game-processes must be 1");
    expect(await bad([], ["--ninjask-python"])).toContain("native module is not named");
    expect(await bad([], [], "fails")).toContain("cannot build the native standing: the ledger is not the one the config names");
  });
});

describe("ratios", () => {
  it("takes records, says what it needs, and refuses a file that is not a record", async () => {
    expect((await cli(["ratios"])).code).toBe(2);
    const dir = tempDir();
    writeFileSync(join(dir, "record.json"), "{}");
    const run = await cli(["ratios", dir]);
    expect(run.code).toBe(1);
    expect(run.err).not.toBe("");
  });
});
