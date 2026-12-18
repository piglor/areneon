// `--arm mb` (M-B PE, #1539): the M-A arms with native probe routing in the native one, the fail-closed checks in front of the idle wait, the native probe
// share beside the record and in `summarise`, and `ratios` over the M-B runs. The play is the M-A stand-in, which logs the router's line and records what it was given.
import { mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { addItem, admissionHash, admissionLines, buildLedger, freshSeed, MIN_FRESH_ITEMS, N_EXERCISED, newTally } from "@areneon/differential";
import { ACTIVE_FORMAT, NATIVE_PROBE_FORMAT, PINNED_NINJASK_COMMIT, PINNED_SHOWDOWN_COMMIT, readThroughputRecord, type ThroughputRecord } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { runThroughputCli } from "../../src/throughput/cli.ts";
import { renderComparison } from "../../src/throughput/summary.ts";
import { nativeShareOf, parseNativeProbe, readNativeProbe, writeNativeProbe } from "../../src/throughput/probe-share.ts";
import { fakeDeps, tempDir } from "./support.ts";

const FAKE_PLAY = new URL("./fake-native-play.ts", import.meta.url).pathname;
const POLICY = `policy:${"a".repeat(64)}`;
const quick = ["--proc-interval-ms", "50", "--condition-interval-ms", "150", "--start-window-ms", "5", "--mode", "non-idle"];
const FORMAT = ACTIVE_FORMAT;
// The committed probe ledger is history of the pins before #1636 (the live pins refuse it), so the runs here use a small ledger built at the live
// pins: one entity admitted, the rest of the fresh corpus a filler.
const LIVE_LEDGER = (() => {
  const backend = { kind: "native-probe", backend_format: NATIVE_PROBE_FORMAT, backend_commit: PINNED_NINJASK_COMMIT };
  const tally = newTally({ id: "fresh-x", kind: "fresh", seed: freshSeed(backend), pool: "9".repeat(64) });
  for (let position = 0; position < MIN_FRESH_ITEMS["mechanics-query"]; position++) {
    const entities = position < N_EXERCISED ? ["kind:stats", "species:garchomp"] : ["filler:item"];
    addItem(tally, { position, key: String(position), entities, exercised: entities, difference: null });
  }
  return buildLedger({ level: "mechanics-query", backend, showdown_commit: PINNED_SHOWDOWN_COMMIT, tallies: [tally] });
})();
const ROWS = { games: 3, episodes: 5, without_sidecar: 1, rows: 41, differences: 0, ms: 900 };
const LINE = `native probe: ${JSON.stringify({ queries: 1000, distinct: 400, native: 300, ledger_routed: 90, abstained: 10, by_kind: {}, by_reason: {}, frames: 12, restarts: 1, rows_shadow: ROWS })}`;

interface Project {
  repo: string;
  out: string;
  root: string;
  base: string[];
}

/** A checkout with a run config that names a candidate feature set, a ledger file and a probe binary with a clean build record of the pinned commit. */
function project(options: { features?: boolean; build?: Record<string, unknown> | null } = {}): Project {
  const repo = tempDir();
  const config = join(repo, "config.json");
  const encoder = options.features === false ? {} : { options: { candidate_features: { feature_set: "probe-outcome/1" } } };
  writeFileSync(config, JSON.stringify({ format_id: FORMAT, team_dataset: { path: "/data/train-v1", dataset_hash: "7".repeat(64) }, model: { encoder } }));
  const root = join(repo, "ninjask");
  mkdirSync(join(root, "target", "release"), { recursive: true });
  if (options.build !== null) writeFileSync(join(root, "build.json"), JSON.stringify(options.build ?? { fork_commit: PINNED_NINJASK_COMMIT, fork_clean: true }));
  writeFileSync(join(repo, "probe-ledger.jsonl"), admissionLines(LIVE_LEDGER));
  mkdirSync(join(repo, "nj-data", "format"), { recursive: true });
  writeFileSync(join(repo, "nj-data", "format", `${FORMAT}.json`), "{}");
  const out = join(repo, "out");
  const base = ["run", "--arm", "mb", "--out", out, "--run-id", "mb", "--repo-root", repo, "--play-script", FAKE_PLAY, "--config", config, "--run-dir", join(repo, "run"), "--preview", "1".repeat(64), "--battle", "2".repeat(64), "--engine-data", join(repo, "engine-data.json"), "--worker-python", "python3", "--policy-id", POLICY, "--encoder-version", "enc1:x", "--ids-python", "/venv/python", "--backend-ledger", join(repo, "ledger.jsonl"), "--ninjask-python", "/py312", "--ninjask-data", join(repo, "nj-data"), "--ninjask-pythonpath", "/nj/python", "--native-probe-ledger", join(repo, "probe-ledger.jsonl"), "--ninjask-probe", join(root, "target", "release", "ninjask-probe"), ...quick];
  return { repo, out, root, base };
}

async function cli(argv: string[], deps = fakeDeps({})) {
  const out: string[] = [];
  const err: string[] = [];
  const calls: string[] = [];
  const code = await runThroughputCli(argv, {
    out: (line) => out.push(line),
    err: (line) => err.push(line),
    repoRoot: "/unused",
    deps: () => ({ ...deps, sleep: () => Promise.resolve() }),
    runCommand: (_command, args) => {
      calls.push(args.join(" "));
      return JSON.stringify({ state: args[args.indexOf("--state-out") + 1] });
    },
  });
  return { code, out: out.join("\n"), err: err.join("\n"), calls };
}

describe("run --arm mb", () => {
  it("plays the Showdown loop and the native loop with probe routing in interleaved rounds, leaves the probe share beside the record and summarises it", async () => {
    const { out, base, root, repo } = project();
    const hash = admissionHash(LIVE_LEDGER);
    const run = await cli([...base, "--native-probe-admission-hash", hash, "--keep-arm-output", "--repeats", "2"]);
    expect(run.err).toBe("");
    expect(run.code).toBe(0);
    expect(readdirSync(out).sort()).toEqual(["mb-nat-r1", "mb-nat-r2", "mb-sd-r1", "mb-sd-r2"]);
    const order = run.out.split("\n").filter((line) => /^mb-(sd|nat)-r\d: VALID/.test(line)).map((line) => line.split(":")[0]);
    expect(order).toEqual(["mb-sd-r1", "mb-nat-r1", "mb-nat-r2", "mb-sd-r2"]);

    const nat = readThroughputRecord(JSON.parse(readFileSync(join(out, "mb-nat-r1", "record.json"), "utf8")) as unknown);
    expect(nat.report.arm.id).toBe("native-loop-probe");
    expect(nat.report.arm.label).toContain("native probe routing");
    const given = JSON.parse(readFileSync(join(out, "mb-nat-r1", "arm", "probe-env.json"), "utf8")) as Record<string, unknown>;
    expect(given).toEqual({ bin: join(root, "target", "release", "ninjask-probe"), data: join(repo, "nj-data"), ledger: join(repo, "probe-ledger.jsonl"), hash });
    expect(readNativeProbe(join(out, "mb-nat-r1"))).toEqual({ format: "native-probe-share/1", queries: 1000, distinct: 400, native: 300, ledger_routed: 90, abstained: 10, restarts: 1, rows_shadow: ROWS });
    const sd = readThroughputRecord(JSON.parse(readFileSync(join(out, "mb-sd-r1", "record.json"), "utf8")) as unknown);
    expect(sd.report.arm.id).toBe("showdown");
    expect(readdirSync(join(out, "mb-sd-r1", "arm")).includes("probe-env.json")).toBe(false); // the Showdown arm gets no router
    expect(readNativeProbe(join(out, "mb-sd-r1"))).toBeNull();

    const summary = await cli(["summarise", out]);
    expect(summary.code).toBe(0);
    expect(summary.out).toMatch(/\| native-loop-probe [^|]+\| 2 of 2 \|/);
    expect(summary.out).toMatch(/\| showdown [^|]+\| 2 of 2 \|/);
    expect(summary.out).toContain("## Native probe share");
    expect(summary.out).toMatch(/\| native-loop-probe [^|]+\| 2 \| 750,000 \(75\.0000%\) \| 1,000 \| 400 \| 300 \| 90 \| 10 \| 1 \| 3 \| 41 \| 0 \|/);
    expect(summary.out).toContain("shadow games");

    const ratios = await cli(["ratios", out]);
    expect(ratios.code).toBe(0);
    expect(ratios.out).toContain("Valid runs: Showdown 2, native 2.");
  });

  it("is the M-A arm plus the router: without the optional admission hash the flag is not passed", async () => {
    const { out, base } = project();
    const run = await cli([...base, "--keep-arm-output"]);
    expect(run.code).toBe(0);
    expect((JSON.parse(readFileSync(join(out, "mb-nat-r1", "arm", "probe-env.json"), "utf8")) as { hash: unknown }).hash).toBeNull();
  });

  it("takes the probe binary from ARENEON_NINJASK_PROBE when --ninjask-probe is not given", async () => {
    const { base, root } = project();
    const flag = base.indexOf("--ninjask-probe");
    const without = [...base.slice(0, flag), ...base.slice(flag + 2)];
    expect((await cli(without)).code).toBe(2);
    process.env.ARENEON_NINJASK_PROBE = join(root, "target", "release", "ninjask-probe");
    try {
      expect((await cli(without)).code).toBe(0);
    } finally {
      delete process.env.ARENEON_NINJASK_PROBE;
    }
  });

  it("voids a run whose play did not log the router's line, and keeps the arm's evidence", async () => {
    const { out, base } = project();
    process.env.FAKE_NO_PROBE_LINE = "1";
    try {
      const run = await cli([...base, "--keep-arm-output"]);
      expect(run.err).toContain("native probe lines instead of one");
      expect(run.code).toBe(1);
      expect(readNativeProbe(join(out, "mb-nat-r1"))).toBeNull();
    } finally {
      delete process.env.FAKE_NO_PROBE_LINE;
    }
  });

  it.each([
    ["a difference", { FAKE_ROWS_DIFF: "1" }, /probe-rows shadow saw a difference/],
    ["no game sampled", { FAKE_ROWS_GAMES: "0" }, /probe-rows shadow did not run/],
    ["no row compared", { FAKE_ROWS_ROWS: "0" }, /probe-rows shadow did not run/],
    ["no usable sidecar for more than half of the Episodes", { FAKE_ROWS_WITHOUT: "3" }, /no usable play-time sidecar for more than half/],
    ["no shadow counts on the line", { FAKE_NO_ROWS_SHADOW: "1" }, /probe-rows shadow did not run/],
  ])("voids a run with %s and keeps the share beside the record", async (_name, env, message) => {
    const { out, base } = project();
    Object.assign(process.env, env);
    try {
      const run = await cli([...base, "--repeats", "1"]);
      expect(run.code).toBe(1);
      expect(run.out + run.err).toMatch(message);
      const share = readNativeProbe(join(out, "mb-nat-r1"));
      expect(share).not.toBeNull();
      if (!("FAKE_NO_ROWS_SHADOW" in env)) expect(share?.rows_shadow).toMatchObject({ differences: Number((env as Record<string, string>).FAKE_ROWS_DIFF ?? 0) });
    } finally {
      for (const key of Object.keys(env)) Reflect.deleteProperty(process.env, key);
    }
  });

  const refused: [string, (project: Project) => string[], RegExp][] = [
    ["no router ledger", (p) => p.base.filter((_, i, all) => all[i] !== "--native-probe-ledger" && all[i - 1] !== "--native-probe-ledger"), /--native-probe-ledger is required/],
    ["an unreadable router ledger", (p) => [...p.base, "--native-probe-ledger", join(p.repo, "absent.jsonl")], /ledger file cannot be read/],
    ["a malformed admission hash", (p) => [...p.base, "--native-probe-admission-hash", "ABC"], /64 hex digits/],
    ["no probe binary", (p) => p.base.filter((_, i, all) => all[i] !== "--ninjask-probe" && all[i - 1] !== "--ninjask-probe"), /ARENEON_NINJASK_PROBE/],
    ["a malformed router ledger", (p) => { writeFileSync(join(p.repo, "bad.jsonl"), "{}\n"); return [...p.base, "--native-probe-ledger", join(p.repo, "bad.jsonl")]; }, /ledger is refused/],
    ["a ledger of another admission hash", (p) => [...p.base, "--native-probe-admission-hash", "d".repeat(64)], /ledger is refused: .*admission_hash/],
    ["a data directory without the run's format file", (p) => { rmSync(join(p.repo, "nj-data", "format", `${FORMAT}.json`)); return p.base; }, /format\/<format_id>\.json/],
    ["no data directory", (p) => p.base.filter((_, i, all) => all[i] !== "--ninjask-data" && all[i - 1] !== "--ninjask-data"), /--ninjask-data/],
  ];
  for (const [name, argv, message] of refused) {
    it(`refuses ${name} before anything starts`, async () => {
      const made = project();
      delete process.env.ARENEON_NINJASK_DATA;
      delete process.env.ARENEON_NINJASK_PROBE;
      const run = await cli(argv(made));
      expect(run.code).toBe(2);
      expect(run.err).toMatch(message);
      expect(run.calls).toEqual([]); // not even the standing was built
      expect(readdirSync(made.repo)).not.toContain("out");
    });
  }

  it("refuses a run config with no candidate feature set", async () => {
    const run = await cli(project({ features: false }).base);
    expect(run.code).toBe(2);
    expect(run.err).toContain("candidate feature set");
  });

  it.each([
    ["no build record", null, /no build record/],
    ["another commit", { fork_commit: "0".repeat(40), fork_clean: true }, /another commit/],
    ["a dirty checkout", { fork_commit: PINNED_NINJASK_COMMIT, fork_clean: false }, /uncommitted/],
  ])("refuses a probe binary with %s", async (_name, build, message) => {
    const run = await cli(project({ build }).base);
    expect(run.code).toBe(2);
    expect(run.err).toMatch(message);
  });

  it("refuses the router flags of another arm", async () => {
    const { base } = project();
    const run = await cli(base.map((arg) => (arg === "mb" ? "ma" : arg)));
    expect(run.code).toBe(2);
    expect(run.err).toContain("--arm mb");
  });
});

describe("a malformed share sidecar", () => {
  it("is reported by the run, which has no share, and does not stop the run", async () => {
    const { out, base } = project();
    // the play's stand-in writes a share; a second run into the same directory finds the sidecar of the first corrupted by the test between the two
    expect((await cli([...base, "--keep-arm-output"])).code).toBe(0);
    writeFileSync(join(out, "mb-nat-r1", "native-probe.json"), "{}");
    const summary = await cli(["summarise", out]);
    expect(summary.code).toBe(1);
    expect(summary.err).toContain("not a native-probe-share/1 file");
  });

  it("is reported by the run, which goes on without a share for it", async () => {
    const { out, base } = project();
    process.env.FAKE_NO_PROBE_LINE = "1"; // the collector then writes no share, and the play leaves a corrupt one
    process.env.FAKE_CORRUPT_SHARE = "1";
    try {
      const run = await cli([...base, "--repeats", "1"]);
      expect(run.err).toContain("mb-nat-r1: native-probe.json is not a native-probe-share/1 file: the run has no native probe share");
      expect(run.code).toBe(1);
      expect(run.out).not.toContain("## Native probe share");
      expect(readdirSync(out)).toContain("mb-sd-r1");
    } finally {
      delete process.env.FAKE_NO_PROBE_LINE;
      delete process.env.FAKE_CORRUPT_SHARE;
    }
  });
});

describe("the native probe share", () => {
  it("is parsed from the one line, and the share is native over distinct in ppm", () => {
    const share = parseNativeProbe(`noise\n${LINE}\n`);
    expect(share).toMatchObject({ queries: 1000, distinct: 400, native: 300, ledger_routed: 90, abstained: 10, restarts: 1 });
    expect(nativeShareOf(share)).toBe(750_000);
    expect(nativeShareOf({ ...share, distinct: 0, native: 0 })).toBeNull();
  });

  it("is n/a in the summary when the arm asked no distinct query", () => {
    const share = { ...parseNativeProbe(LINE), distinct: 0, native: 0 };
    const record = { ...(JSON.parse(readFileSync(new URL("../../../../fixtures/contracts/v1/throughput-record/valid/showdown-idle-4-processes.json", import.meta.url), "utf8")) as ThroughputRecord) };
    const text = renderComparison([record], new Map([[record.run_id, share]]));
    expect(text).toMatch(/\| 1 \| n\/a \| 1,000 \| 0 \| 0 \|/);
  });

  it("reads the probe-rows shadow's counts from the line, keeps them in the sidecar, and still reads a line without them", () => {
    expect(parseNativeProbe(LINE).rows_shadow).toEqual(ROWS);
    const dir = tempDir();
    writeNativeProbe(dir, parseNativeProbe(LINE));
    expect(readNativeProbe(dir)?.rows_shadow).toEqual(ROWS);
    const old = `native probe: ${JSON.stringify({ queries: 1, distinct: 1, native: 1, ledger_routed: 0, abstained: 0, restarts: 0 })}`;
    expect(parseNativeProbe(old).rows_shadow).toBeUndefined();
    writeNativeProbe(dir, parseNativeProbe(old));
    expect(readNativeProbe(dir)?.rows_shadow).toBeUndefined();
  });

  const base = { queries: 1, distinct: 1, native: 1, ledger_routed: 0, abstained: 0, restarts: 0 };
  it.each([
    ["rows_shadow that is not an object", { ...base, rows_shadow: 3 }],
    ["a rows_shadow count that is not an integer", { ...base, rows_shadow: { ...ROWS, rows: 1.5 } }],
    ["a negative rows_shadow count", { ...base, rows_shadow: { ...ROWS, differences: -1 } }],
    ["a missing rows_shadow count", { ...base, rows_shadow: { games: 1 } }],
  ])("refuses %s", (_name, counts) => {
    expect(() => parseNativeProbe(`native probe: ${JSON.stringify(counts)}`)).toThrow(/rows_shadow.*run is void/);
  });

  it("refuses a sidecar whose rows_shadow is not integers", () => {
    const dir = tempDir();
    writeFileSync(join(dir, "native-probe.json"), JSON.stringify({ format: "native-probe-share/1", ...base, rows_shadow: { ...ROWS, ms: "x" } }));
    expect(() => readNativeProbe(dir)).toThrow(/not a native-probe-share\/1 file/);
  });

  it.each([
    ["no line", "noise\n"],
    ["two lines", `${LINE}\n${LINE}\n`],
    ["a line that is not JSON", "native probe: {nope\n"],
    ["a line that is not an object", "native probe: [1]\n"],
    ["a count that is not an integer", `native probe: ${JSON.stringify({ queries: 1.5, distinct: 1, native: 1, ledger_routed: 0, abstained: 0, restarts: 0 })}\n`],
    ["a missing count", `native probe: ${JSON.stringify({ queries: 1 })}\n`],
    ["more native than distinct", `native probe: ${JSON.stringify({ queries: 5, distinct: 1, native: 2, ledger_routed: 0, abstained: 0, restarts: 0 })}\n`],
  ])("refuses %s", (_name, text) => {
    expect(() => parseNativeProbe(text)).toThrow(/run is void/);
  });

  it("is read back, and a file of another shape is refused", () => {
    const dir = tempDir();
    expect(readNativeProbe(dir)).toBeNull();
    writeNativeProbe(dir, parseNativeProbe(LINE));
    expect(readNativeProbe(dir)?.native).toBe(300);
    writeFileSync(join(dir, "native-probe.json"), "{}");
    expect(() => readNativeProbe(dir)).toThrow(/not a native-probe-share\/1 file/);
  });
});
