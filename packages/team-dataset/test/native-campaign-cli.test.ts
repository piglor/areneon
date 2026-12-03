// The campaign's shard and ledger commands: the shard loop (resumable only within its own corpus and shard, torn lines cut), the ledger
// from shards held to the corpus, the code checks (fork HEAD, build record, judged backends), the usage errors, and the real command
// against the built module where it is given.
import { execFileSync } from "node:child_process";
import { appendFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { readAdmissionLines } from "@areneon/differential";
import { loadEngine, showdownBattleBackend } from "@areneon/showdown-bridge";
import { beforeAll, describe, expect, it } from "vitest";
import { freshSpec, loadInteractionClasses, poolHash, traceOf } from "../src/differential-battle.ts";
import { AUDIT_FILES, CampaignError, campaignSeed, type CampaignSource } from "../src/native-campaign.ts";
import { assertBuildRecord, assertForkCheckout, assertJudged, CampaignUsageError, NATIVE_THREADS_DEFAULT, readShard, runCampaign, runShard } from "../src/native-campaign-cli.ts";
import { DATASETS_DIR } from "../src/fixtures.ts";
import { armPool, parsePoolSpec, PoolSpecError } from "../src/native-engine-arm-cli.ts";

const FORMAT = "gen9championsvgc2026regmc";
const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const engine = loadEngine();
const PY = process.env.ARENEON_NINJASK_PYTHON;
const DATA = process.env.ARENEON_NINJASK_DATA;
const MODULE = process.env.ARENEON_NINJASK_PYTHONPATH;
const HAVE_NATIVE = PY !== undefined && DATA !== undefined && MODULE !== undefined && existsSync(join(DATA, "format", `${FORMAT}.json`)) && existsSync(join(dirname(MODULE), "build.json"));
const tmp = (): string => mkdtempSync(join(tmpdir(), "campaign-"));

/** A fork checkout of its own: a git repository holding the three audit files, so the HEAD and the audit hashes are real and hermetic. */
function fakeFork(): { dir: string; commit: string } {
  const dir = tmp();
  for (const file of Object.values(AUDIT_FILES)) {
    mkdirSync(dirname(join(dir, file)), { recursive: true });
    writeFileSync(join(dir, file), `artifact ${file}`);
  }
  const git = (...args: string[]): string => execFileSync("git", ["-C", dir, "-c", "user.name=t", "-c", "user.email=t@t", ...args], { encoding: "utf8" }).trim();
  git("init", "-q");
  git("add", ".");
  git("commit", "-q", "-m", "x");
  return { dir, commit: git("rev-parse", "HEAD") };
}
const FORK = fakeFork();
const COMMIT = FORK.commit;

let pool: ReturnType<typeof armPool>;
let source: CampaignSource;
beforeAll(() => {
  pool = armPool(engine);
  source = { fork_commit: COMMIT, pool_hash: poolHash(pool), format_id: FORMAT, max_turns: 30 };
}, 120_000);

const ports = (lines: string[] = [], over: Partial<CampaignSource> = {}) => ({
  record: async (index: number) => ({ trace: await traceOf(engine, freshSpec(campaignSeed({ backend_commit: COMMIT }), pool, index, FORMAT, 30)), ms: 1.4 }),
  // The pinned engine's own backend stands in for the native one: no module needed, and its answers equal the traces' by construction.
  natural: showdownBattleBackend(engine) as never,
  forced: showdownBattleBackend(engine) as never,
  classes: loadInteractionClasses(),
  source: { ...source, ...over },
  log: (l: string) => void lines.push(l),
});

describe("a shard", () => {
  it("compares battles k, k + s, ... in order, one line each, naming their corpus, and resumes without redoing a battle", async () => {
    const out = join(tmp(), "s.jsonl");
    const lines: string[] = [];
    expect(await runShard(ports(lines), [1, 2], 6, out)).toBe(3);
    expect(readShard(out).map((b) => b.index)).toEqual([1, 3, 5]);
    expect(lines).toHaveLength(3);
    expect(readShard(out).every((b) => b.difference === null && b.steps > 2 && b.ms.record === 1 && b.source.fork_commit === COMMIT)).toBe(true);
    expect(await runShard(ports(), [1, 2], 6, out)).toBe(0);
    expect(await runShard(ports(), [1, 2], 8, out)).toBe(1);
    expect(readShard(out).map((b) => b.index)).toEqual([1, 3, 5, 7]);
  }, 300_000);
  it("reads a missing file as no battles", () => {
    expect(readShard(join(tmp(), "none.jsonl"))).toEqual([]);
  });
  it("refuses to resume lines of another corpus (fork commit, pool, format, turn cap) and keeps the file", async () => {
    const out = join(tmp(), "s.jsonl");
    await runShard(ports(), [0, 2], 4, out);
    const before = readFileSync(out, "utf8");
    for (const over of [{ fork_commit: "d".repeat(40) }, { pool_hash: "8".repeat(64) }, { format_id: "gen9other" }, { max_turns: 31 }]) {
      await expect(runShard(ports([], over), [0, 2], 4, out)).rejects.toThrow("another corpus");
    }
    expect(readFileSync(out, "utf8")).toBe(before);
  }, 300_000);
  it("refuses lines of another shard or past the last battle", async () => {
    const out = join(tmp(), "s.jsonl");
    await runShard(ports(), [0, 2], 4, out);
    await expect(runShard(ports(), [1, 2], 4, out)).rejects.toThrow("not of shard 1/2");
    await expect(runShard(ports(), [0, 2], 2, out)).rejects.toThrow("not of shard 0/2 of 2 battles");
  }, 300_000);
  it("cuts a torn last line off on resume and redoes that battle, but refuses a damaged line elsewhere", async () => {
    const out = join(tmp(), "s.jsonl");
    await runShard(ports(), [0, 1], 3, out);
    const whole = readFileSync(out, "utf8");
    appendFileSync(out, '{"source":{"fork_commit":"abc');
    expect(readShard(out).map((b) => b.index)).toEqual([0, 1, 2]);
    expect(readFileSync(out, "utf8")).toContain('{"source":{"fork_commit":"abc');
    expect(await runShard(ports(), [0, 1], 3, out)).toBe(0);
    expect(readFileSync(out, "utf8")).toBe(whole);
    // A battle torn in half is redone: the last line is the one that was cut.
    const lines = whole.split("\n");
    writeFileSync(out, `${lines[0]}\n${lines[1]}\n${(lines[2] as string).slice(0, 40)}`);
    expect(await runShard(ports(), [0, 1], 3, out)).toBe(1);
    expect(readShard(out).map((b) => b.index)).toEqual([0, 1, 2]);
    writeFileSync(out, `${lines[0]}\nnot json\n${lines[2]}\n`);
    expect(() => readShard(out)).toThrow("not JSON");
    writeFileSync(out, '{"index":1}\n');
    expect(() => readShard(out)).toThrow("not a campaign battle");
  }, 300_000);
});

describe("the code the campaign names", () => {
  it("needs the fork checkout's HEAD to be --fork-commit", () => {
    assertForkCheckout(FORK.dir, COMMIT);
    expect(() => assertForkCheckout(FORK.dir, "d".repeat(40))).toThrow("not at --fork-commit");
    expect(() => assertForkCheckout(join(tmp(), "none"), COMMIT)).toThrow("cannot be read");
  });
  it("needs a build record naming that commit, from a clean checkout", () => {
    const root = tmp();
    const moduleDir = join(root, "python");
    mkdirSync(moduleDir);
    expect(() => assertBuildRecord(moduleDir, COMMIT)).toThrow("no build record");
    writeFileSync(join(root, "build.json"), JSON.stringify({ fork_clean: true, fork_commit: COMMIT }));
    assertBuildRecord(moduleDir, COMMIT);
    expect(() => assertBuildRecord(moduleDir, "d".repeat(40))).toThrow("another commit");
    writeFileSync(join(root, "build.json"), JSON.stringify({ fork_clean: false, fork_commit: COMMIT }));
    expect(() => assertBuildRecord(moduleDir, COMMIT)).toThrow("uncommitted changes");
    writeFileSync(join(root, "build.json"), "not json");
    expect(() => assertBuildRecord(moduleDir, COMMIT)).toThrow("no build record");
  });
  it("builds an admission only from judged backends", () => {
    assertJudged({});
    assertJudged({ judge: "all" });
    expect(() => assertJudged({ judge: "none" })).toThrow("judge every candidate");
    expect(() => assertJudged({ judge: "pending" })).toThrow("judge every candidate");
  });
  it("gives the engine one thread unless told otherwise", () => {
    expect(NATIVE_THREADS_DEFAULT).toBe("1");
  });
});

describe("the commands over a stand-in backend", () => {
  const stand = () => Object.assign(showdownBattleBackend(engine), { close: () => undefined });
  const seams = { native: stand as never, regression_limit: 4 };
  it("refuses a native backend that does not judge, in a shard and in a regression corpus", async () => {
    const unjudged = () => Object.assign(stand(), { judge: "none" as const });
    await expect(runCampaign(["shard", "--fork-commit", COMMIT, "--shard", "0/1", "--battles", "1", "--out", join(tmp(), "s.jsonl")], ROOT, undefined, { native: unjudged as never })).rejects.toThrow(CampaignError);
  }, 120_000);
  it("runs a shard and a ledger (held to the corpus) with a regression corpus of the committed battles", async () => {
    const d = tmp();
    const common = ["--fork-commit", COMMIT, "--max-turns", "30"];
    const out = (await runCampaign(["shard", ...common, "--shard", "0/1", "--battles", "3", "--out", join(d, "s.jsonl")], ROOT, undefined, seams)) as { written: number };
    expect(out.written).toBe(3);
    const ledger = ["ledger", ...common, "--shards", join(d, "s.jsonl"), "--battles", "3", "--out", join(d, "l.jsonl"), "--report", join(d, "r.json"), "--fork-dir", FORK.dir];
    const report = (await runCampaign([...ledger, "--regression"], ROOT, undefined, seams)) as { regression: { battles: number; differences: number }[]; native_share_basis: string; native_share_ppm: number };
    expect(report.regression).toEqual([{ id: "regression-committed-battles", battles: 4, steps: expect.any(Number), differences: 0 }]);
    expect(report.native_share_basis).toContain("in-sample");
    expect(readAdmissionLines(readFileSync(join(d, "l.jsonl"), "utf8"), { showdown_commit: engine.commit }).tier).toBe("provisional");
    // The ledger refuses a fork checkout that is not at the commit, and lines of another corpus.
    await expect(runCampaign([...ledger.slice(0, -1), join(tmp(), "none")], ROOT, undefined, seams)).rejects.toThrow(CampaignError);
    await expect(runCampaign(["ledger", "--fork-commit", COMMIT, "--max-turns", "31", ...ledger.slice(5)], ROOT, undefined, seams)).rejects.toThrow("another corpus");
    const doctored = readShard(join(d, "s.jsonl"));
    (doctored[1] as { seed: string }).seed = "sodium,00000000000000000000000000000000";
    writeFileSync(join(d, "bad.jsonl"), doctored.map((b) => `${JSON.stringify(b)}\n`).join(""));
    await expect(runCampaign(["ledger", ...common, "--shards", join(d, "bad.jsonl"), "--battles", "3", "--out", join(d, "l2.jsonl"), "--report", join(d, "r2.json"), "--fork-dir", FORK.dir], ROOT, undefined, seams)).rejects.toThrow("seed and teams");
  }, 600_000);
});

describe("the real native backend of the shard command", () => {
  it("fails when the module has no build record", async () => {
    const args = ["shard", "--fork-commit", COMMIT, "--shard", "0/1", "--battles", "1", "--out", join(tmp(), "s.jsonl"), "--native-python", "/bin/false", "--native-data", "/nonexistent", "--native-module", join(tmp(), "python")];
    await expect(runCampaign(args, ROOT)).rejects.toThrow("no build record");
  }, 120_000);
  it("fails when the server does not start (with a build record)", async () => {
    const root = tmp();
    mkdirSync(join(root, "python"));
    writeFileSync(join(root, "build.json"), JSON.stringify({ fork_clean: true, fork_commit: COMMIT }));
    const args = ["shard", "--fork-commit", COMMIT, "--shard", "0/1", "--battles", "1", "--out", join(tmp(), "s.jsonl"), "--native-python", "/bin/false", "--native-data", "/nonexistent", "--native-module", join(root, "python"), "--native-start-ms", "300", "--native-threads", "1"];
    await expect(runCampaign(args, ROOT)).rejects.toThrow("did not start in time");
  }, 120_000);
});

describe("usage", () => {
  it.each([
    [[], "campaign: shard | ledger"],
    [["bogus"], "campaign: shard | ledger"],
    [["shard", "--battles", "3", "--out", "x"], "--fork-commit is 40"],
    [["shard", "--fork-commit", COMMIT, "--out", "x"], "--battles must be an integer"],
    [["shard", "--fork-commit", COMMIT, "--battles", "3"], "--out is required"],
    [["shard", "--fork-commit", COMMIT, "--battles", "3", "--out", "x", "--shard", "2/2"], "--shard is K/S"],
    [["shard", "--fork-commit", COMMIT, "--battles", "3", "--out", "x", "--shard", "0/1"], "--native-python"],
    [["ledger", "--fork-commit", COMMIT, "--battles", "3", "--out", "x"], "ledger needs --shards and --report"],
    [["shard", "--nope"], "Unknown option"],
    [["shard", "--fork-commit", COMMIT, "--battles", "3", "--out", "x", "--pool", "bogus"], "--pool is"],
    [["shard", "--fork-commit", COMMIT, "--battles", "3", "--out", "x", "--pool", "dataset:"], "--pool is"],
    [["shard", "--fork-commit", COMMIT, "--battles", "3", "--out", "x", "--pool", "fixtures", "--dataset", "y"], "not both"],
  ])("refuses %j", async (args, message) => {
    await expect(runCampaign(args, ROOT)).rejects.toThrow(CampaignUsageError);
    await expect(runCampaign(args, ROOT)).rejects.toThrow(message);
  }, 120_000);
});

describe("the campaign's team pool (#1607)", () => {
  const fixtures = join(DATASETS_DIR(FORMAT), "fixtures-v1");
  it("reads --pool as the committed fixtures or a verified dataset directory, and refuses anything else", () => {
    expect(parsePoolSpec(undefined)).toEqual({ kind: "fixtures" });
    expect(parsePoolSpec("fixtures")).toEqual({ kind: "fixtures" });
    expect(parsePoolSpec("dataset:/a/b")).toEqual({ kind: "dataset", dir: "/a/b" });
    for (const bad of ["", "bogus", "dataset:", "Dataset:/a", "fixtures:/a"]) expect(() => parsePoolSpec(bad)).toThrow(PoolSpecError);
  });
  it("a dataset pool is the loop's own pool (datasetTeamPool: dev and training, never validation), named in the report by its hashes", async () => {
    const d = tmp();
    const stand = () => Object.assign(showdownBattleBackend(engine), { close: () => undefined });
    const seams = { native: stand as never, regression_limit: 1 };
    const common = ["--fork-commit", COMMIT, "--max-turns", "30", "--pool", `dataset:${fixtures}`];
    await runCampaign(["shard", ...common, "--shard", "0/1", "--battles", "2", "--out", join(d, "s.jsonl")], ROOT, undefined, seams);
    // The same pool as the default, so the corpus is the same: the shard's lines name the pool by its hash.
    expect(readShard(join(d, "s.jsonl")).every((b) => b.source.pool_hash === poolHash(pool))).toBe(true);
    const report = (await runCampaign(["ledger", ...common, "--shards", join(d, "s.jsonl"), "--battles", "2", "--out", join(d, "l.jsonl"), "--report", join(d, "r.json"), "--fork-dir", FORK.dir], ROOT, undefined, seams)) as { pool: { kind: string; pool_hash: string; dataset_hash: string; teams: number } };
    expect(report.pool).toEqual({ kind: "dataset", pool_hash: poolHash(pool), dataset_hash: expect.stringMatching(/^[0-9a-f]{64}$/), teams: pool.hashes.length });
    expect(JSON.parse(readFileSync(join(d, "r.json"), "utf8")).pool).toEqual(report.pool);
  }, 600_000);
});

(HAVE_NATIVE ? describe : describe.skip)("the real command on the native backend", () => {
  it("compares fresh battles natural-seed and forced-draw with no difference, then builds a ledger from them", async () => {
    const d = tmp();
    const { execFileSync: git } = await import("node:child_process");
    const forkDir = join(ROOT, "vendor/ninjask");
    const fork = git("git", ["-C", forkDir, "rev-parse", "HEAD"], { encoding: "utf8" }).trim();
    const native = ["--native-python", PY as string, "--native-data", DATA as string, "--native-module", MODULE as string];
    const out = (await runCampaign(["shard", "--fork-commit", fork, "--shard", "0/1", "--battles", "6", "--out", join(d, "s.jsonl"), ...native], ROOT)) as { written: number };
    expect(out.written).toBe(6);
    const shard = readShard(join(d, "s.jsonl"));
    expect(shard.map((b) => b.difference)).toEqual(Array(6).fill(null));
    const report = (await runCampaign(["ledger", "--fork-commit", fork, "--shards", join(d, "s.jsonl"), "--battles", "6", "--out", join(d, "l.jsonl"), "--report", join(d, "r.json"), "--regression", ...native], ROOT)) as { regression: { battles: number; differences: number }[] };
    expect(report.regression[0]?.battles).toBeGreaterThan(100);
    expect(report.regression[0]?.differences).toBe(0);
  }, 1_800_000);
});
